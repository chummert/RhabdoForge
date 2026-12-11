"""
Optomotor reversal experiment (binocular mirror-symmetric microsaccadic sampling).

Reproduces (conceptually) the flight-simulator "drum" experiments described in:
    Supplementary Information, Section VII (p.102-108), "binocularMirrorSymmetricMicrosaccadicSampling"
    - a tethered fly surrounded by a rotating striped cup
    - the fly's (virtual) yaw torque is estimated from the perceived left/right optic flow
      imbalance between its two eyes, via a Hassenstein-Reichardt correlator (HR-EMD)
    - at certain stripe angular periods / rotation speeds, the two eyes' photoreceptor
      microsaccades desynchronise the perceived motion between the eyes, flipping the sign
      of the net estimated torque relative to the true stimulus rotation ("optomotor
      reversal")

This script does NOT move the fly/agent: the agent stays fixed at the arena centre and only
the striped cylindrical "cup" rotates. The torque is purely a derived readout from the
per-eye motion-detector signals, never fed back into the simulation (open loop).

Conditions:
    - cup diameter: small (2.5 cm) / big (5.0 cm)
    - rotation speed: 45 / 100 deg/s
    - bar angular resolution: 5 values per (cup, speed) combination (from the paper)
    - eye condition: binocular / left_only / right_only (one eye's EMD excluded from the
      combined torque readout; both eyes are still rendered)
    - microsaccades: enabled / disabled (Renderer.enable_microsaccades)

Trial timing: 1 s pause -> 2 s clockwise -> 1 s pause -> 2 s counter-clockwise -> (pause),
repeated N_REPEATS times.

Outputs: per-condition figures of optic flow / yaw-torque proxy traces (mean +/- per-trial),
saved as vector graphics (.svg and .pdf) in OUTPUT_DIR. No raw data is saved to disk.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import itertools

from pyglm import glm

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from rhabdoforge.engine import get_context, Agent, Scene, Asset
from rhabdoforge.engine.meshes import cylinder_geom
from rhabdoforge.engine.materials_utils import grating_texture
from rhabdoforge.compound_eyes import Model
from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle
from rhabdoforge.compound_eyes.helpers.waveguide import WaveguideAcceptance
from rhabdoforge.renderers import Renderer
from rhabdoforge.types import RandomnessMode, WORLD_FORWARD

from own.optic_flow_estimation import SignedHassensteinReichardtEMD


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

CUP_SMALL = 'small'
CUP_BIG = 'big'


PHASE_PAUSE1 = 'pause_pre'
PHASE_CW = 'cw'
PHASE_PAUSE2 = 'pause_mid'
PHASE_CCW = 'ccw'
PHASE_PAUSE3 = 'pause_post'

WORLD_FORWARD = glm.vec3(0.0, 0.0, -1.0)


@dataclass
class Configuration:

    # Cup diameters (metres)
    diameters_m: Dict[str, float] = field(default_factory=lambda: {
        CUP_SMALL: 0.05,
        CUP_BIG: 0.1,
    })
    cup_height_m: float = 0.3          # tall enough to exceed the eye's vertical FOV

    # Bar angular resolutions (degrees), exactly as listed in the paper, keyed by (cup, speed)
    bar_resolutions_deg: Dict[Tuple[str, float], List[float]] = field(default_factory=lambda: {
        (CUP_SMALL, 45.0):  [6.43], #[1.17, 2.34, 3.21, 6.43, 12.35],
        (CUP_SMALL, 100.0): [6.43], #[1.17, 2.34, 3.21, 6.43, 12.35],
        (CUP_BIG, 45.0):    [6.43], #[1.17, 2.34, 3.21, 6.43, 12.35],
        (CUP_BIG, 100.0):   [6.43], #[1.17, 2.34, 3.21, 6.43, 12.35],
    })

    rotation_speeds_deg_s: List[float] = field(default_factory=lambda: [45.0, 100.0]) # 45.0
    cup_conditions: List[str] = field(default_factory=lambda: [CUP_SMALL, CUP_BIG])
    microsaccade_conditions: List[bool] = field(default_factory=lambda: [True]) #, False

    # Trial timing (s)
    pause_s: float = 1.0
    rotate_s: float = 2.0
    n_repeats: int = 1 #10

    # Simulation
    time_step: float = 1.0 / 200.0       # fine enough for 100 deg/s rotation + microsaccades
    nb_samples: int = 128
    tau_delay: float = 0.020
    tau_highpass: float = 0.08
    emd_pooling_k: Optional[int] = None  # auto

    # Texture
    texture_height_px: int = 64
    texture_width_px: int = 2048

    # Output
    output_dir: Path = Path('own/outputs/optomotor_reversal')


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

@dataclass
class RunLog:

    time: List[float] = field(default_factory=list)
    phase: List[str] = field(default_factory=list)
    rotation_sign: List[float] = field(default_factory=list)   # +1 CW, -1 CCW, 0 pause
    left_flow: List[float] = field(default_factory=list)
    right_flow: List[float] = field(default_factory=list)
    torque: List[float] = field(default_factory=list)
    right_output: List[bool] = field(default_factory=list)
    left_output: List[bool] = field(default_factory=list)

    def arr(self, name: str) -> np.ndarray:
        return np.asarray(getattr(self, name), dtype=float)


Results = Dict[Tuple[str, float, float, str, bool], List[RunLog]]  # (cup, speed, bar_res, eye_cond, microsaccades) -> trials


# ---------------------------------------------------------------------
# Model / scene construction
# ---------------------------------------------------------------------

def make_drosophila_model() -> Model:
    model = Model.from_file(
        'assets/drosophila_scaffold.npz',
        bundle=drosophila_bundle(),
        acceptance=WaveguideAcceptance(),
    )
    model.scale(1e-6)   # model constructed in micrometres
    return model


def build_arena_cup(cfg: Configuration, cup_condition: str, bar_res_deg: float) -> Tuple[Scene, 'object']:
    """
    Builds the striped cylindrical arena ("cup") scene for one (diameter, bar resolution)
    condition. Ambient-only, shadow-free lighting (no directional sun / HDRI), to avoid the
    stripe self-shadowing issues we've run into with sun/HDRI-based lighting and to
    approximate the paper's "uniformly illuminated, no visible or only negligible shadows"
    ring-light setup.

    Returns (scene, cup_instance). The returned instance should be spun with
    `cup_instance.rotate_axis(angle_deg, 'up')` to simulate drum rotation.
    """

    radius = cfg.diameters_m[cup_condition] / 2.0
    height = cfg.cup_height_m

    # Bright, uniform (ambient-only, shadow-free) background. Renderer is built with
    # enable_direct=False, enable_shadows=False, so this ambient term is the sole light source,
    # which avoids the stripe self-shadowing / directional-light artefacts we've seen before.
    scene = Scene(background_color=(0.8, 0.8, 0.8))

    num_bands = 360.0 / bar_res_deg
    texture = grating_texture(
        width=cfg.texture_width_px,
        height=cfg.texture_height_px,
        num_bands=num_bands,
        orientation='vertical',     # vertical bars -> horizontal (yaw) motion when rotated
        wave_type='square',
    )

    verts, uv, faces = cylinder_geom(radius=radius, height=height, segments=720, inwards=True)
    # Centre the cylinder vertically around the eye height (fly sits at arena centre, y=0)
    verts = verts.copy()
    verts[:, 1] -= height / 2.0

    asset_cup = Asset.from_arrays(
        name=f'cup_{cup_condition}_{bar_res_deg:.3f}',
        vertices=verts, faces=faces, uv_coords=uv, texture=texture,
        sRGB=False,
    )
    cup_instance = scene.add_instance(asset=asset_cup, dynamic=True)

    return scene, cup_instance


# ---------------------------------------------------------------------
# Trial sequencing
# ---------------------------------------------------------------------

def _phase_schedule(cfg: Configuration) -> List[Tuple[str, float, float]]:
    """Returns [(phase_name, duration_s, rotation_sign), ...] for one repeat cycle."""
    return [
        (PHASE_PAUSE1, cfg.pause_s, 0.0),
        (PHASE_CW, cfg.rotate_s, +1.0),
        (PHASE_PAUSE2, cfg.pause_s, 0.0),
        (PHASE_CCW, cfg.rotate_s, -1.0),
        (PHASE_PAUSE3, cfg.pause_s, 0.0),
    ]


def run_trial(cfg: Configuration, context, renderer: Renderer, cup_instance, agent,
              left_eye, right_eye, model, rotation_speed_deg_s: float) -> RunLog:
    """
    Runs one full N_REPEATS-repeat pause/CW/pause/CCW/pause sequence (open loop: the cup
    rotates, the agent never moves), logging per-eye signed EMD estimates and the combined
    torque proxy at every simulated step.
    """

    left_emd = SignedHassensteinReichardtEMD(
        eye=left_eye, direction=(1.0, 0.0, 0.0),   # local "rightward" probe direction (cartesian)
        tau_delay=cfg.tau_delay, tau_highpass=cfg.tau_highpass, pooling_k=cfg.emd_pooling_k,
    )
    right_emd = SignedHassensteinReichardtEMD(
        eye=right_eye, direction=(1.0, 0.0, 0.0),
        tau_delay=cfg.tau_delay, tau_highpass=cfg.tau_highpass, pooling_k=cfg.emd_pooling_k,
    )

    log = RunLog()
    schedule = _phase_schedule(cfg)

    t0 = context.total_time
    renderer.clear_history()


    for _rep in range(cfg.n_repeats):
        for phase_name, duration_s, sign in schedule:

            phase_elapsed = 0.0
            while phase_elapsed < duration_s:

                # visualize for inspection
                while context.run_interactive(use_dashboard=False):
                    context.input()  # processes inputs from keyboard / gamepad etc (optional)

                    cup_instance.rotate_axis(rotation_speed_deg_s * context.dt, 'up')
                    # agent.rotate(yaw=5.0 * context.dt, degrees=True)

                    # Render one biological step
                    output = renderer.step()

                    context.display()

                pass
                for dt in context.run_headless(steps=1):

                    output = renderer.step()
                    dt = context.dt

                    if sign != 0.0:
                        cup_instance.rotate_axis(sign * rotation_speed_deg_s * dt, 'up')

                    if output is not None:
                        left_emd.process(output, dt)
                        right_emd.process(output, dt)

                        left_sig = left_emd.last_signed_estimate
                        right_sig = right_emd.last_signed_estimate
                        torque = right_sig - left_sig


                        log.time.append(context.total_time - t0)
                        log.phase.append(phase_name)
                        log.rotation_sign.append(sign)
                        log.left_flow.append(left_sig)
                        log.right_flow.append(right_sig)
                        log.torque.append(torque)


                    phase_elapsed += dt

    visual_output = renderer.history
    left_forwardOmmat = model.left_ommatidia.query_directions(WORLD_FORWARD)
    left_idx = left_forwardOmmat[0]._omm_indices

    right_forwardOmmat = model.right_ommatidia.query_directions(WORLD_FORWARD)
    right_idx = right_forwardOmmat[0]._omm_indices

    left_output = visual_output.per_ommatidium.radiance[:, left_idx, :]
    right_output = visual_output.per_ommatidium.radiance[:, right_idx, :]

    log.left_output = left_output.tolist()
    log.right_output = right_output.tolist()


    return log


# ---------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------

def run_all_trials(cfg: Configuration) -> Results:

    context = get_context()
    context.time_step = cfg.time_step

    model = make_drosophila_model()
    left_eye = model.eyes_by_side('left')[0]
    right_eye = model.eyes_by_side('right')[0]


    agent = Agent(position=(0.0, 0.0, 0.0))

    results: Results = {}

    for cup_condition in cfg.cup_conditions:
        for speed in cfg.rotation_speeds_deg_s:

            bar_resolutions = cfg.bar_resolutions_deg[(cup_condition, speed)]

            for bar_res_deg in bar_resolutions:

                scene, cup_instance = build_arena_cup(cfg, cup_condition, bar_res_deg)

                for microsaccades in cfg.microsaccade_conditions:

                    renderer = Renderer(
                        model=model, scene=scene, agent=agent,
                        nb_samples=cfg.nb_samples,
                        time_dithering=True,
                        randomness_mode=RandomnessMode.Halton,
                        enable_microsaccades=microsaccades,
                        track_history=True, batch_size=1,
                        enable_direct=False, enable_shadows=False, enable_ambient=True,
                    )

                    print(f'[run] cup={cup_condition} speed={speed:.0f} bar_res={bar_res_deg:.3f}deg '
                          f'microsaccades={microsaccades}')

                    log = run_trial(
                        cfg, context, renderer, cup_instance, agent,
                        left_eye, right_eye, model, speed,
                    )

                    key = (cup_condition, speed, bar_res_deg, microsaccades)
                    results[key] = [log]

    context.free()
    return results


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

CMAP_NAME = 'viridis'


def plot_condition_figure(axes, cfg: Configuration, results: Results, cup_condition: str,
                           speed: float, microsaccades: bool): # -> plt.Axes:
    """One figure: torque trace across the full pause/CW/pause/CCW/pause x N_REPEATS
    sequence, one line per bar resolution, for a fixed (cup, speed, eye_condition,
    microsaccade) combination."""

    bar_resolutions = cfg.bar_resolutions_deg[(cup_condition, speed)]
    cmap = matplotlib.colormaps[CMAP_NAME]



    for i, bar_res_deg in enumerate(bar_resolutions):
        key = (cup_condition, speed, bar_res_deg, microsaccades)
        if key not in results or not results[key]:
            continue

        log = results[key][0]
        t = log.arr('time')
        torque = log.arr('torque')
        left_flow = log.arr('left_flow')
        right_flow = log.arr('right_flow')
        start_idx = int(np.searchsorted(t, cfg.pause_s/2, side="left"))

        color = cmap(i / max(1, len(bar_resolutions) - 1))
        axes[0].plot(t[start_idx:], torque[start_idx:], color=color, lw=1.0, label=f'{bar_res_deg:.2f}°')
        axes[1].plot(t[start_idx:], left_flow[start_idx:], color=color, lw=1.0, label=f'{bar_res_deg:.2f}°')
        axes[2].plot(t[start_idx:], right_flow[start_idx:], color=color, lw=1.0, label=f'{bar_res_deg:.2f}°')

    # Shade CW/CCW phases of every repeat cycle for readability
    cycle_len = sum(d for _, d, _ in _phase_schedule(cfg))
    cw_start = cfg.pause_s
    cw_end = cw_start + cfg.rotate_s
    ccw_start = cw_end + cfg.pause_s
    ccw_end = ccw_start + cfg.rotate_s

    for rep in range(cfg.n_repeats):
        offset = rep * cycle_len
        for i in range(len(axes)):
            axes[i].axvspan(offset + cw_start, offset + cw_end, color='tab:blue', alpha=0.06, lw=0)
            axes[i].axvspan(offset + ccw_start, offset + ccw_end, color='tab:orange', alpha=0.06, lw=0)

    axes[0].axhline(0.0, color='k', lw=0.6, ls='--')
    axes[-1].set_xlabel('Time (s)')
    axes[0].set_ylabel('Yaw torque proxy (a.u.)')
    axes[1].set_ylabel('Left flow')
    axes[2].set_ylabel('Right flow')
    ms_label = 'Mov.Rc' if microsaccades else 'Non=-mov.Rc'
    axes[0].set_title(f'{cup_condition} cup | {speed:.0f}°/s | {ms_label}') #| {eye_condition}
    axes[-1].legend(title='Bar resolution', fontsize=8, ncol=2, loc='upper right')

    return axes

def plot_receptor_outputs(cfg: Configuration, results: Results, cup_condition: str,
                           speed: float, microsaccades: bool):

    bar_resolutions = cfg.bar_resolutions_deg[(cup_condition, speed)]
    cmap = matplotlib.colormaps[CMAP_NAME]

    fig, axes = plt.subplots(nrows=7, ncols=len(bar_resolutions), figsize=(15, 9), sharex=True, sharey='row')



    for i, bar_res_deg in enumerate(bar_resolutions):
        key = (cup_condition, speed, bar_res_deg, microsaccades)
        if key not in results or not results[key]:
            continue

        log = results[key][0]
        t = log.arr('time')
        left_output = log.arr('left_output')
        right_output = log.arr('right_output')
        start_idx = int(np.searchsorted(t, cfg.pause_s / 2, side="left"))

        for rc in range(left_output.shape[-1]):
            axes[rc,i].plot(t[start_idx:], left_output[start_idx:,0,rc], color=cmap(0.0), lw=1.0, label=f'{bar_res_deg:.2f}°')
            axes[rc,i].plot(t[start_idx:], right_output[start_idx:,0,rc], color=cmap(1.0), lw=1.0, label=f'{bar_res_deg:.2f}°')

    # Shade CW/CCW phases of every repeat cycle for readability
    cycle_len = sum(d for _, d, _ in _phase_schedule(cfg))
    cw_start = cfg.pause_s
    cw_end = cw_start + cfg.rotate_s
    ccw_start = cw_end + cfg.pause_s
    ccw_end = ccw_start + cfg.rotate_s

    for rep in range(cfg.n_repeats):
        offset = rep * cycle_len
        for ax in axes.reshape(-1):
            ax.axvspan(offset + cw_start, offset + cw_end, color='tab:blue', alpha=0.06, lw=0)
            ax.axvspan(offset + ccw_start, offset + ccw_end, color='tab:orange', alpha=0.06, lw=0)


    axes[-1,0].set_xlabel('Time (s)')
    axes[-1,0].set_ylabel('Radiance (binocular)')
    ms_label = 'microsaccades ON' if microsaccades else 'microsaccades OFF'
    axes[0,0].set_title(f'{cup_condition} cup | {speed:.0f}°/s | {eye_condition} | {ms_label}')
    axes[-1,-1].legend(title='Bar resolution', fontsize=8, ncol=2, loc='upper right')

    return fig


def plot_all_figures(cfg: Configuration, results: Results) -> None:

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    combos = itertools.product(
        cfg.cup_conditions, cfg.rotation_speeds_deg_s, cfg.microsaccade_conditions #cfg.eye_conditions,
    )
    num_conditions = len(cfg.cup_conditions)* len(cfg.rotation_speeds_deg_s)  * len(cfg.microsaccade_conditions) #*len(cfg.eye_conditions)
    fig, ax = plt.subplots(nrows=3, ncols=num_conditions, figsize=(15, 9))

    ct =0
    for cup_condition, speed, microsaccades in combos: #eye_condition,
        axes = ax[:,ct]
        _ = plot_condition_figure(axes, cfg, results, cup_condition, speed,  microsaccades) #eye_condition,
        fig_rc = plot_receptor_outputs(cfg, results, cup_condition, speed,  microsaccades) #eye_condition,

        ms_tag = 'msON' if microsaccades else 'msOFF'
        stem = f'{cup_condition}_{speed:.0f}dps_{ms_tag}'#_{eye_condition}

        fig_rc.tight_layout()
        fig_rc.savefig(cfg.output_dir / f'RcOut_{stem}.svg', format='svg')
        fig_rc.savefig(cfg.output_dir / f'RcOut_{stem}.pdf', format='pdf')
        plt.close(fig_rc)

        print(f'[plot] saved {stem}.svg / .pdf')
        ct = ct + 1


    fig.tight_layout()
    fig.savefig(cfg.output_dir / f'{stem}.svg', format='svg')
    fig.savefig(cfg.output_dir / f'{stem}.pdf', format='pdf')


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------

if __name__ == '__main__':

    cfg = Configuration()

    results = run_all_trials(cfg)


    plot_all_figures(cfg, results)

    print('Done.')
