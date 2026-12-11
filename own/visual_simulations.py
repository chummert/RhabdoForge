"""
Visual simulations:
- moving edge (step edge) sweeping across the visual field
- approach/recede from an edge
- gap array traversal
- optional comparison with FlyVis receptor outputs
"""


'''ToDos?:
make my depth map more similar to a reasonable neural network output: the model doesn't need to learn true depth, it could also learn relative depth or something like:
there is something at a salient depth there in my visual field.

'''
from pathlib import Path
from datetime import datetime
import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from flyvis import utils
from flyvis.analysis.animations.hexscatter import HexScatter
from flyvis.datasets.moving_bar import MovingEdge
from sympy.plotting.textplot import rescale
from pyglm import glm

# from own.make_gapEnvironment import start_x
from rhabdoforge.engine import get_context, Agent, Scene, Asset
from rhabdoforge.engine.scene import InstanceGroup
from rhabdoforge.engine.lights import AreaLight, PointLight
from rhabdoforge.engine.meshes import plane_geom
from rhabdoforge.engine.movement import Curve, Trajectory
from rhabdoforge.compound_eyes import Model
from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle
from rhabdoforge.compound_eyes.helpers.waveguide import WaveguideAcceptance
from rhabdoforge.renderers import Renderer
from rhabdoforge.types import RandomnessMode
from rhabdoforge.geometry.spherical import spherical_to_cartesian
from rhabdoforge.engine.meshes import CUBE_VERTICES, CUBE_INDICES
from rhabdoforge.compound_eyes.helpers.resampling import (
    _hex_to_xy,
    DiscreteResampler,
    SamplingGrid,
    plot_flyvis_frame,
    flyvis_hex_uv,
)

### optic flow experiment imports
from flyvis import utils
from flyvis.analysis.visualization.plots import hex_flow
from examples.tunnel_POC import Configuration
from rhabdoforge.compound_eyes.helpers.alignment import BundlesAligner
from rhabdoforge.types import WORLD_FORWARD, OverlayColormap, WORLD_BACKWARD
from rhabdoforge.neuromorphic.basic_models import HassensteinReichardtEMD, GradientFlowDetector


'''ToDo:
- Moving edge orientation real fix: always build edge in front of agent, then translate and rotate agent (yaw-axis?) so that right eye is looking straight at plane middle. 
In agent trajectory definition rotate the agent (roll axis?) so that edge matches flyvis orientations.
- what's up with polar plot?
- reorganize code
- try training (with optic flow?)
'''

# ---------------------------------------------------------------------
# Global config
# ---------------------------------------------------------------------

EXPERIMENT =  "moving_edge"  # "moving_edge" | "approach_edge" | "gap_array"

COMPARE_FLYVIS = True
SAVE_EXPERIMENT = False
SAVE_FIG = True
ENABLE_ANIMATIONS = False  # animate_in_notebook() assumes a Jupyter cell context;
                            # calling it from a plain script is a likely source of
                            # the matplotlib colorbar crash. Leave off until a
                            # script-safe save/export method is confirmed.

ENABLE_DYNAMICS = False
ENABLE_SHADOWS  = True
HEADLESS = True

ENABLE_WIRING_DIAGNOSTICS = False   # receptor arrangement / wiring sanity plots (run once)
ENABLE_T4C_TUNING = True          # direction-tuning curve across all EDGE_ANGLES_DEG

# Receptor-level traces are flat outside this window (edge hasn't reached the central
# cartridge / lamina cell yet, or has already fully passed) - trim plots to this range.
PLOT_T_START = 0.5
PLOT_T_END = 2.0

SAMPLES_PER_RHABDOMERE = 64
BATCH_SIZE = 1000
DT = 1 / 50.0

OUTPUT_DIR = Path("datasets")
FIGUERS_DIR = Path.home() / "ResearchProject_depthPercept/plots/rhabdoFlyvis/"

BLENDER_FILE = "gapArray1to5_wPath"
GAP_DATA_DIR = Path.home() / "Programming/blender"

SELECTED_AZIMUTHS_DEG = [-20, 0, 20]
SELECTED_ELEVATION_DEG = 0.0

# Moving-edge stimulus, matched to FlyVis's MovingEdge parameterisation
EDGE_OFFSETS = [-10, 11]        # sweep start/end, FlyVis LED units
EDGE_INTENSITIES = [0] #[0, 1]
EDGE_SPEEDS = [19]              # FlyVis speed units (angular speed of the edge)
EDGE_HEIGHT = 80                # unused for geometry now (see EDGE_SPAN_DEG below);
                                 # kept only because MovingEdge's constructor wants it
EDGE_ANGLES_DEG = list(np.arange(0, 360, 45)) # list(np.arange(0, 360, 30))
EDGE_T_PRE = 1.0
EDGE_T_POST = 1.0
EDGE_POST_PAD_MODE = "continue"

FLYVIS_OFFSET_LED_DEG = 2.25     # deg per LED unit, for converting EDGE_OFFSETS -> deg
FLYVIS_SPEED_LED_DEG = 5.8       # deg/s per FlyVis speed unit

BAR_DISTANCE = 1.0
GREY = 0.5                                   # flyvis background level
WORLD_UP = np.array([0.0, 1.0, 0.0])         # RhabdoForge is Y-up (your flight curves are built as [x, z, y])
EDGE_SPAN_DEG = 175.0                        # plane size: just has to exceed the eye's FOV
FLIP_WINDING = False                         # set True if the scene still renders as uniform grey/black


# Approach/recede stimulus
APPROACH_START_Z = 8.0
APPROACH_END_Z = 2.0
APPROACH_SPEED = 1.5

_LUM_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


'''
Debug notes (kept for context, do not re-add the stale ToDo items below - they are
now implemented further down in this file):

- Receptor-base difference (flyvis vs RhabdoForge): CONFIRMED, and it is a genuine
  structural difference, not a bug. In flyvis's connectome (`ConnectomeFromAvgFilters`),
  every cell type (R1-R8, L1-L5, ...) has exactly one node per hex column (u, v); R1..R6
  feeding a given lamina cartridge's L1 all sit at the *same* (u, v) as that L1 (verified:
  for the central L1 at (0,0), all 6 R1-R6 source nodes are also at (0,0), see
  `plot_receptor_wiring_diagram`). So flyvis's "R1..R6 of one ommatidium" are NOT distinct
  angular samples in the connectome graph - the optical superposition (each of the 6
  outer receptors of a cartridge actually looking through a different, neighbouring facet)
  is pre-baked into the rendering step (`BoxEye`/`render_bar`), which already collapses
  each hex column to a single scalar before it ever reaches the network. That is why
  `make_flyvis_moving_bar_stimulus` just repeats the same per-hexal movie value 8x
  (`np.repeat(movie[:, None, :], 8, axis=1)`) - flyvis approximates all receptors of a
  cartridge as receiving an identical signal, whereas RhabdoForge's neural_superposition
  wiring (`Model.cartridge_indices`) genuinely raytraces R1-R6 from 6 different physical
  ommatidia converging on one cartridge. This makes direct RhabdoForge<->flyvis
  receptor-level comparison approximate by construction, not just noisy: flyvis's "ground
  truth" per-receptor signal is already spatially pooled/idealised.

- RhabdoForge radiance vs flyvis input units ("radiance mismatch"): NOT a bug, but a real
  units/calibration mismatch that does make raw-value comparisons meaningless. flyvis's
  MovingEdge stimulus is a synthetic image with fixed, hand-picked levels: background
  luminance is hard-coded to GREY=0.5 and the edge to one of `intensities` (typically 0 or
  1) - see `flyvis.datasets.moving_bar.MovingBar.bg_intensity`. RhabdoForge's `.radiance`
  (`VisualOutput.radiance`, mean of the adapted RGB channels) is a physically-raytraced,
  Naka-Rushton-adapted signal driven by the actual scene lighting (sky texture + textured
  plane luminance), so its absolute scale depends on scene brightness, the eye's
  photon-adaptation state, and the arbitrary 0-255 texture luminance chosen in
  `make_textured_plane` - there is no reason for it to land near [0, 1] or straddle 0.5.
  That's why plots comparing raw RhabdoForge radiance directly against flyvis's normalised
  input can look offset/scaled relative to each other even when the underlying spatial
  pattern (edge sweeping across the retina) matches. `calibrate_to_flyvis()` in this file
  already implements the fix: an affine per-movie rescaling that maps the RhabdoForge
  background level to flyvis's GREY=0.5 and the edge level to the target `intensity`
  (using the first/last frame of each movie, where the sweep is known to be background/
  edge-only, as calibration anchors). Use `rhabdo_input = calibrate_to_flyvis(remapped,
  intensity)` instead of the raw `remapped` array whenever comparing absolute levels
  against flyvis (e.g. before running `simulate_flyvis_receptors`, which drives the
  network and is far more sensitive to absolute drive than the qualitative wiring/shape
  comparisons here).

See `run_moving_edge_orientation` for where the new diagnostic plots are invoked, and
`plot_receptor_wiring_diagram`, `plot_input_sanity_check`, `plot_central_ommatidium_receptors`,
`plot_central_cartridge_vs_lamina`, and `run_t4c_direction_tuning` below for the analyses.
'''
# ---------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------

def save_take(rows: list, layout: dict, meta: dict) -> None:
    if not rows:
        print("[record] nothing to save (empty take)")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    stem = f"{meta['environment']}_{datetime.now():%Y%m%d_%H%M%S}"

    df = pl.DataFrame(rows).with_columns(
        pl.col("output_per_cartridge").cast(pl.List(pl.Float32))
    )
    df.write_parquet(OUTPUT_DIR / f"{stem}.parquet")
    np.savez(OUTPUT_DIR / f"{stem}_layout.npz", **layout)

    with open(OUTPUT_DIR / f"{stem}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[record] saved {len(rows)} frames -> {stem}.parquet")


# ---------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------
def get_eye_axis(model, eye_side: str) -> np.ndarray:
    """Mean optical axis of the right eye (unit vector), in the model/agent frame.

    Assumes the agent is at its default orientation, so model frame == world frame.
    """
    dirs = np.asarray(model.ommatidia_by_side(eye_side).directions, dtype=float)
    axis = dirs.mean(axis=0)
    return axis / np.linalg.norm(axis)

def make_textured_plane(name: str, v0, v1, v2, v3, luminance: int, texture_size: int = 32) -> Asset:
    texture = np.ones((texture_size, texture_size), dtype=np.uint8) * luminance
    verts, uv, faces = plane_geom(v0, v1, v2, v3)
    return Asset.from_arrays(name=name, vertices=verts, faces=faces, uv_coords=uv, texture=texture)

def edge_frame(view_axis: np.ndarray, orientation_deg: float):
    """Orthonormal frame (d, motion, long) with motion x long == d.

    d       : viewing axis (agent -> plane)
    motion  : direction the edge moves across the retina; orientation_deg rotates it
              within the plane perpendicular to d (0 = matches flyvis's MovingEdge
              convention: boundary horizontal, motion vertical)
    long    : the edge's long axis (the boundary line itself)

    Note: flyvis's MovingEdge angle=0 renders a *horizontal* boundary that sweeps
    *vertically* (see flyvis.datasets.rendering.utils.render_bars_cartesian +
    rotate_image - angle=0 bar spans the full image width, moving in y). The naive
    e1/e2 basis below has e1 horizontal (roughly world-right) and e2 vertical
    (roughly world-up), so a plain th=orientation_deg would give the OPPOSITE
    convention (vertical boundary at angle=0). The + pi/2 phase shift below fixes
    that mismatch while preserving motion x long == d for every angle - see the
    debug notes near the top of this file.
    """
    d = view_axis / np.linalg.norm(view_axis)
    ref = WORLD_UP if abs(d @ WORLD_UP) < 0.95 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, d)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)                      # e1 x e2 == d

    th = np.radians(orientation_deg) # + np.pi / 2.0  # phase shift to match flyvis's angle=0 convention
    motion = np.cos(th) * e1 + np.sin(th) * e2
    long_axis = -np.sin(th) * e1 + np.cos(th) * e2
    return d, motion, long_axis

def make_moving_edge_scene(view_axis, orientation_deg: float, intensity: float,
                           distance: float = BAR_DISTANCE, span_deg: float = EDGE_SPAN_DEG) -> Scene:
    """Grey field with one half-plane of luminance `intensity` behind the moving boundary.

    The plane is perpendicular to the eye's optical axis and centred in front of it. The edge is
    fixed in the world; the agent translates along -motion, so the boundary sweeps across the
    retina along +motion. The already-swept region is the -motion side, so the plane extends
    from the boundary toward -motion and the +motion side stays background grey.
    """
    scene = Scene(background_color=[GREY, GREY, GREY])

    d, motion, long_axis = edge_frame(view_axis, orientation_deg)
    half = distance * np.tan(np.radians(span_deg) / 2.0)
    center = distance * d

    # Same vertex order as the original bar (which rendered): first edge along +motion,
    # second along +long, so the normal is motion x long == d (pointing away from the agent).
    corners = [
        center - 2.0 * half * motion - half * long_axis,
        center                       - half * long_axis,
        center                       + half * long_axis,
        center - 2.0 * half * motion + half * long_axis,
    ]
    if FLIP_WINDING:
        corners = [corners[0], corners[3], corners[2], corners[1]]

    edge = make_textured_plane(
        f"edge_{orientation_deg:g}_{intensity:g}", *corners,
        luminance=int(round(255 * intensity)),
    )
    scene.add_instance(edge)
    return scene


def make_edge_scene(distance: float = BAR_DISTANCE) -> Scene:
    """Static half-field bright plane against dark background, for the approach/recede experiment."""
    scene = Scene(background_color=[0.02, 0.02, 0.02])
    bright_half = make_textured_plane(
        "bright_half_field",
        v0=[0.0, -8.0, distance], v1=[0.0, 8.0, distance],
        v2=[8.0, 8.0, distance], v3=[8.0, -8.0, distance],
        luminance=255,
    )
    scene.add_instance(bright_half)
    return scene


def make_gap_array_scene() -> tuple[Scene, dict]:
    scene = Scene(background_color=[0.2, 0.2, 0.2])
    obj_path = GAP_DATA_DIR / f"{BLENDER_FILE}.obj"
    npz_path = GAP_DATA_DIR / f"{BLENDER_FILE}.npz"
    scene.load(obj_path)
    gap_data = dict(np.load(npz_path))
    return scene, gap_data




# ---------------------------------------------------------------------
# Model / renderer helpers
# ---------------------------------------------------------------------

def make_drosophila_model() -> Model:
    model = Model.from_file(
        "assets/drosophila_scaffold.npz",
        bundle=drosophila_bundle(),
        acceptance=WaveguideAcceptance(),
    )
    #        neural_superposition=True,
    model.scale(1e-6)
    return model


def make_renderer(scene: Scene, model: Model, agent: Agent, ENABLE_DYNAMICS: bool=True, ENABLE_SHADOWS: bool=True) -> Renderer:
    renderer = Renderer(
        model=model, scene=scene, agent=agent,
        nb_samples=SAMPLES_PER_RHABDOMERE,
        time_dithering=True,
        randomness_mode=RandomnessMode.Halton,
        enable_microsaccades=ENABLE_DYNAMICS,
        enable_direct=True, enable_shadows=ENABLE_SHADOWS, enable_ambient=True,
        track_history=True, batch_size=1,
    )
    renderer.hybrid_sampling = True
    renderer.photon_concentration = 0.0
    return renderer


def model_layout(model: Model) -> dict:
    cart = model.ommatidia.cartridges
    N, R = model.shape
    return {
        "N": N, "R": R,
        "azimuth": np.asarray(cart.rhabdomere_azimuth, dtype=np.float32),
        "elevation": np.asarray(cart.rhabdomere_elevation, dtype=np.float32),
    }


def make_linear_trajectory(start, end, speed: float, n_points: int = 64, loop: bool = False) -> Trajectory:
    points = np.linspace(np.asarray(start, dtype=float), np.asarray(end, dtype=float), n_points)
    return Trajectory(Curve(points), speed=speed, loop=loop)


def make_sinusoidal_trajectory(start, end, speed: float, amplitude: float = 0.1,
                                n_cycles: float = 3.0, wavelength: float | None = None,
                                height_axis: int = 1, min_height: float | None = None,
                                phase: float = 0.0, n_points: int = 96,
                                loop: bool = False) -> Trajectory:
    """Build a Trajectory from `start` to `end` with a sinusoidal height variation added
    on top of the straight-line path, to avoid the degenerate "flat floor" case where the
    depth target is ~constant and the network/decoder can trivially collapse its output
    (which drives the EPE/L2 loss to exactly 0 and triggers the sqrt(0) gradient singularity).

    `start`/`end` follow the same (x, height/up, forward) convention used elsewhere in this
    file (e.g. `agent.position = (y_disp, z_disp, 0)`), so the sinusoid is added on
    `height_axis` (default 1, i.e. the up axis) by default.

    Args:
        start, end: 3-vectors (or array-likes), trajectory endpoints.
        speed: forward speed passed through to Trajectory.
        amplitude: peak deviation (in scene units) of the height oscillation.
        n_cycles: number of full sine cycles over the length of the path. Ignored if
            `wavelength` is given.
        wavelength: if given, overrides `n_cycles`; number of cycles is derived from the
            straight-line start->end distance divided by `wavelength`.
        height_axis: index (0, 1 or 2) of the position component to oscillate.
        min_height: if given, clips the oscillated height component to this minimum so the
            path can never dip through/below the floor (e.g. pass -FlOOR_z + small margin).
        phase: phase offset (radians) added to the sinusoid; useful to decorrelate multiple
            trajectories sampled with the same amplitude/n_cycles.
        n_points: number of waypoints used to build the underlying Curve. The Curve
            interpolates piecewise-linearly between them and reparameterises by arc length,
            so this just controls how finely the sinusoid is resolved.
        loop: passed through to Trajectory.

    Returns:
        A Trajectory following the oscillating path from `start` to `end`.
    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    t = np.linspace(0.0, 1.0, n_points)
    points = start[None, :] + t[:, None] * (end - start)[None, :]

    if wavelength is not None:
        path_length = float(np.linalg.norm(end - start))
        n_cycles = path_length / max(wavelength, 1e-8)

    oscillation = amplitude * np.sin(2.0 * np.pi * n_cycles * t + phase)
    points[:, height_axis] += oscillation

    if min_height is not None:
        points[:, height_axis] = np.clip(points[:, height_axis], min_height, None)

    return Trajectory(Curve(points), speed=speed, loop=loop)


# ---------------------------------------------------------------------
# Simulation runners
# ---------------------------------------------------------------------

def run_trajectory_simulation(context, agent: Agent, renderer: Renderer, trajectory: Trajectory,
                               n_frames: int, align: bool = True, HEADLESS: bool = False,
                               stop_at_finish: bool = True) -> dict:
    """
    Args:
        stop_at_finish: if True (default), stops as soon as `trajectory.is_finished`, so
            the number of frames produced varies with the trajectory's arc length/speed.
            Set to False to always run exactly `n_frames` steps - once a non-looping
            Trajectory finishes, `advance()` clamps to the curve's end point, so the
            extra frames are static repeats of the final position/orientation. Use this
            when multiple trajectories (e.g. different sinusoidal phases at the same
            nominal speed) need to be stacked into one array and must share length T.
    """
    positions, gazes, times = [], [], []
    context.reset_timers()
    if not HEADLESS:
        while context.run_interactive(use_dashboard=False):
            context.input()
            # agent.follow(trajectory, dt=context.dt, align=align)
            output = renderer.step()
            if output is not None:
                positions.append(np.asarray(agent.position, dtype=float))
                gazes.append(np.asarray(agent.forward, dtype=float))
                times.append(context.total_time)
            context.display()
    else:
        for _ in context.run_headless(n_frames, reset_timers=True):
            agent.follow(trajectory, dt=context.dt, align=align)
            output = renderer.step()
            if output is not None:
                positions.append(np.asarray(agent.position, dtype=float))
                gazes.append(np.asarray(agent.forward, dtype=float))
                times.append(context.total_time)
            if stop_at_finish and trajectory.is_finished:
                break

    return {"output": renderer.history, "pos": np.asarray(positions),
            "gaze": np.asarray(gazes), "t": np.asarray(times)}




def make_flyvis_matched_agent_trajectory(motion: np.ndarray, distance: float, n_stim_frames: int,
                                         speed_units: float = EDGE_SPEEDS[0]):
    """Translate the agent along -motion so the fixed edge sweeps across the retina at the
    angular speed of flyvis's MovingEdge.

    Returns (trajectory, first_motion_frame, last_motion_frame). Create the Agent at
    trajectory.curve.points[0].
    """
    pre_frames = int(round(EDGE_T_PRE / DT))
    post_frames = int(round(EDGE_T_POST / DT))
    first_motion_frame = pre_frames
    last_motion_frame = max(first_motion_frame, n_stim_frames - post_frames - 1)

    start_offset = distance * np.tan(np.radians(EDGE_OFFSETS[0] * FLYVIS_OFFSET_LED_DEG))
    end_offset = distance * np.tan(np.radians(EDGE_OFFSETS[1] * FLYVIS_OFFSET_LED_DEG))

    start = -start_offset * motion
    end = -end_offset * motion

    linear_speed = distance * np.radians(speed_units * FLYVIS_SPEED_LED_DEG)
    points = np.linspace(start, end, max(2, last_motion_frame - first_motion_frame + 1))
    trajectory = Trajectory(Curve(points), speed=linear_speed, loop=False)
    return trajectory, first_motion_frame, last_motion_frame




def run_flyvis_timed_trajectory_simulation(context, agent: Agent, renderer: Renderer, trajectory: Trajectory,
                                            n_frames: int, first_motion_frame: int, last_motion_frame: int) -> dict:
    positions, gazes, times = [], [], []

    # Each moving-edge orientation is a fresh simulation: the sim clock must start at t=0
    # for every call, otherwise context.total_time keeps accumulating across orientations
    # (run_headless does not reset the clock by default).
    if not HEADLESS:
        context.reset_timers()
        while context.run_interactive(use_dashboard=False):
            context.input()
            agent.follow(trajectory, dt=context.dt, align=False)
            output = renderer.step()
            if output is not None:
                positions.append(np.asarray(agent.position, dtype=float))
                gazes.append(np.asarray(agent.forward, dtype=float))
                times.append(context.total_time)
            context.display()
    else:
        for frame_idx, _ in enumerate(context.run_headless(n_frames, reset_timers=True)):
            if first_motion_frame <= frame_idx <= last_motion_frame:
                agent.follow(trajectory, dt=context.dt, align=False)
            output = renderer.step()
            if output is not None:
                positions.append(np.asarray(agent.position, dtype=float))
                gazes.append(np.asarray(agent.forward, dtype=float))
                times.append(context.total_time)

    return {"output": renderer.history, "pos": np.asarray(positions),
            "gaze": np.asarray(gazes), "t": np.asarray(times)}


# ---------------------------------------------------------------------
# Response extraction
# ---------------------------------------------------------------------

def cartridge_directions_deg(layout: dict) -> tuple[np.ndarray, np.ndarray]:
    az = np.asarray(layout["azimuth"], dtype=np.float64)
    el = np.asarray(layout["elevation"], dtype=np.float64)
    az_mean = np.arctan2(np.sin(az).mean(axis=1), np.cos(az).mean(axis=1))
    return np.degrees(az_mean), np.degrees(el.mean(axis=1))


def pick_ommatidia_by_direction(layout: dict, azimuth_deg, elevation_deg: float = 0.0, candidates=None) -> np.ndarray:
    az, el = cartridge_directions_deg(layout)
    requested_az = np.atleast_1d(np.asarray(azimuth_deg, dtype=float))
    requested_el = np.broadcast_to(np.atleast_1d(np.asarray(elevation_deg, dtype=float)), requested_az.shape)

    pool = np.arange(az.size) if candidates is None else np.asarray(candidates)
    if candidates is not None and pool.dtype == bool:
        pool = np.flatnonzero(pool)
    pool = pool.astype(int).ravel()

    chosen = []
    for a, e in zip(requested_az, requested_el):
        d_az = (az[pool] - a + 180.0) % 360.0 - 180.0
        d_el = el[pool] - e
        chosen.append(int(pool[np.argmin(d_az**2 + d_el**2)]))
    return np.asarray(chosen, dtype=int)


def rhabdo_luminance_per_cartridge(visual_output) -> np.ndarray:
    """(T, N), averaged over rhabdomeres."""
    pc = visual_output.per_cartridge.data
    lum = (pc[..., :3] * _LUM_WEIGHTS).sum(axis=-1)
    return lum.mean(axis=-1)


# ---------------------------------------------------------------------
# FlyVis helpers
# ---------------------------------------------------------------------

def make_flyvis_network():
    import flyvis
    network_view = flyvis.NetworkView(flyvis.results_dir / "flow/0000/000")
    return network_view.init_network()


def flyvis_receptor_xy(network, receptor_type: str = "R1") -> np.ndarray:
    nodes = network.connectome.nodes
    u, v = nodes.u[:], nodes.v[:]
    idx = network.stimulus.layer_index[receptor_type]
    uv = np.asarray(list(zip(u[idx].ravel(), v[idx].ravel())))
    return _hex_to_xy(uv)


def flyvis_target_grid(network) -> SamplingGrid:
    xy = flyvis_receptor_xy(network, receptor_type="R1")
    return SamplingGrid.from_positions2d(xy, name="flyvis_R1_grid")


def make_flyvis_moving_bar_stimulus(dataset: MovingEdge, sequence_idx: int) -> np.ndarray:
    """FlyVis MovingEdge stimulus as network input, shape (1, T, 8, 721)."""
    movie = np.asarray(dataset[sequence_idx], dtype=np.float32)
    if movie.ndim == 3 and movie.shape[1] == 1:
        movie = movie[:, 0, :]
    elif movie.ndim != 2:
        raise ValueError(f"Unexpected MovingEdge sample shape: {movie.shape}")
    receptor_movie = np.repeat(movie[:, None, :], 8, axis=1)
    return receptor_movie[None].astype(np.float32)


def moving_edge_dataset_index(dataset: MovingEdge, angle_deg: float,
                               speed: float = EDGE_SPEEDS[0], intensity: float = 1) -> int:
    if hasattr(dataset, "arg_df"):
        df = dataset.arg_df
        mask = np.ones(len(df), dtype=bool)
        if "angle" in df:
            mask &= np.asarray(df["angle"]) == angle_deg
        if "speed" in df:
            mask &= np.asarray(df["speed"]) == speed
        if "intensity" in df:
            mask &= np.asarray(df["intensity"]) == intensity
        hits = np.flatnonzero(mask)
        if len(hits):
            return int(hits[0])
    return int(np.argmin(np.abs(np.asarray(EDGE_ANGLES_DEG, dtype=float) - angle_deg)))


def normalise_movie01(movie: np.ndarray) -> np.ndarray:
    movie = np.asarray(movie, dtype=np.float32)
    lo, hi = float(np.nanmin(movie)), float(np.nanmax(movie))
    return (movie - lo) / (hi - lo + 1e-8)


def central_or_mean_layer(activity, layer_name: str) -> np.ndarray:
    try:
        arr = activity.central[layer_name]
        return arr.squeeze().detach().cpu().numpy()
    except Exception:
        arr = activity[layer_name].squeeze().detach().cpu().numpy()
        return arr.mean(axis=-1) if arr.ndim == 2 else arr


def simulate_flyvis_receptors(network, flyvis_input: np.ndarray, dt: float = DT):
    import torch
    from flyvis.utils.activity_utils import LayerActivity

    x = torch.as_tensor(flyvis_input).float()
    network.stimulus.zero(x.shape[0], x.shape[1])
    network.stimulus.add_input(x)
    # initial_state = network.steady_state(1.0, dt, batch_size=x.shape[0])
    stationary_state = network.fade_in_state(0.0, dt, x[[0]])
    response = network(network.stimulus(), dt, state=stationary_state).cpu()
    return LayerActivity(response, network.connectome, keepref=True)



def remap_rhabdo_to_flyvis_receptor_grid(visual_output, model: Model, network,
                                          max_frames: int | None = None, eye_side: str = 'right') -> np.ndarray:
    """RhabdoForge per-rhabdomere output -> (1, T, 8, 721) for network.stimulus.add_input."""
    id_right = model.ommatidia_by_side(eye_side)
    az, el = id_right.azimuth, id_right.elevation
    cart_dirs = spherical_to_cartesian(az, el)

    source_grid = SamplingGrid.from_directions(list(cart_dirs), index=id_right.indices)
    target_grid = flyvis_target_grid(network)
    remap = DiscreteResampler(source=source_grid, target=target_grid, k=1, method="topology")
    print(f"[remap] RhabdoForge -> FlyVis coverage: {remap.coverage:.1%}")

    T = visual_output.shape[0]
    if max_frames is not None:
        T = min(T, max_frames)

    receptor_layers = [remap(visual_output.per_rhabdomere(r)[:T], sigma=0.1) for r in range(7)]
    receptor_layers.append(remap(visual_output.per_rhabdomere(-1)[:T], sigma=0.1))
    receptor_layers = np.stack(receptor_layers, axis=2)          # (T, 721, 8, 4)
    receptor_layers = np.transpose(receptor_layers, (0, 2, 1, 3))  # (T, 8, 721, 4)
    receptor_mean = receptor_layers[..., :3].mean(axis=-1)         # (T, 8, 721)
    return receptor_layers #receptor_mean[None].astype(np.float32)


def plot_flyvis_frame_with_colorbar(values, extent: int = 15, ax=None, cmap: str = 'jet', label: str = '', **kwargs):
    """
    Thin wrapper around `plot_flyvis_frame` that also attaches a colorbar.

    `plot_flyvis_frame` itself stays untouched: it draws the hexal lattice via a
    `matplotlib.collections.PolyCollection` added with `ax.add_collection(pc)`, and that
    PolyCollection is already a normal matplotlib "mappable" (it carries the cmap/array).
    So the colorbar can be attached afterwards from outside, just by grabbing the last
    collection added to the axis - no need to modify or duplicate the plotting logic.

    Only suitable for scalar (non-RGB) value arrays, since a colorbar needs a scalar mappable.
    """
    ax = plot_flyvis_frame(values, extent=extent, ax=ax, cmap=cmap, **kwargs)
    mappable = ax.collections[-1]  # the PolyCollection drawn by plot_flyvis_frame
    cbar = ax.figure.colorbar(mappable, ax=ax, orientation='horizontal', fraction=0.046, pad=0.04)
    if label:
        cbar.set_label(label)
    return ax, cbar


def remap_depth_to_flyvis_grid(depth_TN: np.ndarray, model: Model, network,
                                eye_side: str = 'right', sigma: float = 0.1,
                                fill: float = 0.0) -> np.ndarray:
    """
    Resample a per-ommatidium depth array (T, N) - as produced by
    `build_geometric_depth_map` - onto the flyvis 721-hexal target grid.

    Mirrors the source/target grid construction used in
    `remap_rhabdo_to_flyvis_receptor_grid`, but for a scalar per-ommatidium signal
    (geometric depth) rather than a per-rhabdomere radiance tensor.

    Returns (T, 721).
    """
    eye = model.ommatidia_by_side(eye_side)
    az, el = eye.azimuth, eye.elevation
    cart_dirs = spherical_to_cartesian(az, el)

    source_grid = SamplingGrid.from_directions(list(cart_dirs), index=eye.indices)
    target_grid = flyvis_target_grid(network)
    remap = DiscreteResampler(source=source_grid, target=target_grid, k=1, method="topology")

    depth_TN = np.asarray(depth_TN, dtype=np.float32)
    return remap(depth_TN, sigma=sigma, fill=fill)


def make_flyvis_moving_edge_dataset() -> MovingEdge:
    return MovingEdge(
        offsets=EDGE_OFFSETS, intensities=EDGE_INTENSITIES, speeds=EDGE_SPEEDS,
        height=EDGE_HEIGHT, post_pad_mode=EDGE_POST_PAD_MODE,
        t_pre=EDGE_T_PRE, t_post=EDGE_T_POST, dt=DT, angles=EDGE_ANGLES_DEG,
    )

def calibrate_to_flyvis(remapped: np.ndarray, intensity: float) -> np.ndarray:
    """Affine-map rhabdoforge radiance so background -> 0.5 and the edge surface -> intensity.

    remapped: (1, T, 8, 721). Reference levels come from the movie itself: frame 0 is mostly
    background (the edge is still at the periphery), the last frame is mostly edge surface.
    Assumes rendered radiance is roughly linear in the texture value.
    """
    x = np.asarray(remapped, dtype=np.float32)
    r_grey = float(np.median(x[0, 50]))  ## after light adapatation (10 frames)
    r_edge = float(np.median(x[0, -1]))

    if abs(r_edge - r_grey) < 1e-3 * max(abs(r_grey), 1e-6):
        print(f"[calibrate] WARNING: background ({r_grey:.4g}) and edge ({r_edge:.4g}) radiance are "
              "indistinguishable - the edge probably isn't being rendered (try FLIP_WINDING)")
        return np.full_like(x, GREY)

    return GREY + (x - r_grey) / (r_edge - r_grey) * (intensity - GREY)



# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def time_window_slice(time: np.ndarray, t_start: float = PLOT_T_START, t_end: float = PLOT_T_END) -> slice:
    """
    Index slice into `time` covering [t_start, t_end].

    This is the vectorised equivalent of `np.argwhere(time >= t_start)[0]` (which only
    finds the start and still needs a second lookup / manual slicing for the end, and
    raises IndexError if nothing matches). `np.searchsorted` is preferred here because:
      - it's O(log n) instead of O(n) and doesn't allocate the intermediate boolean/argwhere array,
      - it works correctly even if no sample satisfies `time >= t_start` (returns len(time)),
      - it naturally also gives the end bound in one extra call, so a single slice covers
        the whole window instead of hand-rolling `time[start_idx:end_idx]` separately per call site.
    `time` must be sorted ascending (true for all `result["t"]` arrays here).
    """
    time = np.asarray(time)
    start_idx = int(np.searchsorted(time, t_start, side="left"))
    end_idx = int(np.searchsorted(time, t_end, side="right"))
    return slice(start_idx, end_idx)


def plot_rhabdo_response(result: dict, layout: dict, selected_omm: np.ndarray, title: str):
    response = result["output"].per_cartridge.radiance
    #rhabdo_luminance_per_cartridge(result["output"])
    az, _ = cartridge_directions_deg(layout)
    time = result["t"]

    fig, axes = plt.subplots(len(selected_omm), 1, figsize=(9, 1.8 * len(selected_omm)),
                              sharex=True, squeeze=False)
    axes = axes[:, 0]
    win = time_window_slice(time)
    for ax, omm_idx in zip(axes, selected_omm):
        ax.plot(time[win], response[win, omm_idx], lw=1.0) #color="black",
        ax.set_ylabel(f"{omm_idx}\n{az[omm_idx]:+.0f}\u00b0")
        ax.grid(alpha=0.25)
    axes[0].set_title(title)
    axes[0].legend(['R1', 'R2', 'R3','R4', 'R5', 'R6', 'R7'])
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    return fig, axes


def plot_native_vs_rhabdo_driven_flyvis(native_responses, rhabdo_driven_responses, dt: float,
                                         layers=("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "L1", "L2"),
                                         title: str = "FlyVis native MovingEdge vs RhabdoForge-remapped input"):
    fig, axes = plt.subplots(len(layers), 1, figsize=(9, 1.9 * len(layers)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, layer in zip(axes, layers):
        native = central_or_mean_layer(native_responses, layer)
        rhabdo = central_or_mean_layer(rhabdo_driven_responses, layer)
        n = min(native.shape[0], rhabdo.shape[0])
        t = np.arange(n) * dt
        win = time_window_slice(t)
        ax.plot(t[win], native[win], color="tab:blue", lw=1.4, label="FlyVis dataset")
        ax.plot(t[win], rhabdo[win], color="tab:orange", lw=1.2, label="RhabdoForge \u2192 FlyVis")
        ax.set_ylabel(layer)
        ax.grid(alpha=0.25)
    axes[0].set_title(title)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    if SAVE_FIG:
        fig.savefig(f"/home/cora/ResearchProject_depthPercept/plots/rhabdoFlyvis/movingEdge/RcOutputs/{title}.svg", dpi=300)
    return fig, axes


def plot_native_vs_rhabdo_driven_response(native_responses, rhabdo_driven_responses, axes, color, dt: float ):
    layers = ("T4c")

    native = central_or_mean_layer(native_responses, layers)
    rhabdo = central_or_mean_layer(rhabdo_driven_responses, layers)
    n = min(native.shape[0], rhabdo.shape[0])
    t = np.arange(n) * dt
    win = time_window_slice(t)
    axes[0,0].plot(t[win], native[win], color=color, lw=1.4, label="FlyVis dataset") #color="tab:blue",
    axes[1,0].plot(t[win], rhabdo[win], color=color, lw=1.2, label="RhabdoForge \u2192 FlyVis") #color="tab:orange",

    return  axes


def plot_flyvis_style_frames(flyvis_movie, rhabdo_movie, frame_indices, receptor_type: int = 0,
                              title: str = "FlyVis dataset vs RhabdoForge-remapped input"):
    flyvis_movie = np.asarray(flyvis_movie)
    rhabdo_movie = np.asarray(rhabdo_movie)
    flyvis_frames = flyvis_movie[:, 0, :] if flyvis_movie.ndim == 3 else flyvis_movie
    rhabdo_frames = rhabdo_movie[0, :, receptor_type, :]

    fig, axes = plt.subplots(2, len(frame_indices), figsize=(2.8 * len(frame_indices), 5.2), squeeze=False)
    for col, frame_idx in enumerate(frame_indices):
        frame_idx = min(frame_idx, flyvis_frames.shape[0] - 1, rhabdo_frames.shape[0] - 1)
        plt.sca(axes[0, col])
        plot_flyvis_frame(flyvis_frames[frame_idx], extent=15)
        axes[0, col].set_title(f"FlyVis t={frame_idx}")
        plt.sca(axes[1, col])
        plot_flyvis_frame(rhabdo_frames[frame_idx], extent=15)
        axes[1, col].set_title(f"RhabdoForge R{receptor_type + 1} t={frame_idx}")
    fig.suptitle(title)
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------
# Wiring / receptor-arrangement diagnostics
# ---------------------------------------------------------------------

RECEPTOR_TYPES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]


def flyvis_node_table(network) -> dict:
    """(type, u, v) arrays for every node in the flyvis connectome."""
    nodes = network.connectome.nodes
    return {
        "type": np.asarray(nodes.type[:]),
        "u": np.asarray(nodes.u[:]),
        "v": np.asarray(nodes.v[:]),
    }


def flyvis_receptors_of_hexal(network, receptor_types=RECEPTOR_TYPES, u: int = 0, v: int = 0) -> np.ndarray:
    """(u, v) hex coordinate of each receptor_type's node at the given hexal - to check
    whether flyvis places all receptors of one ommatidium on the same hexagon."""
    nodes = flyvis_node_table(network)
    coords = []
    for rt in receptor_types:
        idx = network.stimulus.layer_index[rt]
        mask = (nodes["u"][idx] == u) & (nodes["v"][idx] == v)
        hit = np.flatnonzero(mask)
        coords.append((nodes["u"][idx][hit][0], nodes["v"][idx][hit][0]) if len(hit) else (np.nan, np.nan))
    return np.asarray(coords, dtype=float)


def flyvis_sources_to_lamina(network, lamina_type: str = "L1", u: int = 0, v: int = 0,
                              source_types=("R1", "R2", "R3", "R4", "R5", "R6")) -> list:
    """(source_type, source_u, source_v) for every R-cell edge feeding the lamina cell
    `lamina_type` at hex position (u, v). This is the actual receptor -> lamina wiring."""
    edges = network.connectome.edges
    st, tt = np.asarray(edges.source_type[:]), np.asarray(edges.target_type[:])
    su, sv = np.asarray(edges.source_u[:]), np.asarray(edges.source_v[:])
    tu, tv = np.asarray(edges.target_u[:]), np.asarray(edges.target_v[:])

    type_bytes = [t.encode() if isinstance(t, str) else t for t in source_types]
    lamina_bytes = lamina_type.encode() if isinstance(lamina_type, str) else lamina_type

    mask = (tt == lamina_bytes) & (tu == u) & (tv == v) & np.isin(st, type_bytes)
    return [(s.decode() if isinstance(s, bytes) else s, int(su_), int(sv_))
            for s, su_, sv_ in zip(st[mask], su[mask], sv[mask])]


def plot_receptor_wiring_diagram(network, extent: int = 15,
                                  title: str = "Receptor arrangement: flyvis vs RhabdoForge wiring") -> tuple:
    """
    Answers: "are all of flyvis's R1-R7 of one ommatidium sampling the same hexagon?"
    Left: highlights the (u, v) of every R1-R8 node feeding the central hexal - they all
    land on the same single hexagon (by construction, in ConnectomeFromAvgFilters).
    Right (in the title): which (source_type, u, v) actually feed the central L1, i.e. the
    true receptor -> lamina-cartridge wiring diagram (still all at (0,0) in flyvis).
    """
    coords = flyvis_receptors_of_hexal(network, RECEPTOR_TYPES, u=0, v=0)
    wiring = flyvis_sources_to_lamina(network, lamina_type="L1", u=0, v=0)

    hex_uv = flyvis_hex_uv(extent)
    xy_all = _hex_to_xy(hex_uv)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    axes[0].scatter(xy_all[:, 0], xy_all[:, 1], s=6, color="lightgrey", zorder=0)
    xy0 = _hex_to_xy(np.array([[0.0, 0.0]]))
    axes[0].scatter(xy0[:, 0], xy0[:, 1], s=260, facecolors="none", edgecolors="crimson", linewidths=2, zorder=2)
    for i, rt in enumerate(RECEPTOR_TYPES):
        axes[0].annotate(rt, xy0[0], xytext=(0, 6 * (i - 3.5)), textcoords="offset points",
                          fontsize=7, ha="center", color="crimson")
    axes[0].set_title(f"flyvis: R1-R8 of central hexal\nall sample (u,v)={tuple(coords[0])}")
    axes[0].set_aspect("equal")

    axes[1].scatter(xy_all[:, 0], xy_all[:, 1], s=6, color="lightgrey", zorder=0)
    axes[1].scatter(xy0[:, 0], xy0[:, 1], s=260, facecolors="none", edgecolors="steelblue", linewidths=2, zorder=2)
    wiring_str = ", ".join(f"{s}@({u},{v})" for s, u, v in wiring) or "(none found)"
    axes[1].set_title(f"flyvis: R-cells wired to central L1\n{wiring_str}", fontsize=8)
    axes[1].set_aspect("equal")

    fig.suptitle(title)
    fig.tight_layout()
    print(f"[wiring] flyvis central-hexal R1-R8 coordinates: {coords.tolist()}")
    print(f"[wiring] flyvis R-cells -> central L1: {wiring}")
    return fig, axes


def plot_input_sanity_check(flyvis_input: np.ndarray, rhabdo_remapped: np.ndarray, frame_idx: int,
                             extent: int = 15,
                             title: str = "Input sanity check: flyvis vs RhabdoForge-remapped, R1-R7") -> tuple:
    """
    One time point, all receptor types: native flyvis input (top row, expected identical
    across R1-R7 since flyvis repeats the same scalar per hexal - see module docstring),
    remapped RhabdoForge input (bottom row, expected to actually differ across R1-R7
    since each is separately raytraced through neural superposition).
    """
    flyvis_frame = np.asarray(flyvis_input)[0, frame_idx]        # (8, 721)
    rhabdo_frame = np.asarray(rhabdo_remapped)[0, frame_idx]      # (8, 721)

    n_show = 7
    fig, axes = plt.subplots(2, n_show, figsize=(2.4 * n_show, 5.2), squeeze=False)
    for r in range(n_show):
        plt.sca(axes[0, r])
        plot_flyvis_frame(flyvis_frame[r], extent=extent, ax=axes[0, r])
        axes[0, r].set_title(f"flyvis R{r + 1}", fontsize=8)

        plt.sca(axes[1, r])
        plot_flyvis_frame(rhabdo_frame[r], extent=extent, ax=axes[1, r])
        axes[1, r].set_title(f"RhabdoForge R{r + 1}", fontsize=8)

    axes[0, 0].set_ylabel("native flyvis")
    axes[1, 0].set_ylabel("RhabdoForge -> flyvis grid")
    fig.suptitle(f"{title} (t={frame_idx})")
    fig.tight_layout()
    return fig, axes


def plot_central_ommatidium_receptors(rhabdo_signals: np.ndarray, flyvis_signals: np.ndarray, time: np.ndarray,
                                       combined: bool = True,
                                       title: str = "Central ommatidium: RhabdoForge R1-R8 vs flyvis R1-R8") -> list:
    """
    rhabdo_signals, flyvis_signals: (T, 8) traces of the central ommatidium's receptors.
    combined=True -> one plot with all 8 traces overlaid (x2 for each source);
    combined=False -> one subplot per receptor, both sources overlaid (easier to compare shapes).
    """
    rhabdo_signals = np.asarray(rhabdo_signals)
    flyvis_signals = np.asarray(flyvis_signals)
    n = min(rhabdo_signals.shape[0], flyvis_signals.shape[0], time.shape[0])
    time = time[:n]
    win = time_window_slice(time)
    figs = []
    if combined:
        fig, ax = plt.subplots(figsize=(9, 5))
        cmap = plt.get_cmap("tab10")
        for r in range(rhabdo_signals.shape[1]):
            ax.plot(time[win], rhabdo_signals[win, r], color=cmap(r % 10), lw=1.4, label=f"RhabdoForge R{r + 1}")
            ax.plot(time[win], flyvis_signals[win, r], color=cmap(r % 10), lw=1.0, ls="--", label=f"flyvis R{r + 1}")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("response (a.u.)")
        ax.set_title(title)
        ax.legend(fontsize=6, ncol=2, loc="best")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        figs.append(fig)
    else:
        R = rhabdo_signals.shape[1]
        fig, axes = plt.subplots(R, 1, figsize=(8, 1.6 * R), sharex=True, squeeze=False)
        axes = axes[:, 0]
        for r, ax in enumerate(axes):
            ax.plot(time[win], rhabdo_signals[win, r], color="tab:orange", lw=1.4, label="RhabdoForge")
            ax.plot(time[win], flyvis_signals[win, r], color="tab:blue", lw=1.2, ls="--", label="flyvis")
            ax.set_ylabel(f"R{r + 1}")
            ax.grid(alpha=0.25)
        axes[0].set_title(title)
        axes[0].legend(loc="best", fontsize=7)
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        figs.append(fig)
    return figs


def plot_central_cartridge_vs_lamina(rhabdo_cartridge_signals: np.ndarray, flyvis_lamina_source_signals: dict,
                                      time: np.ndarray, combined: bool = True,
                                      title: str = "Central cartridge: RhabdoForge wiring vs flyvis L1 inputs") -> list:
    """
    rhabdo_cartridge_signals: (T, R) RhabdoForge output for the central cartridge, with R
        entries already following the neural-superposition wiring (model.cartridge_indices),
        i.e. the R different physical ommatidia converging onto this cartridge.
    flyvis_lamina_source_signals: dict {source_type -> (T,)} for the R-cells that flyvis's
        connectome actually wires to the central lamina cell (see `flyvis_sources_to_lamina`).
        Since flyvis places all of these at the same (u, v), they are all identical traces -
        this plot makes that visible directly.
    """
    rhabdo_cartridge_signals = np.asarray(rhabdo_cartridge_signals)
    lengths = [rhabdo_cartridge_signals.shape[0], time.shape[0]]
    lengths += [v.shape[0] for v in flyvis_lamina_source_signals.values()]
    n = min(lengths)
    time = time[:n]
    win = time_window_slice(time)

    figs = []
    if combined:
        fig, ax = plt.subplots(figsize=(9, 5))
        cmap = plt.get_cmap("tab10")
        for r in range(rhabdo_cartridge_signals.shape[1]):
            ax.plot(time[win], rhabdo_cartridge_signals[win, r], color=cmap(r % 10), lw=1.4,
                    label=f"RhabdoForge cartridge slot {r + 1}")
        for i, (name, sig) in enumerate(flyvis_lamina_source_signals.items()):
            ax.plot(time[win], np.asarray(sig)[win], color="k", lw=1.0, ls=":",
                    label="flyvis R-cells\u2192L1" if i == 0 else None, alpha=0.6)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("response (a.u.)")
        ax.set_title(title)
        ax.legend(fontsize=6, ncol=2, loc="best")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        figs.append(fig)
    else:
        R = rhabdo_cartridge_signals.shape[1]
        fig, axes = plt.subplots(R, 1, figsize=(8, 1.6 * R), sharex=True, squeeze=False)
        axes = axes[:, 0]
        flyvis_names = list(flyvis_lamina_source_signals.keys())
        for r, ax in enumerate(axes):
            ax.plot(time[win], rhabdo_cartridge_signals[win, r], color="tab:orange", lw=1.4, label="RhabdoForge")
            if r < len(flyvis_names):
                name = flyvis_names[r]
                ax.plot(time[win], np.asarray(flyvis_lamina_source_signals[name])[win], color="tab:blue", lw=1.2,
                        ls="--", label=f"flyvis {name}")
            ax.set_ylabel(f"slot {r + 1}")
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize=7)
        axes[0].set_title(title)
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        figs.append(fig)
    return figs

def animate_hex_movie(movie: np.ndarray, title: str, step: int = 4, vmin: float = 0.0, vmax: float = 1.0):
    """Notebook-only - guarded by ENABLE_ANIMATIONS, see the module docstring."""
    movie = np.asarray(movie)
    if movie.ndim == 4:
        if movie.shape[2] == 8:
            movie = movie.mean(axis=2, keepdims=True)
        movie_for_anim = movie[:, ::step]
    elif movie.ndim == 3:
        movie_for_anim = movie[None, ::step]
    elif movie.ndim == 2:
        movie_for_anim = movie[None, ::step, None]
    else:
        raise ValueError(f"Unsupported movie shape for animation: {movie.shape}")
    print(f"[animation] {title}: {movie_for_anim.shape}")
    return HexScatter(movie_for_anim, vmin=vmin, vmax=vmax).animate_in_notebook()


def run_movingEdge_direction_tuning(context, model, layout, selected_omm, network, dataset, eye_axis,
                              cell_type: str = "T4c") -> tuple:
    """
    Drive the flyvis network with RhabdoForge-remapped moving-edge input across all
    EDGE_ANGLES_DEG and plot the peak central `cell_type` response per direction, mirroring
    flyvis's own moving-edge direction-selectivity example. Confirms whether direction
    selectivity still emerges downstream of RhabdoForge's 3D-raytraced input.
    """
    angles = np.asarray(EDGE_ANGLES_DEG, dtype=float)
    angles_rhabd = [90, 45, 0, 315, 270, 225, 180, 135]
    order_rhb = np.argsort(angles_rhabd)
    peak_native = np.zeros_like(angles)
    peak_rhabdo = np.zeros_like(angles)

    flyvis_in = []
    rhabdoforge_res = []
    flyvis_resp = []
    rhabdo_resp = []

    cmap =  plt.get_cmap('viridis')
    colors = list(cmap(np.linspace(0.1, 0.9, len(angles) ) ) )

    DEBUG_ORIENTATION = False
    if DEBUG_ORIENTATION:
        fig_orient, axes_orient = plt.subplots(2, len(angles), figsize=(5, 5), sharex=True, squeeze=False)
        axes_orient[0, 0].set_ylabel(f"Rhabdoforge")
        axes_orient[1, 0].set_ylabel(f"Flyvis")

    fig, axes = plt.subplots(2, 1, figsize=(5, 5), sharex=True, squeeze=False)
    s = ''.join(cell_type)
    title = f"FlyVis native MovingEdge vs RhabdoForge {s} responses to moving edge"
    fig_name = f"{s}_compEdgeResponses.svg"
    ct = 0
    for i, angle in enumerate(angles):
        sequence_idx = moving_edge_dataset_index(dataset, angle, speed=EDGE_SPEEDS[0], intensity=EDGE_INTENSITIES[0])
        flyvis_input = make_flyvis_moving_bar_stimulus(dataset, sequence_idx)
        n_frames = flyvis_input.shape[1]

        angle_rhb = angles_rhabd[ct]
        scene = make_moving_edge_scene(eye_axis, angle_rhb, EDGE_INTENSITIES[0])
        _, motion, _ = edge_frame(eye_axis, angle_rhb)
        trajectory, first_motion_frame, last_motion_frame = make_flyvis_matched_agent_trajectory(
            motion, BAR_DISTANCE, n_frames, speed_units=EDGE_SPEEDS[0])
        agent = Agent(position=tuple(np.asarray(trajectory.curve.points[0], dtype=float)))
        renderer = make_renderer(scene, model, agent)
        renderer.selected_ommatidia = selected_omm

        result = run_flyvis_timed_trajectory_simulation(
            context, agent, renderer, trajectory, n_frames, first_motion_frame, last_motion_frame)

        flyvis_in.append(flyvis_input)
        rhabdoforge_res.append(result)

        remapped = remap_rhabdo_to_flyvis_receptor_grid(result["output"], model, network, max_frames=n_frames, eye_side='right')
        rhabdo_input = np.mean(remapped[:,:,:,:-1], axis=-1)[None, :,:,:] #calibrate_to_flyvis(remapped, EDGE_INTENSITIES[0])

        if DEBUG_ORIENTATION:
            mid_frame = (first_motion_frame + last_motion_frame) // 2
            flyvis_frame = np.asarray(flyvis_input)[0, mid_frame]  # (8, 721)
            rhabdo_frame = np.asarray(rhabdo_input)[0, mid_frame]  # (8, 721)
            plot_flyvis_frame(rhabdo_frame[7], extent=15, ax=axes_orient[0, ct])
            plot_flyvis_frame(flyvis_frame[7], extent=15, ax=axes_orient[1, ct])
            axes_orient[0, ct].set_title(f"angle={angle}")


        if COMPARE_FLYVIS:

            native_responses = simulate_flyvis_receptors(network, flyvis_input, dt=DT)
            rhabdo_responses = simulate_flyvis_receptors(network, rhabdo_input, dt=DT)
            # plot_native_vs_rhabdo_driven_flyvis(
            #     native_responses, rhabdo_responses, dt=DT,
            #     layers=(cell_type),
            #     title=f"{s}_flyvis-Rhabdoforge,{angle}")

            plot_native_vs_rhabdo_driven_response(native_responses, rhabdo_responses, axes, colors[ct], DT)

            peak_native[i] = np.abs(central_or_mean_layer(native_responses, cell_type)).max()
            peak_rhabdo[i] = np.abs(central_or_mean_layer(rhabdo_responses, cell_type)).max()

            # flyvis_resp.append(native_responses)
            # rhabdo_resp.append(rhabdo_responses)

        renderer.clear_history()
        print(f"[t4c-tuning] angle={angle:g}\u00b0 native_peak={peak_native[i]:.4g} rhabdo_peak={peak_rhabdo[i]:.4g}")
        ct = ct+1

    axes[0,0].set_ylabel("Tc4 response")
    axes[1, 0].set_ylabel("Rhabdoforge inputs")
    axes[0,0].grid(alpha=0.25)
    axes[1,0].grid(alpha=0.25)
    axes[0,0].set_title(title)
    axes[0,0].legend(np.char.mod('Angle=%d deg', angles))
    axes[-1,0].set_xlabel("time (s)")
    fig.tight_layout()


    if not COMPARE_FLYVIS:
        results_dict = {'flvisInputs': flyvis_in, 'rhabdoforgeResults': rhabdoforge_res}
    else:
        results_dict = {'flvisInputs': flyvis_in, 'rhabdoforgeResults': rhabdoforge_res, 'flyvisResponse': flyvis_resp, 'rhabdoResponse': rhabdo_resp }


    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": "polar"})
    th = np.radians(angles)
    ax.plot(np.append(th, th[0]), np.append(peak_native, peak_native[0]), "o-", color="tab:blue",
            label="flyvis dataset")
    ax.plot(np.append(th, th[0]), np.append(peak_rhabdo, peak_rhabdo[0]), "o-", color="tab:orange",
            label="RhabdoForge \u2192 flyvis")
    ax.set_title(f"{cell_type} direction tuning (moving edge)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    fig.tight_layout()

    return results_dict




# ---------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------

_wiring_diagnostics_done = False  # module-level guard: these plots don't depend on the
                                   # stimulus/orientation, so they must only run once per
                                   # process (not once per angle x intensity combination).


def run_moving_edge_orientation(orientation_deg, intensity, model, layout, selected_omm,
                                network, dataset, context, eye_axis):
    tag = f"angle {orientation_deg:g}\u00b0, intensity {intensity:g}"
    print(f"[experiment] moving edge, {tag}")

    # Native flyvis stimulus, used exactly as the dataset returns it (no normalisation)
    sequence_idx = moving_edge_dataset_index(dataset, orientation_deg, speed=EDGE_SPEEDS[0], intensity=intensity)
    flyvis_input = make_flyvis_moving_bar_stimulus(dataset, sequence_idx)
    n_frames = flyvis_input.shape[1]
    # describe_native_first_frame(flyvis_input)

    # RhabdoForge side: edge centred on the right eye, agent starts at the sweep start
    scene = make_moving_edge_scene(eye_axis, orientation_deg, intensity)
    _, motion, _ = edge_frame(eye_axis, orientation_deg)
    trajectory, first_motion_frame, last_motion_frame = make_flyvis_matched_agent_trajectory(
        motion, BAR_DISTANCE, n_frames, speed_units=EDGE_SPEEDS[0])

    agent = Agent(position=tuple(np.asarray(trajectory.curve.points[0], dtype=float)))
    renderer = make_renderer(scene, model, agent)
    renderer.selected_ommatidia = selected_omm

    result = run_flyvis_timed_trajectory_simulation(
        context, agent, renderer, trajectory, n_frames, first_motion_frame, last_motion_frame)
    result["orientation_deg"] = orientation_deg
    result["intensity"] = intensity
    result["flyvis_sequence_idx"] = sequence_idx

    # check_scene_not_blank(result, model.right_ommatidia.indices, tag)
    # plot_rhabdo_response(result, layout, selected_omm, title=f"RhabdoForge receptor input, {tag}")

    if COMPARE_FLYVIS:
        remapped = remap_rhabdo_to_flyvis_receptor_grid(result["output"], eye_axis, model, network, max_frames=n_frames, eye_side='right')
        # `remapped` is raw RhabdoForge radiance (raytraced + adapted, arbitrary scale) - it is
        # NOT expected to land near flyvis's [0, 1]/GREY=0.5 convention, see the "radiance
        # mismatch" debug note near the top of this file. Swap in `calibrate_to_flyvis(remapped,
        # intensity)` here instead of the raw pass-through whenever comparing absolute levels
        # against flyvis (e.g. before driving the network with `simulate_flyvis_receptors`).
        rhabdo_input = calibrate_to_flyvis(remapped, intensity)

        frame_indices = [0, first_motion_frame, (first_motion_frame + last_motion_frame) // 2,
                         last_motion_frame, n_frames - 1]

        # plot_flyvis_style_frames(flyvis_input[0].mean(axis=1), rhabdo_input, frame_indices,
        #                          receptor_type=0, title=f"Stimulus check, {tag}")

        if ENABLE_ANIMATIONS:
            animate_hex_movie(native_flyvis_input, title=f"Native FlyVis MovingEdge {orientation_deg:g}\u00b0", step=8)
            animate_hex_movie(rhabdo_remapped, title=f"RhabdoForge-remapped input {orientation_deg:g}\u00b0", step=8)



        # Central ommatidium: raw RhabdoForge per-cartridge R1-R8 vs the (identical, since
        # repeated) flyvis per-hexal R1-R8 native input, both time-aligned.
        #
        # Bug fix: `selected_omm[0]` is just the first entry of the cone-query result
        # (arbitrary KD-tree order), not necessarily the ommatidium whose optical axis is
        # actually closest to `eye_axis` - that's why its receptor traces never changed
        # (likely an edge-of-cone ommatidium sitting in a wiring-conflict/shadowed slot).
        # `per_cartridge`/`radiance` are indexed by GLOBAL ommatidium id (0..N-1, the full
        # two-eye model), same space as `selected_omm`, so pick the right element out of
        # `selected_omm` by actual angular distance to eye_axis instead.
        selected_omm_arr = np.asarray(selected_omm)
        selected_dirs = np.asarray(model[selected_omm_arr].directions)
        central_omm_idx = int(selected_omm_arr[np.argmin(np.sum((selected_dirs - eye_axis) ** 2, axis=1))])
        rhabdo_central_cartridge = np.asarray(result["output"].per_cartridge.radiance)[:, central_omm_idx, :]
        flyvis_central_receptors = np.tile(flyvis_input[0, :, 0, [360]].T, (1, rhabdo_central_cartridge.shape[1]))
        plot_central_ommatidium_receptors(
            rhabdo_central_cartridge, flyvis_central_receptors, result["t"], combined=True,
            title=f"Central ommatidium: RhabdoForge vs flyvis (native), {tag}")
        plot_central_ommatidium_receptors(
            rhabdo_central_cartridge, flyvis_central_receptors, result["t"], combined=False,
            title=f"Central ommatidium: RhabdoForge vs flyvis (native), {tag}")

        # Central cartridge (post neural-superposition wiring) vs the flyvis R-cells that
        # the connectome actually wires to the central L1 (see plot_receptor_wiring_diagram).
        wiring = flyvis_sources_to_lamina(network, lamina_type="L1", u=0, v=0)
        flyvis_lamina_sources = {
            f"{name}#{i}": np.asarray(flyvis_input[0, :, 0, 360])
            for i, (name, _u, _v) in enumerate(wiring)
        }
        plot_central_cartridge_vs_lamina(
            rhabdo_central_cartridge, flyvis_lamina_sources, result["t"], combined=True,
            title=f"Central cartridge vs flyvis lamina inputs, {tag}")
        plot_central_cartridge_vs_lamina(
            rhabdo_central_cartridge, flyvis_lamina_sources, result["t"], combined=False,
            title=f"Central cartridge vs flyvis lamina inputs, {tag}")

        native_responses = simulate_flyvis_receptors(network, flyvis_input, dt=DT)
        rhabdo_responses = simulate_flyvis_receptors(network, rhabdo_input, dt=DT)

        plot_native_vs_rhabdo_driven_flyvis(
            native_responses, rhabdo_responses, dt=DT,
            layers=("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "L1", "L2"),
            title=f"FlyVis responses: native vs RhabdoForge input, {tag}")

        if (ENABLE_WIRING_DIAGNOSTICS and orientation_deg==0):
            # Receptor arrangement + input sanity check, done once per orientation (cheap, reuses
            # data already computed above) - see module docstring for the wiring findings.
            plot_receptor_wiring_diagram(network, title=f"Receptor arrangement / wiring, {tag}")

            mid_frame = (first_motion_frame + last_motion_frame) // 2
            plot_input_sanity_check(flyvis_input, rhabdo_input, frame_idx=mid_frame,
                                     title=f"Input sanity check (flyvis vs RhabdoForge-remapped), {tag}")


    renderer.clear_history()
    return result


def plot_opticflow(flow, frame, ax=None, flip=False, extent: int = 15, cmap: str = 'hsv', cwheel: bool = True):
    """Hex-grid optic-flow plot using the SAME hex-to-pixel convention as
    `plot_flyvis_frame` (`_hex_to_xy` + its `master_hex` tile layout), rather
    than flyvis's own `hex_flow` helper.

    `hex_flow` uses flyvis's internal `hex_to_pixel(mode="default")` formula
    (x = 1.5*v, y = -sqrt(3)*(u + v/2)) plus a hexagon `orientation` of 30deg -
    a different, mutually-rotated convention from `_hex_to_xy`'s
    (x = u + 0.5*v, y = (sqrt(3)/2)*v) used everywhere else in this codebase
    (`plot_flyvis_frame`, `flyvis_target_grid`, the resamplers, ...). That
    mismatch is what made the flow plot look rotated relative to the
    luminance plots - this version shares the exact same lattice layout.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    flow_2n = np.asarray(flow[frame])  # (2, N)
    n_hexals = flow_2n.shape[-1]

    uv = flyvis_hex_uv(extent)
    if uv.shape[0] != n_hexals:
        # Infer extent from n_hexals = 3*extent*(extent+1) + 1, in case the
        # caller's flow array uses a different grid size than `extent`.
        inferred = int(round((np.sqrt(12 * n_hexals - 3) - 3) / 6))
        uv = flyvis_hex_uv(inferred)
    xy = _hex_to_xy(uv)

    r = np.linalg.norm(flow_2n, axis=0)
    r = r / (r.max() + 1e-12)
    theta = np.arctan2(flow_2n[1], flow_2n[0])

    cmap_obj = plt.get_cmap(cmap)
    colors = np.asarray(cmap_obj((theta + np.pi) / (2 * np.pi)))
    colors[:, -1] = r  # alpha encodes flow magnitude

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    radius = 1 / np.sqrt(3)
    angles = np.linspace(0, 2 * np.pi, 7) + np.pi / 6
    master_hex = np.column_stack([np.cos(angles), np.sin(angles)]) * radius
    verts = xy[:, np.newaxis, :] + master_hex[np.newaxis, :, :]

    pc = PolyCollection(verts, facecolors=colors, edgecolors='face', linewidths=0.5, antialiaseds=True)
    ax.add_collection(pc)
    ax.set_aspect('equal')
    ax.set_xlim(xy[:, 0].min() - 1, xy[:, 0].max() + 1)
    ax.set_ylim(xy[:, 1].min() - 1, xy[:, 1].max() + 1)
    ax.axis('off')

    if cwheel:
        fig = ax.figure
        bbox = ax.get_position()
        wheel_size = 0.22 * min(bbox.width, bbox.height)
        wheel_ax = fig.add_axes(
            [bbox.x1 - wheel_size, bbox.y0, wheel_size, wheel_size], projection='polar'
        )
        n_wedge = 256
        wedge_theta = np.linspace(-np.pi, np.pi, n_wedge)
        wedge_colors = cmap_obj((wedge_theta + np.pi) / (2 * np.pi))
        wheel_ax.bar(wedge_theta, np.ones(n_wedge), width=2 * np.pi / n_wedge,
                     color=wedge_colors, linewidth=0)
        wheel_ax.set_yticklabels([])
        wheel_ax.set_xticklabels([])
        wheel_ax.spines['polar'].set_visible(False)
        wheel_ax.grid(False)

    return ax.figure, ax

def run_moving_edge_experiment(context, model, layout, selected_omm):
    dataset = make_flyvis_moving_edge_dataset()
    network = make_flyvis_network()
    import flyvis

    from flyvis.task.decoder import DecoderGAVP

    network_view = flyvis.NetworkView(flyvis.results_dir / "flow/0000/000")
    network = network_view.init_network()

    network_view.dir.config.task.decoder
    decoder = network_view.init_decoder()["flow"]


    eye_axis = get_eye_axis(model, 'right')

    if COMPARE_FLYVIS and ENABLE_WIRING_DIAGNOSTICS:
        # Purely a property of the flyvis connectome (independent of the stimulus/
        # orientation), so plot it exactly once here rather than once per orientation.
        plot_receptor_wiring_diagram(network, title="Receptor arrangement / wiring")

    results = run_movingEdge_direction_tuning(context, model, layout, selected_omm, network, dataset, eye_axis,
                                  cell_type=["R1", "L1", "T4c"])

    import torch
    fig, axes = plt.subplots(nrows=5, ncols=len(results['flvisInputs']))
    for orient in range(len(results['flvisInputs'])):
        flyvis_in = results['flvisInputs'][orient]
        mid_frame = int(np.ceil(flyvis_in.shape[1] / 2))
        x = torch.as_tensor(flyvis_in[0,:,0,:]).float()

        # ## This works, do not touch!
        initial_state = network.fade_in_state(1.0, DT, x[[0]])
        response = network.simulate(x[None, :, None, :], DT, initial_state=initial_state)
        y_pred = decoder(response)

        ## simulation with stimulus input (also works, but worse):
        # stationary_state = network.fade_in_state(0.0, DT, x[[0]])
        # x_stim = torch.as_tensor(flyvis_in).float()
        # network.stimulus.add_input(x_stim)
        # response = network(network.stimulus(), DT, state=stationary_state).cpu()
        # y_pred = decoder(response)

        plot_opticflow(y_pred[0,...].detach().numpy(), mid_frame, ax=axes[1,orient])
        plot_flyvis_frame(flyvis_in[0,mid_frame,-1,:], extent=15, ax=axes[0,orient])


        ## plot rhabdoforge response
        # left eye, mov 1
        rhabdo_in = results['rhabdoforgeResults'][orient]['output']

        mid_frame = int(np.ceil(rhabdo_in.shape[0] / 2))
        remapped = remap_rhabdo_to_flyvis_receptor_grid(rhabdo_in, model, network, max_frames=rhabdo_in.shape[0], eye_side='right')
        lum = np.mean(remapped[:,:,:,:3], axis=-1)
        x_stim = torch.as_tensor(lum[None]).float()
        # t_out_mov1 = target[0]
        stationary_state = network.fade_in_state(1.0, DT, x_stim[0,0,:1,:])
        responses = network.simulate(x_stim, DT, initial_state=stationary_state)
        y_pred_mov1 = decoder(responses)

        plot_opticflow(y_pred_mov1[0,...].detach().numpy(), mid_frame, ax=axes[3,orient])
        plot_flyvis_frame(lum[mid_frame,0,:], extent=15, ax=axes[2,orient])

        lum_mean = np.mean(lum, axis=1)

        x_stim = torch.as_tensor(lum_mean[None,:,None,:]).float()
        # t_out_mov1 = target[0]
        stationary_state = network.fade_in_state(1.0, DT, x_stim[0,0,:1,:])
        responses = network.simulate(x_stim, DT, initial_state=stationary_state)
        y_pred_mov1 = decoder(responses)

        plot_opticflow(y_pred_mov1[0,...].detach().numpy(), mid_frame, ax=axes[4,orient])


    pass

    # results = [
    #     run_moving_edge_orientation(angle, intensity, model, layout, selected_omm,
    #                                 network, dataset, context, eye_axis)
    #     for angle in EDGE_ANGLES_DEG
    #     for intensity in EDGE_INTENSITIES
    # ]


    return results


def run_approach_edge_experiment(context, model, layout, selected_omm):
    print("[experiment] approach/recede from edge")
    results = []

    for start, end, title in [
        (APPROACH_START_Z, APPROACH_END_Z, "RhabdoForge approach toward edge"),
        (APPROACH_END_Z, APPROACH_START_Z, "RhabdoForge receding from edge"),
    ]:
        scene = make_edge_scene(distance=BAR_DISTANCE)
        agent = Agent(position=(0.0, 0.0, start))
        agent.lookat((0.0, 0.0, BAR_DISTANCE))
        renderer = make_renderer(scene, model, agent)
        renderer.selected_ommatidia = selected_omm

        trajectory = make_linear_trajectory((0.0, 0.0, start), (0.0, 0.0, end),
                                             speed=APPROACH_SPEED, n_points=96)
        result = run_trajectory_simulation(context, agent, renderer, trajectory, n_frames=600, align=False)
        results.append(result)
        plot_rhabdo_response(result, layout, selected_omm, title=title)

    return results




def _add_structure(scene: Scene, name: str, corners: int, color: None, texture: None):
    v, uv, idx = plane_geom(*corners)

    if color==None:
        sRGB_value = False
    else:
        sRGB_value = True
    # Asset.from_arrays(name=f'bar{i}', vertices=verts, faces=faces, uv_coords=uv, color=(1, 1, 1)))
    return Asset.from_arrays(name=name, vertices=v, faces=idx, color=color, texture=texture, sRGB = sRGB_value )
     #, uv_coords=uv) )





def run_gap_array_experiment(context, model, layout, selected_omm):
    print("[experiment] gap array traversal")
    if not BLENDER_FILE:

        raise ValueError("Set GAP_ARRAY_FILE for the gap-array experiment.")

    scene, gap_data = make_gap_array_scene()
    gap_array_dims = gap_data["gapArrayDims"]
    gaps_end_pos = gap_data["gaps_endPos"]

    flight_x = np.linspace(gap_array_dims[0, 0], gaps_end_pos[-1], len(gaps_end_pos))
    flight_y = gap_array_dims[0, 1] + gap_array_dims[1, 1] * np.ones(len(flight_x))
    flight_z = gap_array_dims[0, 2] * np.ones(len(flight_x))
    curve = Curve(np.stack([flight_x, flight_z, flight_y], axis=1))
    trajectory = Trajectory(curve, speed=2.5, loop=False)

    agent = Agent(position=tuple(np.asarray(curve.points[0], dtype=float)))
    renderer = make_renderer(scene, model, agent)
    renderer.selected_ommatidia = selected_omm

    result = run_trajectory_simulation(context, agent, renderer, trajectory, n_frames=BATCH_SIZE, align=True)
    plot_rhabdo_response(result, layout, selected_omm, title="RhabdoForge gap-array traversal")

    network = make_flyvis_network()


    remapped_right = remap_rhabdo_to_flyvis_receptor_grid(result["output"], model, network, max_frames=result["output"].shape[0],
                                                    eye_side='right')
    responses_right = simulate_flyvis_receptors(network, remapped_right, dt=DT)


    remapped_left = remap_rhabdo_to_flyvis_receptor_grid(result["output"], model, network, max_frames=result["output"].shape[0],
                                                    eye_side='left')
    responses_left = simulate_flyvis_receptors(network, remapped_left, dt=DT)

    return [result]






EXPERIMENTS = {
    "moving_edge": run_moving_edge_experiment,
    "approach_edge": run_approach_edge_experiment,
    "gap_array": run_gap_array_experiment,
}


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

if __name__ == "__main__":
    context = get_context()
    context.time_step = DT

    model = make_drosophila_model()
    layout = model_layout(model)
    selected_omm_by_deg = pick_ommatidia_by_direction(
        layout, azimuth_deg=SELECTED_AZIMUTHS_DEG, elevation_deg=SELECTED_ELEVATION_DEG,
        candidates=model.right_ommatidia.indices,
    )

    rightLoooking = np.round(np.mean(model.right_ommatidia.directions, axis=0), 3)
    selected_omm = model.query_cone(center_direction=rightLoooking, angle=5.0, degrees=True)
    print(f"[selection] selected ommatidia: {selected_omm.indices.tolist()}")

    try:
        if EXPERIMENT not in EXPERIMENTS:
            raise ValueError(f"Unknown EXPERIMENT={EXPERIMENT!r}")
        all_results = EXPERIMENTS[EXPERIMENT](context, model, layout, selected_omm.indices)
        plt.show()
    finally:
        context.free()
