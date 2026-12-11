'''
Script to run visual simulations:
- moving edge / bright bar on dark background
- approach/recede from an edge
- gap array traversal
- optional comparison with FlyVis receptor outputs
'''

from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from flyvis.analysis import animations
from flyvis.analysis.visualization import plt_utils, plots
from flyvis.analysis.animations.hexscatter import HexScatter
from flyvis.datasets.moving_bar import MovingEdge

from rhabdoforge.engine import get_context, Agent, Scene, Asset
from rhabdoforge.engine.meshes import plane_geom
from rhabdoforge.engine.movement import Curve, Trajectory
from rhabdoforge.compound_eyes import Model
from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle
from rhabdoforge.compound_eyes.helpers.waveguide import WaveguideAcceptance
from rhabdoforge.renderers import Renderer
from rhabdoforge.types import RandomnessMode, SamplingMode
from rhabdoforge.geometry.spherical import spherical_to_cartesian
from rhabdoforge.compound_eyes.helpers.resampling import (
    _hex_to_xy,
    DiscreteResampler,
    SamplingGrid,
    plot_flyvis_frame,
)

# ---------------------------------------------------------------------
# Global config
# ---------------------------------------------------------------------

EXPERIMENT = "moving_edge"
# Options:
#   "moving_edge"
#   "approach_edge"
#   "gap_array"

COMPARE_FLYVIS = True
SAVE_EXPERIMENT = False

HEADLESS = True
ENABLE_DYNAMICS = True
FOLLOW_PATH = True

SAMPLES_PER_RHABDOMERE = 64
BATCH_SIZE = 1000
DT = 1 / 200.0
N_FRAMES = 220

OUTPUT_DIR = Path("datasets")

GAP_ARRAY_FILE =  "gapArray1to5_wPath"
GAP_DATA_DIR = Path.home() / "Programming/blender"

SELECTED_AZIMUTHS_DEG = [-20, 0, 20]
SELECTED_ELEVATION_DEG = 0.0

# Moving-edge stimulus
EDGE_OFFSETS = [-10, 11]              # in FlyVis LED units
EDGE_INTENSITIES = [0, 1]
EDGE_SPEEDS = [19]                    # in FlyVis speed units (# speed of bar in 1 * radians(5.8) / s
EDGE_HEIGHT = 80                      # in FlyVis LED units
EDGE_ANGLES_DEG = [0, 30] #list(np.arange(0, 360, 30))
EDGE_T_PRE = 1.0
EDGE_T_POST = 1.0
EDGE_POST_PAD_MODE = "continue"

# FlyVis dataset unit conversions used in its moving-edge example.
FLYVIS_OFFSET_LED_DEG = 2.25
FLYVIS_SPEED_LED_DEG = 5.8

BAR_DISTANCE = 1.0

# Total frames are obtained from the actual FlyVis sample below.
N_FRAMES = None

# Approach/recede stimulus
APPROACH_START_Z = 8.0
APPROACH_END_Z = 2.0
APPROACH_SPEED = 1.5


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

def make_textured_plane(
    name: str,
    v0,
    v1,
    v2,
    v3,
    luminance: int,
    texture_size: int = 32,
) -> Asset:
    texture = np.ones((texture_size, texture_size), dtype=np.uint8) * luminance
    verts, uv, faces = plane_geom(v0, v1, v2, v3)
    return Asset.from_arrays(
        name=name,
        vertices=verts,
        faces=faces,
        uv_coords=uv,
        texture=texture,
    )


def make_bar_scene(
    orientation_deg: float,
    distance: float = BAR_DISTANCE,
    height_led_units: float = EDGE_HEIGHT,
    angular_extent_deg: float = 160.0,
) -> Scene:
    """Bright bar on dark background with FlyVis-like angular size.

    orientation_deg is the motion direction. The edge/bar long axis is orthogonal
    to motion, matching FlyVis MovingEdge's angle convention.
    """
    scene = Scene(background_color=[0.0, 0.0, 0.0])

    motion_theta = np.radians(orientation_deg)
    motion_axis = np.array([np.cos(motion_theta), np.sin(motion_theta), 0.0], dtype=float)

    # Bar long axis is orthogonal to motion direction.
    long_axis = np.array([-np.sin(motion_theta), np.cos(motion_theta), 0.0], dtype=float)
    short_axis = motion_axis

    bar_height_deg = height_led_units * FLYVIS_OFFSET_LED_DEG
    bar_length = 2.0 * distance * np.tan(np.radians(bar_height_deg) / 2.0)

    # A moving edge/bar should be thin along the motion axis. One FlyVis LED width
    # is a reasonable first approximation for visual matching.
    bar_width_deg = FLYVIS_OFFSET_LED_DEG
    bar_width = 2.0 * distance * np.tan(np.radians(bar_width_deg) / 2.0)

    center = np.array([0.0, 0.0, distance], dtype=float)
    half_l = 0.5 * bar_length * long_axis
    half_t = 0.5 * bar_width * short_axis

    v0 = center - half_l - half_t
    v1 = center - half_l + half_t
    v2 = center + half_l + half_t
    v3 = center + half_l - half_t

    bar = make_textured_plane(
        name=f"flyvis_like_bright_bar_{orientation_deg:g}",
        v0=v0,
        v1=v1,
        v2=v2,
        v3=v3,
        luminance=255,
    )
    scene.add_instance(bar)
    return scene


def make_edge_scene(distance: float = BAR_DISTANCE) -> Scene:
    """Half-field bright plane against dark background."""
    scene = Scene(background_color=[0.02, 0.02, 0.02])

    bright_half = make_textured_plane(
        name="bright_half_field",
        v0=[0.0, -8.0, distance],
        v1=[0.0, 8.0, distance],
        v2=[8.0, 8.0, distance],
        v3=[8.0, -8.0, distance],
        luminance=255,
    )
    scene.add_instance(bright_half)
    return scene


def make_gap_array_scene() -> tuple[Scene, dict]:
    scene = Scene(background_color=[0.2, 0.2, 0.2])

    obj_path = GAP_DATA_DIR / f"{GAP_ARRAY_FILE}.obj"
    npz_path = GAP_DATA_DIR / f"{GAP_ARRAY_FILE}.npz"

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
        neural_superposition=True,
    )
    model.scale(1e-6)
    return model


def make_renderer(scene: Scene, model: Model, agent: Agent) -> Renderer:
    renderer = Renderer(
        model=model,
        scene=scene,
        agent=agent,
        nb_samples=SAMPLES_PER_RHABDOMERE,
        time_dithering=True,
        randomness_mode=RandomnessMode.Halton,
        sampling_mode=SamplingMode.Waveguide,
        enable_microsaccades=ENABLE_DYNAMICS,
        enable_direct=True,
        enable_shadows=True,
        enable_ambient=True,
        track_history=True,
        batch_size=1,
    )
    renderer.hybrid_sampling = True
    renderer.photon_concentration = 0.0
    return renderer


def model_layout(model: Model) -> dict:
    cart = model.ommatidia.cartridges
    N, R = model.shape
    return {
        "N": N,
        "R": R,
        "azimuth": np.asarray(cart.rhabdomere_azimuth, dtype=np.float32),
        "elevation": np.asarray(cart.rhabdomere_elevation, dtype=np.float32),
    }


def make_linear_trajectory(
    start,
    end,
    speed: float,
    n_points: int = 64,
    loop: bool = False,
) -> Trajectory:
    points = np.linspace(np.asarray(start, dtype=float), np.asarray(end, dtype=float), n_points)
    return Trajectory(Curve(points), speed=speed, loop=loop)


def run_trajectory_simulation(
    context,
    agent: Agent,
    renderer: Renderer,
    trajectory: Trajectory,
    n_frames: int,
    align: bool = True,
) -> dict:
    visual_outputs = []
    positions = []
    gazes = []
    times = []

    for _ in context.run_headless(n_frames):
        agent.follow(trajectory, dt=context.dt, align=align)

        output = renderer.step()
        if output is not None:
            visual_outputs.append(output)
            positions.append(np.asarray(agent.position, dtype=float))
            gazes.append(np.asarray(agent.forward, dtype=float))
            times.append(context.total_time)

        if trajectory.is_finished:
            break

    history = renderer.history

    return {
        "output": history,
        "pos": np.asarray(positions),
        "gaze": np.asarray(gazes),
        "t": np.asarray(times),
    }


def run_yaw_edge_simulation(
    context,
    agent: Agent,
    renderer: Renderer,
    yaw_start_deg: float,
    yaw_end_deg: float,
    n_frames: int,
) -> dict:
    visual_outputs = []
    positions = []
    gazes = []
    times = []

    yaws = np.linspace(yaw_start_deg, yaw_end_deg, n_frames)

    for i, _ in enumerate(context.run_headless(n_frames)):
        agent.set_rotation(yaw=float(yaws[i]), pitch=0.0, roll=0.0, degrees=True)

        output = renderer.step()
        if output is not None:
            visual_outputs.append(output)
            positions.append(np.asarray(agent.position, dtype=float))
            gazes.append(np.asarray(agent.forward, dtype=float))
            times.append(context.total_time)

    history = renderer.history

    return {
        "output": history,
        "pos": np.asarray(positions),
        "gaze": np.asarray(gazes),
        "t": np.asarray(times),
        "yaw": yaws[: len(times)],
    }

# ---------------------------------------------------------------------
# Response extraction / plotting
# ---------------------------------------------------------------------

_LUM_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def cartridge_directions_deg(layout: dict) -> tuple[np.ndarray, np.ndarray]:
    az = np.asarray(layout["azimuth"], dtype=np.float64)
    el = np.asarray(layout["elevation"], dtype=np.float64)

    az_mean = np.arctan2(np.sin(az).mean(axis=1), np.cos(az).mean(axis=1))
    el_mean = el.mean(axis=1)

    return np.degrees(az_mean), np.degrees(el_mean)


def pick_ommatidia_by_direction(
    layout: dict,
    azimuth_deg,
    elevation_deg: float = 0.0,
    candidates=None,
) -> np.ndarray:
    az, el = cartridge_directions_deg(layout)

    requested_az = np.atleast_1d(np.asarray(azimuth_deg, dtype=float))
    requested_el = np.broadcast_to(
        np.atleast_1d(np.asarray(elevation_deg, dtype=float)),
        requested_az.shape,
    )

    if candidates is None:
        pool = np.arange(az.size)
    else:
        pool = np.asarray(candidates)
        if pool.dtype == bool:
            pool = np.flatnonzero(pool)
        pool = pool.astype(int).ravel()

    chosen = []
    for a, e in zip(requested_az, requested_el):
        d_az = (az[pool] - a + 180.0) % 360.0 - 180.0
        d_el = el[pool] - e
        chosen.append(int(pool[np.argmin(d_az**2 + d_el**2)]))

    return np.asarray(chosen, dtype=int)


def rhabdo_luminance_per_cartridge(visual_output) -> np.ndarray:
    """Return shape (T, N), averaged over rhabdomeres."""
    pc = visual_output.per_cartridge.data  # (T, N, R, 4)
    lum = (pc[..., :3] * _LUM_WEIGHTS).sum(axis=-1)
    return lum.mean(axis=-1)


def rhabdo_luminance_per_rhabdomere(visual_output) -> np.ndarray:
    """Return shape (T, N, R)."""
    pc = visual_output.per_cartridge.data
    return (pc[..., :3] * _LUM_WEIGHTS).sum(axis=-1)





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
    return SamplingGrid.from_positions2d(
        xy,
        name="flyvis_R1_grid",
        flip_x=0,
        flip_y=0,
        swap_xy=0,
    )


def make_flyvis_moving_bar_stimulus(
    dataset: MovingEdge,
    sequence_idx: int,
) -> np.ndarray:
    """Return FlyVis MovingEdge stimulus as network input, shape (1, T, 8, 721)."""
    movie = np.asarray(dataset[sequence_idx], dtype=np.float32)

    # Common FlyVis dataset item shape is (T, 1, 721).
    if movie.ndim == 3 and movie.shape[1] == 1:
        movie = movie[:, 0, :]
    elif movie.ndim != 2:
        raise ValueError(f"Unexpected MovingEdge sample shape: {movie.shape}")

    # Same scalar luminance to all receptor types.
    receptor_movie = np.repeat(movie[:, None, :], 8, axis=1)  # (T, 8, 721)
    return receptor_movie[None].astype(np.float32)

def flyvis_edge_offset_deg(offset_led_units: float) -> float:
    return offset_led_units * FLYVIS_OFFSET_LED_DEG


def flyvis_edge_speed_deg_per_s(speed_units: float) -> float:
    return speed_units * FLYVIS_SPEED_LED_DEG


def make_flyvis_matched_agent_trajectory(
    angle_deg: float,
    distance: float,
    n_stim_frames: int,
    speed_units: float = EDGE_SPEEDS[0],
) -> tuple[Trajectory, int, int]:
    """Create an agent trajectory that matches FlyVis MovingEdge angular motion.

    Returns:
        trajectory, first_motion_frame, last_motion_frame
    """
    pre_frames = int(round(EDGE_T_PRE / DT))
    post_frames = int(round(EDGE_T_POST / DT))

    first_motion_frame = pre_frames
    last_motion_frame = max(first_motion_frame, n_stim_frames - post_frames - 1)

    start_angle_deg = flyvis_edge_offset_deg(EDGE_OFFSETS[0])
    end_angle_deg = flyvis_edge_offset_deg(EDGE_OFFSETS[1])

    start_offset = distance * np.tan(np.radians(start_angle_deg))
    end_offset = distance * np.tan(np.radians(end_angle_deg))

    theta = np.radians(angle_deg)
    motion_axis = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)

    # Move the agent opposite to the desired image motion.
    start = -start_offset * motion_axis
    end = -end_offset * motion_axis
    start[2] = 0.0
    end[2] = 0.0

    angular_speed_deg_s = flyvis_edge_speed_deg_per_s(speed_units)
    linear_speed = distance * np.radians(angular_speed_deg_s)

    points = np.linspace(start, end, max(2, last_motion_frame - first_motion_frame + 1))
    trajectory = Trajectory(Curve(points), speed=linear_speed, loop=False)

    return trajectory, first_motion_frame, last_motion_frame


def run_flyvis_timed_trajectory_simulation(
    context,
    agent: Agent,
    renderer: Renderer,
    trajectory: Trajectory,
    n_frames: int,
    first_motion_frame: int,
    last_motion_frame: int,
) -> dict:
    positions = []
    gazes = []
    times = []

    for frame_idx, _ in enumerate(context.run_headless(n_frames)):
        if first_motion_frame <= frame_idx <= last_motion_frame:
            agent.follow(trajectory, dt=context.dt, align=False)

        output = renderer.step()
        if output is not None:
            positions.append(np.asarray(agent.position, dtype=float))
            gazes.append(np.asarray(agent.forward, dtype=float))
            times.append(context.total_time)
        context.display()

    history = renderer.history

    return {
        "output": history,
        "pos": np.asarray(positions),
        "gaze": np.asarray(gazes),
        "t": np.asarray(times),
    }
def central_or_mean_layer(activity, layer_name: str) -> np.ndarray:
    """Return central trace if available, otherwise mean over hexals."""
    try:
        arr = activity.central[layer_name]
        arr = arr.squeeze().detach().cpu().numpy()
        return arr
    except Exception:
        arr = activity[layer_name].squeeze().detach().cpu().numpy()
        if arr.ndim == 2:
            return arr.mean(axis=-1)
        return arr



def simulate_flyvis_receptors(network, flyvis_input: np.ndarray, dt: float = DT):
    import torch
    from flyvis.utils.activity_utils import LayerActivity

    x = torch.as_tensor(flyvis_input).float()

    network.stimulus.zero(x.shape[0], x.shape[1])
    network.stimulus.add_input(x)

    initial_state = network.steady_state(1.0, dt, batch_size=x.shape[0])
    response = network(network.stimulus(), dt, state=initial_state).cpu()

    return LayerActivity(response, network.connectome, keepref=True)


def remap_rhabdo_to_flyvis_receptor_grid(
    visual_output,
    model: Model,
    network,
    max_frames: int | None = None,
) -> np.ndarray:
    """Map RhabdoForge per-rhabdomere outputs onto FlyVis receptor grid.

    Returns:
        shape (1, T, 8, 721), suitable for FlyVis network.stimulus.add_input.
    """
    id_right = model.right_ommatidia

    az = model.right_ommatidia.azimuth
    el = model.right_ommatidia.elevation
    cart_dirs = spherical_to_cartesian(az, el)

    source_grid = SamplingGrid.from_directions(list(cart_dirs), index=id_right.indices)
    target_grid = flyvis_target_grid(network)

    remap = DiscreteResampler(
        source=source_grid,
        target=target_grid,
        k=1,
        method="topology",
    )
    print(f"[remap] RhabdoForge -> FlyVis coverage: {remap.coverage:.1%}")

    T = visual_output.shape[0]
    if max_frames is not None:
        T = min(T, max_frames)

    receptor_layers = []

    for r in range(7):
        receptor_layers.append(remap(visual_output.per_rhabdomere(r)[:T, :, :], sigma=0.1))

    receptor_layers.append(remap(visual_output.per_rhabdomere(-1)[:T, :, :], sigma=0.1))

    # list of 8 arrays, each (T, 721, 4)
    receptor_layers = np.stack(receptor_layers, axis=2)  # (T, 721, 8, 4)
    receptor_layers = np.transpose(receptor_layers, (0, 2, 1, 3))  # (T, 8, 721, 4)

    # FlyVis input wants scalar receptor activation, not RGB.
    receptor_mean = receptor_layers[..., :3].mean(axis=-1)  # (T, 8, 721)

    return receptor_mean[None].astype(np.float32)

def make_flyvis_moving_edge_dataset() -> MovingEdge:
    return MovingEdge(
        offsets=EDGE_OFFSETS,
        intensities=EDGE_INTENSITIES,
        speeds=EDGE_SPEEDS,
        height=EDGE_HEIGHT,
        post_pad_mode=EDGE_POST_PAD_MODE,
        t_pre=EDGE_T_PRE,
        t_post=EDGE_T_POST,
        dt=DT,
        angles=EDGE_ANGLES_DEG,
    )


def moving_edge_dataset_index(
    dataset: MovingEdge,
    angle_deg: float,
    speed: float = EDGE_SPEEDS[0],
    intensity: float = 1,
) -> int:
    """Find a dataset item matching the requested MovingEdge parameters.

    This tries to use dataset.arg_df if available; otherwise it falls back to
    the common ordering where angle varies across items.
    """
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
    lo = float(np.nanmin(movie))
    hi = float(np.nanmax(movie))
    return (movie - lo) / (hi - lo + 1e-8)

''' plotting functions'''
def plot_selected_rhabdo_outputs(
    time: np.ndarray,
    response: np.ndarray,
    selected_omm: np.ndarray,
    layout: dict,
    title: str,
):
    az, el = cartridge_directions_deg(layout)

    fig, axes = plt.subplots(
        len(selected_omm),
        1,
        figsize=(9, 1.8 * len(selected_omm)),
        sharex=True,
        squeeze=False,
    )
    axes = axes[:, 0]

    for ax, omm_idx in zip(axes, selected_omm):
        ax.plot(time[: response.shape[0]], response[:, omm_idx], color="black", lw=1.4)
        ax.set_ylabel(f"{omm_idx}\n{az[omm_idx]:+.0f}°")
        ax.grid(alpha=0.25)

    axes[0].set_title(title)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    return fig, axes



def plot_rhabdo_vs_flyvis_receptors(
    time_rhabdo: np.ndarray,
    rhabdo_response: np.ndarray,
    time_flyvis: np.ndarray,
    flyvis_response: np.ndarray,
    selected_labels: list[str],
    title: str,
):
    n = len(selected_labels)

    fig, axes = plt.subplots(
        n,
        1,
        figsize=(9, 1.9 * n),
        sharex=False,
        squeeze=False,
    )
    axes = axes[:, 0]

    for i, label in enumerate(selected_labels):
        ax = axes[i]
        ax.plot(
            time_rhabdo[: rhabdo_response.shape[0]],
            rhabdo_response[:, i],
            color="black",
            lw=1.4,
            label="RhabdoForge",
        )
        ax.plot(
            time_flyvis[: flyvis_response.shape[0]],
            flyvis_response[:, i],
            color="tab:orange",
            lw=1.2,
            alpha=0.85,
            label="FlyVis",
        )
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)

    axes[0].set_title(title)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    return fig, axes



def plot_native_vs_rhabdo_driven_flyvis(
    native_responses,
    rhabdo_driven_responses,
    dt: float,
    layers: tuple[str, ...] = ("R1", "R2", "L1", "L2", "C2"),
    title: str = "FlyVis native MovingEdge vs RhabdoForge-remapped input",
):
    fig, axes = plt.subplots(
        len(layers),
        1,
        figsize=(9, 1.9 * len(layers)),
        sharex=True,
        squeeze=False,
    )
    axes = axes[:, 0]

    for ax, layer in zip(axes, layers):
        native = central_or_mean_layer(native_responses, layer)
        rhabdo = central_or_mean_layer(rhabdo_driven_responses, layer)

        n = min(native.shape[0], rhabdo.shape[0])
        t = np.arange(n) * dt

        ax.plot(t, native[:n], color="tab:blue", lw=1.4, label="FlyVis dataset")
        ax.plot(t, rhabdo[:n], color="tab:orange", lw=1.2, label="RhabdoForge → FlyVis")
        ax.set_ylabel(layer)
        ax.grid(alpha=0.25)

    axes[0].set_title(title)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    return fig, axes


def animate_hex_movie(movie: np.ndarray, title: str, step: int = 4, vmin: float = 0.0, vmax: float = 1.0):
    """Animate a FlyVis-shaped movie in notebooks.

    Accepts:
        (T, 721)
        (T, 1, 721)
        (1, T, 1, 721)
        (1, T, 8, 721)
    """
    movie = np.asarray(movie)

    if movie.ndim == 4:
        # If receptor-type dimension exists, show mean across receptor types.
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
    animation = HexScatter(movie_for_anim, vmin=vmin, vmax=vmax)
    return animation.animate_in_notebook()


def plot_flyvis_style_frames(
    flyvis_movie: np.ndarray,
    rhabdo_movie: np.ndarray,
    frame_indices: list[int],
    receptor_type: int = 0,
    title: str = "FlyVis dataset vs RhabdoForge-remapped input",
):
    """Plot selected frames from FlyVis stimulus and RhabdoForge remapped stimulus.

    flyvis_movie expected shape: (T, 1, 721) or (T, 721)
    rhabdo_movie expected shape: (1, T, 8, 721)
    """
    flyvis_movie = np.asarray(flyvis_movie)
    rhabdo_movie = np.asarray(rhabdo_movie)

    if flyvis_movie.ndim == 3:
        flyvis_frames = flyvis_movie[:, 0, :]
    elif flyvis_movie.ndim == 2:
        flyvis_frames = flyvis_movie
    else:
        raise ValueError(f"Unexpected FlyVis movie shape: {flyvis_movie.shape}")

    rhabdo_frames = rhabdo_movie[0, :, receptor_type, :]

    fig, axes = plt.subplots(
        2,
        len(frame_indices),
        figsize=(2.8 * len(frame_indices), 5.2),
        squeeze=False,
    )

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

''' main '''
if __name__ == "__main__":
    context = get_context()
    context.time_step = DT

    model = make_drosophila_model()
    layout = model_layout(model)

    right_eye_indices = model.right_ommatidia.indices
    selected_omm = pick_ommatidia_by_direction(
        layout,
        azimuth_deg=SELECTED_AZIMUTHS_DEG,
        elevation_deg=SELECTED_ELEVATION_DEG,
        candidates=right_eye_indices,
    )

    print(f"[selection] selected ommatidia: {selected_omm.tolist()}")

    all_results = []


    try:
        if EXPERIMENT == "moving_edge":
            dataset = make_flyvis_moving_edge_dataset()
            network = make_flyvis_network()

            for orientation_deg in EDGE_ANGLES_DEG:
                print(f"[experiment] FlyVis-matched moving edge, angle={orientation_deg:g} deg")

                sequence_idx = moving_edge_dataset_index(
                    dataset=dataset,
                    angle_deg=orientation_deg,
                    speed=EDGE_SPEEDS[0],
                    intensity=1,
                )

                flyvis_input = make_flyvis_moving_bar_stimulus(
                    dataset=dataset,
                    sequence_idx=sequence_idx,
                )
                n_frames = flyvis_input.shape[1]

                scene = make_bar_scene(
                    orientation_deg=orientation_deg,
                    distance=BAR_DISTANCE,
                    height_led_units=EDGE_HEIGHT,
                )

                agent = Agent(position=(0.0, 0.0, 0.0))
                agent.lookat((0.0, 0.0, BAR_DISTANCE))

                renderer = make_renderer(scene, model, agent)
                renderer.selected_ommatidia = selected_omm

                trajectory, first_motion_frame, last_motion_frame = make_flyvis_matched_agent_trajectory(
                    angle_deg=orientation_deg,
                    distance=BAR_DISTANCE,
                    n_stim_frames=n_frames,
                    speed_units=EDGE_SPEEDS[0],
                )

                result = run_flyvis_timed_trajectory_simulation(
                    context=context,
                    agent=agent,
                    renderer=renderer,
                    trajectory=trajectory,
                    n_frames=n_frames,
                    first_motion_frame=first_motion_frame,
                    last_motion_frame=last_motion_frame,
                )
                result["orientation_deg"] = orientation_deg
                result["flyvis_sequence_idx"] = sequence_idx
                all_results.append(result)

                rhabdo_resp = rhabdo_luminance_per_cartridge(result["output"])
                plot_selected_rhabdo_outputs(
                    time=result["t"],
                    response=rhabdo_resp,
                    selected_omm=selected_omm,
                    layout=layout,
                    title=f"RhabdoForge receptor input, FlyVis-matched edge {orientation_deg:g}°",
                )

                if COMPARE_FLYVIS:
                    rhabdo_remapped = remap_rhabdo_to_flyvis_receptor_grid(
                        visual_output=result["output"],
                        model=model,
                        network=network,
                        max_frames=n_frames,
                    )
                    rhabdo_remapped = normalise_movie01(rhabdo_remapped)

                    native_flyvis_input = normalise_movie01(flyvis_input)

                    # Visual sanity check: selected frames.
                    frame_indices = [
                        0,
                        first_motion_frame,
                        (first_motion_frame + last_motion_frame) // 2,
                        last_motion_frame,
                        n_frames - 1,
                    ]
                    plot_flyvis_style_frames(
                        flyvis_movie=native_flyvis_input[0].mean(axis=1),
                        rhabdo_movie=rhabdo_remapped,
                        frame_indices=frame_indices,
                        receptor_type=0,
                        title=f"Stimulus check, angle {orientation_deg:g}°",
                    )

                    # Notebook animations. Comment these out when running outside notebooks.
                    animate_hex_movie(
                        native_flyvis_input,
                        title=f"Native FlyVis MovingEdge {orientation_deg:g}°",
                        step=8,
                    )
                    animate_hex_movie(
                        rhabdo_remapped,
                        title=f"RhabdoForge-remapped input {orientation_deg:g}°",
                        step=8,
                    )

                    native_responses = simulate_flyvis_receptors(
                        network=network,
                        flyvis_input=native_flyvis_input,
                        dt=DT,
                    )

                    rhabdo_driven_responses = simulate_flyvis_receptors(
                        network=network,
                        flyvis_input=rhabdo_remapped,
                        dt=DT,
                    )

                    plot_native_vs_rhabdo_driven_flyvis(
                        native_responses=native_responses,
                        rhabdo_driven_responses=rhabdo_driven_responses,
                        dt=DT,
                        layers=("R1", "R2", "R3", "R4", "R5", "R6", "L1", "L2", "C2"),
                        title=f"FlyVis responses: native vs RhabdoForge input, angle {orientation_deg:g}°",
                    )

                # Start each orientation with a clean renderer history.
                renderer.clear_history()

        elif EXPERIMENT == "approach_edge":
            print("[experiment] approach/recede from edge")

            scene = make_edge_scene(distance=BAR_DISTANCE)
            agent = Agent(position=(0.0, 0.0, APPROACH_START_Z))
            agent.lookat((0.0, 0.0, BAR_DISTANCE))

            renderer = make_renderer(scene, model, agent)
            renderer.selected_ommatidia = selected_omm

            approach = make_linear_trajectory(
                start=(0.0, 0.0, APPROACH_START_Z),
                end=(0.0, 0.0, APPROACH_END_Z),
                speed=APPROACH_SPEED,
                n_points=96,
                loop=False,
            )

            result_approach = run_trajectory_simulation(
                context=context,
                agent=agent,
                renderer=renderer,
                trajectory=approach,
                n_frames=N_FRAMES,
                align=False,
            )
            all_results.append(result_approach)

            rhabdo_resp = rhabdo_luminance_per_cartridge(result_approach["output"])
            plot_selected_rhabdo_outputs(
                time=result_approach["t"],
                response=rhabdo_resp,
                selected_omm=selected_omm,
                layout=layout,
                title="RhabdoForge approach toward edge",
            )

            # Recede: reset renderer history to keep traces separate.
            renderer.clear_history()
            recede = make_linear_trajectory(
                start=(0.0, 0.0, APPROACH_END_Z),
                end=(0.0, 0.0, APPROACH_START_Z),
                speed=APPROACH_SPEED,
                n_points=96,
                loop=False,
            )

            result_recede = run_trajectory_simulation(
                context=context,
                agent=agent,
                renderer=renderer,
                trajectory=recede,
                n_frames=N_FRAMES,
                align=False,
            )
            all_results.append(result_recede)

            rhabdo_resp = rhabdo_luminance_per_cartridge(result_recede["output"])
            plot_selected_rhabdo_outputs(
                time=result_recede["t"],
                response=rhabdo_resp,
                selected_omm=selected_omm,
                layout=layout,
                title="RhabdoForge receding from edge",
            )

        elif EXPERIMENT == "gap_array":
            print("[experiment] gap array traversal")

            if not GAP_ARRAY_FILE:
                raise ValueError("Set GAP_ARRAY_FILE for the gap-array experiment.")

            scene, gap_data = make_gap_array_scene()

            gap_array_dims = gap_data["gapArrayDims"]
            gaps_end_pos = gap_data["gaps_endPos"]

            flight_x = np.linspace(gap_array_dims[0, 0], gaps_end_pos[-1], len(gaps_end_pos))
            flight_y = gap_array_dims[0, 1] + gap_array_dims[1, 1] * np.ones(len(flight_x))
            flight_z = gap_array_dims[0, 2] * np.ones(len(flight_x))

            curve = Curve(np.stack([flight_x, flight_z, flight_y], axis=1))
            trajectory = Trajectory(curve, speed=2.5, loop=False)

            agent = Agent(position=tuple(np.asarray(curve.points[0], dtype=float) ) )
            renderer = make_renderer(scene, model, agent)
            renderer.selected_ommatidia = selected_omm

            result = run_trajectory_simulation(
                context=context,
                agent=agent,
                renderer=renderer,
                trajectory=trajectory,
                n_frames=BATCH_SIZE,
                align=True,
            )
            all_results.append(result)

            rhabdo_resp = rhabdo_luminance_per_cartridge(result["output"])
            plot_selected_rhabdo_outputs(
                time=result["t"],
                response=rhabdo_resp,
                selected_omm=selected_omm,
                layout=layout,
                title="RhabdoForge gap-array traversal",
            )

        else:
            raise ValueError(f"Unknown EXPERIMENT={EXPERIMENT!r}")

        plt.show()

    finally:
        context.free()