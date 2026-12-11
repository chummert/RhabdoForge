"""
Train a flyvis network on RhabdoForge-rendered input, for either a depth or an
optic-flow task.

Standalone script: scene construction, trajectory generation, RhabdoForge ->
flyvis remapping and the training loop all live here (no dependency on
`visual_simulations.py`, which has grown too large/chaotic to extend safely).
The scene is shared between the two tasks (a simple lit scene with a textured
floor and a few textured cubes at different depths) - the difference is only
in what ground truth is computed per trajectory and how the decoder/loss are
shaped.

Usage: set TASK below to "depth" or "flow" and run.
"""
from os import wait
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pyglm import glm

from rhabdoforge.engine import get_context, Agent, Scene, Asset
from rhabdoforge.engine.movement import Curve, Trajectory
from rhabdoforge.engine.meshes import plane_geom, CUBE_VERTICES, CUBE_INDICES
from rhabdoforge.compound_eyes import Model
from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle
from rhabdoforge.compound_eyes.helpers.waveguide import WaveguideAcceptance
from rhabdoforge.compound_eyes.helpers.resampling import (
    DiscreteResampler, SamplingGrid, plot_flyvis_frame, _hex_to_xy, flyvis_hex_uv,
)
from rhabdoforge.renderers import Renderer
from rhabdoforge.types import RandomnessMode, WORLD_UP, WORLD_RIGHT
from rhabdoforge.geometry.spherical import spherical_to_cartesian
from optic_flow_estimation import OpticFlow2D

from flyvis.analysis.visualization.plots import hex_flow
from flyvis import utils
import flyvis

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------

TASK = "flow"  # "depth" | "flow"

TEST_ORIGINAL_FLYVIS = False

VISUAL_SCENE_INSPECT = False
SIMPLE_SCENE = True

DT = 1 / 100.0
SAMPLES_PER_RHABDOMERE = 64

DISTANCE = 4.5          # nominal scene depth (floor/cube placement)
FLOOR_Z = 0.05
FLOOR_W = 5.0
FLOOR_L = 5.0
CUBE_SIZE = 1.0
CUBE_DISPLACEMENT = 1.5
AGENT_MIN_HEIGHT = -FLOOR_Z + 0.005

## pattern wall
BlOCK_SIZE = 6 # fine chequer size
ASYM_FACTOR = 4  # larger chequer = block_size * asym_factor
CHECKER_RATIO = 0.5
TEXT_RES = 1024



APPROACH_SPEEDS = (2.0, 2.5)
START_Y = (-2.5, 2.5, 0.0, 0.0, 0.0, 0.0)  # tuple(np.linspace(-1, 1, 3))
START_Z = (1, 1, 7.5, 12.5, 1, 1) # tuple(np.linspace(-1, 1, 3))
START_Dist = (1.5, 1.5, 1.5, 1.5, 0.0, DISTANCE)
AGENT_MOV_AXIS = (np.asarray([1,0,0]), np.asarray([-1,0,0]), np.asarray([0,1,0]), np.asarray([0,-1,0]),  np.asarray([0,0,1,]), np.asarray([0,0,-1])) # [0,0,1] for approach
## optic flow test
# START_Y = (-5, 5, 0, 0)  # tuple(np.linspace(-1, 1, 3))
# START_Z = (0.1, 0.1, 0.5, 8.5) # tuple(np.linspace(-1, 1, 3))
# AGENT_MOV_AXIS = (np.asarray([1,0,0]), np.asarray([-1,0,0]), np.asarray([0,1,0]), np.asarray([0,-1,0]) ) # [0,0,1] for approach


# Must be enough frames for the *slowest* configured speed to actually traverse the
# full DISTANCE before the headless loop's hard frame cap kicks in - otherwise every
# trajectory (regardless of speed) gets truncated at the same N_FRAMES and never
# reaches its end_pos (faster trajectories still finish early via `is_finished`,
# naturally producing fewer frames than slower ones, as expected).
N_FRAMES = int(np.ceil(DISTANCE / min(APPROACH_SPEEDS) / DT)) + 10

# Lateral/yaw drift added on top of straight-line approach, so trajectories
# carry genuine rotational + translational flow structure rather than pure
# forward (radial-expansion-only) motion - a tunnel flight is nearly all
# forward translation, which is a poor training signal for 2D flow.
LATERAL_AMPLITUDE = 0.0 #0.35
LATERAL_N_CYCLES = 2.0
YAW_AMPLITUDE_DEG = 0.0 #12.0
YAW_N_CYCLES = 1.5

MIN_DEPTH = 0.001
MAX_DEPTH = 100000.0

GREY = 0.5  # flyvis background level

BATCH_SIZE = 4
CHUNK_SIZE = 75
WARMUP = 10
LEARNING_RATE = 1e-5 #1e-4
EPOCHS = 1000
T_PRE = 0.5

# "analytic": exact rigid-motion optic flow from true agent velocity/angular
#   velocity + ray-cast depth (flow = -(V_perp)/Z - Omega x d). Ground truth
#   in the strict sense, independent of any image-based estimator.
# "detector": OpticFlow2D's gradient-based estimate from the rendered movie
#   itself (a biologically-plausible proxy, matching how GradientFlowDetector
#   is used for closed-loop steering elsewhere in this project).
FLOW_METHOD = "analytic"  # "analytic" | "detector"


# ---------------------------------------------------------------------
# Model / renderer / network helpers
# ---------------------------------------------------------------------

def make_drosophila_model() -> Model:
    model = Model.from_file(
        "assets/drosophila_scaffold.npz",
        bundle=drosophila_bundle(),
        acceptance=WaveguideAcceptance(),
    )
    model.scale(1e-6)
    return model


def make_renderer(scene: Scene, model: Model, agent: Agent,
                   enable_dynamics: bool = True, enable_shadows: bool = True) -> Renderer:
    renderer = Renderer(
        model=model, scene=scene, agent=agent,
        nb_samples=SAMPLES_PER_RHABDOMERE,
        time_dithering=True,
        randomness_mode=RandomnessMode.Halton,
        enable_microsaccades=enable_dynamics,
        enable_direct=True, enable_shadows=enable_shadows, enable_ambient=True,
        track_history=True, batch_size=1,
    )
    renderer.hybrid_sampling = True
    renderer.photon_concentration = 0.0
    return renderer


def make_flyvis_network():

    if TASK == "flow":
        ## untrained network
        network = flyvis.Network()
        # ## pretrained network
        # network_view = flyvis.NetworkView(flyvis.results_dir / "flow/0000/000")
        # network = network_view.init_network()
    else:
        network = flyvis.Network()
    return network


def flyvis_receptor_xy(network, receptor_type: str = "R1") -> np.ndarray:
    nodes = network.connectome.nodes
    u, v = nodes.u[:], nodes.v[:]
    idx = network.stimulus.layer_index[receptor_type]
    uv = np.asarray(list(zip(u[idx].ravel(), v[idx].ravel())))
    return _hex_to_xy(uv)


def flyvis_target_grid(network) -> SamplingGrid:
    xy = flyvis_receptor_xy(network, receptor_type="R1")
    return SamplingGrid.from_positions2d(xy, name="flyvis_R1_grid")


def normalise_movie01(movie: np.ndarray) -> np.ndarray:
    movie = np.asarray(movie, dtype=np.float32)
    lo, hi = float(np.nanmin(movie)), float(np.nanmax(movie))
    return (movie - lo) / (hi - lo + 1e-8)



def calibrate_to_flyvis(remapped: np.ndarray, intensity: float = 1.0) -> np.ndarray:
    """Affine-map RhabdoForge radiance so background -> 0.5 and the brightest
    surface -> intensity, using the movie's own 5th/95th percentile as anchors
    (robust to a few saturated/occluded hexals)."""
    x = np.asarray(remapped, dtype=np.float32)
    r_lo = float(np.percentile(x, 5))
    r_hi = float(np.percentile(x, 95))
    if abs(r_hi - r_lo) < 1e-6:
        print("[calibrate] WARNING: input has ~no contrast, returning flat GREY")
        return np.full_like(x, GREY)
    return GREY + (x - r_lo) / (r_hi - r_lo) * (intensity - GREY)


# ---------------------------------------------------------------------
# Remapping: RhabdoForge per-ommatidium arrays -> flyvis 721-hexal grid
# ---------------------------------------------------------------------

def remap_rhabdo_to_flyvis_receptor_grid(visual_output, model: Model, network,
                                          max_frames: int | None = None,
                                          eye_side: str = 'right') -> np.ndarray:
    """RhabdoForge per-rhabdomere output -> (T, 8, 721, 4)."""
    eye = model.ommatidia_by_side(eye_side)
    az, el = eye.azimuth, eye.elevation
    cart_dirs = spherical_to_cartesian(az, el)

    source_grid = SamplingGrid.from_directions(list(cart_dirs), index=eye.indices)
    target_grid = flyvis_target_grid(network)
    remap = DiscreteResampler(source=source_grid, target=target_grid, k=1, method="topology")
    print(f"[remap] RhabdoForge -> FlyVis coverage: {remap.coverage:.1%}")

    T = visual_output.shape[0]
    if max_frames is not None:
        T = min(T, max_frames)

    receptor_layers = [remap(visual_output.per_rhabdomere(r).colours[:T], sigma=0.1) for r in range(7)]
    receptor_layers.append(remap(visual_output.per_rhabdomere(-1).colours[:T], sigma=0.1))
    receptor_layers = np.stack(receptor_layers, axis=0)             # (T, 721, 8, 4)
    receptor_layers = np.transpose(receptor_layers, (1,0,2, 3))   # (T, 8, 721, 4)

    return receptor_layers


def remap_scalar_to_flyvis_grid(values_TN: np.ndarray, model: Model, network,
                                 eye_side: str = 'right', sigma: float = 0.1,
                                 fill: float = 0.0) -> np.ndarray:
    """Resample a per-ommatidium scalar array (T, N) onto the flyvis 721-hexal
    target grid. Used for both the depth target and each flow component."""
    eye = model.ommatidia_by_side(eye_side)
    az, el = eye.azimuth, eye.elevation
    cart_dirs = spherical_to_cartesian(az, el)

    source_grid = SamplingGrid.from_directions(list(cart_dirs), index=eye.indices)
    target_grid = flyvis_target_grid(network)
    remap = DiscreteResampler(source=source_grid, target=target_grid, k=1, method="topology")

    values_TN = np.asarray(values_TN, dtype=np.float32)
    return remap(values_TN, sigma=sigma, fill=fill)


# ---------------------------------------------------------------------
# Scene (shared between depth and flow tasks)
# ---------------------------------------------------------------------

def checkerboard_texture(width: int, height: int, block_size: int = 1, ratio: float = 0.5) -> np.ndarray:
    """
    Generate a full contrast chequerboard pattern.

    Args:
        - width (int): Texture width (pixels)
        - height (int): Texture height (pixels)
        - block_size (float): Size of each block
        - ratio (float): Ratio of black vs. white squares
    """

    low_res_w = width // block_size
    low_res_h = height // block_size

    random_grid = np.random.random((low_res_w, low_res_h))
    small_pattern = (random_grid < ratio).astype(np.uint8) * 255

    pattern = np.repeat(np.repeat(small_pattern, block_size, axis=0), block_size, axis=1)

    return pattern.astype(np.uint8)



def _add_plane(scene: Scene, name: str, corners, color=None, texture=None):
    v, uv, idx = plane_geom(*corners)

    if texture is not None:
        scene.add_instance(Asset.from_arrays(name=name, vertices=v, faces=idx, uv_coords=uv, texture=texture))
    else:
        scene.add_instance(Asset.from_arrays(name=name, vertices=v, faces=idx, uv_coords=uv, color=color))



def build_training_scene() -> Scene:
    """Lit floor + a handful of textured cubes at different depths/offsets -
    shared geometry for both the depth and optic-flow training tasks."""
    scene = Scene(background_color=(0.15, 0.15, 0.3))
    scene.add_sky('assets/textures/kloppenheim_05_4k.exr')


    ## add walls
    if TASK=="flow" and SIMPLE_SCENE:
        BlOCK_SIZE = 6  # fine chequer size
        ASYM_FACTOR = 4  # larger chequer = block_size * asym_factor
        CHECKER_RATIO = 0.5

        wall_h = 10
        wall_l = DISTANCE - 0.2

        tex_h, tex_w = int(TEXT_RES / wall_h), int(TEXT_RES / wall_l)

        tex_checker = checkerboard_texture(tex_w, tex_h, block_size=BlOCK_SIZE, ratio=CHECKER_RATIO )
        plt.imshow(tex_checker, cmap='gray')

        # _add_plane(scene, 'left_wall',
        #           ([-FLOOR_W/2 -0.5, 0.0, -DISTANCE+0.5], [-FLOOR_W/2 -0.5,  wall_h, -DISTANCE+0.5], [-FLOOR_W/2 -0.5, wall_h, -DISTANCE/2+0.5], [-FLOOR_W/2 -0.5, 0.0, -DISTANCE/2+0.5]),
        #            color=None, texture='assets/textures/rock.jpg')
        #
        # _add_plane(scene, 'right_wall',
        #           ([FLOOR_W/2 +0.5, 0.0, -DISTANCE +0.5], [FLOOR_W/2 +0.5,  wall_h, -DISTANCE+0.5], [FLOOR_W/2 +0.5, wall_h, -DISTANCE/2+0.5], [FLOOR_W/2 +0.5, 0.0, -DISTANCE/2+0.5]),
        #            color=None, texture='assets/textures/rock.jpg')

        _add_plane(scene, 'back_wall',
                   ([-FLOOR_W / 2, -FLOOR_Z, -DISTANCE * 1.5], [FLOOR_W / 2, -FLOOR_Z, -DISTANCE * 1.5],
                    [FLOOR_W / 2, wall_h - FLOOR_Z, -DISTANCE * 1.5],
                    [-FLOOR_W / 2, wall_h - FLOOR_Z, -DISTANCE * 1.5]),
                   color=None, texture='assets/textures/rock.jpg')

        _add_plane(scene, 'background_wall',
                   ([-FLOOR_W *5, -FLOOR_Z, -DISTANCE * 10], [FLOOR_W *5, -FLOOR_Z, -DISTANCE * 1.5],
                    [FLOOR_W *5, wall_h*10 - FLOOR_Z, -DISTANCE * 10],
                    [-FLOOR_W *5, wall_h*10 - FLOOR_Z, -DISTANCE * 10]),
                   color=None, texture=tex_checker)
    else:

        BlOCK_SIZE = 6  # fine chequer size
        ASYM_FACTOR = 4  # larger chequer = block_size * asym_factor
        CHECKER_RATIO = 0.5

        wall_h = 5
        wall_l = DISTANCE - 0.5

        tex_h, tex_w = int(TEXT_RES / wall_h), int(TEXT_RES / wall_l)

        tex_checker = checkerboard_texture(tex_w, tex_h, block_size=BlOCK_SIZE, ratio=CHECKER_RATIO )

        _add_plane(scene, 'back_wall',
                   ([-FLOOR_W / 2, -FLOOR_Z, -DISTANCE*1.5], [FLOOR_W / 2, -FLOOR_Z, -DISTANCE*1.5],
             [FLOOR_W / 2, wall_h-FLOOR_Z, -DISTANCE*1.5], [-FLOOR_W / 2, wall_h-FLOOR_Z, -DISTANCE*1.5]),
                   color=None, texture=tex_checker)


        _add_plane(scene, 'floor',
            ([-FLOOR_W / 2, -FLOOR_Z, -DISTANCE + FLOOR_L], [FLOOR_W / 2, -FLOOR_Z, -DISTANCE + FLOOR_L],
             [FLOOR_W / 2, -FLOOR_Z, -DISTANCE + FLOOR_L / 2], [-FLOOR_W / 2, -FLOOR_Z, -DISTANCE + FLOOR_L / 2]),
                   color=None, texture='assets/textures/grass.jpg')

        _add_plane(scene, 'lower_floor',
            ([-FLOOR_W / 2, -FLOOR_Z * 2, -DISTANCE + FLOOR_L * 1.5], [FLOOR_W / 2, -FLOOR_Z * 2, -DISTANCE + FLOOR_L * 1.5],
             [FLOOR_W / 2, -FLOOR_Z * 2, -DISTANCE + FLOOR_L], [-FLOOR_W / 2, -FLOOR_Z * 2, -DISTANCE + FLOOR_L]),
                   color=None, texture='assets/textures/grass.jpg')

        _add_plane(scene, 'wall',
                   ([-FLOOR_W / 2, -FLOOR_Z * 2, -DISTANCE + FLOOR_L], [FLOOR_W / 2, -FLOOR_Z * 2, -DISTANCE + FLOOR_L],
             [FLOOR_W / 2, -FLOOR_Z, -DISTANCE + FLOOR_L], [-FLOOR_W / 2, -FLOOR_Z, -DISTANCE + FLOOR_L]),
                   color=[0.1, 0.8, 0.15], texture=None)


        ## cubes
        cube_w = CUBE_SIZE / 2
        cube_vertc = CUBE_VERTICES * cube_w
        cube_positions, cube_uvs = np.split(cube_vertc.reshape(-1, 5), [3], axis=1)
        cube_faces = CUBE_INDICES.reshape(-1, 3)

        cube_centers_textures = [
            (np.asarray([0, cube_w - FLOOR_Z, cube_w - DISTANCE]), 'assets/textures/wood.jpg'),
            (np.asarray([cube_w + CUBE_DISPLACEMENT * 1.5, cube_w - FLOOR_Z, cube_w - DISTANCE + DISTANCE * 0.25]), 'assets/textures/rock.jpg'),
            (np.asarray([-cube_w - CUBE_DISPLACEMENT, cube_w - FLOOR_Z, cube_w - DISTANCE + DISTANCE * 0.5]), 'assets/textures/grass.jpg'),
            #(np.asarray([cube_w + CUBE_DISPLACEMENT * 0.75, cube_w - FLOOR_Z, cube_w - DISTANCE + DISTANCE * 0.8]), 'assets/textures/wood.jpg'),
        ]

        for i, (center, texture) in enumerate(cube_centers_textures):
            cube = Asset.from_arrays(name=f'cube_{i}', vertices=cube_positions, faces=cube_faces,
                                      uv_coords=cube_uvs, texture=texture, sRGB=False)
            scene.add_instance(asset=cube, transform=tuple(center))


    return scene


# ---------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------

def make_drift_trajectory(start, end, speed: float, lateral_amplitude: float = LATERAL_AMPLITUDE,
                           n_cycles: float = LATERAL_N_CYCLES, n_points: int = 96,
                           phase: float = 0.0, min_height: float | None = None, mov_axis: list = [0,1,0]) -> Trajectory:
    """Straight-line path from `start` to `end` with a lateral (x-axis)
    sinusoidal drift superimposed, so the agent's motion has a genuine
    rotational/lateral flow component in addition to forward expansion -
    better training signal for 2D optic flow than pure forward flight.
    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    t = np.linspace(0.0, 1.0, n_points)
    points = start[None, :] + t[:, None] * (end - start)[None, :]

    lateral = lateral_amplitude * np.sin(2.0 * np.pi * n_cycles * t + phase)
    ax_lat = np.argwhere(np.asarray(mov_axis)==0).flatten()
    points[:, ax_lat[0]] += lateral  # x axis: lateral drift

    if min_height is not None:
        points[:, 1] = np.clip(points[:, 1], min_height, None)

    return Trajectory(Curve(points), speed=speed, loop=False)


def run_headless_trajectory(context, agent: Agent, renderer: Renderer, trajectory: Trajectory,
                             n_frames: int, yaw_amplitude_deg: float = YAW_AMPLITUDE_DEG,
                             yaw_n_cycles: float = YAW_N_CYCLES) -> dict:
    """Step the renderer for exactly `n_frames` frames while following
    `trajectory`, with a slow sinusoidal yaw oscillation layered on top (so
    the view direction doesn't stay purely forward-facing - genuine
    rotational flow component). Returns positions/yaws/the VisualOutput
    history (same structure for every call, so results can be stacked).
    """
    positions, yaws, times = [], [], []
    context.reset_timers()

    frame_idx = 0
    for _ in context.run_headless(n_frames, reset_timers=True):
        agent.follow(trajectory, dt=context.dt, align=False)

        phase = frame_idx / max(1, n_frames - 1)
        agent.yaw = yaw_amplitude_deg * np.sin(2.0 * np.pi * yaw_n_cycles * phase)

        output = renderer.step()
        if output is not None:
            positions.append(np.asarray(agent.position, dtype=float))
            yaws.append(float(agent.yaw))
            times.append(context.total_time)
        frame_idx += 1
        if trajectory.is_finished:
            break

    return {"output": renderer.history, "pos": np.asarray(positions),
            "yaw": np.asarray(yaws), "t": np.asarray(times)}


def run_inspection_trajectory(context, agent: Agent, renderer: Renderer, trajectory: Trajectory) -> dict:
    """Step the renderer for exactly `n_frames` frames while following
    `trajectory`, with a slow sinusoidal yaw oscillation layered on top (so
    the view direction doesn't stay purely forward-facing - genuine
    rotational flow component). Returns positions/yaws/the VisualOutput
    history (same structure for every call, so results can be stacked).
    """
    traj_start_delay = 2.0
    context.reset_timers()
    agent_pos = []
    agent_rot = []
    times = []

    while context.run_interactive(use_dashboard=False):

        context.input()

        # Make the agent follow the trajectory
        if (not(trajectory.is_finished) and context.total_time> traj_start_delay):
            agent.follow(trajectory, dt=context.dt, align=False)

        output = renderer.step()
        # if output is not None:
        #     agent_pos.append(np.asarray(agent.position, dtype=float))
        #     agent_rot.append(np.asarray([agent.yaw, agent.pitch, agent.roll], dtype=float))
        #     times.append(context.total_time)
        context.display()

    # context.free()

    return {"output": renderer.history} #, "agent_pos":agent_pos, "agent_rot":agent_rot, "times":times}

# ---------------------------------------------------------------------
# Ground truth: depth
# ---------------------------------------------------------------------

def build_geometric_depth_map_both_eyes(renderer, model, agent, trajectory, context,
                                         n_frames: int, max_depth: float = MAX_DEPTH,
                                         min_depth: float = MIN_DEPTH,
                                         yaw_amplitude_deg: float = YAW_AMPLITUDE_DEG,
                                         yaw_n_cycles: float = YAW_N_CYCLES) -> tuple:
    """Per-receptor ground-truth depth via BVH ray casting against the real
    scene geometry (independent of lighting/shading/shadows). Steps the same
    trajectory (+ yaw oscillation) used for the lit render pass, so depth and
    visual_input end up frame-for-frame aligned.

    Returns (depth_left, depth_right) as clipped nearness (1/depth), each
    shape (T, N_side).
    """
    from pytinybvh import Ray

    tlas = renderer._baker.tlas
    if tlas is None:
        raise RuntimeError("Renderer has no baked BVH; step the renderer at least once first.")

    eye_left = model.ommatidia_by_side('left')
    eye_right = model.ommatidia_by_side('right')
    local_dirs_left = np.asarray(eye_left.directions, dtype=np.float64)
    local_dirs_left /= np.linalg.norm(local_dirs_left, axis=1, keepdims=True)
    local_dirs_right = np.asarray(eye_right.directions, dtype=np.float64)
    local_dirs_right /= np.linalg.norm(local_dirs_right, axis=1, keepdims=True)

    def _cast(origin, rot, local_dirs):
        world_dirs = local_dirs @ rot.T
        frame_depth = np.full(local_dirs.shape[0], max_depth, dtype=np.float64)
        for i, d in enumerate(world_dirs):
            ray = Ray(origin=tuple(origin), direction=tuple(d), t=max_depth)
            t = tlas.intersect(ray)
            if ray.prim_id != -1:
                frame_depth[i] = t
        return frame_depth

    depths_left, depths_right = [], []
    context.reset_timers()

    frame_idx = 0
    for _ in context.run_headless(n_frames, reset_timers=True):
        agent.follow(trajectory, dt=context.dt, align=False)
        phase = frame_idx / max(1, n_frames - 1)
        agent.yaw = yaw_amplitude_deg * np.sin(2.0 * np.pi * yaw_n_cycles * phase)

        origin = np.asarray(agent.position, dtype=np.float64)
        rot = np.asarray(glm.mat3_cast(agent.rotation), dtype=np.float64)

        depths_left.append(_cast(origin, rot, local_dirs_left))
        depths_right.append(_cast(origin, rot, local_dirs_right))

        frame_idx += 1
        if trajectory.is_finished:
            break

    target_left = 1.0 / np.clip(np.asarray(depths_left, dtype=np.float32), min_depth, None)
    target_right = 1.0 / np.clip(np.asarray(depths_right, dtype=np.float32), min_depth, None)
    return target_left, target_right


def _cast_depth_both_eyes(renderer, origin: np.ndarray, rot: np.ndarray,
                           local_dirs_left: np.ndarray, local_dirs_right: np.ndarray,
                           max_depth: float):
    """One-frame BVH ray cast for both eyes; shared by the depth and analytic
    flow ground-truth passes."""
    from pytinybvh import Ray

    tlas = renderer._baker.tlas

    def _cast(local_dirs):
        world_dirs = local_dirs @ rot.T
        frame_depth = np.full(local_dirs.shape[0], max_depth, dtype=np.float64)
        for i, d in enumerate(world_dirs):
            ray = Ray(origin=tuple(origin), direction=tuple(d), t=max_depth)
            t = tlas.intersect(ray)
            if ray.prim_id != -1:
                frame_depth[i] = t
        return frame_depth

    return _cast(local_dirs_left), _cast(local_dirs_right)


# ---------------------------------------------------------------------
# Ground truth: optic flow
# ---------------------------------------------------------------------

def run_analytic_flow_trajectory(context, model, agent: Agent, renderer: Renderer, trajectory: Trajectory,
                                  n_frames: int, max_depth: float = MAX_DEPTH, min_depth: float = MIN_DEPTH,
                                  yaw_amplitude_deg: float = YAW_AMPLITUDE_DEG,
                                  yaw_n_cycles: float = YAW_N_CYCLES) -> dict:
    """Exact analytic (egomotion) optic flow, from the classic rigid-body flow
    equation rather than estimated from the rendered image.

    For a rigidly-moving observer with translational velocity V and angular
    velocity Omega (both expressed in the local eye frame), a world point at
    depth Z along viewing direction d produces angular flow in the local
    tangent plane spanned by (right, up):

        flow = -(V_perp) / Z  -  Omega x d,   V_perp = V - (V . d) d

    This is the same equation underlying classical time-to-contact/egomotion
    models (Koenderink & van Doorn, 1987) and is exact given the true V,
    Omega and Z - no gradient estimation involved, so (unlike
    `GradientFlowDetector`/`OpticFlow2D`) it is independent of scene
    texture/contrast and not limited by the aperture problem.

    V and Omega are obtained by finite-differencing the agent's true
    position/orientation frame-to-frame (both known exactly from the
    trajectory/yaw schedule, not estimated from the image).

    Returns the same dict shape as `run_flow_trajectory` (with "flow_left"/
    "flow_right" of shape (T, N_side, 2), in each eye's local (right, up) basis).
    """
    eye_left = model.ommatidia_by_side('left')
    eye_right = model.ommatidia_by_side('right')

    local_dirs_left = np.asarray(eye_left.directions, dtype=np.float64)
    local_dirs_left /= np.linalg.norm(local_dirs_left, axis=1, keepdims=True)
    local_right_left = np.asarray(eye_left.right, dtype=np.float64)
    local_up_left = np.asarray(eye_left.up, dtype=np.float64)

    local_dirs_right = np.asarray(eye_right.directions, dtype=np.float64)
    local_dirs_right /= np.linalg.norm(local_dirs_right, axis=1, keepdims=True)
    local_right_right = np.asarray(eye_right.right, dtype=np.float64)
    local_up_right = np.asarray(eye_right.up, dtype=np.float64)

    positions, yaws, times = [], [], []
    flow_left, flow_right = [], []

    context.reset_timers()
    renderer.clear_history()
    renderer.step()  # bake the BVH against the current scene if not already baked

    prev_origin, prev_rot = None, None
    frame_idx = 0

    for _ in context.run_headless(n_frames, reset_timers=True):
        agent.follow(trajectory, dt=context.dt, align=False)
        phase = frame_idx / max(1, n_frames - 1)
        agent.yaw = agent.yaw + yaw_amplitude_deg * np.sin(2.0 * np.pi * yaw_n_cycles * phase)
        ## fixed for general agent orientations?

        origin = np.asarray(agent.position, dtype=np.float64)
        rot = np.asarray(glm.mat3_cast(agent.rotation), dtype=np.float64)  # local -> world

        if prev_origin is None:
            prev_origin, prev_rot = origin, rot
            frame_idx += 1
            if trajectory.is_finished:
                break
            flow_left.append(np.zeros((local_up_right.shape[0],2) ) )
            flow_right.append(np.zeros((local_up_right.shape[0],2) ) )
            positions.append(origin)
            yaws.append(float(agent.yaw))
            times.append(context.total_time)
            continue

        dt = context.dt

        # True linear velocity, world space -> current local frame (rot is
        # orthonormal, so rot.T == rot^-1).
        V_world = (origin - prev_origin) / dt
        V_local = rot.T @ V_world

        # True angular velocity in the local (body) frame: for R(t) the
        # local->world rotation, R_dot = R @ [Omega]_x (body-frame angular
        # velocity convention), so R(t)^-1 @ R(t+dt) ~= I + dt * [Omega]_x
        # for small dt, giving Omega = vee(delta_R - delta_R.T) / (2 dt).
        delta_R = prev_rot.T @ rot
        omega_local = np.array([
            delta_R[2, 1] - delta_R[1, 2],
            delta_R[0, 2] - delta_R[2, 0],
            delta_R[1, 0] - delta_R[0, 1],
        ]) / (2.0 * dt)

        depth_left, depth_right = _cast_depth_both_eyes(
            renderer, origin, rot, local_dirs_left, local_dirs_right, max_depth)
        depth_left = np.clip(depth_left, min_depth, max_depth)
        depth_right = np.clip(depth_right, min_depth, max_depth)

        def _analytic_flow(local_dirs, local_right, local_up, depth):
            V_dot_d = np.sum(V_local[None, :] * local_dirs, axis=1, keepdims=True)
            V_perp = V_local[None, :] - V_dot_d * local_dirs                     # (N, 3)
            translational = -V_perp / depth[:, None]                            # (N, 3)
            rotational = -np.cross(np.broadcast_to(omega_local, local_dirs.shape), local_dirs)  # (N, 3)
            flow_3d = translational + rotational
            flow_right_comp = np.sum(flow_3d * local_right, axis=1)
            flow_up_comp = np.sum(flow_3d * local_up, axis=1)
            return np.stack([flow_right_comp, flow_up_comp], axis=-1).astype(np.float32)

        output = renderer.step()
        if output is not None:
            flow_left.append(_analytic_flow(local_dirs_left, local_right_left, local_up_left, depth_left))
            flow_right.append(_analytic_flow(local_dirs_right, local_right_right, local_up_right, depth_right))
            positions.append(origin)
            yaws.append(float(agent.yaw))
            times.append(context.total_time)

        prev_origin, prev_rot = origin, rot
        frame_idx += 1
        if trajectory.is_finished:
            break

    return {"output": renderer.history, "pos": np.asarray(positions),
            "yaw": np.asarray(yaws), "t": np.asarray(times),
            "flow_left": np.asarray(flow_left), "flow_right": np.asarray(flow_right)}


def run_flow_trajectory(context, model, agent: Agent, renderer: Renderer, trajectory: Trajectory,
                         n_frames: int, yaw_amplitude_deg: float = YAW_AMPLITUDE_DEG,
                         yaw_n_cycles: float = YAW_N_CYCLES) -> dict:
    """Step the renderer while following `trajectory` (+ yaw oscillation),
    simultaneously computing per-ommatidium 2D flow (via `OpticFlow2D`, built
    on world right/up probe directions) for both eyes. Returns the VisualOutput
    history plus (T, N_side, 2) flow arrays for left/right eyes.
    """
    left_eye = model.ommatidia_by_side('left')
    right_eye = model.ommatidia_by_side('right')

    left_flow_detector = OpticFlow2D(eye=left_eye, direction_a=WORLD_RIGHT, direction_b=WORLD_UP)
    right_flow_detector = OpticFlow2D(eye=right_eye, direction_a=WORLD_RIGHT, direction_b=WORLD_UP)

    positions, yaws, times = [], [], []
    flow_left, flow_right = [], []
    context.reset_timers()
    renderer.clear_history()

    frame_idx = 0
    for _ in context.run_headless(n_frames, reset_timers=True):
        agent.follow(trajectory, dt=context.dt, align=False)
        phase = frame_idx / max(1, n_frames - 1)
        agent.yaw = yaw_amplitude_deg * np.sin(2.0 * np.pi * yaw_n_cycles * phase)

        output = renderer.step()
        if output is not None:
            left_flow = left_flow_detector.process(output, context.dt)
            right_flow = right_flow_detector.process(output, context.dt)

            positions.append(np.asarray(agent.position, dtype=float))
            yaws.append(float(agent.yaw))
            times.append(context.total_time)
            flow_left.append(left_flow)
            flow_right.append(right_flow)

        frame_idx += 1
        if trajectory.is_finished:
            break

    return {"output": renderer.history, "pos": np.asarray(positions),
            "yaw": np.asarray(yaws), "t": np.asarray(times),
            "flow_left": np.asarray(flow_left), "flow_right": np.asarray(flow_right)}


# ---------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------

def generate_dataset(context, model: Model, network, task: str) -> dict:
    """Runs a handful of (speed x start_y) trajectories through the shared
    training scene and collects (visual_input, target) pairs, where target is
    either geometric depth or 2D optic flow, remapped onto the flyvis
    721-hexal grid and matching the (T, 2, 721) layout expected by
    DecoderGAVP(shape=[8,2]).
    """
    assert task in ("depth", "flow")


    scene = build_training_scene()
    agent = Agent(position=(0.0, 0.0, 0.0))
    agent.lookat((0.0, 0.0, -DISTANCE))

    renderer = make_renderer(scene, model, agent, enable_dynamics=True, enable_shadows=True)

    if VISUAL_SCENE_INSPECT:

        for y_disp in [2,4]:
            start_pos = (START_Y[y_disp], START_Z[y_disp], -START_Dist[0])
            end_pos = start_pos + DISTANCE* AGENT_MOV_AXIS[y_disp]

            rng = np.random.default_rng()
            test_trajectory = make_drift_trajectory(
                start_pos, end_pos,
                speed=0.25, phase=rng.uniform(0, 2 * np.pi), n_points=96,
                min_height=AGENT_MIN_HEIGHT,
                mov_axis = list(AGENT_MOV_AXIS[y_disp]),
            )
            agent.position = start_pos
            agent.yaw = 0.0
            agent.lookat(start_pos - np.asarray([0,0,DISTANCE]))

            res = run_inspection_trajectory(context, agent, renderer, test_trajectory)

        # result = run_headless_trajectory(context, agent, test_renderer, test_trajectory, n_frames=N_FRAMES)



    # Flat lists: one entry per trajectory (left/right eye each contribute one entry).
    # Trajectories are NOT stacked into a single ndarray since their T (frame count)
    # genuinely differs across speeds/start configs (faster trajectories legitimately
    # finish in fewer frames) - padding/truncating to a common T would either waste
    # recorded frames or fabricate synthetic "nothing happening" labels. sample_batch
    # draws per-trajectory start offsets to handle the resulting variable lengths.
    visual_input, target, traj_speed = [], [], []
    renderer = make_renderer(scene, model, agent, enable_dynamics=True, enable_shadows=True)
    ct = 0
    for speed in APPROACH_SPEEDS:
        for y_disp in range(len(START_Y)):

            start_pos = (START_Y[y_disp], START_Z[y_disp], 0.0-START_Dist[0])
            end_pos = start_pos + DISTANCE* AGENT_MOV_AXIS[y_disp]
            print(f'simNr: {ct}, start: {start_pos}, end: {end_pos}')


            rng = np.random.default_rng()
            trajectory = make_drift_trajectory(
                start_pos, end_pos,
                speed=speed, phase=rng.uniform(0, 2 * np.pi), n_points=96,
                min_height=AGENT_MIN_HEIGHT,
                mov_axis=list(AGENT_MOV_AXIS[y_disp]),
            )

            agent.position = start_pos
            agent.yaw = 0.0
            agent.lookat(start_pos - np.asarray([0,0,DISTANCE]))

            # curve = Curve(traj[y_disp])
            # trajectory = Trajectory(trajectory.curve, speed=trajectory.speed, loop=trajectory.loop)

            if task == "depth":
                # Bake the BVH once (geometry doesn't change frame-to-frame here).
                renderer.step()
                depth_left_TN, depth_right_TN = build_geometric_depth_map_both_eyes(
                    renderer, model, agent, trajectory, context, n_frames=N_FRAMES)

                depth_map_left = remap_scalar_to_flyvis_grid(depth_left_TN, model, network,
                                                               eye_side='left', fill=1.0 / MAX_DEPTH)
                depth_map_right = remap_scalar_to_flyvis_grid(depth_right_TN, model, network,
                                                                eye_side='right', fill=1.0 / MAX_DEPTH)

                # Re-run the (stateful, now-exhausted) trajectory's curve for the lit pass.
                rgb_trajectory = Trajectory(trajectory.curve, speed=trajectory.speed, loop=trajectory.loop)
                agent.position = start_pos
                agent.yaw = 0.0
                agent.lookat(start_pos - np.asarray([0,0,DISTANCE]))
                result = run_headless_trajectory(context, agent, renderer, rgb_trajectory, n_frames=N_FRAMES)

                T = min(result["output"].shape[0], depth_map_left.shape[0], depth_map_right.shape[0])
                remapped_left = remap_rhabdo_to_flyvis_receptor_grid(result["output"], model, network, max_frames=T, eye_side='left')
                remapped_right = remap_rhabdo_to_flyvis_receptor_grid(result["output"], model, network, max_frames=T, eye_side='right')

                lum_left = calibrate_to_flyvis(remapped_left[..., :3].mean(axis=-1))
                lum_right = calibrate_to_flyvis(remapped_right[..., :3].mean(axis=-1))

                # target duplicated across the 2 decoder output channels (scalar depth task)
                target_left = np.repeat(depth_map_left[:T, None, :], 2, axis=1)   # (T, 2, 721)
                target_right = np.repeat(depth_map_right[:T, None, :], 2, axis=1)

            else:  # task == "flow"
                if FLOW_METHOD == "analytic":
                    result = run_analytic_flow_trajectory(context, model, agent, renderer, trajectory, n_frames=N_FRAMES)
                else:
                    result = run_flow_trajectory(context, model, agent, renderer, trajectory, n_frames=N_FRAMES)

                T = result["output"].shape[0]
                remapped_left = remap_rhabdo_to_flyvis_receptor_grid(result["output"], model, network, max_frames=T, eye_side='left')
                remapped_right = remap_rhabdo_to_flyvis_receptor_grid(result["output"], model, network, max_frames=T, eye_side='right')

                lum_left = normalise_movie01(remapped_left.mean(axis=-1))
                lum_right = normalise_movie01(remapped_right.mean(axis=-1))

                ## this is nonsense, flyvis wants values between 0 and 1
                # lum_left = calibrate_to_flyvis(remapped_left.mean(axis=-1))
                # lum_right = calibrate_to_flyvis(remapped_right.mean(axis=-1))

                flow_left_TN2 = result["flow_left"][:T]    # (T, N, 2)
                flow_right_TN2 = result["flow_right"][:T]

                flow_left_c0 = remap_scalar_to_flyvis_grid(flow_left_TN2[..., 0], model, network, eye_side='left')
                flow_left_c1 = remap_scalar_to_flyvis_grid(flow_left_TN2[..., 1], model, network, eye_side='left')
                flow_right_c0 = remap_scalar_to_flyvis_grid(flow_right_TN2[..., 0], model, network, eye_side='right')
                flow_right_c1 = remap_scalar_to_flyvis_grid(flow_right_TN2[..., 1], model, network, eye_side='right')

                target_left = np.stack([flow_left_c0, flow_left_c1], axis=1)      # (T, 2, 721)
                target_right = np.stack([flow_right_c0, flow_right_c1], axis=1)


            visual_input.append(lum_left)
            visual_input.append(lum_right)
            target.append(target_left)
            target.append(target_right)
            traj_speed.append(speed)
            traj_speed.append(speed)
            ct = ct+1


    # visual_input/target stay as flat Python lists of (T_i, 8 or 2, 721) arrays -
    # T_i genuinely varies per trajectory (see note above), so they are NOT stacked
    # into a single ndarray here. sample_batch() draws per-trajectory start offsets.
    return {"visual_input": visual_input, "target": target, "speed": np.asarray(traj_speed)}


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def epe_safe(y_est, y_gt, eps: float = 1e-8):
    """Endpoint error with an epsilon inside the sqrt, to avoid the
    non-differentiable/exploding-gradient singularity at y_est == y_gt
    (d/dx sqrt(x) -> inf as x -> 0 with the unprotected flyvis `epe`, which is
    almost certainly why training stalled/blew up previously)."""
    import torch
    return torch.sqrt(((y_est - y_gt) ** 2).sum(dim=2) + eps).mean()


def sample_batch(lum: list, target: list, batch_size: int, chunk: int, rng: np.random.Generator):
    """Draw `batch_size` (sequence, start) pairs from a *flat list* of
    variable-length trajectories (lum[i]/target[i] have shape (T_i, ...), with
    T_i differing per trajectory - see generate_dataset). The valid start range
    is computed per-drawn-sequence from that sequence's own T_i, not from a
    single shared T, so this works regardless of how much trajectory lengths
    vary (e.g. across speeds).

    Trajectories shorter than `chunk` are rejected and redrawn (rather than
    clipped), so every batch keeps a fixed `chunk` length - clipping would
    silently shrink the *entire* batch's chunk length whenever a short
    trajectory happens to get drawn, which both wastes the rest of the batch's
    potential chunk length and makes `CHUNK_SIZE` not actually constant across
    training steps. Requires at least one trajectory in `lum` with T_i >= chunk.
    """
    import torch
    n_seq = len(lum)
    lengths = np.asarray([x.shape[0] for x in lum])
    eligible = np.flatnonzero(lengths >= chunk)
    if eligible.size == 0:
        raise ValueError(
            f"No trajectory has >= chunk={chunk} frames (max available: {lengths.max()}); "
            "reduce CHUNK_SIZE or increase N_FRAMES/trajectory lengths."
        )
    seq = rng.choice(eligible, batch_size)

    x_chunks, t_chunks = [], []
    for q in seq:
        T_q = lum[q].shape[0]
        start = int(rng.integers(0, T_q - chunk + 1))
        sl = slice(start, start + chunk)
        x_chunks.append(torch.as_tensor(lum[q][sl]).float())
        t_chunks.append(torch.as_tensor(target[q][sl]).float())

    x_in = torch.stack(x_chunks)
    t_out = torch.stack(t_chunks)
    return x_in, t_out


def train(network, dataset: dict, task: str):
    import torch
    from torch.optim import Adam
    from flyvis.task.decoder import DecoderGAVP

    decoder = DecoderGAVP(network.connectome, shape=[8, 2], kernel_size=5)
    optimizer = Adam((*network.parameters(), *decoder.parameters()), lr=LEARNING_RATE)

    lum = dataset["visual_input"]      # list of n_seq arrays, each (T_i, 8, 721)
    target = dataset["target"]         # list of n_seq arrays, each (T_i, 2, 721)

    plot_opticflow(target[0], 100, ax=None) #left eye


    rng = np.random.default_rng()
    errors = []
    initial_state = network.steady_state(T_PRE, DT, BATCH_SIZE)

    for e in range(EPOCHS):
        x_in, t_out = sample_batch(lum, target, BATCH_SIZE, CHUNK_SIZE, rng)

        optimizer.zero_grad()

        network.stimulus.zero(x_in.shape[0], x_in.shape[1])
        network.stimulus.add_input(x_in)


        activity = network(network.stimulus(), dt=DT, state=initial_state)
        y_pred = decoder(activity)

        batch_error = epe_safe(y_pred[:, WARMUP:], t_out[:, WARMUP:])
        errors.append(batch_error.item())
        batch_error.backward()
        optimizer.step()

        if e % 10 == 0:
            print(f"[{task}] epoch {e}: loss={batch_error.item():.6f}")

    return decoder, errors


def plot_results(network, decoder, dataset: dict, errors: list, task: str):
    fig, ax = plt.subplots()
    ax.plot(errors)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('EPE loss (epsilon-stabilised)')
    ax.set_title(f'Training loss ({task})')

    import torch
    lum = dataset["visual_input"]      # list of n_seq arrays, each (T_i, 8, 721)
    target = dataset["target"]         # list of n_seq arrays, each (T_i, 2, 721)

    # left eye
    x_in = torch.as_tensor(lum[0][None]).float()   # (1, T_0, 8, 721)
    t_out = target[0]                              # (T_0, 2, 721)

    with torch.no_grad():
        initial_state = network.steady_state(T_PRE, DT, 1)
        network.stimulus.zero(1, x_in.shape[1])
        network.stimulus.add_input(x_in)
        activity = network(network.stimulus(), dt=DT, state=initial_state)
        y_pred = decoder(activity).cpu().numpy()[0]   # (T, 2, 721)

    frame = min(60, y_pred.shape[0] - 1)
    frames = np.arange(0, y_pred.shape[0], 100)

    if task == "depth":
        fig2, axes = plt.subplots(nrows=len(frames), ncols=2)
        plot_flyvis_frame(t_out[frames, 0, :], extent=15, ax=axes[0], cmap='plasma')
        plot_flyvis_frame(y_pred[frames, 0, :], extent=15, ax=axes[1], cmap='plasma')
        axes[0].set_title('Target depth')
        axes[1].set_title('Predicted depth')
    else:
        fig2, axes = plt.subplots(nrows=len(frames), ncols=3)
        for i in range(len(frames)):
            plot_flyvis_frame(lum[0][frames[i]+1, -1, :], extent=15, ax=axes[i,0])
            plot_opticflow(t_out, frames[i]+1, axes[i,1])
            plot_opticflow(y_pred, frames[i]+1, axes[i,2])
        axes[0,0].set_title('Target flow magnitude')
        axes[0,1].set_title('Predicted flow magnitude')

        frames = np.arange(0, lum[-4].shape[0], 50)
        fig, ax = plt.subplots(nrows=len(frames), ncols=4)
        for i in range(len(frames)):
            plot_flyvis_frame(lum[-4][frames[i]+1, -1, :], extent=15, ax=ax[i, 0])
            plot_flyvis_frame(lum[-3][frames[i]+1, -1, :], extent=15, ax=ax[i, 2])

            plot_opticflow(target[-4], frames[i]+1, ax[i, 1])
            plot_opticflow(target[-3], frames[i]+1, ax[i, 3])

        ax[0,0].set_title("Left eye")
        ax[0,1].set_title("Right eye")
        ax[1,0].set_ylabel("Optic flow")
        ax[0,0].set_ylabel("Luminance")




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

# def plot_whole_network():
#     frame = -1
#     wnf = WholeNetworkFigure(ctome)
#     wnf.init_figure(
#         figsize=(5.250, 1.3125),
#         decoder_box=False,
#         cell_type_labels=False,
#         fontsize=5,
#         add_graph_kwargs={
#             "constant_edge_width": 0.2,
#             "edge_width": 0.15,  # this scales edges relative to each other
#             "constant_edge_color": "k",
#             "edge_alpha": 0.1,
#             "nx_kwargs": {
#                 "min_source_margin": 0,
#                 "min_target_margin": 5,
#                 "selfloop_x0": 0,
#                 "selfloop_y0": 0,
#                 "selfloop_h_shift": 0.025,
#                 "selfloop_v_shift": 0.1275,
#             },
#         },
#         network_layout_axes_kwargs={
#             "types_per_column": 4,
#             "region_spacing": 1.25,
#             "wspace": 0.0,
#         },
#     )
#
#     for i, cell_type in enumerate(wnf.layout.keys()):
#         ax = wnf.axes[i]
#         u = nodes[nodes.type == cell_type].u.values
#         v = nodes[nodes.type == cell_type].v.values
#         hex_scatter(
#             u,
#             v,
#             responses[cell_type][0, frame],
#             fig=wnf.fig,
#             ax=ax,
#             label=f"{cell_type}",
#             label_color=cell_type_colors[cell_type],
#             cmap=plt.cm.binary_r,
#             cbar=False,
#             fontsize=5,
#             fill=True,
#             labelxy="auto",
#         )
#         (xmin, ymin, xmax, ymax) = ax.dataLim.extents
#         ax.set_xlim(plt_utils.get_lims((xmin, xmax), 0.01))
#         ax.set_ylim(plt_utils.get_lims((ymin, ymax), 0.02))

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

if __name__ == "__main__":
    context = get_context()
    context.time_step = DT
    import torch

    # d = torch.load("/home/cora/ResearchProject_depthPercept/data/rhabdoFlyvis/sintel_lum_flow.pt", map_location=torch.device('cpu'))
    # target_left = d['flow']
    # lum = d['lum']


    model = make_drosophila_model()
    network = make_flyvis_network()

    '''test flyvis: '''
    if TEST_ORIGINAL_FLYVIS:
        from tqdm.notebook import tqdm
        from torch.optim import Adam
        from torch.utils.data import DataLoader

        from flyvis.network import Network
        from flyvis.task.decoder import DecoderGAVP

        from flyvis.datasets.sintel import MultiTaskSintel
        from flyvis.task.objectives import l2norm, epe

        network = Network()
        decoder = DecoderGAVP(network.connectome, shape=[8, 2], kernel_size=5)

        dataset = MultiTaskSintel(
            tasks=["flow"],
            boxfilter=dict(extent=15, kernel_size=13),
            vertical_splits=1,
            n_frames=19,
            dt=1 / 100,
            augment=False,
            resampling=True,
            interpolate=True,
        )

        ## training comparison:
        training = False
        if training:
            t_pre = 0.5
            dt = 1 / 50
            batch_size = 4
            train_loader = DataLoader(dataset, batch_size=batch_size)

            optimizer = Adam((*network.parameters(), *decoder.parameters()), lr=1e-5)

            batch = next(iter(train_loader))

            loss_fn = epe

            epochs = 1000

            errors = []

            initial_state = network.steady_state(t_pre, dt, batch_size)

            for e in range(epochs):
                lum = batch["lum"]
                flow = batch["flow"]

                optimizer.zero_grad()
                network.stimulus.zero()
                network.stimulus.add_input(lum)

                activity = network(network.stimulus(), dt=1 / 50, state=initial_state)
                y_pred = decoder(activity)

                batch_error = loss_fn(y_pred, flow)
                errors.append(batch_error.cpu().item())
                batch_error.backward()
                optimizer.step()

                if e % 10 == 0:
                    print(f"Epoch {e}: {batch_error.item()}")

            fig, ax = plt.subplots()
            ax.plot(errors)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('EPE loss')
            ax.set_title(f'Training loss ({TASK})')

            ## test on overfitted (same data as training data)
            data = dataset[0]

            lum = data["lum"]
            flow = data["flow"]

            stationary_state = network.fade_in_state(1.0, dataset.dt, lum[[0]])
            responses = network.simulate(lum[None], dataset.dt, initial_state=stationary_state)

            y_pred = decoder(responses)

            frames = [np.ceil(lum.shape[0]/2)-5, np.ceil(lum.shape[0]/2), np.ceil(lum.shape[0]/2)+5]
            fig2, axes = plt.subplots(nrows=len(frames), ncols=3)
            for i in range(len(frames)):
                plot_flyvis_frame(lum[int(frames[i]), 0, :], extent=15, ax=axes[i, 0])
                plot_opticflow(flow, int(frames[i]), axes[i, 1])
                plot_opticflow(y_pred[0,:].detach().numpy(), int(frames[i]), axes[i, 2])
            axes[0, 1].set_title('Luminance')
            axes[0, 1].set_title('Target flow magnitude')
            axes[0, 2].set_title('Predicted flow magnitude')
            task_error = ((y_pred - flow) ** 2).sqrt().mean()
        else:
            data = dataset[0]
            lum = data["lum"]
            flow = data["flow"]

        ## load best model
        from flyvis import results_dir
        from flyvis.network import NetworkView

        network_view = NetworkView(results_dir / "flow/0000/000")

        network_best = network_view.init_network()

        network_view.dir.config.task.decoder

        decoder_best = network_view.init_decoder()["flow"]

        stationary_state = network_best.fade_in_state(1.0, dataset.dt, lum[[0]])
        responses = network_best.simulate(lum[None], dataset.dt, initial_state=stationary_state)

        y_pred = decoder_best(responses)

        frames = [np.ceil(lum.shape[0]/2)-5, np.ceil(lum.shape[0]/2), np.ceil(lum.shape[0]/2)+5]
        fig2, axes = plt.subplots(nrows=len(frames), ncols=3)
        for i in range(len(frames)):
            plot_flyvis_frame(lum[int(frames[i]), 0, :], extent=15, ax=axes[i, 0])
            plot_opticflow(flow, int(frames[i]), axes[i, 1])
            plot_opticflow(y_pred[0,:].detach().numpy(), int(frames[i]), axes[i, 2])
        axes[0, 1].set_title('Luminance')
        axes[0, 1].set_title('Target flow magnitude')
        axes[0, 2].set_title('Predicted flow magnitude')
        task_error_best = ((y_pred - flow) ** 2).sqrt().mean()

        if training:
            (f'task error (trained): {task_error}, task error (best): {task_error_best}')
        ## test on moving edge
        from flyvis.datasets.moving_bar import MovingEdge

        dataset = MovingEdge(
            offsets=[-10, 11],  # offset of bar from center in 1 * radians(2.25) led size
            intensities=[0],  # intensity of bar [0,1]
            speeds=[19],  # speed of bar in 1 * radians(5.8) / s
            height=80,  # height of moving bar in 1 * radians(2.25) led size
            post_pad_mode="continue",  # for post-stimulus period, continue with the last frame of the stimulus
            t_pre=1.0,  # duration of pre-stimulus period
            t_post=1.0,  # duration of post-stimulus period
            dt=1 / 100,  # temporal resolution of rendered video
            angles=list(np.arange(0, 360, 30)),  # motion direction (orthogonal to edge)
        )

        fig2, axes = plt.subplots(nrows=2, ncols=len(dataset))
        fig_best, axes_best = plt.subplots(nrows=2, ncols=len(dataset))
        task_errors = []
        for orient in range(len(dataset)):
            lum = dataset[orient]
            if training:
                stationary_state = network.fade_in_state(1.0, dataset.dt, lum[[0]])
                responses = network.simulate(lum[None, :,None,:], dataset.dt, initial_state=stationary_state)

                y_pred = decoder(responses)

                mid_frame = int(np.ceil(lum.shape[0] / 2))
                plot_flyvis_frame(lum[mid_frame, :], extent=15, ax=axes[0, orient])
                plot_opticflow(y_pred[0, :].detach().numpy(), mid_frame, axes[1, orient])


            stationary_state = network_best.fade_in_state(1.0, dataset.dt, lum[[0]])
            responses = network_best.simulate(lum[None, :, None, :], dataset.dt, initial_state=stationary_state)

            y_pred = decoder_best(responses)
            # task_errors.append( ((y_pred - flow) ** 2).sqrt().mean() )

            mid_frame = int(np.ceil(lum.shape[0] / 2))

            plot_flyvis_frame(lum[mid_frame, :], extent=15, ax=axes_best[0, orient])
            plot_opticflow(y_pred[0, :].detach().numpy(), mid_frame, axes_best[1, orient])


            ### input stimulus instead of luminance. This doesn't work, network simulate does something different (box eye rendering?):
            x = torch.as_tensor(lum[None, :, None, :]).float()
            network_best.stimulus.zero(x.shape[0], x.shape[1])

            # initial_state = network.steady_state(1.0, dt, batch_size=x.shape[0])
            stationary_state = network_best.fade_in_state(1.0, DT, lum[[0]]) # = x[0,0,:,:]
            network_best.stimulus.add_input(x)
            response = network(network_best.stimulus(), DT, state=stationary_state).cpu()
            y_pred = decoder_best(response)

            plot_flyvis_frame(lum[mid_frame, :], extent=15, ax=axes[0, orient])
            plot_opticflow(y_pred[0, :].detach().numpy(), mid_frame, axes[1, orient])

        if training:
            axes[0, 0].set_title('Luminance')
            axes[1, 0].set_title('Predicted flow magnitude')

        axes_best[0, 0].set_title('Luminance')
        axes_best[1, 0].set_title('Predicted flow magnitude (best model)')




    dataset = generate_dataset(context, model, network, task=TASK)
    context.free()


    ## test on best Flyvis model:
    ## load best model
    from flyvis import results_dir
    from flyvis.network import NetworkView

    network_view = NetworkView(results_dir / "flow/0000/000")

    network_best = network_view.init_network()

    network_view.dir.config.task.decoder

    decoder_best = network_view.init_decoder()["flow"]

    lum = dataset["visual_input"]      # list of n_seq arrays, each (T_i, 8, 721)
    target = dataset["target"]         # list of n_seq arrays, each (T_i, 2, 721)

    # left eye, mov 1
    fig2, axes = plt.subplots(nrows=3, ncols=4)
    for m in [0,2,4,6]:
        lum_mov1 = torch.as_tensor(lum[m][None]).float()
        t_out_mov1 = target[m]
        stationary_state = network_best.fade_in_state(1.0, DT, lum_mov1[0,0,:1,:])
        responses = network_best.simulate(lum_mov1, DT, initial_state=stationary_state) degrees=True)

        y_pred_mov1 = decoder_best(responses)

        mid_frame = int(np.ceil(lum_mov1.shape[1] / 2))

        m_pl = int(np.floor(m/2))

        plot_flyvis_frame(lum_mov1[0,mid_frame,-1, :].detach().numpy(), extent=15, ax=axes[0,m_pl])
        plot_opticflow(t_out_mov1, mid_frame, axes[1,m_pl])
        plot_opticflow(y_pred_mov1[0, :].detach().numpy(), mid_frame, axes[2,m_pl])


    frames = [np.ceil(lum_mov1.shape[0] / 2) - 5, np.ceil(lum_mov1.shape[0] / 2), np.ceil(lum_mov1.shape[0] / 2) + 5]
    fig2, axes = plt.subplots(nrows=len(frames), ncols=3)
    for i in range(len(frames)):
        plot_flyvis_frame(x_in_mov1[int(frames[i]), 0,:], extent=15, ax=axes[i, 0])
        plot_opticflow(t_out_mov1, int(frames[i]), axes[i, 1])
        plot_opticflow(y_pred_mov1[0, :].detach().numpy(), int(frames[i]), axes[i, 2])
    axes[0, 1].set_title('Luminance')
    axes[0, 1].set_title('Target flow magnitude')
    axes[0, 2].set_title('Predicted flow magnitude')

    x = torch.as_tensor(lum[0][None,:,:,:]).float()
    network.stimulus.zero(x.shape[0], x.shape[1])
    network.stimulus.add_input(x)
    # initial_state = network.steady_state(1.0, dt, batch_size=x.shape[0])
    stationary_state = network.fade_in_state(0.0, DT, x[[0]])
    response = network(network.stimulus(), DT, state=stationary_state).cpu()

    y_pred = decoder_best(response)

    frames = [np.ceil(x.shape[1] / 2) - 5, np.ceil(x.shape[1] / 2), np.ceil(x.shape[1] / 2) + 5]
    fig2, axes = plt.subplots(nrows=len(frames), ncols=3)
    for i in range(len(frames)):
        plot_flyvis_frame(x[0,int(frames[i]), 0, :], extent=15, ax=axes[i, 0])
        plot_opticflow(t_out, int(frames[i]), axes[i, 1])
        plot_opticflow(y_pred[0, :].detach().numpy(), int(frames[i]), axes[i, 2])
    axes[0, 1].set_title('Luminance')
    axes[0, 1].set_title('Target flow magnitude')
    axes[0, 2].set_title('Predicted flow magnitude')

    ## train data
    decoder, errors = train(network, dataset, task=TASK)

    plot_results(network, decoder, dataset, errors, task=TASK)

    plt.show()


