"""
Drop-in replacements for visual_simulations.py (paste over the functions of the same name).

What changes:
  * background is flyvis grey (0.5) and there is ONE edge whose luminance is the flyvis intensity (0 or 1)
  * the edge is built around the right eye's mean optical axis, not straight ahead of the agent
  * the agent starts at the sweep start position (it used to sit at the origin during t_pre)
  * rhabdoforge radiance is mapped with fixed anchors (grey -> 0.5, edge -> intensity)
    instead of per-movie min-max, which destroys the grey baseline
  * flyvis simulation starts from fade_in_state(0.0, ...) and runs under no_grad

Everything else (make_textured_plane, make_renderer, remap_rhabdo_to_flyvis_receptor_grid,
plotting helpers, ...) stays as it is.
"""

import numpy as np
import torch

GREY = 0.5                                   # flyvis background level
WORLD_UP = np.array([0.0, 1.0, 0.0])         # RhabdoForge is Y-up (your flight curves are built as [x, z, y])
EDGE_SPAN_DEG = 175.0                        # plane size: just has to exceed the eye's FOV
FLIP_WINDING = False                         # set True if the scene still renders as uniform grey/black


# ---------------------------------------------------------------------
# Geometry: everything is built relative to the right eye's optical axis
# ---------------------------------------------------------------------

def right_eye_axis(model) -> np.ndarray:
    """Mean optical axis of the right eye (unit vector), in the model/agent frame.

    Assumes the agent is at its default orientation, so model frame == world frame.
    """
    dirs = np.asarray(model.right_ommatidia.directions, dtype=float)
    axis = dirs.mean(axis=0)
    return axis / np.linalg.norm(axis)


def edge_frame(view_axis: np.ndarray, orientation_deg: float):
    """Orthonormal frame (d, motion, long) with motion x long == d.

    d       : viewing axis (agent -> plane)
    motion  : direction the edge moves across the retina; orientation_deg rotates it
              within the plane perpendicular to d (0 = horizontal)
    long    : the edge's long axis
    """
    d = view_axis / np.linalg.norm(view_axis)
    ref = WORLD_UP if abs(d @ WORLD_UP) < 0.95 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, d)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)                      # e1 x e2 == d

    th = np.radians(orientation_deg)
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


# ---------------------------------------------------------------------
# Calibration and sanity checks
# ---------------------------------------------------------------------

def calibrate_to_flyvis(remapped: np.ndarray, intensity: float) -> np.ndarray:
    """Affine-map rhabdoforge radiance so background -> 0.5 and the edge surface -> intensity.

    remapped: (1, T, 8, 721). Reference levels come from the movie itself: frame 0 is mostly
    background (the edge is still at the periphery), the last frame is mostly edge surface.
    Assumes rendered radiance is roughly linear in the texture value.
    """
    x = np.asarray(remapped, dtype=np.float32)
    r_grey = float(np.median(x[0, 0]))
    r_edge = float(np.median(x[0, -1]))

    if abs(r_edge - r_grey) < 1e-3 * max(abs(r_grey), 1e-6):
        print(f"[calibrate] WARNING: background ({r_grey:.4g}) and edge ({r_edge:.4g}) radiance are "
              "indistinguishable - the edge probably isn't being rendered (try FLIP_WINDING)")
        return np.full_like(x, GREY)

    return GREY + (x - r_grey) / (r_edge - r_grey) * (intensity - GREY)


def check_scene_not_blank(result: dict, eye_indices, tag: str) -> None:
    """Prints luminance spread over the right eye at the first and last frame."""
    lum = rhabdo_luminance_per_cartridge(result["output"])[:, eye_indices]
    for name, frame in (("first", lum[0]), ("last", lum[-1])):
        print(f"[check] {tag} {name} frame: min={frame.min():.4g} max={frame.max():.4g} mean={frame.mean():.4g}")
    if np.ptp(lum) < 1e-6:
        print("[check] WARNING: right eye sees a perfectly uniform field - edge not rendered "
              "(try FLIP_WINDING, or check lighting)")


def describe_native_first_frame(flyvis_input: np.ndarray) -> None:
    """Uniform grey => flyvis's t_pre is blank; a step => t_pre shows the static edge at its start offset."""
    f0 = flyvis_input[0, 0, 0]
    print(f"[check] flyvis frame 0: min={f0.min():.2f} max={f0.max():.2f}")


# ---------------------------------------------------------------------
# FlyVis simulation
# ---------------------------------------------------------------------

def simulate_flyvis_receptors(network, flyvis_input: np.ndarray, dt: float = DT):
    from flyvis.utils.activity_utils import LayerActivity

    x = torch.as_tensor(flyvis_input).float()

    with torch.no_grad():   # no autograd graph, so nothing to .detach() later
        network.stimulus.zero(x.shape[0], x.shape[1])
        network.stimulus.add_input(x)
        stationary_state = network.fade_in_state(0.0, dt, x[[0]])
        response = network(network.stimulus(), dt, state=stationary_state).cpu()

    return LayerActivity(response, network.connectome, keepref=True)


# ---------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------

def run_moving_edge_orientation(orientation_deg, intensity, model, layout, selected_omm,
                                network, dataset, context, eye_axis):
    tag = f"angle {orientation_deg:g}\u00b0, intensity {intensity:g}"
    print(f"[experiment] moving edge, {tag}")

    # Native flyvis stimulus, used exactly as the dataset returns it (no normalisation)
    sequence_idx = moving_edge_dataset_index(dataset, orientation_deg, speed=EDGE_SPEEDS[0], intensity=intensity)
    flyvis_input = make_flyvis_moving_bar_stimulus(dataset, sequence_idx)
    n_frames = flyvis_input.shape[1]
    describe_native_first_frame(flyvis_input)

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

    check_scene_not_blank(result, model.right_ommatidia.indices, tag)
    plot_rhabdo_response(result, layout, selected_omm, title=f"RhabdoForge receptor input, {tag}")

    if COMPARE_FLYVIS:
        remapped = remap_rhabdo_to_flyvis_receptor_grid(result["output"], model, network, max_frames=n_frames)
        rhabdo_input = calibrate_to_flyvis(remapped, intensity)

        frame_indices = [0, first_motion_frame, (first_motion_frame + last_motion_frame) // 2,
                         last_motion_frame, n_frames - 1]
        plot_flyvis_style_frames(flyvis_input[0].mean(axis=1), rhabdo_input, frame_indices,
                                 receptor_type=0, title=f"Stimulus check, {tag}")

        native_responses = simulate_flyvis_receptors(network, flyvis_input, dt=DT)
        rhabdo_responses = simulate_flyvis_receptors(network, rhabdo_input, dt=DT)
        plot_native_vs_rhabdo_driven_flyvis(
            native_responses, rhabdo_responses, dt=DT,
            layers=("R1", "R2", "R3", "R4", "R5", "R6", "L1", "L2", "C2"),
            title=f"FlyVis responses: native vs RhabdoForge input, {tag}")

    renderer.clear_history()
    return result


def run_moving_edge_experiment(context, model, layout, selected_omm):
    dataset = make_flyvis_moving_edge_dataset()
    network = make_flyvis_network()
    eye_axis = right_eye_axis(model)

    return [
        run_moving_edge_orientation(angle, intensity, model, layout, selected_omm,
                                    network, dataset, context, eye_axis)
        for angle in EDGE_ANGLES_DEG
        for intensity in EDGE_INTENSITIES
    ]