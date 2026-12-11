from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import itertools

from pyglm import glm

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


from own.optomotor_reversal import plot_all_figures
from own.visual_simulations import EXPERIMENT
from rhabdoforge.engine import get_context, Agent, Scene, Asset
from rhabdoforge.engine.meshes import cylinder_geom, plane_geom, CUBE_VERTICES, CUBE_INDICES
from rhabdoforge.engine.materials_utils import grating_texture
from rhabdoforge.compound_eyes import Model
from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle
from rhabdoforge.compound_eyes.helpers.waveguide import WaveguideAcceptance
from rhabdoforge.renderers import Renderer
from rhabdoforge.types import RandomnessMode, WORLD_FORWARD

from own.optic_flow_estimation import SignedHassensteinReichardtEMD
from rhabdoforge.compound_eyes.helpers.alignment import BundlesAligner
from scipy import  signal
import time
from copy import deepcopy

'''ToDo look at vergence'''
WORLD_FORWARD = glm.vec3(0.0, 0.0, -1.0)

EXPERIMENT = "PNAS_CUP" # "STRIPED_CUP", "BLANK_CUP", "DARK_CUP", "NO_ENVIRONMENT", "PNAS_CUP"
COLORS_INVERT = False

LOAD_DATA = False
SAVE_DATA = False
PATH_DAT = Path('/home/cora/ResearchProject_depthPercept/data/rhabdoFlyvis')
PATH_FIG = Path('/home/cora/ResearchProject_depthPercept/plots/rhabdoFlyvis/PNAS_exp')
FILENAME = f'whiteInvert{COLORS_INVERT}_varDist_'

ENVIRONMENT_FILE = {"STRIPED_CUP": "stereopsisExp_stripedArena.obj",  "BLANK_CUP": "stereopsisExp_whiteArena.obj", "DARK_CUP": "stereopsisExp_blackArena.obj"}
STRIPED_CUP_FILE = "stereopsisExp_bigStripesHiddenPinArena.obj" #"stereopsisExp_stripedArena.obj"
WHITE_CUP_FILE = "stereopsisExp_blackArena.obj" #"stereopsisExp_whiteArena.obj"
'''Pin at 90deg, Dot at -90deg'''
STIMULUS_POS_DEG = {'Pin': 0.0, 'DOT': 0.0} # {'Pin': 90.0, 'DOT': -90.0}

STIMULUS_ROT_DIR = {'Pin': -1, 'DOT': -1}
STIMULUS_DIAMETER = {'Pin': 2.7, 'DOT': 3.9} #deg -- real experiment values (angular size as seen head-on)

# --- "PNAS_CUP" experiment: native rhabdoforge build of the original PNAS stereopsis arena ---
# White cup, 2.5 cm radius. Condition 'DOT': black dot (3.9 deg) on the wall at azimuth 0 deg
# (straight ahead). Condition 'Pin': same dot PLUS a 4 mm pin protruding from the wall toward
# the fly at azimuth 0 deg, with a diameter chosen so its TIP subtends 2.7 deg as seen from the
# fly -- i.e. retinally matched to the dot only when viewed head-on; the two diverge once the
# fly rotates and the pin's tip enters one eye's field earlier than a flat dot would.
# Built as two fully independent scenes (not one shared scene) so the dot's position relative
# to the (identical, ambient-only) light source is exactly the same in both conditions --
# isolating the pin's 3D geometry as the only difference between conditions.
PNAS_CUP_RADIUS_M = 25/1000       # 2.5 cm - visible for 0.05
PNAS_CUP_HEIGHT_M = 8/1000        # kept small so a low "sun"/light setup still illuminates evenly
PNAS_PIN_LENGTH_M = 4/1000       # 4 mm # visible for 0.008
PNAS_WALL_EPS_M = 2/1000        # pulled inward from the true wall radius to avoid z-fighting;
                                 # applied identically to the dot and the pin's base/tip anchor
PNAS_AMBIENT_COLOR = (0.95, 0.95, 0.95)   # near-white background -> bright, uniform fill light
PNAS_AMBIENT_INTENSITY = 4.0              # def=1.0; pushed up to drive photoreceptor adaptation

TIME_STEP = 1/1000

NUM_TRAILS = 1

ROT_SPEED = [50.0] #, 150.0,]

NB_SAMPLES = 128
MICROSACCADES_COND = [True]      #False, 

T_PRE_ROT = 0.4
T_PAUSE = 0.4

DUR_DEG = 45 # 50.0
CONE_ANGLE = 7.0

### EMD
TAU_DELAY: float = 0.020
TAU_HIGHPASS: float = 0.08


### microsaccades parameters

### "Matched retinal size" control experiment (NO_ENVIRONMENT) #######################################
#
# Two stimuli, one on each side of the fly:
#   - 'big_far_dot'   : a flat disc, farther away
#   - the near stimulus: a flat disc (matched so it subtends the SAME visual angle as the far
#     dot) placed MATCHED_NEAR_OFFSET_M closer to the fly, OR (if NEAR_STIMULUS_SHAPE == 'pin')
#     a cylinder ("pin") of the same angular width whose long axis points straight at the fly,
#     tip at the same near distance.
#
# Rationale: Pin responses in the full experiment are much larger than Dot responses. If two
# *flat* discs matched for retinal size give (as expected) matching responses, but swapping the
# near disc for a radially-pointing cylinder changes the response, that isolates the pin's 3D
# (depth-cue / self-occlusion) geometry -- rather than its retinal size or position -- as the
# driver of the discrepancy.

NEAR_STIMULUS_SHAPE = 'pin'  # 'dot' or 'pin' -- toggle to switch the near stimulus's geometry

MATCHED_AZIMUTH_DEG = 0.0 #90.0      # dots placed at +/- this azimuth from forward (deg)
MATCHED_FAR_DIST_M = PNAS_CUP_RADIUS_M     # far dot distance (25 mm)
MATCHED_ANGULAR_DIAMETER_DEG = STIMULUS_DIAMETER['DOT']  # common retinal (angular) size for both stimuli


def _azimuth_direction(azimuth_deg: float) -> np.ndarray:
    """Unit direction at `azimuth_deg` from WORLD_FORWARD=(0,0,-1), rotating towards +X (right)."""
    theta = np.radians(azimuth_deg)
    return np.array([np.sin(theta), 0.0, -np.cos(theta)])


def _add_disc(scene: Scene, name: str, center, diameter: float, normal, color=None, segments: int = 48):
    """
    Adds a flat circular disc of world-space `diameter`, centred at `center`, facing `normal`.
    """
    center = np.asarray(center, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)

    ref = np.array([0.0, 1.0, 0.0]) if abs(normal @ np.array([0.0, 1.0, 0.0])) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    radius = diameter / 2.0
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    rim = center[None, :] + radius * (np.cos(angles)[:, None] * u[None, :] + np.sin(angles)[:, None] * v[None, :])
    vertices = np.vstack([center[None, :], rim]).astype(np.float32)

    faces = np.array([[0, i + 1, (i + 1) % segments + 1] for i in range(segments)], dtype=np.uint32)
    uv = np.zeros((vertices.shape[0], 2), dtype=np.float32)

    scene.add_instance(Asset.from_arrays(name=name, vertices=vertices, faces=faces, uv_coords=uv, color=color))

def build_arena_cup(scene, height, radius, color):
    verts, uv, faces = cylinder_geom(radius=radius, height=height, segments=720, inwards=True)
    # Centre the cylinder vertically around the eye height (fly sits at arena centre, y=0)
    verts = verts.copy()
    verts[:, 1] -= height / 2.0

    asset_cup = Asset.from_arrays(
        name=f'cup',
        vertices=verts, faces=faces, uv_coords=uv, color=color,
        sRGB=False,
    )
    cup_instance = scene.add_instance(asset=asset_cup) #, dynamic=True)


def _add_pin(scene: Scene, name: str, tip_center, direction_to_fly, length: float, diameter: float,
             color=None, segments: int = 48):
    """
    Adds an upright cylinder ("pin") whose long axis points straight at the fly: the tip
    (closest point, at `tip_center`) faces the fly along `direction_to_fly`, and the body
    extends backwards (away from the fly) by `length`. A disc caps the tip so it appears as a
    solid circle when viewed head-on, matching the flat-disc stimulus it replaces.
    """
    tip_center = np.asarray(tip_center, dtype=np.float64)
    direction_to_fly = np.asarray(direction_to_fly, dtype=np.float64)
    direction_to_fly = direction_to_fly / np.linalg.norm(direction_to_fly)

    radius = diameter / 2.0
    verts, uv, faces = cylinder_geom(radius=radius, height=length, segments=segments, inwards=False)

    # cylinder_geom builds the tube along local +Y, from y=0 (base) to y=length (tip).
    # Rotate local +Y onto direction_to_fly, then place the tip (local y=length) at tip_center.
    y_axis = np.array([0.0, 1.0, 0.0])
    axis = np.cross(y_axis, direction_to_fly)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-8:
        rot = np.eye(3) * np.sign(y_axis @ direction_to_fly or 1.0)
    else:
        axis = axis / axis_norm
        angle = np.arccos(np.clip(y_axis @ direction_to_fly, -1.0, 1.0))
        K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        rot = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)

    translation = tip_center - rot @ (y_axis * length)
    verts_world = (verts.astype(np.float64) @ rot.T) + translation[None, :]


    scene.add_instance(Asset.from_arrays(
        name=name, vertices=verts_world.astype(np.float32), faces=faces, uv_coords=uv, color=color))

    # Cap the tip with a disc facing the fly, so the pin looks solid (not a hollow tube) head-on.
    _add_disc(scene, f'{name}_tip_cap', center=tip_center, diameter=diameter, normal=direction_to_fly,
              color=color, segments=segments)


def build_pnas_cup_scenes():
    """
    Builds the native rhabdoforge "PNAS_CUP" scenes: a white cylindrical cup (2.5 cm radius)
    with, in `scene_dot`, a single black dot (3.9 deg) on the wall straight ahead (azimuth 0
    deg), and in `scene_pin`, the SAME dot plus a 4 mm pin protruding from the wall toward the
    fly at the same azimuth. The pin's diameter is chosen so its TIP subtends 2.7 deg as seen
    from the fly centre -- i.e. retinally matched to the dot only when the fly looks straight
    at it; rotating the fly should reveal the pin's tip entering one eye's field earlier than a
    flat dot would, since the tip sits PNAS_PIN_LENGTH_M closer to the fly than the wall.

    Both the dot and the pin's wall-anchored end are pulled PNAS_WALL_EPS_M inward from the
    true wall radius (identically in both scenes/stimuli) to avoid z-fighting with the cup mesh.

    Lighting is ambient-only (no sun/sky), using a bright near-white `background_color` as a
    uniform, shadow-free "ring light": `renderer.enable_direct=False, enable_shadows=False` so
    only `sh_irradiance(normal) * ambient_intensity` drives illumination, which -- since only
    the constant (L0) SH term is populated from a flat background colour -- is independent of
    surface orientation (genuinely uniform, no self-shadowing).

    Returns (scene_dot, scene_pin).
    """

    white = (1.0, 1.0, 1.0)
    black = (0.0, 0.0, 0.0)


    dir0 = _azimuth_direction(0.0)  # straight ahead (WORLD_FORWARD)

    # Dot: present in BOTH scenes, pulled in by the wall epsilon; diameter computed from that
    # (slightly reduced) distance so its angular size still matches STIMULUS_DIAMETER['DOT'].
    dot_dist = PNAS_CUP_RADIUS_M - PNAS_WALL_EPS_M
    dot_diam = 2.0 * dot_dist * np.tan(np.radians(STIMULUS_DIAMETER['DOT']) / 2.0)
    dot_pos = dir0 * dot_dist


    #_add_disc(scene_pin, 'dot', center=dot_pos, diameter=dot_diam, normal=-dir0, color=black)

    # Pin: only in scene_pin, in addition to the dot above. Base anchored at the same
    # (epsilon-pulled-in) wall distance as the dot; tip sits PNAS_PIN_LENGTH_M closer to the
    # fly. Diameter is computed from the TIP distance so the TIP subtends STIMULUS_DIAMETER['Pin'].
    pin_base_dist = PNAS_CUP_RADIUS_M - PNAS_WALL_EPS_M
    pin_tip_dist = pin_base_dist - PNAS_PIN_LENGTH_M
    pin_diam = 2.0 * pin_tip_dist * np.tan(np.radians(STIMULUS_DIAMETER['DOT']) / 2.0)
            #2.0 * pin_tip_dist * np.tan(np.radians(STIMULUS_DIAMETER['Pin']) / 2.0))
    pin_tip_pos = dir0 * pin_tip_dist

    if COLORS_INVERT:
        scene_dot = Scene(background_color=black)
        scene_pin = Scene(background_color=black)
        _add_disc(scene_dot, 'dot', center=dot_pos, diameter=dot_diam, normal=-dir0, color=white)
        _add_pin(scene_pin, 'pin', tip_center=pin_tip_pos, direction_to_fly=-dir0,
                 length=PNAS_PIN_LENGTH_M, diameter=pin_diam, color=white)

        scene_dot.sun.elevation, scene_dot.sun.azimuth, scene_dot.sun.color = 1.0, 180.0, (1.0, 1.0, 1.0)
        scene_pin.sun.elevation, scene_pin.sun.azimuth, scene_pin.sun.color = 1.0, 180.0, (1.0, 1.0, 1.0)
    else:
        scene_dot = Scene(background_color=PNAS_AMBIENT_COLOR)
        scene_pin = Scene(background_color=PNAS_AMBIENT_COLOR)

        #_add_disc(scene_dot, 'dot', center=dot_pos, diameter=dot_diam, normal=-dir0, color=black)
        dotPin_pos  = dir0 *( PNAS_CUP_RADIUS_M - PNAS_WALL_EPS_M/2  )
        _add_pin(scene_dot, 'dot', tip_center=dotPin_pos, direction_to_fly= -dir0,
                  length=PNAS_WALL_EPS_M/2 , diameter=dot_diam, color=black)

        _add_pin(scene_pin, 'pin', tip_center=pin_tip_pos, direction_to_fly=-dir0,
                 length=PNAS_PIN_LENGTH_M, diameter=pin_diam, color=black)

        scene_dot.sun.elevation, scene_dot.sun.azimuth, scene_dot.sun.color = 1.0, 180.0, (1.0, 1.0, 1.0)
        scene_pin.sun.elevation, scene_pin.sun.azimuth, scene_pin.sun.color = 1.0, 180.0, (1.0, 1.0, 1.0)

        # build_arena_cup(scene_dot, height=PNAS_CUP_HEIGHT_M, radius=PNAS_CUP_RADIUS_M, color=white)
        # build_arena_cup(scene_pin, height=PNAS_CUP_HEIGHT_M, radius=PNAS_CUP_RADIUS_M, color=white)


    # Match the (scene_pin, scene_dot) ordering used elsewhere in make_scenes(), so that
    # scenes[i] lines up with list(STIMULUS_POS_DEG.keys())[i] == ['Pin', 'DOT'][i].
    return scene_pin, scene_dot


def make_scenes(EXPERIMENT):
    """
    Builds the striped cylindrical arena ("cup") scene for one (diameter, bar resolution)
    condition. Ambient-only, shadow-free lighting (no directional sun / HDRI), to avoid the
    stripe self-shadowing issues we've run into with sun/HDRI-based lighting and to
    approximate the paper's "uniformly illuminated, no visible or only negligible shadows"
    ring-light setup.

    Returns (scene, cup_instance). The returned instance should be spun with
    `cup_instance.rotate_axis(angle_deg, 'up')` to simulate drum rotation.
    """



    if EXPERIMENT == "PNAS_CUP":
        return build_pnas_cup_scenes()

    white = (1.0, 1.0, 1.0)
    black = (0.0, 0.0, 0.0)
    scene_dot = Scene(background_color=black)
    scene_pin = Scene(background_color=black)

    ## load obj
    if EXPERIMENT == "NO_ENVIRONMENT":
        dir_far = _azimuth_direction(MATCHED_AZIMUTH_DEG)
        dir_near = _azimuth_direction(-MATCHED_AZIMUTH_DEG)

        dist_far = MATCHED_FAR_DIST_M
        dist_near = dist_far - PNAS_PIN_LENGTH_M

        # Physical diameters chosen so both stimuli subtend the SAME visual angle on the retina:
        # d = 2 * distance * tan(angular_diameter / 2)

        diam_far_dot = 2 * dist_far * np.tan(np.radians(MATCHED_ANGULAR_DIAMETER_DEG ) / 2.0)
        diam_near_dot = 2.0 * dist_near * np.tan(np.radians(MATCHED_ANGULAR_DIAMETER_DEG ) / 2.0)

        pos_far = WORLD_FORWARD* dist_far
        #dir_far * dist_far
        pos_near = dir_near * dist_near

        _add_disc(scene_dot, 'big_far_dot', center=pos_far, diameter=diam_far_dot, normal=-dir_far, color=white)
        wall_height = 0.5
        build_arena_cup(scene_pin, wall_height, MATCHED_FAR_DIST_M*2 +0.01, black)
        build_arena_cup(scene_dot, wall_height, MATCHED_FAR_DIST_M*2 +0.01, black)

        if NEAR_STIMULUS_SHAPE == 'pin':


            _add_pin(scene_pin, 'near_pin', tip_center=pos_near, direction_to_fly=-dir_near,
                     length=PNAS_PIN_LENGTH_M, diameter= diam_near_dot, color=white)
        else:
            _add_disc(scene_pin, 'small_near_dot', center=pos_near, diameter= diam_near_dot, normal=-dir_near, color=white)

        scene_dot.sun.elevation, scene_dot.sun.azimuth, scene_dot.sun.color = 10.0, 180.0, (1.0, 1.0, 1.0)
        scene_pin.sun.elevation, scene_pin.sun.azimuth, scene_pin.sun.color = 10.0, 180.0, (1.0, 1.0, 1.0)
        # scene.sun.elevation, scene.sun.azimuth, scene.sun.color = 1.0, 0.0, (1.0, 1.0, 1.0)
        # scene_dot.add_sky('assets/textures/kloppenheim_05_4k.exr')
        # scene_pin.add_sky('assets/textures/kloppenheim_05_4k.exr')
        scene_dot.add_sky('assets/textures/kloppenheim_05_4k.exr')


    else:
        example_obj = Path().home() / 'Programming/blender' / ENVIRONMENT_FILE[EXPERIMENT]
        scene_dot.load(example_obj)

        scene_dot.add_sky('assets/textures/kloppenheim_05_4k.exr')
        scene_pin = scene_dot
    # scene.add_sky('assets/textures/bright_day_nosun')


    return scene_pin, scene_dot

def make_drosophila_model() -> Model:


    bundle = drosophila_bundle()

    # droso_head_pitch = np.deg2rad(10.1)  # drosophila head pitch in flight
    #
    # aligner = BundlesAligner(
    #     ref_direction=np.array([0.0, np.sin(droso_head_pitch), np.cos(droso_head_pitch)]),  # optic flow in flight
    #     combing_strength=1.0,
    #     combing_angle_deg=45.0,
    #     combing_falloff=0.7,
    #     alignment_smoothing_iter=5,
    #     saccade_smoothing_iter=5,
    #     flip_polarity=False,
    #     flip_saccade_polarity=True,
    #     equatorial_discontinuity=True,
    # )

    model = Model.from_file(
        'assets/drosophila_scaffold.npz',
        bundle=bundle,
        acceptance=WaveguideAcceptance(),
        # orientation=aligner,
    )

    # model.refine_superposition(smooth_iters=5, relax=0.8, adjust_scale=True, adjust_anisotropy=True, rewire=True)
    # model.refine_superposition(smooth_iters=5, relax=0.8, adjust_scale=True, adjust_anisotropy=True, rewire=False)
    #
    # model.scale(1e-6)
    # model.tau_membrane = bundle.tau_membrane
    # model.tau_adapt_fast = bundle.tau_fast
    # model.tau_adapt_slow = bundle.tau_adapt


    # model = Model.from_file(
    #     'assets/drosophila_scaffold.npz',
    #     bundle=drosophila_bundle(),
    #     acceptance=WaveguideAcceptance(),
    # )
    model.scale(1e-6)   # model constructed in micrometres
    return model

@dataclass
class RunLog:

    time: List[float] = field(default_factory=list)
    rot_angle: List[str] = field(default_factory=list)
    rotation_sign: List[float] = field(default_factory=list)   # +1 CW, -1 CCW, 0 pause
    left_flow: List[float] = field(default_factory=list)
    right_flow: List[float] = field(default_factory=list)
    torque: List[float] = field(default_factory=list)
    right_output: List[float] = field(default_factory=list)
    left_output: List[float] = field(default_factory=list)
    left_cartOutput: List[float] = field(default_factory=list)
    right_cartOutput: List[float] = field(default_factory=list)
    left_disp: List[float] = field(default_factory=list)
    right_disp: List[float] = field(default_factory=list)
    schedule: List[float] = field(default_factory=list)

    def arr(self, name: str) -> np.ndarray:
        return np.asarray(getattr(self, name), dtype=float)


Results = Dict[Tuple[str, float, float, str, bool], List[RunLog]]


def run_trial(context, renderer: Renderer, agent,
              left_eye, right_eye, model, stim, rotation_speed_deg_s: float) -> RunLog:
    """
    Runs one full N_REPEATS-repeat pause/CW/pause/CCW/pause sequence (open loop: the cup
    rotates, the agent never moves), logging per-eye signed EMD estimates and the combined
    torque proxy at every simulated step.
    """

    left_emd = SignedHassensteinReichardtEMD(
        eye=left_eye, direction=(1.0, 0.0, 0.0),   # local "rightward" probe direction (cartesian)
        tau_delay=TAU_DELAY, tau_highpass=TAU_HIGHPASS, pooling_k=None,
    )
    right_emd = SignedHassensteinReichardtEMD(
        eye=right_eye, direction=(1.0, 0.0, 0.0),
        tau_delay=TAU_DELAY, tau_highpass=TAU_HIGHPASS, pooling_k=None,
    )

    log = RunLog()

    t0 = context.total_time
    renderer.clear_history()


    rot_duration = DUR_DEG/rotation_speed_deg_s

    left_forwardOmmat =  model.left_ommatidia.query_cone(WORLD_FORWARD, angle=CONE_ANGLE, degrees=True, avoid_conflicts=True)
    # model.left_ommatidia.query_directions(WORLD_FORWARD)

    rhb = left_forwardOmmat[0].rhabdomeres
    cart = left_forwardOmmat[0].cartridges
    # cart.rhab_indices
    # for d in [0.01, 0.025, 0.5, 0.75, 1.0, 20]:
    #     print( model.left_ommatidia.query_lookat((0,0, d), 2))
    # rhb_dir= []
    # for r in cart.rhabdomeres:
    #     rhb_dir.append(r.directions)

    left_idx = left_forwardOmmat.omm_indices


    #
    # left_forwardOmmat = model.left_ommatidia.query_directions(
    #
    # left_forwardOmmat[0].cartridge_indices

    right_forwardOmmat = model.right_ommatidia.query_cone(WORLD_FORWARD, angle=CONE_ANGLE, degrees=True, avoid_conflicts=True)
        # model.right_ommatidia.query_lookat((0,0, 0.025), 2))

    # better match from plotting
    right_idx = np.flip(right_forwardOmmat.omm_indices)


    az_right = right_forwardOmmat[0].azimuth
    el_right = right_forwardOmmat[0].elevation

    cone = model.query_cone(WORLD_FORWARD, angle=6.0, degrees=True, avoid_conflicts=True)
    cone_idx = cone.omm_indices

    # left_idx = np.insert(left_forwardOmmat[0]._omm_indices, 0, selected_l)

    # Depth estimation (estimate_depth_ratio): ensure slot 0 of left_idx/right_idx
    # is the "parallel" forward pair and slot 1 of right_idx/left_idx is the
    # "crossing" receptor (looking across into the other eye's forward field).
    depth_pair = select_depth_receptor_pairs(model)
    left_idx = np.concatenate((
        [depth_pair.idx_left_fwd],
        left_idx[left_idx != depth_pair.idx_left_fwd],
    ))
    left_idx = np.concatenate((
        left_idx[:1],
        [depth_pair.idx_left_cross],
        left_idx[1:][left_idx[1:] != depth_pair.idx_left_cross],
    ))
    right_idx = np.concatenate((
        [depth_pair.idx_right_fwd],
        right_idx[right_idx != depth_pair.idx_right_fwd],
    ))
    right_idx = np.concatenate((
        right_idx[:1],
        [depth_pair.idx_right_cross],
        right_idx[1:][right_idx[1:] != depth_pair.idx_right_cross],
    ))

    print(f'right Ommatidia: {right_idx}\nleft Ommatidia: {left_idx}')

    rotation_sign = np.asarray([0, np.sign(STIMULUS_ROT_DIR[stim]), 0, np.sign(STIMULUS_ROT_DIR[stim])*-1, 0])
    if np.all(rotation_sign==0):
        rotation_sign = np.asarray([0, -1, 0, 1, 0])
    schedule_times = np.asarray([T_PRE_ROT, rot_duration, T_PAUSE, rot_duration, T_PAUSE])
    schedule = np.cumsum(schedule_times)
    run_duration = schedule[-1]

    # # visualize for inspection / run interactive
    # context.move_speed = 0.25
    #
    # rotation_sign = np.insert(rotation_sign, rotation_sign.size, 0.0)
    # schedule_times = np.insert(schedule_times, schedule_times.size, 50.0)
    # schedule = np.cumsum(schedule_times)
    # run_duration = schedule[-1]
    # agent_rot = []
    # vis_output_left = []
    # vis_output_right = []
    # agent_yaw = []
    # left_disp = []
    # t = []
    # right_disp = []
    #
    # for _rep in range(NUM_TRAILS):
    #     agent.position = (0.0, 0.0, 0.0)
    #
    #     # agent.set_rotation(45, 0.0, 0.0)
    #     agent.set_rotation(rotation_sign[1] * (STIMULUS_POS_DEG[stim] - DUR_DEG / 2), 0.0, 0.0)
    #
    #     t_start, phase = None, -1
    #     while context.run_interactive(use_dashboard=False):
    #         context.input()  # processes inputs from keyboard / gamepad etc (optional)
    #
    #         if t_start is None:
    #             t_start = context.total_time
    #
    #         elapsed = context.total_time - t_start
    #         if elapsed >= run_duration:
    #             break
    #         phase = np.argwhere(schedule > elapsed).flatten()[0]
    #
    #         # Render one biological step
    #         output = renderer.step()
    #         agent.rotate(yaw= rotation_sign[phase] *rotation_speed_deg_s * context.dt, degrees=True)
    #         if output is not None:
    #             agent_rot.append([agent.yaw, agent.roll, agent.pitch])
    #             vis_output_left.append(output.per_ommatidium.radiance[left_idx, :])
    #             vis_output_right.append(output.per_ommatidium.radiance[right_idx, :])
    #             dyn_left = renderer.eye_buffers['omm_dynamic'].read(start=left_idx[0], count=1)[0]
    #             left_disp.append([ float(dyn_left['curr_axial_disp']), float(dyn_left['curr_lateral_disp'])])
    #             dyn_right = renderer.eye_buffers['omm_dynamic'].read(start=right_idx[0], count=1)[0]
    #             right_disp.append([ float(dyn_right['curr_axial_disp']), float(dyn_right['curr_lateral_disp'])])
    #             agent_yaw.append(agent.yaw)
    #             t.append(context.total_time)
    #         context.display()
    #
    #
    #     left_output = np.asarray(vis_output_left)
    #     right_output = np.asarray(vis_output_right)
    #     fig, ax = plt.subplots(nrows=3, ncols=2, sharex=True)
    #     for rc in range(7):
    #         ax[0,0].plot(np.asarray(t),left_output[:, 0, rc], '--', color='tab:blue')
    #         ax[0,1].plot(np.asarray(t),right_output[:, 0, rc], '--', color='tab:orange')
    #
    #     ax[0, 0].plot(np.asarray(t), np.sum(left_output[:, 0, :], axis=-1),  color='tab:blue')
    #     ax[0, 1].plot(np.asarray(t), np.sum(right_output[:, 0, :], axis=-1), color='tab:orange')
    #
    #     ax[1,0].plot(np.asarray(t), np.asarray(left_disp)[:,0])
    #     ax[2, 0].plot(np.asarray(t),np.asarray(left_disp)[:, 1])
    #     ax[1,1].plot(np.asarray(t),np.asarray(right_disp)[:,0])
    #     ax[2,1].plot(np.asarray(t),np.asarray(right_disp)[:, 1])
    #     ax[2, 0].set_xlabel('Time [sec]')
    #     ax[0, 0].set_ylabel('Radiance')
    #     ax[1, 0].set_ylabel('Axial Rhabdomere displacement [mm]')
    #     ax[1, 0].set_ylabel('Lateral Rhabdomere displacement [mm]')
    #     rotation_sign = rotation_sign[:-2]
    #     schedule_times = schedule_times[:-2]
    #     schedule = np.cumsum(schedule_times)
    #     run_duration = schedule[-1]

    ''' headless simulation'''
    for _rep in range(NUM_TRAILS):

        renderer.clear_history()
        agent.position = (0.0, 0.0, 0.0)

        agent.set_rotation(rotation_sign[1] *(STIMULUS_POS_DEG[stim]-DUR_DEG/2), 0.0, 0.0)

        t_start, phase = None, -1

        left_rhabomere_displacement = np.zeros((len(left_idx),2))
        right_rhabomere_displacement = np.zeros((len(left_idx), 2))
        left_disp = []
        right_disp = []

        for dt in context.run_headless():
            dt = context.dt
            output = renderer.step()

            if t_start is None:
                t_start = context.total_time

            elapsed = context.total_time - t_start
            if elapsed >= run_duration:
                break
            phase = np.argwhere(schedule > elapsed).flatten()[0]
            agent.rotate(yaw=rotation_sign[phase] * rotation_speed_deg_s * context.dt, degrees=True)

            if output is not None:
                left_emd.process(output, dt)
                right_emd.process(output, dt)

                left_sig = left_emd.last_signed_estimate
                right_sig = right_emd.last_signed_estimate
                torque = right_sig - left_sig

                for idx in range(len(left_idx)):
                    dyn_left = renderer.eye_buffers['omm_dynamic'].read(start=left_idx[idx], count=1)[0]
                    left_rhabomere_displacement[idx,:] = float(dyn_left['curr_axial_disp']),float(dyn_left['curr_lateral_disp'])
                    dyn_right = renderer.eye_buffers['omm_dynamic'].read(start=right_idx[idx], count=1)[0]
                    right_rhabomere_displacement[idx, :] = float(dyn_right['curr_axial_disp']), float(
                        dyn_right['curr_lateral_disp'])
                log.left_disp.append(deepcopy(left_rhabomere_displacement) )
                log.right_disp.append(deepcopy(right_rhabomere_displacement) )


                log.time.append(context.total_time - t0)
                log.rot_angle.append(agent.yaw)
                log.rotation_sign.append(rotation_sign[phase])
                log.left_flow.append(left_sig)
                log.right_flow.append(right_sig)
                log.torque.append(torque)
                log.left_output.append(output.per_ommatidium.radiance[left_idx, :])
                log.right_output.append(output.per_ommatidium.radiance[right_idx, :])
                log.left_cartOutput.append(output.peripheral_signal[left_idx, :])
                log.right_cartOutput.append(output.peripheral_signal[right_idx, :])



        # fig, ax = plt.subplots(nrows=2, ncols=2, sharex=True)
        # win = time_window_slice(log.arr('time'), 0.0, np.asarray(log.time)[-1]) #T_PRE_ROT
        # for rc in range(7):
        #     ax[0,0].plot(np.asarray(log.time)[win], np.asarray(log.left_output)[win, 0, rc], '--', color='tab:blue')
        #     ax[0,1].plot(np.asarray(log.time)[win], np.asarray(log.right_output)[win, 0, rc], '--', color='tab:orange')
        # ax[0, 0].plot(np.asarray(log.time)[win], np.sum(np.asarray(log.left_output)[win, 0, :], axis=-1),  color='tab:blue')
        # ax[0, 1].plot(np.asarray(log.time)[win], np.sum(np.asarray(log.right_output)[win, 0, :], axis=-1), color='tab:orange')
        #
        # ax[1, 0].plot(np.asarray(log.time)[win], np.asarray(log.left_disp)[win, 0, 0],  color='tab:blue')
        # ax[1, 1].plot(np.asarray(log.time)[win], np.asarray(log.right_disp)[win, 0, 0],  color='tab:orange')


        log.schedule = list(schedule)


    return log

def run_all_trials(scene, model, stim, pupil_drive):

    agent = Agent(position=(0.0, 0.0, 0.0))

    context = get_context()
    context.time_step = TIME_STEP

    left_eye = model.eyes_by_side('left')[0]
    right_eye = model.eyes_by_side('right')[0]



    results: Results = {}

    ## this is now done outside the function, with different scenes
    # for stim in list(STIMULUS.keys()):


    for microsaccades in MICROSACCADES_COND:

        for speed in ROT_SPEED:

            if EXPERIMENT == "PNAS_CUP":
                # Uniform, shadow-free "ring light": ambient-only (no directional/direct term),
                # so illumination is purely sh_irradiance(normal) * ambient_intensity, which is
                # independent of surface orientation for a flat (L0-only) background colour.
                renderer = Renderer(
                    model=model, scene=scene, agent=agent,
                    nb_samples=NB_SAMPLES,
                    time_dithering=True,
                    randomness_mode=RandomnessMode.Halton,
                    enable_microsaccades=microsaccades,
                    enable_direct=True, enable_shadows=False, enable_ambient=True,
                )
                renderer.ambient_intensity = PNAS_AMBIENT_INTENSITY
            else:
                renderer = Renderer(
                    model=model, scene=scene, agent=agent,
                    nb_samples=NB_SAMPLES,
                    time_dithering=True,
                    randomness_mode=RandomnessMode.Halton,
                    enable_microsaccades=microsaccades,
                    enable_direct=True, enable_shadows=False, enable_ambient=True,
                )
                renderer.ambient_intensity = 1.5  # def=1.0
            # renderer.photon_concentration = 0.0 #def=0.0

            # renderer.pupil_drive = pupil_drive  # light-adapted: 1.0

            t0 = time.process_time()
            print(f'[run] speed={speed:.0f} microsaccades={microsaccades}')

            log = run_trial(context, renderer, agent,
                left_eye, right_eye, model, stim, speed)

            print(f'Run finished at {time.process_time() - t0} seconds')

            key = (speed, microsaccades, stim)
            results[key] = [log]

            if SAVE_DATA:
                fn = FILENAME + f'_{stim}_sp={speed}_Ms={microsaccades}'
                filename = PATH_DAT /fn

                np.savez_compressed(filename,  time = log.arr('time'),
                                    rot_angle = log.arr('rot_angle'),
                                    rot_sign = log.arr('rotation_sign'),
                                    left_flow = log.arr('left_flow'),
                                    right_flow = log.arr('right_flow'),
                                    torque = log.arr('torque'),
                                    left_output = log.arr('left_output'),
                                    right_output = log.arr('right_output'),
                                    right_disp=log.arr('right_disp'),
                                    left_disp=log.arr('left_disp'),
                                    right_cartOutput=log.arr('right_cartOutput'),
                                    left_cartOutput=log.arr('left_cartOutput'),
                                    schedule = log.arr('schedule'),
                                    key = np.asarray([speed, microsaccades, stim]) )

    context.free()

    return results



def time_window_slice(time: np.ndarray, t_start: float, t_end: float) -> slice:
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

def plot_rcOutputs(results, name):

    col_nr = 0
    entries = list(results.keys())


    for key in entries:
        fig, ax = plt.subplots(nrows=4, ncols=8, sharex='row', sharey='col')

        log = results[key][0]
        stim_idx = [np.flatnonzero(abs(log.arr('rot_angle')[:int(len(log.arr('rot_angle')) / 2)] - STIMULUS_POS_DEG[key[-1]]) < STIMULUS_DIAMETER[  key[-1]]),
                    int(len(log.arr('rot_angle'))/2)+np.flatnonzero(abs(log.arr('rot_angle')[int(len(log.arr('rot_angle'))/2):] - STIMULUS_POS_DEG[key[-1]] )<STIMULUS_DIAMETER[key[-1]] ) ]


        idx_pin = np.argmin(abs(log.arr('rot_angle') - 90))
        idx_dot = np.argmin(abs(log.arr('rot_angle') + 90))
        schedule = log.arr('schedule').flatten()
        for rot in range(2):
            win = time_window_slice(log.arr('time'), schedule[rot * 2], schedule[rot * 2 + 1])
            for ommat in range(2):
                for rc in range(7):
                    ax[rot + 2*ommat, rc].plot(log.arr('time')[win], log.arr('left_output')[win, ommat, rc], color='tab:orange' )
                    ax[rot+ 2*ommat, rc].plot(log.arr('time')[win], log.arr('right_output')[win, ommat, rc], color='tab:blue')
                    ax[rot + 2 * ommat, rc].axvspan(log.arr('time')[int(min(stim_idx[rot]))],
                                                    log.arr('time')[int(max(stim_idx[rot]))], color='tab:gray',
                                                    alpha=0.1, lw=0)

                    ax[0, rc].set_title(f'R{rc}')

                ax[rot + 2*ommat, -1].plot(log.arr('time')[win], log.arr('left_disp')[win, ommat, 0], color='tab:orange' )
                ax[rot+ 2*ommat, -1].plot(log.arr('time')[win], log.arr('right_disp')[win, ommat, 0], color='tab:blue')
                ax[rot + 2 * ommat, -1].axvspan(log.arr('time')[int(min(stim_idx[rot]))],
                                                log.arr('time')[int(max(stim_idx[rot]))], color='tab:gray',
                                                alpha=0.1, lw=0)


            # ax[0, col_nr].set_title(f'{key}')
            col_nr += 1

        ax[-1,0].set(xlabel='time', ylabel='Radiance')
        ax[0,-1].set_ylabel('Axial displacement [mm]')

        ax[0, 0].set_title('clockwise, Ommatidia 1')
        ax[1, 0].set_title('counterclockwise')
        ax[0, 0].set_title('clockwise, Ommatidia 2')

        ax[0, 0].legend(['Left Eye', 'Right Eye'])
        fig.tight_layout()
        fig.savefig( f'{name}_{key}.svg', format='svg')

    # for i in range(len(axes)):
    #     axes[i].axvspan(offset + cw_start, offset + cw_end, color='tab:blue', alpha=0.06, lw=0)
    #     axes[i].axvspan(offset + ccw_start, offset + ccw_end, color='tab:orange', alpha=0.06, lw=0)

def plot_rcOutVsAngle(results, name):
    col_nr = 0
    entries = list(results.keys())
    left_selected = 0
    right_selected = 1
    ls = ['-', '--']

    fig, ax = plt.subplots(nrows=4, ncols=4, sharex='all', sharey='row') #len(entries)

    for key in entries:

            log = results[key][0]
            stim = key[-1]
            speed = key[0]
            microsaccade = key[1]

            col_nr = int(speed/150) + 2*int(stim== 'Pin')


            stim1_idx = np.flatnonzero(
                abs(log.arr('rot_angle')[:int(len(log.arr('rot_angle')) / 2)] - STIMULUS_POS_DEG[key[-1]]) < STIMULUS_DIAMETER[
                    key[-1]])
            # stim2_idx = int(len(log.arr('rot_angle'))/2)+np.flatnonzero(abs(log.arr('rot_angle')[int(len(log.arr('rot_angle'))/2):] - STIMULUS[key[-1]] )<STIMULUS_DIAMETER[key[-1]] )

            for rot in range(2):
                if rot>0:
                    win = np.flatnonzero(log.arr('rotation_sign') == STIMULUS_ROT_DIR[key[-1]]) #clockwise rotation
                    #np.sign(STIMULUS[key[-1]]))
                else:
                    win = np.flatnonzero(log.arr('rotation_sign') == -STIMULUS_ROT_DIR[key[-1]]) #counterclockwise rotation
                    # -np.sign(STIMULUS[key[-1]]))
                left_cart_output = np.mean(log.arr('left_cartOutput')[win, left_selected, :3], axis=-1)
                right_cart_output = np.mean(log.arr('right_cartOutput')[win, right_selected, :3], axis=-1)

                # Normalize the rotation angle for THIS window so every trace starts at 0 deg
                # and runs over the same physical travel range, regardless of the absolute
                # angle value at which this particular condition happened to start its rotation.
                # This is what makes the shared x-axis (sharex='all') actually comparable
                # across speed/stimulus/microsaccade conditions -- previously the code added
                # back the raw starting angle (`+log.arr('rot_angle')[win[0]]`), which only
                # shifts the curve without aligning it to a common reference, so different
                # conditions ended up plotted over different, non-overlapping x-ranges.
                norm_angle = np.abs(log.arr('rot_angle')[win] - log.arr('rot_angle')[win[0]])

                ax[rot*2, col_nr].plot(norm_angle, log.arr('left_output')[win, left_selected, -1], ls[int(microsaccade)], color='tab:orange' )
                ax[rot*2, col_nr].plot(norm_angle, log.arr('right_output')[win, right_selected, -1], ls[int(microsaccade)], color='tab:blue')

                ax[rot*2 +1, col_nr].plot(norm_angle, left_cart_output, ls[int(microsaccade)], color='tab:blue')
                ax[rot*2 +1, col_nr].plot(norm_angle, right_cart_output, ls[int(microsaccade)], color='tab:orange')

                # Shade the stimulus window using the SAME normalization and the SAME
                # per-rot `win`/offset as the data just plotted on this row pair.
                # Previously this axvspan call lived outside the `rot` loop and always
                # reused the stale `win` from the last (CW) iteration, so the CCW rows
                # (ax[0]/ax[1]) were shaded using the CW window's offset -- misaligning
                # the gray stimulus band relative to the curves in half of the subplots.
                if len(stim1_idx):
                    stim_lo = np.abs(log.arr('rot_angle')[int(min(stim1_idx))] - log.arr('rot_angle')[win[0]])
                    stim_hi = np.abs(log.arr('rot_angle')[int(max(stim1_idx))] - log.arr('rot_angle')[win[0]])
                    ax[rot*2, col_nr].axvspan(min(stim_lo, stim_hi), max(stim_lo, stim_hi), color='tab:gray', alpha=0.1, lw=0)
                    ax[rot*2 + 1, col_nr].axvspan(min(stim_lo, stim_hi), max(stim_lo, stim_hi), color='tab:gray', alpha=0.1, lw=0)

            ax[0, col_nr].set_title(f'{key}')
            col_nr += 1


    ax[-1,0].set(xlabel='Rotation angle, normalized [deg]', ylabel='Peripheral signal (LMC input)')
    ax[0,0].set_ylabel('Central Photoreceptor signal')
    ax[1, 0].set_ylabel('CCW rotation: Peripheral signal')
    ax[2, 0].set_ylabel('CW rotation: Central Photoreceptor signal')
    ax[3, 0].set_ylabel('CW rotation: Peripheral signal')
    ax[0, 0].legend(['Left Eye, Mov.Off', 'Right Eye, Mov.Off', 'Left Eye, Mov.On', '', 'Right Eye, Mov.On'])
    fig.tight_layout()
    fig.savefig( f'{name}.svg', format='svg')



def plot_outputs(results, name, subplot_keys, left_selected=0, right_selected=0, rc_channel=-1,
                  key_names=None):
    """
    Generalized version of `plot_rcOutVsAngle_microsaccadeCompare`: compares up
    to two conditions (given as positional indices into the `results` key
    tuples via `subplot_keys`) directly by overlaying their traces (color /
    linestyle) in the SAME subplot, plotted against the normalized rotation
    angle (see `plot_rcOutVsAngle` for why normalization matters: it puts
    every condition's rotation onset at 0 deg so the shared x-axis is
    actually comparable).

    Every key index that is NOT in `subplot_keys` instead becomes part of the
    column layout: the number of columns is the number of distinct
    combinations of values taken by those remaining indices, found by
    scanning `results.keys()` -- NOT simply `len(entries) - len(subplot_keys)`,
    which conflates "number of runs" with "number of key dimensions" and only
    worked by accident for the previous 2-condition, few-runs case. This
    approach generalizes to any number of leftover conditions (speed,
    distance, future additions, ...) and to ragged/partial result sets.

    Layout: 4 rows (CCW/CW rotation x R7/cartridge output) x
    (2 * n_col_combos) columns -- the factor of 2 is the left/right eye
    split, which is structural and not one of the `results` key conditions.

    Parameters
    ----------
    results : Results
        Same results dict consumed by `plot_rcOutVsAngle`.
    name : str
        Output file stem (saved as f'{name}.svg').
    subplot_keys : sequence of int, max length 2
        Positional indices into each `results` key tuple identifying the
        condition(s) to compare within a single subplot. subplot_keys[0]
        controls color, subplot_keys[1] (if given) controls linestyle.
    left_selected, right_selected : int
        Index of the selected ommatidium on the left/right eye to plot.
    rc_channel : int
        Index into the last axis of `left_output`/`right_output` (receptor
        channel); -1 matches the channel used in `plot_rcOutVsAngle`
        (summed/cartridge output).
    key_names : sequence of str, optional
        Human-readable names for each key-tuple position, used to label
        columns and the legend. Defaults to positional indices if omitted.
    """
    assert 1 <= len(subplot_keys) <= 2, "plot_outputs supports comparing at most 2 conditions per subplot"

    entries = list(results.keys())
    key_len = len(entries[0])
    if key_names is None:
        key_names = [f'key[{i}]' for i in range(key_len)]

    # Every key index not selected for in-subplot comparison becomes a column axis.
    col_idx = [i for i in range(key_len) if i not in subplot_keys]
    col_combos = sorted(set(tuple(key[i] for i in col_idx) for key in entries), key=str)
    combo_to_col = {combo: i for i, combo in enumerate(col_combos)}
    n_col_combos = len(col_combos)

    # Build color/linestyle maps dynamically from the values actually observed
    # for the condition(s) selected for in-subplot comparison.
    color_cycle = plt.rcParams['axes.prop_cycle'].by_key().get('color', ['tab:orange', 'tab:gray', 'tab:blue'])
    linestyle_cycle = ['-', '--', '-.', ':']

    color_key_idx = subplot_keys[0]
    color_values = sorted(set(key[color_key_idx] for key in entries), key=str)
    colors = {v: color_cycle[i % len(color_cycle)] for i, v in enumerate(color_values)}

    if len(subplot_keys) > 1:
        ls_key_idx = subplot_keys[1]
        ls_values = sorted(set(key[ls_key_idx] for key in entries), key=str)
        ls = {v: linestyle_cycle[i % len(linestyle_cycle)] for i, v in enumerate(ls_values)}
    else:
        ls_key_idx = None
        ls = None

    fig, ax = plt.subplots(nrows=4, ncols=2 * n_col_combos, sharex='all', sharey='row')
    if n_col_combos == 1:
        ax = ax.reshape(4, 2)
    for key in entries:
        log = results[key]
        stim = key[2]

        col_combo = tuple(key[i] for i in col_idx)
        col_nr = combo_to_col[col_combo]

        label = ', '.join(f'{key_names[i]}={key[i]}' for i in subplot_keys)
        color = colors[key[color_key_idx]]
        linestyle = ls[key[ls_key_idx]] if ls is not None else '-'

        stim1_idx = np.flatnonzero(
            abs(log.arr('rot_angle')[:int(len(log.arr('rot_angle')) / 2)] - STIMULUS_POS_DEG[stim]) <
            STIMULUS_DIAMETER[stim])

        for rot in range(2):
            if rot > 0:
                win = np.flatnonzero(log.arr('rotation_sign') == STIMULUS_ROT_DIR[stim])  # clockwise rotation
            else:
                win = np.flatnonzero(log.arr('rotation_sign') == -STIMULUS_ROT_DIR[stim])  # counterclockwise rotation

            norm_angle = np.abs(log.arr('rot_angle')[win] - log.arr('rot_angle')[win[0]])
            left_cart_output = np.mean(log.arr('left_cartOutput')[win, left_selected, :3], axis=-1)
            right_cart_output = np.mean(log.arr('right_cartOutput')[win, right_selected, :3], axis=-1)

            ax[rot, col_nr].plot(
                norm_angle,
                log.arr('left_output')[win, left_selected, rc_channel],
                linestyle,
                color=color,
                label=label,
            )

            ax[rot+2, col_nr].plot(
                norm_angle,
                left_cart_output,
                linestyle,
                color=color,
                label=label,
            )

            ax[rot, col_nr+n_col_combos].plot(
                norm_angle,
                log.arr('right_output')[win, right_selected, rc_channel],
                linestyle,
                color=color,
                label=label,
            )

            ax[rot+2, col_nr+n_col_combos].plot(
                norm_angle,
                right_cart_output,
                linestyle,
                color=color,
                label=label,
            )

            if len(stim1_idx):
                stim_lo = np.abs(log.arr('rot_angle')[int(min(stim1_idx))] - log.arr('rot_angle')[win[0]])
                stim_hi = np.abs(log.arr('rot_angle')[int(max(stim1_idx))] - log.arr('rot_angle')[win[0]])
                ax[rot, col_nr].axvspan(min(stim_lo, stim_hi), max(stim_lo, stim_hi), color='tab:gray', alpha=0.1, lw=0)
                ax[rot+2, col_nr].axvspan(min(stim_lo, stim_hi), max(stim_lo, stim_hi), color='tab:gray', alpha=0.1, lw=0)
                ax[rot, col_nr+n_col_combos].axvspan(min(stim_lo, stim_hi), max(stim_lo, stim_hi), color='tab:gray', alpha=0.1, lw=0)
                ax[rot+2, col_nr+n_col_combos].axvspan(min(stim_lo, stim_hi), max(stim_lo, stim_hi), color='tab:gray', alpha=0.1, lw=0)

        col_title = ', '.join(f'{key_names[i]}={v}' for i, v in zip(col_idx, col_combo))
        ax[0, col_nr].set_title(f'{col_title}\nLeft Eye')
        ax[0, col_nr+n_col_combos].set_title(f'{col_title}\nRight Eye')

    ax[1, 0].set_title('CCW rot.\nR7')
    ax[1, -1].set_title('CCW rot.\nR7')
    ax[2, 0].set_title('CW rot.\ncartridge')
    ax[3, -1].set_title('CCW rot.\ncartridge')

    ax[0, 0].set_ylabel('Radiance')
    ax[-1, 0].set_xlabel('Rotation angle, normalized [deg]')

    handles, legend_labels = ax[0, 0].get_legend_handles_labels()
    by_label = dict(zip(legend_labels, handles))
    ax[0, 0].legend(by_label.values(), by_label.keys())

    fig.tight_layout()
    fig.savefig(f'{name}.svg', format='svg')
    return fig





def plot_flow_comp(results, name):

    entries = list(results.keys())
    fig, ax = plt.subplots(nrows=2, ncols=2, sharex='col', sharey='row')

    for key in entries:
            stim =key[-1]
            speed = key[0]
            microsaccade = key[1]
            log = results[key][0]


            stim1_idx = np.flatnonzero(abs(log.arr('rot_angle')[:int(len(log.arr('rot_angle'))/2)] - STIMULUS_POS_DEG[key[-1]] )<STIMULUS_DIAMETER[key[-1]] )
            stim2_idx = int(len(log.arr('rot_angle'))/2)+np.flatnonzero(abs(log.arr('rot_angle')[int(len(log.arr('rot_angle'))/2):] - STIMULUS_POS_DEG[key[-1]] )<STIMULUS_DIAMETER[key[-1]] )

            win = time_window_slice(log.arr('time'), T_PRE_ROT-0.01, log.arr('time')[-1])


            if stim== 'Pin':
                ax[int(microsaccade), int(speed/150)].plot(log.arr('time')[win], log.arr('left_flow')[win], color='tab:blue')
                ax[int(microsaccade),int(speed/150)].plot(log.arr('time')[win], log.arr('right_flow')[win], color='tab:orange')
            else:
                ax[int(microsaccade), int(speed/150)].plot(log.arr('time')[win], log.arr('left_flow')[win], '--', color='tab:blue')
                ax[int(microsaccade), int(speed/150)].plot(log.arr('time')[win], log.arr('right_flow')[win], '--', color='tab:orange')

            ax[int(microsaccade), int(speed/150) ].axvspan(log.arr('time')[int(min(stim1_idx))], log.arr('time')[int(max(stim1_idx))], color='tab:gray', alpha=0.1, lw=0)
            ax[int(microsaccade), int(speed/150)].axvspan(log.arr('time')[int(min(stim2_idx))], log.arr('time')[int(max(stim2_idx))],
                                       color='tab:gray', alpha=0.1, lw=0)


    ax[0,0].set_title('Mov. Off')
    ax[1,0].set_title('Mov. On')

    ax[-1,0].set(xlabel='Time')
    ax[0,0].set_ylabel('Speed: 50')
    ax[0,1].set_ylabel('Speed: 150')

    ax[0, 0].legend(['Pin, Flow left Eye', 'Pin, Flow right Eye', 'Dot, Flow left Eye', 'Dot, Flow right Eye'])
    fig.tight_layout()
    fig.savefig( f'{name}.svg', format='svg')


@dataclass
class DepthReceptorPair:
    """
    Global ommatidium indices (+ world-space optical axes) for the receptor
    triplet used by `estimate_depth_ratio`:

      - idx_left_fwd / idx_right_fwd : "parallel" pair, one ommatidium per eye,
        both aimed close to WORLD_FORWARD (small vergence -> their correlation
        lag should stay close to constant across object depth).
      - idx_right_cross : a right-eye ommatidium whose optical axis points back
        across the midline, as close as possible to the *left* eye's forward
        axis (large vergence -> its correlation lag with the left-forward
        receptor should vary strongly with object depth).
      - idx_left_cross : the mirror-symmetric left-eye equivalent (axis closest
        to the right eye's forward direction), for the symmetric estimate.
    """
    idx_left_fwd: int
    idx_right_fwd: int
    idx_right_cross: int
    idx_left_cross: int
    left_fwd_dir: np.ndarray
    right_fwd_dir: np.ndarray
    right_cross_dir: np.ndarray
    left_cross_dir: np.ndarray


def select_depth_receptor_pairs(model: Model) -> DepthReceptorPair:
    """
    Picks the "parallel" (left/right forward) and "crossing" (looking into the
    other eye's visual field) ommatidia used to build a depth-correlated lag
    ratio. Instead of using a single hand-picked convergent pair with
    analytically-known geometry (Juusola et al. supplementary Eq. 32-37), we
    pick the pair with the *least* convergence (parallel axes) as the
    speed/common-mode reference, and a second pair with *maximal* convergence
    (one eye looking across into the other eye's forward field) as the
    depth-sensitive lag.
    """
    left_fwd = model.left_ommatidia.query_cone(WORLD_FORWARD, angle=CONE_ANGLE, degrees=True, avoid_conflicts=True)
    right_fwd = model.right_ommatidia.query_cone(WORLD_FORWARD, angle=CONE_ANGLE, degrees=True, avoid_conflicts=True)

    idx_left_fwd = int(left_fwd.omm_indices[0])
    idx_right_fwd = int(right_fwd.omm_indices[0])

    left_fwd_dir = np.asarray(model.left_ommatidia.directions[model.left_ommatidia.omm_indices == idx_left_fwd][0])
    right_fwd_dir = np.asarray(model.right_ommatidia.directions[model.right_ommatidia.omm_indices == idx_right_fwd][0])

    # right-eye ommatidium whose optical axis is closest to the left eye's forward axis
    right_cross_view, _ = model.right_ommatidia.query_directions(left_fwd_dir, k=1)
    idx_right_cross = int(right_cross_view.omm_indices[0])
    right_cross_dir = np.asarray(model.right_ommatidia.directions[model.right_ommatidia.omm_indices == idx_right_cross][0])

    # mirror-symmetric: left-eye ommatidium closest to the right eye's forward axis
    left_cross_view, _ = model.left_ommatidia.query_directions(right_fwd_dir, k=1)
    idx_left_cross = int(left_cross_view.omm_indices[0])
    left_cross_dir = np.asarray(model.left_ommatidia.directions[model.left_ommatidia.omm_indices == idx_left_cross][0])

    return DepthReceptorPair(
        idx_left_fwd=idx_left_fwd, idx_right_fwd=idx_right_fwd,
        idx_right_cross=idx_right_cross, idx_left_cross=idx_left_cross,
        left_fwd_dir=left_fwd_dir, right_fwd_dir=right_fwd_dir,
        right_cross_dir=right_cross_dir, left_cross_dir=left_cross_dir,
    )


def _xcorr_lag(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Lag (in samples) of the cross-correlation peak between two 1-D signals."""
    sig_a = np.asarray(sig_a, dtype=float)
    sig_b = np.asarray(sig_b, dtype=float)
    if sig_a.size < 2 or sig_b.size < 2 or not np.any(sig_a) or not np.any(sig_b):
        return np.nan
    correlation = signal.correlate(sig_a, sig_b, mode="full")
    lags = signal.correlation_lags(sig_a.size, sig_b.size, mode="full")
    return float(lags[np.argmax(correlation)])


def estimate_depth_ratio(results: Results, pair: DepthReceptorPair,
                          r6_index: int = 5) -> Dict[Tuple, dict]:
    """
    Depth-correlated lag ratio estimator (RhabdoForge adaptation of the Juusola
    et al. binocular method, supplementary Eq. 32-37):

    Instead of relying on a single receptor pair with a known, fixed
    convergence angle, two receptor pairs are used:
      - "parallel" pair (idx_left_fwd, idx_right_fwd): near-parallel optical
        axes -> lag `t_parallel` should stay roughly constant with object
        depth (it mostly reflects object speed / common processing delay).
      - "cross" pair (idx_left_fwd, idx_right_cross): one receptor looks
        obliquely across into the other eye's forward field -> lag `t_cross`
        should vary strongly with object depth because the effective
        baseline-to-distance ratio is much larger.

    depth_ratio = t_cross / t_parallel should then be (approximately)
    depth-dependent while cancelling the common dependence on object speed /
    exposure that affects both lags similarly (in the spirit of how Juusola's
    Eq. 37 normalises `t` by the control lag `t_c`).

    Computed twice per trial/phase:
      - on the pooled cartridge/LMC-level signal (`left_cartOutput`/`right_cartOutput`,
        matching `plot_rc_lagCorr`), and
      - on the raw per-ommatidium R6 photoreceptor radiance (`left_output`/`right_output`,
        closer to Juusola's original single-photoreceptor method).

    Note: `left_output`/`right_output`/`left_cartOutput`/`right_cartOutput` in
    `RunLog` are logged only for the `left_idx`/`right_idx` ommatidia selected
    in `run_trial` (forward-cone ommatidia); slot 0 is the forward-most
    ommatidium of each eye and slot 1 its immediate neighbour, used here as a
    stand-in for the "crossing" ommatidium unless `left_idx`/`right_idx` in
    `run_trial` are built directly from `select_depth_receptor_pairs`.

    Returns a dict keyed like `results`, each value holding `'cart'` and
    `'r6'` sub-dicts with `'t_parallel'`, `'t_cross'`, `'ratio'` lists (one
    entry per rotation phase: 0=CW, 1=CCW).
    """
    out: Dict[Tuple, dict] = {}
    fig, ax = plt.subplots(nrows=4, ncols=len(results.keys()), sharex='col', sharey='all', figsize=(12, 6))
    ct = 0
    for key, runlogs in results.items():
        log = runlogs[0]
        schedule = log.arr('schedule').flatten()

        cart = {'t_parallel': [], 't_cross': [], 'ratio': []}
        r6 = {'t_parallel': [], 't_cross': [], 'ratio': []}

        left_cart = log.arr('left_cartOutput')
        right_cart = log.arr('right_cartOutput')
        left_out = log.arr('left_output')
        right_out = log.arr('right_output')

        for rot in range(2):
            win = time_window_slice(log.arr('time'), schedule[rot * 2], schedule[rot * 2 + 1])

            left_fwd_cart = np.mean(left_cart[win, 0, :3], axis=-1)
            right_fwd_cart = np.mean(right_cart[win, 0, :3], axis=-1)
            right_cross_cart = np.mean(right_cart[win, 1, :3], axis=-1)

            t_par_cart = _xcorr_lag(left_fwd_cart, right_fwd_cart)
            t_cross_cart = _xcorr_lag(left_fwd_cart, right_cross_cart)



            cart['t_parallel'].append(abs(t_par_cart) )
            cart['t_cross'].append(abs(t_cross_cart) )
            cart['ratio'].append(abs(t_par_cart / t_cross_cart) if t_cross_cart != 0 else 0)
                #t_cross_cart / t_par_cart if t_par_cart else np.nan)

            left_fwd_r6 = left_out[win, 0, r6_index]
            right_fwd_r6 = right_out[win, 0, r6_index]
            right_cross_r6 = right_out[win, 1, r6_index]

            t_par_r6 = _xcorr_lag(left_fwd_r6, right_fwd_r6)
            t_cross_r6 = _xcorr_lag(left_fwd_r6, right_cross_r6)

            r6['t_parallel'].append(abs(t_par_r6) )
            r6['t_cross'].append(abs(t_cross_r6) )
            r6['ratio'].append(abs(t_par_r6 / t_cross_r6) if t_cross_r6 != 0 else 0)
                #t_cross_r6 / t_par_r6 if t_par_r6 else np.nan)

            ## debug plot
            if (rot == 1 and key[-1] == 'Pin') or (rot == 0 and key[-1] == 'DOT'):
                left_fwd_cart = np.flip(left_fwd_cart)
                right_fwd_cart = np.flip(right_fwd_cart)
                right_cross_cart = np.flip(right_cross_cart)
                left_fwd_r6 = np.flip(left_fwd_r6)
                right_fwd_r6 = np.flip(right_fwd_r6)
                right_cross_r6 = np.flip(right_cross_r6)

            ax[rot, ct].plot(log.arr('time')[win] -log.arr('time')[win][0], left_fwd_cart, color='tab:orange')
            ax[rot, ct].plot(log.arr('time')[win] -log.arr('time')[win][0], right_fwd_cart, color='tab:blue')
            ax[rot, ct].plot(log.arr('time')[win] -log.arr('time')[win][0], right_cross_cart, '--', color='tab:blue')

            ax[rot + 2, ct].plot(log.arr('time')[win] -log.arr('time')[win][0], left_fwd_r6, color='tab:orange')
            ax[rot + 2, ct].plot(log.arr('time')[win]-log.arr('time')[win][0], right_fwd_r6, color='tab:blue')
            ax[rot + 2, ct].plot(log.arr('time')[win]-log.arr('time')[win][0], right_cross_r6, '--', color='tab:blue')

        out[key] = {'cart': cart, 'r6': r6}
        ax[0, ct].set_title(key)
        ax[0, ct].set_xlim(0, log.arr('time')[win][-1]- log.arr('time')[win][0])
        ct = ct +1
    ax[-1, 0].set_xlabel('Time [seconds]')
    ax[-1, 0].set_xlabel('Radiance')
    ax[0,0].legend(['Left Cartridge', 'Right Cartridge', 'Right Cartridge (binocular'])
    return out


def plot_depth_ratio(depth_estimates: Dict[Tuple, dict], name: str):
    """
    Compares t_parallel, t_cross and their ratio across conditions
    (Dot/Pin x speed x microsaccade on/off), one row per signal kind
    (pooled cartridge/LMC vs. raw R6 photoreceptor).
    """
    entries = list(depth_estimates.keys())
    colors = ['tab:blue', 'tab:orange']

    fig, ax = plt.subplots(nrows=2, ncols=3, sharex='all', sharey='col', figsize=(12, 6))

    for key in entries:
        stim = key[-1]
        speed = key[0]
        microsaccade = key[1]
        colNr = int(speed / 150) + 2 * int(stim == 'Pin')

        for row, kind in enumerate(('cart', 'r6')):
            d = depth_estimates[key][kind]
            ax[row, 0].plot([colNr - 0.1], d['t_parallel'][0]*TIME_STEP, 'x',
                             color=colors[int(microsaccade)], markersize=8) # marker='x',
            ax[row, 0].plot([colNr + 0.1], d['t_parallel'][1] * TIME_STEP, '+',
                            color=colors[int(microsaccade)], markersize=8)

            ax[row, 1].plot([colNr - 0.1], d['t_cross'][0]*TIME_STEP, 'x',
                             color=colors[int(microsaccade)], markersize=8)
            ax[row, 1].plot([colNr + 0.1], d['t_cross'][1]*TIME_STEP, '+',
                             color=colors[int(microsaccade)], markersize=8)

            ax[row, 2].plot([colNr - 0.1], d['ratio'][0]*TIME_STEP, 'x',
                             color=colors[int(microsaccade)], markersize=8)
            ax[row, 2].plot([colNr + 0.1], d['ratio'][1]*TIME_STEP, '+',
                             color=colors[int(microsaccade)], markersize=8)

    for row, kind in enumerate(('Cartridge/LMC', 'R6 photoreceptor')):
        ax[row, 0].set_ylabel(f'{kind}\nTime lag (seconds)')

    ax[0, 0].set_title('t_parallel (left/right forward)')
    ax[0, 1].set_title('t_cross (forward vs. crossing)')
    ax[0, 2].set_title('ratio = t_parallel /t_cross') # t_cross / t_parallel')

    ax[-1, 0].set_xticks([0, 1, 2, 3])
    ax[-1, 0].set_xticklabels(['Dot, Speed=50', 'Dot, Speed=150', 'Pin, Speed=50', 'Pin, Speed=150'])
    ax[0, 0].legend(['CW, Mov.Off', 'CCW, Mov.Off', '', '', 'CW, Mov.On', 'CCW, Mov. On'])

    fig.tight_layout()
    fig.savefig(f'{name}.svg', format='svg')
    return fig


def estimate_depth(results):
    entries = list(results.keys())
    t = {}
    cmap_orange = mpl.colormaps['Oranges']
    color_orange = cmap_orange(np.linspace(0.1, 0.9, 7))
    cmap_blue = mpl.colormaps['Blues']
    color_blue = cmap_blue(np.linspace(0.1, 0.9, 7))
    left_selected = 0
    right_selected = 1

    colors = ['tab:blue', 'tab:orange']

    fig_corr, ax_corr = plt.subplots(nrows=3, ncols=1, sharex='all')
    fig, ax = plt.subplots(nrows=2, ncols=len(entries), sharex='col')
    ct = 0
    for key in entries:
        stim =key[-1]
        speed = key[0]
        microsaccade = key[1]
        log = results[key][0]


        schedule = log.arr('schedule').flatten()

        t_left_right = []
        t_left = []
        t_right = []

        for rot in range(2):
            win = time_window_slice(log.arr('time'), schedule[rot*2], schedule[rot*2 +1])
            left_cart_output = np.mean(log.arr('left_cartOutput')[win, left_selected, :3], axis=-1)
            right_cart_output = np.mean(log.arr('right_cartOutput')[win, right_selected, :3], axis=-1)

            correlation = signal.correlate(left_cart_output, right_cart_output,  mode="full")
            lags_t = signal.correlation_lags(left_cart_output.size, right_cart_output.size, mode="full")
            t_left_right.append(lags_t[np.argmax(correlation)] )

            correlation = signal.correlate(log.arr('left_output')[win, 0, 4], log.arr('left_output')[win, 1, 4], mode="full")
            lags_t = signal.correlation_lags(log.arr('left_output')[win, 0, 4].size, log.arr('left_output')[win, 1, 4].size, mode="full")
            t_left.append(lags_t[np.argmax(correlation)] )

            correlation = signal.correlate(log.arr('right_output')[win, 0, 4], log.arr('right_output')[win, 1, 4], mode="full")
            lags_t = signal.correlation_lags(log.arr('right_output')[win, 0, 4].size, log.arr('right_output')[win, 1, 4].size, mode="full")
            t_right.append(lags_t[np.argmax(correlation)] )

            if rot ==0:
                ax[rot,ct ].plot(right_cart_output, color='tab:blue')
                ax[rot, ct].plot(left_cart_output, ':', color='tab:orange')
                ax[rot,ct].plot(log.arr('right_output')[win, right_selected, -1], ':', color='tab:blue')

                ax[rot, ct].plot(log.arr('left_output')[win, 0, 4], '--', color='tab:orange')
                ax[rot, ct].plot(log.arr('left_output')[win, 1, 4], color='tab:orange')
            else:
                ax[rot, ct].plot(left_cart_output, color='tab:orange')
                ax[rot, ct].plot(right_cart_output, ':', color='tab:blue')
                #ax[rot, ct].plot(log.arr('left_output')[win, left_selected, -1], color='tab:orange')

                ax[rot, ct].plot(log.arr('right_output')[win, 0, 4], '--', color='tab:blue')
                ax[rot, ct].plot(log.arr('right_output')[win, 1, 4], color='tab:blue')

        ax[0, 0].legend(['right Cart Output', 'left Cart Output', 'left R7, Omm1', 'left R7, Omm2'])
        ax[1, 0].legend(['left Cart Output', 'right Cart Output', 'right R7, Omm1', 'right R7, Omm2'])
        t[key] = ( t_left_right,  t_left,  t_right)
        colNr = int(speed / 150) + 2 * int(stim == 'Pin')

        ax_corr[0].plot(np.asarray([colNr-0.1, colNr-0.1]), abs(np.asarray(t_left_right)), color= colors[int(microsaccade)], marker='x' , markersize=8)
        ax_corr[1].plot(np.asarray([colNr-0.1, colNr-0.1]), abs(np.asarray(t_left)), color= colors[int(microsaccade)], marker='x', markersize=8)
        ax_corr[2].plot(np.asarray([colNr - 0.1, colNr - 0.1]), abs(np.asarray(t_right)),
                        color=colors[int(microsaccade)], marker='x', markersize=8)

        ct = ct + 1
    ax_corr[-1].set_xticks([0, 1, 2, 3])
    ax_corr[-1].set_xticklabels(['Dot, Speed=50', 'Dot, Speed=150', 'Pin, Speed=50', 'Pin, Speed=150'])

    #ax_corr[colNr].set_title(key)

    ax_corr[0].legend(['clockwise, Mov.Off', 'counterclockwise, Mov.Off', 'clockwise, Mov.On', 'counterclockwise, Mov.On'])
    ax_corr[0].set_ylabel('Time lag (frames')

    return t

if __name__ == '__main__':

    if LOAD_DATA:
        s_in =''
        filnames = []
        results: Results = {}
        # while s_in != 'x':
        #     s_in = input("Enter filename(s), x to stop:")
        #     filnames.append(s_in)
        filnames = ['blackArena_DOT_sp=50.0_Ms=False.npz', 'blackArena_DOT_sp=50.0_Ms=True.npz',
                    'blackArena_DOT_sp=150.0_Ms=False.npz', 'blackArena_DOT_sp=150.0_Ms=True.npz',
                    'blackArena_Pin_sp=50.0_Ms=False.npz', 'blackArena_Pin_sp=50.0_Ms=True.npz',
                    'blackArena_Pin_sp=150.0_Ms=False.npz',  'blackArena_Pin_sp=150.0_Ms=True.npz'
                    ]

        for fn in range(len(filnames)):
            filename = PATH_DAT /filnames[fn]
            if filename.is_file():
                data = np.load(filename)

                log = RunLog()
                log.time = data['time'].tolist()
                log.rot_angle = data['rot_angle'].tolist()
                log.rotation_sign = data['rot_sign'].tolist()
                log.left_flow = data['left_flow'].tolist()
                log.right_flow = data['right_flow'].tolist()
                log.torque = data['torque'].tolist()
                log.left_output = data['left_output'].tolist()
                log.right_output = data['right_output'].tolist()
                log.right_disp = data['right_disp'].tolist()
                log.left_disp = data['left_disp'].tolist()
                log.right_cartOutput = data['right_cartOutput'].tolist()
                log.left_cartOutput = data['left_cartOutput'].tolist()
                log.schedule = data['schedule'].tolist()
                key = data['key']
                results[(float(key[0]), bool(key[1]), str(key[2]))] = [log]
                print(f'file {s_in} loaded.')
            else:
                print('Not a file, try again')
                break

    else:
        distances = np.asarray([56, 58, 60, 62, 64])/1000
        #np.linspace(-4, 24, 8)/1000
        #np.asarray([-2, -1, 0, 1, 2])/1000

        results = {}
        for d in distances:
            PNAS_CUP_RADIUS_M = 25/1000 +d

            scenes = make_scenes(EXPERIMENT)
            # scene_pin, scene_dot

            model = make_drosophila_model()

           #for pupil_drive in [0.0]: #[0.0, 0.5, 1.0]: # dark-adapted, light-adapted, half-way

            pupil_drive = 1.0
            for curr_scene in range(len(scenes)):
                stim = list(STIMULUS_POS_DEG.keys())[curr_scene]
                scene = scenes[curr_scene]
                res = run_all_trials(scene, model, stim, pupil_drive)
                for k in range(len(list(res.keys()))):
                    newkey = list(res.keys())[k] + (PNAS_CUP_RADIUS_M*1000,)
                    results[newkey] = res[ list(res.keys())[k] ][0]
                 #.update(res)

        print('All done')

    # name = f'blackArena_rcOut'
    # plot_rcOutputs(results, name)

    # name = f'blackBckgr_2Dots_outputsVsAngle'
    # plot_rcOutVsAngle(results, name)

    name = FILENAME + f'outputsVsAngle_d{distances[0]}-{distances[-1]}'
    fname = PATH_FIG / name
    subplot_keys = [3]
    key_names = ['speed', 'microsaccade', 'stim', 'distance']
    plot_outputs(results, fname, subplot_keys, left_selected=0, right_selected=0, rc_channel=-1, key_names=key_names)


    # Juusola-style single-pair depth estimate (commented, kept for reference, see
    # bottom of file): t_lag = estimate_depth(results)

    # Depth-correlated lag-ratio estimate (parallel vs. crossing receptor pairs).
    # Needs the model's eye geometry to pick the receptor pair; cheap to (re)build
    # even when LOAD_DATA=True since this only loads the scaffold, no rendering.
    depth_model = make_drosophila_model() if 'model' not in dir() else model
    depth_pair = select_depth_receptor_pairs(depth_model)
    depth_estimates = estimate_depth_ratio(results, depth_pair)

    name = FILENAME + '_depthRatio'
    fname = PATH_FIG / name
    plot_depth_ratio(depth_estimates, name)

    name = f'Flow_drive_{0.5}'
    plot_flow_comp(results, name)




# def estimate_depth(results, model):
#     ###  depth via juusola method:
#     model.interommatidial_angles_rad
#     model._buf['focal_um']

# convergenceAngleEyes = np.deg2rad(90) - paramsCamLeft['viewingAngle_va']
# k = paramsCamRight['camera_origin'][0] - paramsCamLeft['camera_origin'][0]
# f = paramsCamLeft['fo(img_right - img_left)cal_length']

# interommatidialAngle = paramsRecept['interommatidialAngle'][int(np.ceil(paramsRecept['nrReceptors']/2)):]

# nextAngle = np.roll(interommatidialAngle,-1)
# nextAngle[-1] =  interommatidialAngle[-1]
# interommatidialAngle = abs(interommatidialAngle - nextAngle)
# interommatidialAngle[-1] = np.deg2rad(90) -  paramsRecept['interommatidialAngle'][int(np.ceil(paramsRecept['nrReceptors']/2))]
# interommatidialAngle = np.hstack([np.flip(interommatidialAngle),interommatidialAngle])

# l = np.zeros(paramsRecept['nrReceptors'])
# activeRc_staticRight = np.nonzero(RF_output_static_rightCam)
# activeRc_staticLeft = np.nonzero(RF_output_static_leftCam)


# estimDepthStatic_juusola = np.zeros(len(np.unique(activeRc_staticRight[1])))

# rcNrStereo = min(len(np.unique(activeRc_staticRight[1]))-1, len(np.unique(activeRc_staticLeft[1]))-1)


# minLag_rightCam = np.zeros(paramsRecept['nrReceptors'])
# minLag_rightCam_mov = np.zeros(paramsRecept['nrReceptors'])
# minLag_rightCam[:] = np.nan
# minLag_rightCam_mov[:] = np.nan
# depth4Rc_static = np.zeros((paramsRecept['nrReceptors'],2))
# depth4Rc_static[:] = np.nan
# depth4Rc_moving = np.zeros((paramsRecept['nrReceptors'],2))
# depth4Rc_moving[:] = np.nan


# for rc in range(paramsRecept['nrReceptors']):


#     RcRight_signal = RF_output_static_rightCam[:,rc]

#     currRc_right = np.unique(activeRc_staticRight[1])[rc]
#     nextRc_right = currRc_right+1

#     equivRc_left =  np.unique(activeRc_staticLeft[1])[rc]
#     nextRc_left = equivRc_left+1


#     RcRight_signal = RF_output_static_rightCam[:,currRc_right]
#     nextRcRight_signal = RF_output_static_rightCam[:,nextRc_right]
#     correspondingRcLeft_signal = RF_output_static_leftCam[:,equivRc_left]
#     nextRcLeft_signal = RF_output_static_leftCam[:,nextRc_left]

#     correlation = signal.correlate(correspondingRcLeft_signal, RcRight_signal, mode="full")
#     lags_t = signal.correlation_lags(RcRight_signal.size, correspondingRcLeft_signal.size,  mode="full")
#     t = lags_t[np.argmax(correlation)]

#     correlation_tc = signal.correlate(correspondingRcLeft_signal, nextRcLeft_signal, mode="full")
#     lags_tc = signal.correlation_lags(correspondingRcLeft_signal.size, nextRcLeft_signal.size,  mode="full")
#     t_c = lags_tc[np.argmax(correlation)]


#     l[rc] = f/np.sin(paramsRecept['interommatidialAngle'][rc]) #interommatidialAngle[rc])
#     z_f = np.tan(convergenceAngleEyes)*k/2
#     z_r = interommatidialAngle[rc]*l[rc]/t_c *t *np.tan(convergenceAngleEyes)/2
#     estimDepthStatic_juusola[rc] =  z_f + z_r

#     #(k- interommatidialAngle[rc]*f*t/t_c)/(2*np.tan(convergenceAngleEyes)+interommatidialAngle[rc]*t/t_c)