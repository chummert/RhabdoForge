'''
Script to run gap crossing experiment
- simulation of visual input for gap crossing environment with rhabdoforge (or load data)
- simulate flyvis responses (pretrained model)
'''
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import polars as pl
import json

from contourpy.util.data import simple
from cv2.version import headless

from examples.dynamics_POC import DISTANCE
from rhabdoforge.engine import get_context, Agent, Scene, Asset
from rhabdoforge.engine.meshes import CUBE_VERTICES, CUBE_INDICES
from rhabdoforge.engine.movement import Curve, Trajectory, extract_obj_curves
from rhabdoforge.compound_eyes import Model
from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle, honeybee_bundle
from rhabdoforge.compound_eyes.helpers.waveguide import WaveguideAcceptance
from rhabdoforge.renderers import Renderer
from rhabdoforge.interactive.debug import DebugBox, AxesGizmo
from rhabdoforge.renderers.helpers import VisualOutput
from rhabdoforge.types import RandomnessMode, SamplingMode
from rhabdoforge.engine.meshes import plane_geom

SAVE_EXPERIMENT = False
LOAD_EXPERIMENT = False
SIMULATE_MODEL_RESPONSE = True
ENABLE_DYNAMICS = True ## microsaccades
GAP_ARRAY_FILE = '' #'gapArray1to5_wPath'
NUM_FLIGHTS = 1
OUTPUT_DIR = Path('datasets')
FOLLOW_PATH = False
HEADLESS = False

## ToDo
# save mmep numpy to disk, monitor swap and CPU RAM in system monitor
# also fly path needs to be higher (z=5.2-5.3)
def save_take(rows: list, layout: dict, meta: dict) -> None:

    if not rows:
        print('[record] nothing to save (empty take)')
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    stem = f"{meta['environment']}_{datetime.now():%Y%m%d_%H%M%S}"
    # output_per_cartridge
    df = pl.DataFrame(rows).with_columns(pl.col('output_per_cartridge').cast(pl.List(pl.Float32)))
    df.write_parquet(OUTPUT_DIR / f'{stem}.parquet')

    np.savez(OUTPUT_DIR / f'{stem}_layout.npz', **layout)

    with open(OUTPUT_DIR / f'{stem}_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)

    print(f'[record] saved {len(rows)} frames -> {stem}.parquet')

def make_bar(BAR_LENGTH, BAR_thickness, DISTANCE):
        """Build the white horizontal bar for a given angular separation (deg)."""

        bars_lum = np.ones((32, 32), dtype=np.uint8) * 255

        v0 = [-BAR_LENGTH / 2, - BAR_thickness / 2, DISTANCE]
        v1 = [-BAR_LENGTH / 2, + BAR_thickness / 2, DISTANCE]
        v2 = [+BAR_LENGTH / 2, + BAR_thickness / 2, DISTANCE]
        v3 = [+BAR_LENGTH / 2, - BAR_thickness / 2, DISTANCE]
        verts, uv, faces = plane_geom(v0, v1, v2, v3)
        bar = Asset.from_arrays(name=f'bar', vertices=verts, faces=faces, uv_coords=uv, texture=bars_lum)

        return bar

def makeFlyPath(NUM_FLIGHTS, gapArrayDims, gaps_endPos):
        flightPath = []
        flight_xCoords = np.linspace(gapArrayDims[0, 0], gaps_endPos[-1], len(gaps_endPos))
        assayWidth = abs(gapArrayDims[0, 1]) + gapArrayDims[1, 1]
        flight_yCoords = gapArrayDims[0, 1] + gapArrayDims[1, 1] * np.ones(len(flight_xCoords))
        flight_zCoords = gapArrayDims[0, 2] * np.ones(len(flight_xCoords))
        curve = Curve(np.stack([flight_xCoords, flight_zCoords, flight_yCoords], axis=1))
        for fl in range(NUM_FLIGHTS):
            flightPath.append(Trajectory(curve, speed=2.5 + (fl / 2), loop=False))
        return flightPath

if __name__ == "__main__":


    SAMPLES_PER_RHABDOMERE = 64

    BATCH_SIZE = 1000

    ## Make scene
    scene = Scene(background_color=[0.45, 0.6, 0.7])

    # Add a sky
    scene.add_sky('assets/textures/kloppenheim_05_4k.exr')  # from https://polyhaven.com/a/kloppenheim_05

    pathData = Path().home() / 'Programming/blender/'

    ## load scene
    if GAP_ARRAY_FILE=='':
        scene = Scene(background_color=[0.2, 0.2, 0.2])
        DISTANCE = 5.0
        Bar_len = 10.0
        bar_thickness = 4.0
        bar = make_bar(Bar_len, bar_thickness, DISTANCE)

        arenaDims = np.asarray([[0, -Bar_len/2, 0], [0, Bar_len/2, 0],[DISTANCE, -Bar_len/2, 0], [DISTANCE, Bar_len/2, 0]])

        flight_Paths = makeFlyPath(NUM_FLIGHTS, arenaDims, [0.0, DISTANCE])
        cvPoints = flight_Paths[0].curve.points

        scene.add_instance(bar)
    else:

        objFile = GAP_ARRAY_FILE + '.obj'
        example_obj = pathData / objFile
        scene.load(example_obj)

        npzFile = GAP_ARRAY_FILE + '.npz'
        gapData = np.load(pathData / npzFile)
        gap_width_inOrder =  gapData['gap_lengths']
        gap_xPos = gapData['gaps_startPos']
        NrGaps = gapData['NrGaps']
        gapArrayDims = gapData['gapArrayDims']
        gaps_endPos = gapData['gaps_endPos']

        flight_Paths = makeFlyPath(NUM_FLIGHTS, gapArrayDims, gaps_endPos)
        cvPoints = flight_Paths[0].curve.points

    # # Extract curve coords from the .obj file
    # nurbs = extract_obj_curves(example_obj)
    # curve_coords = nurbs['Fly_Path']
    #
    # # Instantiate a Curve and a Trajectory
    # curve = Curve(curve_coords)
    # agent_path = Trajectory(curve, speed=1.5, loop=True)

    ## make eye model
    scaffold_file = 'assets/drosophila_scaffold.npz'

    model = Model.from_file(
        scaffold_file,
        bundle=drosophila_bundle(),
        acceptance=WaveguideAcceptance(),
        neural_superposition=True,
    )
    model.scale(1e-6)

    startPos = tuple(np.asarray(cvPoints[0, :], dtype=float))
    agent = Agent(position=startPos)

    # Setup the renderer

    renderer = Renderer(
        model=model, scene=scene, agent=agent,
        nb_samples=SAMPLES_PER_RHABDOMERE,
        time_dithering=True,
        randomness_mode=RandomnessMode.Halton,
        sampling_mode=SamplingMode.Waveguide,
        enable_microsaccades=ENABLE_DYNAMICS,
        enable_direct=True, enable_shadows=True, enable_ambient=True,
        track_history=True
    )

    cart = model.ommatidia.cartridges
    N, R = model.shape
    layout = {
        'N': N,
        'R': R,
        'azimuth': np.asarray(cart.rhabdomere_azimuth, dtype=np.float32),      # (N, R) rad
        'elevation': np.asarray(cart.rhabdomere_elevation, dtype=np.float32),  # (N, R) rad
    }

    ENVIRONMENT = GAP_ARRAY_FILE
    meta = {
        'environment': ENVIRONMENT,
        'dynamics_enabled': ENABLE_DYNAMICS,
        'pupil_drive': renderer.pupil_drive,
        'nb_samples_per_rhabdomere': SAMPLES_PER_RHABDOMERE,
        'sampling_mode': 'Waveguide',
        'model_scale': 1e-6,
        'visual_output_channels': ['R', 'G', 'B', 'gain'],
        'visual_output_shape': [N, R, 4],
    }

    context = get_context()
    context.time_step = 1 / 50.0

    def run_simulation(context, agent, renderer, simParams):
        visual_output = []
        agent_pos = []
        agent_gaze = []
        tp = []

        if simParams['headless']:
            for dt in context.run_headless(BATCH_SIZE):

                # Move the agent forward at 0.5 m/s and yaw at 25 deg/s
                #agent.translate(agent.forward * 1.5 * dt).rotate(yaw=25.0 * dt, degrees=True)
                agent.follow(agent_path, dt=context.dt, align=True)

                # Render one biological step
                output = renderer.step()

                # # If the return value is not None, it's a valid chunk of data (either a single frame or a full batch)
                if output is not None:
                    tp.append(context.total_time)
                    visual_output.append( output)
                    agent_pos.append(agent.position)
                    agent_gaze.append(agent.forward)
                #     tp.append(context.total_time)

                if agent_path.is_finished:
                    break
        elif simParams['follow_path']:
            while context.run_interactive():

                agent.follow(agent_path, dt=context.dt, align=True)

                # Render one biological step
                output = renderer.step()
                if output is not None:
                    tp.append(context.total_time)
                    visual_output.append( output)
                    agent_pos.append(agent.position)
                    agent_gaze.append(agent.forward)

                context.display()  # displays to the viewport (also optional)

                if agent_path.is_finished:
                    break
        else:
            ## for visual inspection
            while context.run_interactive():
                context.input()

                # Render one biological step
                output = renderer.step()
                if output is not None:
                    tp.append(context.total_time)
                    visual_output.append( output)
                    agent_pos.append(agent.position)
                    agent_gaze.append(agent.forward)

                context.display()

        final_batch = renderer.flush()
        visual_output = renderer.history
        all_data = {'output': visual_output, 'pos': agent_pos, 'gaze': agent_gaze, 't': tp}
        return all_data

    simParams = {'follow_path': FOLLOW_PATH, 'headless': HEADLESS, 'batch_size': BATCH_SIZE, 'save_experiment': SAVE_EXPERIMENT }
    for fl in range(NUM_FLIGHTS):
        agent_path = flight_Paths[fl]

        all_data = run_simulation(context, agent, renderer, simParams)

    context.free()

    if SAVE_EXPERIMENT:
        print(f'Saving ({len(all_data)} frames)')
        save_take(all_data['output'], layout, meta)



    '''analysis'''

    visual_output = all_data['output']
from gap_analysis import (
    frames_to_arrays, reduce_output, segment_gaps,
    pick_ommatidia_by_direction, plot_gap_responses, plot_width_tuning,
)
## extract visual data for just gaps:
# plot visual outputs (per cartridge) for bunch of ommatidia in one eye, aligned with gap start (until end of gap)


#frames = frames_to_arrays(all_data['output'].peripheral_signal.colours, meta)
# resp = reduce_output(all_data['output'].peripheral_signal, channel="lum", rhabdomere="mean")

# segs = segment_gaps(all_data['output'].peripheral_signal, gap_xPos, gaps_endPos, gap_width_inOrder, pad_s=0.2)

# oms = pick_ommatidia_by_direction(
#     layout, azimuth_deg=[0, 30, 60, 90, 120], elevation_deg=0.0,
#     candidates=id_right,
# )

# plot_gap_responses(segs, resp, selected_omm.omm_indices, layout, align="time")
# plot_width_tuning(segs, resp, selected_omm.omm_indices, stat="ptp")
# plt.show()



if SIMULATE_MODEL_RESPONSE:
    ## flyvis imports
    import torch
    import flyvis
    from typing import List
    from tqdm import tqdm
    import pandas as pd

    from flyvis import connectome_file
    from flyvis import ConnectomeFromAvgFilters, ConnectomeView
    from flyvis.analysis import animations
    from flyvis.analysis.visualization import plt_utils, plots

    from datamate import root, Directory

    from flyvis.utils.dataset_utils import load_moving_mnist
    from flyvis.datasets.datasets import SequenceDataset
    from flyvis.utils.activity_utils import LayerActivity

    ## for resampling
    import logging
    from abc import ABC, abstractmethod
    from dataclasses import dataclass, field, replace
    from typing import TYPE_CHECKING, Optional, Sequence, Union
    import numpy as np
    from numpy.typing import ArrayLike
    from scipy.spatial import cKDTree
    from scipy.ndimage import map_coordinates
    from rhabdoforge.geometry.spherical import cartesian_to_spherical, spherical_to_cartesian

    from rhabdoforge.geometry.spherical import sphere_to_stereo
    from rhabdoforge.utils import infer_name, norm_rms

    from rhabdoforge.types import WORLD_FORWARD
    from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle

    from rhabdoforge.compound_eyes.helpers.resampling import plot_flyvis_frame, flyvis_lattice, _hex_to_xy, \
        flyvis_hex_uv, ContinuousResampler, DiscreteResampler, Resampler, SamplingGrid

    if TYPE_CHECKING:
        from matplotlib.axes import Axes
        from rhabdoforge.types import ReferenceFrame
        from rhabdoforge.compound_eyes.views import BaseView
        from rhabdoforge.compound_eyes.helpers import SignalView

    logger = logging.getLogger(__name__)


    network_view = flyvis.NetworkView(flyvis.results_dir / "flow/0000/000")
    network = network_view.init_network()

    # get positions of receptors
    nodes = network.connectome.nodes
    u, v = nodes.u[:], nodes.v[:]
    idx_R1 = network.stimulus.layer_index['R1']
    uv_order = np.asarray(list(zip(u[idx_R1].ravel(), v[idx_R1].ravel())))
    xy = _hex_to_xy(uv_order)
    target_xy = SamplingGrid.from_positions2d(
        xy,
        name=f'flyvis(extent={15})',
        flip_x=0,
        flip_y=0,
        swap_xy=0,
    )

    # # plot  for R1 - R8
    # values = np.arange(721)
    # fig, ax = plt.subplots(nrows=8, ncols=3, figsize=(10, 5))
    # for i in range(8):
    #     rc = f'R{i+1}'
    #     idx_R1 = network.stimulus.layer_index[rc]
    #     uv_order = np.asarray(list(zip(u[idx_R1].ravel(), v[idx_R1].ravel())))
    #     xy = _hex_to_xy(uv_order)
    #     target_xy = SamplingGrid.from_positions2d(
    #         xy,
    #         name=f'flyvis(extent={15})',
    #         flip_x=0,
    #         flip_y=0,
    #         swap_xy=0,
    #     )
    #     xy_flyvisTarget = target_xy.positions2d
    #
    #     ax[i, 0].scatter(uv_order[:, 0], uv_order[:, 1], c=values, cmap='viridis')
    #     ax[i, 1].scatter(xy[:, 0], xy[:, 1], c=values, cmap='viridis')
    #     ax[i, 2].scatter(xy_flyvisTarget[:, 0], xy_flyvisTarget[:, 1], c=values, cmap='viridis')
    #     ax[i, 1].title.set_text(rc)
    #
    #     ax[i, 2].set_title('Target')
    # ax[7,0].set_ylabel('u')
    # ax[7,0].set_ylabel('v')
    # ax[7,1].set_xlabel('x')
    # ax[7, 1].set_ylabel('y')


    id_right = model.right_ommatidia
    rightLoooking = np.round(np.mean(model.right_ommatidia.directions, axis=0), 3)
    selected_omm = model.query_cone(center_direction=rightLoooking, angle=100.0, degrees=True)  # angle=60.0


    # --- 1. One eye only. flyvis's 721-hexal grid models a single eye, not both. ---

    az = model.right_ommatidia.azimuth #layout['azimuth'][id_right]  # (n_eye, R)
    el = model.right_ommatidia.elevation # layout['elevation'][id_right]  # (n_eye, R)

    # representative direction per cartridge: mean across its R rhabdomeres
    cart_dirs = spherical_to_cartesian(az, el) #.mean(axis=1)  # (n_eye, 3) - check az/el argument order

    cart_grid = SamplingGrid.from_directions(list(cart_dirs), index=id_right.indices)
    xy_target = cart_grid.positions2d
    values = np.arange(xy_target.shape[0])

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(5, 5))
    ax[0, 0].scatter(az, el, c=values, cmap='viridis')
    ax[0, 1].scatter(xy_target[:, 0], xy_target[:, 1], c=values, cmap='viridis')
    ax[0, 0].title.set_text('rhabdoforge target (right eye)')
    ax[0, 0].set_ylabel('az')
    ax[0, 0].set_ylabel('el')
    ax[0, 1].set_xlabel('X')
    ax[0, 1].set_ylabel('Y')

    #cart_grid = SamplingGrid.from_model(visual_output.per_cartridge, index=id_right, name="rhabdoforge_cartridges")


    # --- 3. One topology fit, reused for every receptor type ---
    remap = DiscreteResampler(source=cart_grid, target=target_xy, k=1, method="topology")
    print(f"coverage: {remap.coverage:.1%}")  # sanity check: should be reasonably high with 1962 source cartridges

    # --- 4. Apply the same mapping to each receptor type's signal ---
    # receptor_signal: (n_frames, N, R) - a per-type reduction of your (n_frames,N,R,4) output, NOT averaged over R
    tp = 200
    r1to7 = np.stack(
        [remap(visual_output.per_rhabdomere(r)[:tp,:,:], sigma=0.1) for r in
        range(7)],
        axis=-2,
    )
    # visual_output.per_cartridge[0,:,r,:]

    R8 = remap(visual_output.per_rhabdomere(-1)[:tp,:,:], sigma=0.1)
    rc_remapped = np.concatenate((r1to7, R8[:, :, np.newaxis, :]), axis=2)

    for rc in range(7):
        plot_flyvis_frame(rc_remapped[10,:,rc,:], extent=15)
    rc_meanRGB = np.mean(np.transpose(rc_remapped, (0, 2, 1, 3)), axis=-1)
    x = torch.as_tensor(rc_meanRGB[None]).float()  # (1, n_frames, n_types, 721) for add_input

    network.stimulus.zero(x.shape[0], x.shape[1])
    network.stimulus.add_input(x)
    dt = context.dt

    initial_state = network.steady_state(1.0, dt, batch_size=x.shape[0])
    resp = network(network.stimulus(), dt, state=initial_state).cpu()
    responses = LayerActivity(resp, network.connectome, keepref=True)
    R2_central = responses.central["R2"]

    n_frames = tp #movie_input.shape[0]
    time = np.arange(0, n_frames * dt, dt)
    #time = np.arange(0, R2_central.squeeze().shape[0] * dt, dt)
    plt.plot(time, R2_central.squeeze())
    plt.xlabel("time (s)")
    plt.ylabel("R2 response (a.u.)")

    ###
    # map receptor outputs to flyvis stimulus as connectome layer
    # flyvis.network.stimulus.StimulusProtocol

    # stim = Stimulus(network.connectome, *x.shape[:2])
    # stim.add_input(x)
    # response = network(stim(), dt)





    # ToDo:
    # in Rhabdoforge find Receptor indices being pooled (for each cartridge L_j) peripheral_indices? /per_cartridge?
    # in flyvis: also find connections of receptors projecting to one lamina cell
    # loop through all flyvis lamina cells (start from middle index 0), get ind (u,v) of receptors projecting there, also get index in rhabdgoforge, resort so that:
    # original flyvis order: R1 (Om1?), R2 (Om1?), .. R7 (Om1?), R8 (Om1?), R1 (Om2?), R2 (Om2?), ...
    # original rhabdoforge order: R7/8 (Om1?), R7/8 (Om2?), ..., R1 (Om1)
    # new rhabdoforge order: R1 (Om1), R2 (Om1), ..., R7/8 (Om1), R7/8 (Om1), R1 (Om2), R2 (Om2), ...
