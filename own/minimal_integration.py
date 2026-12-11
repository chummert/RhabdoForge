from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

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
from rhabdoforge.geometry.spherical import cartesian_to_spherical

from rhabdoforge.geometry.spherical import sphere_to_stereo
from rhabdoforge.utils import infer_name, norm_rms

from rhabdoforge.types import WORLD_FORWARD
from rhabdoforge.compound_eyes.rhabdomeres import drosophila_bundle

from rhabdoforge.compound_eyes.helpers.resampling import plot_flyvis_frame, flyvis_lattice, _hex_to_xy, flyvis_hex_uv, ContinuousResampler, DiscreteResampler, Resampler, SamplingGrid

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from rhabdoforge.types import ReferenceFrame
    from rhabdoforge.compound_eyes.views import BaseView
    from rhabdoforge.compound_eyes.helpers import SignalView


logger = logging.getLogger(__name__)




if __name__ == "__main__":

    SAMPLES_PER_RHABDOMERE = 64
    HEADLESS = False
    BATCH_SIZE = 1000

    context = get_context()

    scene = Scene(background_color=[0.45, 0.6, 0.7])

    # example_obj = Path().home() / 'Desktop/gapArray.obj'
    # scene.load(example_obj)

    # Add a sky
    scene.add_sky('assets/textures/kloppenheim_05_4k.exr')  # from https://polyhaven.com/a/kloppenheim_05

    # Create a point cloud asset from a file
    # seville = Asset.from_file(name='seville', file_path='assets/seville_filtered.ply')
    # scene.add_instance(seville)

    fn_gapArray = 'gapArray15to45_wPath'  # 'gapArray_withMotionpath'
    pathData = Path().home() / 'Programming/blender/'

    ## load gap array
    objFile = fn_gapArray + '.obj'
    example_obj = pathData / objFile
    scene.load(example_obj)

    npzFile = fn_gapArray + '.npz'
    gapData = np.load(pathData / npzFile)
    gap_width_inOrder = np.arange(6)  # gapData['gap_lengths']
    gap_xPos = gapData['gaps_startPos']

    scaffold_file = 'assets/drosophila_scaffold.npz'

    model = Model.from_file(
        scaffold_file,
        bundle=drosophila_bundle(),
        acceptance=WaveguideAcceptance(),
        neural_superposition=True,
    )
    model.scale(1e-6)

    agent = Agent(position=(0.0, 0.0, 4.0))

    # Setup the renderer
    renderer = Renderer(
        model=model, scene=scene, agent=agent,
        nb_samples=SAMPLES_PER_RHABDOMERE,
        time_dithering=True,
        randomness_mode=RandomnessMode.Halton,
        sampling_mode=SamplingMode.Waveguide if USE_DROSO_MODEL else SamplingMode.Gaussian,
        enable_microsaccades=True if USE_DROSO_MODEL else False,
        enable_direct=True, enable_shadows=True, enable_ambient=True,
        track_history=True,   # history tracking is disk-backed (avoids blowing up RAM on long headless runs)
    )

    # Extract curve coords from the .obj file
    # TODO: This should be done internally by the scene's loader
    nurbs = extract_obj_curves(example_obj)
    curve_coords = nurbs['Fly_Path']

    # Instantiate a Curve and a Trajectory
    curve = Curve(curve_coords)
    agent_path = Trajectory(curve, speed=1.5, loop=True)

    context.time_step = 1 / 50.0
    all_data = []
    agent.follow(agent_path, dt=context.dt, align=True)
    if HEADLESS:
        for dt in context.run_headless(BATCH_SIZE):

            # Move the agent forward at 0.5 m/s and yaw at 25 deg/s
            #agent.translate(agent.forward * 1.5 * dt).rotate(yaw=25.0 * dt, degrees=True)
            agent.follow(agent_path, dt=context.dt, align=True)

            # Render one biological step
            output = renderer.step()

            # If the return value is not None, it's a valid chunk of data (either a single frame or a full batch)
            if output is not None:
                all_data.append(output.peripheral_signal.colours)
    else:
        while context.run_interactive():
            context.input()  # processes inputs from keyboard / gamepad etc (optional)

            # agent.translate(agent.forward * 1.5 * context.dt)
            # agent.follow(agent_path, dt=context.dt, align=True)

            # Render one biological step
            output = renderer.step()

            context.display()  # displays to the viewport (also optional)

            all_data.append(output.peripheral_signal.colours)

    # Grab the final partial batch (if running in async, when renderer created with batch_size > 1)
    final_batch = renderer.flush()
    if final_batch:
       all_data.append(final_batch.peripheral_signal.colours)
    #full_dataset = VisualOutput.from_history(all_data)
    #print(f"Final concatenated dataset shape: {full_dataset.shape}")

    context.free()

    # Define a target (e.g. FlyVis)
    extent = 15
    target = flyvis_lattice(extent=extent)

    # Extract a FOV cone from the full model for instance (both eyes)
    # We query a 45-degree cone looking straight forward
    forward_fov = model.query_cone(center_direction=WORLD_FORWARD, angle=45.0, degrees=True)
    ## remap one eye (right)
    rightLoooking = np.round(np.mean(model.right_ommatidia.directions, axis=0),3)
    forward_fov = model.query_cone(center_direction=rightLoooking, angle=60.0, degrees=True)

    # Create the remapper from this view
    # We use k=1 and a small sigma for Gaussian blur only to smooth the overlapping L/R ommatidia
    remap = forward_fov.remapper(target, k=1, method='topology')

    # Grab the signal and remap
    # We can just pass the full signal array, the mapper will safely extract only the FOV indices
    full_signal = (output.peripheral_signal.colours)
    signal_remapped = remap(full_signal, sigma=0.1)       # sigma should ideally be the IOA

    # Plot
    plot_flyvis_frame(signal_remapped, extent=extent)
    output.plot(pathway='all')


    # to obtain (n_sequences, n_frames, 1, receptors.hexals)

    signal_remapped = np.zeros((len(all_data), 721))
    for frame in range(len(all_data)):
        full_signal = (all_data[frame])
        signal_remapped[frame,:] = np.mean(remap(full_signal, sigma=0.1), axis=1)

    sequencesNr = int(signal_remapped.shape[0] / 20)
    signal_remapped = signal_remapped[None, None]
    signal_remapped = np.transpose(signal_remapped, (0, 2, 1, 3))
    # signal_remapped = signal_remapped.reshape(sequencesNr, 20, 1, 721)

    print(f'remapped outputshape: {signal_remapped.shape}, all data: {all_data[0].shape}')

    # animation = animations.HexScatter(signal_remapped, vmin=0, vmax=1)
    # animation.animate_in_notebook()
    signal_remapped = signal_remapped[:, 0:2000, :, :]

    class RhabdoStimulus(SequenceDataset):
        t_pre = 0.5
        t_post = 0.5
        n_sequences = None
        augment = False

        def __init__(self, data: np.ndarray, dt: float):
            # data: (n_sequences, n_frames, 1, receptors.hexals)
            self.dt = dt
            self.original_framerate = 1 / dt  # frames already spaced at dt, no resampling needed
            self.sequences = torch.tensor(data).float()
            self.n_sequences = self.sequences.shape[0]
            self.arg_df = pd.DataFrame({"sequence_idx": np.arange(self.n_sequences)})

        def get_item(self, key):
            sequence = self.sequences[key]
            resample = self.get_temporal_sample_indices(sequence.shape[0], sequence.shape[0])
            return sequence[resample]


    data = RhabdoStimulus(signal_remapped, dt=context.time_step)
    movie_input = data[0]

    network_view = flyvis.NetworkView(flyvis.results_dir / "flow/0000/000")
    network = network_view.init_network()

    stationary_state = network.fade_in_state(1.0, data.dt, movie_input[[0]])
    responses = network.simulate(movie_input[None], data.dt, initial_state=stationary_state).cpu()

    responses = LayerActivity(responses, network.connectome, keepref=True)

    cell_type = "C2"
    c2_all_hexals = responses["C2"]  # all C2 cells across the hex lattice, shape (1, n_frames, n_hexals)
    c2_central = responses.central["C2"]



    # %%
    # anim = animations.StimulusResponse(movie_input[None], responses[cell_type][:, :, None])
    # anim.animate_in_notebook(frames=np.arange(anim.frames)[::2])

    n_frames = movie_input.shape[0]
    time = np.arange(0, n_frames * context.time_step, data.dt)
    # %%
    #fig, ax = plt_utils.init_plot([1, 4], fontsize=5)
    fig, axes = plt.subplots(3, 1)
    for rc in range(6):
        axes[0].plot(time, responses[f"R{rc+1}"].squeeze())

    axes[0].set_ylabel(f"R{rc+1} response (a.u.)", fontsize=5)

    axes[1].plot(time, responses.central["L2"].squeeze())
    axes[2].plot(time, responses.central[cell_type].squeeze())
    axes[2].set_xlabel("time in s", fontsize=5)
    axes[1].set_ylabel("central L2 response (a.u.)", fontsize=5)
    axes[2].set_ylabel("central C2 response (a.u.)", fontsize=5)

    plt.show()
