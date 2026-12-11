from typing import TYPE_CHECKING, Optional
import numpy as np
from numpy.typing import ArrayLike
from rhabdoforge.neuromorphic.basic_models import GradientFlowDetector

if TYPE_CHECKING:
    from rhabdoforge.compound_eyes import EyeView
    from rhabdoforge.renderers.helpers import VisualOutput


class OpticFlow2D:
    """
    Per-ommatidium 2D optic-flow estimator (direction + magnitude).

    A single `GradientFlowDetector` only recovers the *normal* flow component
    along the one tangent-plane axis it was built with: `I_x` there is the
    spatial gradient sampled along that fixed baseline (the denominator of
    the Lucas-Kanade ratio `v ~= -I_t / I_x`), not a motion direction - this
    is the classic aperture problem. To recover an actual 2D flow vector per
    ommatidium (as visualised in flyvis's `(dx, dy)` decoder outputs), this
    combines two `GradientFlowDetector`s built on two different (ideally
    near-orthogonal) local probe directions and treats their two scalar
    normal-flow estimates as the components of the local flow vector in that
    basis.

    Args:
        eye (EyeView): The single eye to process.
        direction_a, direction_b (ArrayLike): The two probe directions the
            component detectors are built on. Default to world right/up,
            which (projected into each ommatidium's local tangent plane) span
            the local azimuthal/elevational axes almost everywhere except
            very close to the optical axis' own poles.
        tau_smooth (float): smoothing time constant, shared by both component detectors.
        pooling_k (Optional[int]): shared pooling radius, see `GradientFlowDetector`.
        coordinate (str): 'spherical' or 'cartesian' for direction_a/direction_b.

    `process()` returns an (N, 2) array per ommatidium: the local flow vector
    expressed in the (direction_a, direction_b) basis (not necessarily
    orthonormal in general, but is for the default world right/up probe
    directions away from the poles). `last_vector`/`last_magnitude`/
    `last_angle` give pooled scalar summaries (angle in radians, measured
    from `direction_a` towards `direction_b`), analogous to `last_estimate`
    on the single-axis detectors.
    """

    def __init__(self,
            eye: 'EyeView',
            direction_a: ArrayLike = (1.0, 0.0, 0.0),
            direction_b: ArrayLike = (0.0, 1.0, 0.0),
            tau_smooth: float = 0.05,
            pooling_k: Optional[int] = None,
            coordinate: str = 'cartesian',
        ):
        self.eye = eye
        self.det_a = GradientFlowDetector(
            eye=eye, direction=direction_a, tau_smooth=tau_smooth,
            pooling_k=pooling_k, coordinate=coordinate,
        )
        self.det_b = GradientFlowDetector(
            eye=eye, direction=direction_b, tau_smooth=tau_smooth,
            pooling_k=pooling_k, coordinate=coordinate,
        )

        self.last_vector = np.zeros(2, dtype=np.float32)
        self.last_magnitude = 0.0
        self.last_angle = 0.0

    def process(self, visual_output: 'VisualOutput', dt: float) -> np.ndarray:
        """
        Returns (N, 2) per-ommatidium local flow vectors, in the
        (direction_a, direction_b) basis.
        """
        v_a = self.det_a.process(visual_output, dt)  # (N,) signed normal flow along direction_a
        v_b = self.det_b.process(visual_output, dt)  # (N,) signed normal flow along direction_b

        flow = np.stack([v_a, v_b], axis=-1).astype(np.float32)  # (N, 2)

        # Pooled scalar summary from the two components' smoothed EMA estimates
        # (sign-aware, unlike GradientFlowDetector.last_estimate which is abs()'d).
        den_floor_a = 1e-4 + 0.05 * np.max(self.det_a._den_ema)
        den_floor_b = 1e-4 + 0.05 * np.max(self.det_b._den_ema)
        est_a = -self.det_a._num_ema / (self.det_a._den_ema + den_floor_a)
        est_b = -self.det_b._num_ema / (self.det_b._den_ema + den_floor_b)

        self.last_vector = np.array([est_a, est_b], dtype=np.float32)
        self.last_magnitude = float(np.hypot(est_a, est_b))
        self.last_angle = float(np.arctan2(est_b, est_a))

        return flow


class SignedHassensteinReichardtEMD:
    """
    Copy of `rhabdoforge.neuromorphic.basic_models.HassensteinReichardtEMD`, extended
    with a *signed* pooled estimate (`last_signed_estimate`).

    The original class only exposes `last_estimate = np.median(total_motion)`, which can
    already be signed per-ommatidium (the correlator output isn't abs()'d), so the median
    itself is actually sign-aware - but for stimuli where the per-ommatidium motion sign
    flips across the pooled population (e.g. a bar/grating sweeping across the FOV with
    regions out of phase), the *median* can wash out the net directional bias wanted for a
    single-number torque readout here. `last_signed_estimate` instead uses a
    weights-normalised *mean* of `total_motion` (a magnitude + sign estimate robust to the
    local phase of the grating under each ommatidium, mirroring the EMA strategy used by
    `GradientFlowDetector`), used by the optomotor experiment to drive a per-eye signed flow
    estimate that two eyes' outputs can be meaningfully subtracted/added.

    We keep this as a standalone copy here (rather than modifying basic_models.py) per
    project convention of not touching the shared neuromorphic model file for one-off
    experiment-specific additions.
    """

    def __init__(self,
            eye: 'EyeView',
            direction: ArrayLike,
            tau_delay: float = 0.020,      # 20 ms
            tau_highpass: float = 0.08,    # 80 ms
            tau_signed_smooth: float = 0.05,  # extra smoothing for the signed scalar readout
            pooling_k: Optional[int] = None,
            coordinate='cartesian'
        ):

        self.eye = eye
        self.local_indices = np.arange(len(eye))

        median_ioa = np.median(eye.interommatidial_angles[:, 0])
        self.baseline = max(median_ioa * 2.0, np.radians(1.5))

        if pooling_k is None:
            self.pooling_k = max(1, int(round(self.baseline / median_ioa)))
        else:
            self.pooling_k = max(1, pooling_k)

        self.pool_graph = eye._get_neighbour_graph(k=self.pooling_k)['neighbour_indices']

        target_indices, weights = eye.directed_neighbours(
            direction=direction,
            distance=self.baseline,
            k=1,
            coordinate=coordinate,
            return_weights=True,
            k_search=20
        )
        self.local_targets, _ = eye._to_local(target_indices)

        dirs_self = self.eye.directions
        dirs_target = self.eye.model.directions[target_indices]
        self.delta_phi = np.arccos(np.clip(np.sum(dirs_self * dirs_target, axis=1), -1.0, 1.0))

        self.weights = weights / (self.delta_phi + 1e-4)

        self.tau_delay, self.tau_hp = tau_delay, tau_highpass
        self.tau_signed_smooth = tau_signed_smooth
        self._mean_lum = None
        self.last_estimate = 0.0        # median of per-ommatidium motion (as in the original)
        self.last_signed_estimate = 0.0  # weights-normalised mean, EMA-smoothed (new)
        self._signed_ema = 0.0

        self._delayed_ON_A = None
        self._delayed_ON_B = None
        self._delayed_OFF_A = None
        self._delayed_OFF_B = None

    def process(self, visual_output: 'VisualOutput', dt: float) -> np.ndarray:

        raw_luminance = visual_output.lmc_input[self.eye.indices, :3].mean(axis=-1)
        luminance = np.mean(raw_luminance[self.pool_graph], axis=1)

        alpha_hp = dt / (self.tau_hp + dt)
        if self._mean_lum is None:
            self._mean_lum = luminance.copy()
            return np.zeros(len(self.eye), dtype=np.float32)

        self._mean_lum += alpha_hp * (luminance - self._mean_lum)

        contrast = (luminance - self._mean_lum) / (self._mean_lum + 1e-2)

        signal_ON = np.maximum(contrast, 0.0)
        signal_OFF = np.maximum(-contrast, 0.0)

        A_ON = signal_ON[self.local_indices]
        B_ON = signal_ON[self.local_targets]
        A_OFF = signal_OFF[self.local_indices]
        B_OFF = signal_OFF[self.local_targets]

        alpha_delay = dt / (self.tau_delay + dt)

        if self._delayed_ON_A is None:
            self._delayed_ON_A = A_ON.copy()
            self._delayed_ON_B = B_ON.copy()
            self._delayed_OFF_A = A_OFF.copy()
            self._delayed_OFF_B = B_OFF.copy()
            return np.zeros(len(self.eye), dtype=np.float32)

        self._delayed_ON_A += alpha_delay * (A_ON - self._delayed_ON_A)
        self._delayed_ON_B += alpha_delay * (B_ON - self._delayed_ON_B)
        self._delayed_OFF_A += alpha_delay * (A_OFF - self._delayed_OFF_A)
        self._delayed_OFF_B += alpha_delay * (B_OFF - self._delayed_OFF_B)

        motion_ON = B_ON * self._delayed_ON_A - A_ON * self._delayed_ON_B
        motion_OFF = B_OFF * self._delayed_OFF_A - A_OFF * self._delayed_OFF_B

        total_motion = np.tanh(motion_ON + motion_OFF) * self.weights

        self.last_estimate = float(np.median(total_motion))

        # Signed, weights-normalised mean (robust scalar "net motion" readout)
        weight_sum = float(np.sum(np.abs(self.weights))) + 1e-6
        inst_signed = float(np.sum(total_motion)) / weight_sum

        alpha_signed = dt / (self.tau_signed_smooth + dt)
        self._signed_ema += alpha_signed * (inst_signed - self._signed_ema)
        self.last_signed_estimate = self._signed_ema

        return total_motion