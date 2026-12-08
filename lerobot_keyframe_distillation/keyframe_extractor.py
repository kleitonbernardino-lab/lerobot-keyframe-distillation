"""
Deterministic Keyframe Distillation for Robotics Teleoperation & Demonstration Datasets.
Identifies critical topological points (gripper state transitions, velocity zero-crossings,
and acceleration/curvature extrema) without stochastic subsampling.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import numpy as np


@dataclass
class KeyframeConfig:
    """
    Configuration parameters for deterministic keyframe distillation.
    """
    # Minimum time steps between consecutive extracted keyframes
    min_step_interval: int = 2
    # Gripper state change threshold for instant transition capture
    gripper_transition_threshold: float = 0.05
    # Velocity zero-crossing threshold (below which motion is quasi-static)
    velocity_zero_threshold: float = 0.02
    # Kinematic acceleration spike threshold
    acceleration_inflection_threshold: float = 0.50
    # Sampling period in seconds (e.g. 0.02s = 50 Hz teleop)
    dt: float = 0.02


@dataclass
class KeyframeResult:
    """
    Outcome of the deterministic keyframe distillation pipeline.
    """
    indices: List[int]
    num_raw_frames: int
    num_keyframes: int
    compression_ratio: float
    reasons: Dict[int, str] = field(default_factory=dict)


class DeterministicKeyframeDistiller:
    """
    Distills continuous teleoperation trajectories (e.g. SO-101, ALOHA) into
    compact, topologically invariant keyframe sets for policy training.
    """

    def __init__(self, config: Optional[KeyframeConfig] = None):
        self.config = config or KeyframeConfig()

    def distill(
        self,
        trajectory: np.ndarray,
        gripper: Optional[np.ndarray] = None,
    ) -> KeyframeResult:
        """
        Extracts keyframe indices from trajectory array of shape (T, D)
        and optional gripper position/action array of shape (T,).
        """
        T = len(trajectory)
        if T <= 2:
            return KeyframeResult(
                indices=list(range(T)),
                num_raw_frames=T,
                num_keyframes=T,
                compression_ratio=1.0,
                reasons={i: "ENDPOINT" for i in range(T)},
            )

        cfg = self.config
        dt = cfg.dt
        selected_indices = set()
        reasons = {}

        # 1. Mandatory boundary endpoints
        selected_indices.add(0)
        reasons[0] = "ENDPOINT"
        selected_indices.add(T - 1)
        reasons[T - 1] = "ENDPOINT"

        # 2. Gripper actuation transitions
        if gripper is not None and len(gripper) == T:
            dg = np.abs(np.diff(gripper))
            for t in range(1, T - 1):
                if dg[t - 1] >= cfg.gripper_transition_threshold:
                    selected_indices.add(t)
                    reasons[t] = "GRIPPER_TRANSITION"

        # 3. Kinematic derivatives: velocity and acceleration
        # Central difference for interior points
        vel = np.zeros_like(trajectory)
        vel[1:-1] = (trajectory[2:] - trajectory[:-2]) / (2.0 * dt)
        vel[0] = (trajectory[1] - trajectory[0]) / dt
        vel[-1] = (trajectory[-1] - trajectory[-2]) / dt

        acc = np.zeros_like(trajectory)
        acc[1:-1] = (trajectory[2:] - 2.0 * trajectory[1:-1] + trajectory[:-2]) / (dt**2)

        # 4. Velocity zero-crossings (reversal of motion in any joint)
        for t in range(1, T - 1):
            sign_prev = np.sign(vel[t - 1])
            sign_curr = np.sign(vel[t])
            # Check if any joint changed sign with significant velocity
            has_crossing = np.any((sign_prev * sign_curr < 0) & (np.abs(vel[t - 1]) > cfg.velocity_zero_threshold))
            if has_crossing:
                selected_indices.add(t)
                if t not in reasons:
                    reasons[t] = "VELOCITY_ZERO_CROSSING"

        # 5. Acceleration / Curvature Inflection extrema
        acc_mag = np.linalg.norm(acc, axis=1)
        for t in range(2, T - 2):
            # Local peak in acceleration
            if (acc_mag[t] > acc_mag[t - 1] and acc_mag[t] > acc_mag[t + 1] and
                acc_mag[t] >= cfg.acceleration_inflection_threshold):
                selected_indices.add(t)
                if t not in reasons:
                    reasons[t] = "ACCELERATION_INFLECTION"

        # 6. Apply minimum interval constraint to eliminate dense clustering
        sorted_indices = sorted(selected_indices)
        filtered_indices = [sorted_indices[0]]
        for idx in sorted_indices[1:-1]:
            if idx - filtered_indices[-1] >= cfg.min_step_interval:
                filtered_indices.append(idx)
        if sorted_indices[-1] != filtered_indices[-1]:
            filtered_indices.append(sorted_indices[-1])

        num_keyframes = len(filtered_indices)
        compression_ratio = float(T) / float(num_keyframes) if num_keyframes > 0 else 1.0

        filtered_reasons = {i: reasons.get(i, "INTERPOLATION_POINT") for i in filtered_indices}

        return KeyframeResult(
            indices=filtered_indices,
            num_raw_frames=T,
            num_keyframes=num_keyframes,
            compression_ratio=compression_ratio,
            reasons=filtered_reasons,
        )
