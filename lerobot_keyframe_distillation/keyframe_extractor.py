"""
Deterministic Keyframe Distillation for Robotics Teleoperation & Demonstration Datasets.
Identifies critical topological points (boundary endpoints, gripper transitions,
velocity zero-crossings including stationary apexes, and acceleration extrema)
without stochastic subsampling.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class KeyframeConfig:
    """Configuration parameters for deterministic keyframe distillation."""
    min_step_interval: int = 2
    gripper_transition_threshold: float = 0.05
    velocity_zero_threshold: float = 0.02
    acceleration_inflection_threshold: float = 0.50
    dt: float = 0.02

    def __post_init__(self) -> None:
        if int(self.min_step_interval) < 1:
            raise ValueError("min_step_interval must be >= 1")
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and > 0")
        if (
            self.gripper_transition_threshold < 0.0
            or self.velocity_zero_threshold < 0.0
            or self.acceleration_inflection_threshold < 0.0
        ):
            raise ValueError("Thresholds must be non-negative")


@dataclass
class KeyframeResult:
    """Outcome of the deterministic keyframe distillation pipeline."""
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
        Extracts keyframe indices from trajectory array of shape (T, D) or (T,)
        and optional gripper position/action array of shape (T,).
        """
        traj = np.asarray(trajectory, dtype=float)
        if traj.ndim == 1:
            traj = traj[:, None]
        if traj.ndim != 2 or not np.all(np.isfinite(traj)):
            raise ValueError("trajectory must be a finite 1D or 2D array")

        T = traj.shape[0]
        if gripper is not None:
            grip = np.asarray(gripper, dtype=float)
            if grip.shape != (T,) or not np.all(np.isfinite(grip)):
                raise ValueError(f"gripper must be a finite 1D array of length {T}")
        else:
            grip = None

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
        selected_indices = {0, T - 1}
        reasons: Dict[int, str] = {0: "ENDPOINT", T - 1: "ENDPOINT"}

        # 1. Gripper actuation transitions
        if grip is not None:
            dg = np.abs(np.diff(grip))
            grip_hits = np.flatnonzero(dg[:-1] >= cfg.gripper_transition_threshold) + 1
            for t in grip_hits.tolist():
                selected_indices.add(t)
                reasons[t] = "GRIPPER_TRANSITION"

        # 2. Central-difference kinematic velocity and second-difference acceleration
        vel = np.empty_like(traj)
        vel[1:-1] = (traj[2:] - traj[:-2]) / (2.0 * dt)
        vel[0] = (traj[1] - traj[0]) / dt
        vel[-1] = (traj[-1] - traj[-2]) / dt

        acc = np.zeros_like(traj)
        acc[1:-1] = (traj[2:] - 2.0 * traj[1:-1] + traj[:-2]) / (dt ** 2)

        # 3. Velocity zero-crossings (direct sign flip OR stationary discrete apex vel[t] ~ 0)
        thr = cfg.velocity_zero_threshold
        direct_flip = (vel[:-1] * vel[1:] < 0.0) & (
            np.maximum(np.abs(vel[:-1]), np.abs(vel[1:])) > thr
        )
        direct_t = np.flatnonzero(np.any(direct_flip[0:T - 2], axis=1)) + 1

        stationary_apex = (
            (vel[:-2] * vel[2:] < 0.0)
            & (np.abs(vel[1:-1]) <= thr)
            & (np.minimum(np.abs(vel[:-2]), np.abs(vel[2:])) > thr)
        )
        apex_t = np.flatnonzero(np.any(stationary_apex, axis=1)) + 1

        for t in sorted(set(direct_t.tolist()) | set(apex_t.tolist())):
            if 0 < t < T - 1:
                selected_indices.add(t)
                reasons.setdefault(t, "VELOCITY_ZERO_CROSSING")

        # 4. Acceleration / curvature inflection local maxima
        if T >= 5:
            acc_mag = np.linalg.norm(acc, axis=1)
            peaks = (
                (acc_mag[2:T - 2] > acc_mag[1:T - 3])
                & (acc_mag[2:T - 2] > acc_mag[3:T - 1])
                & (acc_mag[2:T - 2] >= cfg.acceleration_inflection_threshold)
            )
            for t in (np.flatnonzero(peaks) + 2).tolist():
                selected_indices.add(t)
                reasons.setdefault(t, "ACCELERATION_INFLECTION")

        # 5. Minimum step interval filter preserving mandatory boundary endpoints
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
