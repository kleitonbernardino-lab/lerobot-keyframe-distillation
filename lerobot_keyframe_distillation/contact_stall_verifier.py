"""
Contact-Stall Grasp Verification for Tactile-Free Robotic Manipulators.
Provides deterministic verification of physical object acquisition using motor
current/load profiling and kinematic stall detection without tactile sensors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ContactStallConfig:
    """Configuration parameters for contact-stall grasp detection and verification."""
    stall_current_threshold: float = 0.35
    min_hold_duration_steps: int = 5
    empty_closure_position: float = 0.02
    max_velocity_threshold: float = 0.05
    max_slip_drop_ratio: float = 0.40
    dt: float = 1.0  # Default 1.0 interprets velocity in position units per step

    def __post_init__(self) -> None:
        if int(self.min_hold_duration_steps) < 1:
            raise ValueError("min_hold_duration_steps must be >= 1")
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and > 0")
        if self.stall_current_threshold <= 0.0:
            raise ValueError("stall_current_threshold must be > 0")


@dataclass
class GraspVerificationResult:
    """Outcome of contact-stall grasp verification analysis."""
    is_grasped: bool
    contact_step: Optional[int]
    sustained_steps: int
    mean_hold_current: float
    slip_detected: bool
    empty_closure_detected: bool
    diagnostics: str


class ContactStallGraspVerifier:
    """
    Verifies object acquisition in tactile-free robotic grippers (e.g., SO-101
    Feetech STS3215, ALOHA Dynamixel XM430) by evaluating motor load profiles,
    kinematic stall states, and temporal hold stability.
    """

    def __init__(self, config: Optional[ContactStallConfig] = None):
        self.config = config or ContactStallConfig()

    def verify(
        self,
        gripper_positions: np.ndarray,
        gripper_currents: np.ndarray,
        gripper_velocities: Optional[np.ndarray] = None,
    ) -> GraspVerificationResult:
        pos = np.asarray(gripper_positions, dtype=float)
        cur = np.asarray(gripper_currents, dtype=float)
        if pos.ndim != 1 or cur.ndim != 1 or pos.shape != cur.shape:
            raise ValueError("gripper_positions and gripper_currents must be 1D arrays of equal length")
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(cur))):
            raise ValueError("gripper_positions and gripper_currents must contain finite values")

        cfg = self.config
        T = pos.shape[0]

        if T < cfg.min_hold_duration_steps:
            return GraspVerificationResult(
                is_grasped=False,
                contact_step=None,
                sustained_steps=0,
                mean_hold_current=0.0,
                slip_detected=False,
                empty_closure_detected=False,
                diagnostics=f"Insufficient trajectory length ({T} < {cfg.min_hold_duration_steps})",
            )

        if gripper_velocities is None:
            vel = np.zeros(T, dtype=float)
            vel[1:] = np.abs(np.diff(pos)) / cfg.dt
        else:
            vel = np.abs(np.asarray(gripper_velocities, dtype=float))
            if vel.shape != (T,) or not np.all(np.isfinite(vel)):
                raise ValueError("gripper_velocities must be a finite 1D array matching gripper_positions")

        tail_length = min(5, T)
        final_position = float(np.mean(pos[-tail_length:]))
        if final_position < cfg.empty_closure_position:
            return GraspVerificationResult(
                is_grasped=False,
                contact_step=None,
                sustained_steps=0,
                mean_hold_current=float(np.mean(cur[-tail_length:])),
                slip_detected=False,
                empty_closure_detected=True,
                diagnostics=f"Empty closure detected: final position {final_position:.4f} < {cfg.empty_closure_position:.4f}",
            )

        is_stalled = (cur >= cfg.stall_current_threshold) & (vel <= cfg.max_velocity_threshold)

        max_hold_len = 0
        best_start: Optional[int] = None
        best_end: Optional[int] = None
        curr_start: Optional[int] = None

        for t in range(T):
            if is_stalled[t]:
                if curr_start is None:
                    curr_start = t
            elif curr_start is not None:
                hold_len = t - curr_start
                if hold_len > max_hold_len:
                    max_hold_len = hold_len
                    best_start = curr_start
                    best_end = t
                curr_start = None

        if curr_start is not None:
            hold_len = T - curr_start
            if hold_len > max_hold_len:
                max_hold_len = hold_len
                best_start = curr_start
                best_end = T

        if max_hold_len < cfg.min_hold_duration_steps or best_start is None or best_end is None:
            return GraspVerificationResult(
                is_grasped=False,
                contact_step=best_start,
                sustained_steps=max_hold_len,
                mean_hold_current=float(np.mean(cur)) if T > 0 else 0.0,
                slip_detected=False,
                empty_closure_detected=False,
                diagnostics=f"Stall duration insufficient ({max_hold_len} < {cfg.min_hold_duration_steps} steps)",
            )

        hold_currents = cur[best_start:best_end]
        peak_current = float(np.max(hold_currents))
        final_hold_current = float(hold_currents[-1])

        slip_detected = False
        if best_end < T:
            post_hold_current = float(np.mean(cur[best_end:min(best_end + 5, T)]))
            did_intentionally_open = pos[-1] > (pos[best_start] + 0.10)
            if not did_intentionally_open and post_hold_current < cfg.stall_current_threshold:
                slip_detected = True

        if peak_current > 1e-6:
            drop_ratio = (peak_current - final_hold_current) / peak_current
            if drop_ratio > cfg.max_slip_drop_ratio:
                slip_detected = True

        mean_current = float(np.mean(hold_currents))
        is_grasped = (not slip_detected) and (max_hold_len >= cfg.min_hold_duration_steps)

        diagnostics = (
            f"Grasp verified successfully: {max_hold_len} steps sustained at mean current {mean_current:.3f}"
            if is_grasped
            else f"Slip detected: hold terminated prematurely at step {best_end} or current dropped"
        )

        return GraspVerificationResult(
            is_grasped=is_grasped,
            contact_step=best_start,
            sustained_steps=max_hold_len,
            mean_hold_current=mean_current,
            slip_detected=slip_detected,
            empty_closure_detected=False,
            diagnostics=diagnostics,
        )
