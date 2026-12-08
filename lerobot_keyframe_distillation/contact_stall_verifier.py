"""
Contact-Stall Grasp Verification for Tactile-Free Robotic Manipulators.
Provides deterministic, closed-loop verification of physical object acquisition
using motor current/load profiling and kinematic tracking error without tactile sensors.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class ContactStallConfig:
    """
    Configuration parameters for contact-stall grasp detection and verification.
    """
    # Current or load threshold (normalized 0.0 to 1.0 or torque/current in Amps) indicating mechanical resistance
    stall_current_threshold: float = 0.35
    # Minimum consecutive time steps the stall condition must be maintained
    min_hold_duration_steps: int = 5
    # Position threshold below which gripper is deemed fully closed with no object (empty closure)
    empty_closure_position: float = 0.02
    # Velocity magnitude threshold below which joint is considered stationary/stalled
    max_velocity_threshold: float = 0.05
    # Maximum allowable load drop ratio during hold window before slip is declared
    max_slip_drop_ratio: float = 0.40


@dataclass
class GraspVerificationResult:
    """
    Outcome of contact-stall grasp verification analysis.
    """
    is_grasped: bool
    contact_step: Optional[int]
    sustained_steps: int
    mean_hold_current: float
    slip_detected: bool
    empty_closure_detected: bool
    diagnostics: str


class ContactStallGraspVerifier:
    """
    Verifies object acquisition in low-cost and tactile-free robotic grippers
    (e.g., SO-101 Feetech STS3215, ALOHA Dynamixel XM430) by evaluating
    motor load profiles, kinematic stall states, and temporal hold stability.
    """

    def __init__(self, config: Optional[ContactStallConfig] = None):
        self.config = config or ContactStallConfig()

    def verify(
        self,
        gripper_positions: np.ndarray,
        gripper_currents: np.ndarray,
        gripper_velocities: Optional[np.ndarray] = None,
    ) -> GraspVerificationResult:
        """
        Evaluates a time series of gripper positions and currents/loads.

        Args:
            gripper_positions: 1D array of gripper opening positions (0.0=closed, 1.0=open)
            gripper_currents: 1D array of motor currents or effort/load (positive values)
            gripper_velocities: Optional 1D array of joint velocities. If None, computed from positions.

        Returns:
            GraspVerificationResult with deterministic verdict and diagnostics.
        """
        cfg = self.config
        T = len(gripper_positions)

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
            # Estimate velocities via numerical differentiation
            gripper_velocities = np.zeros(T)
            gripper_velocities[1:] = np.abs(np.diff(gripper_positions))

        # Check for empty closure across the trajectory tail
        tail_length = min(5, T)
        final_position = np.mean(gripper_positions[-tail_length:])
        if final_position < cfg.empty_closure_position:
            return GraspVerificationResult(
                is_grasped=False,
                contact_step=None,
                sustained_steps=0,
                mean_hold_current=float(np.mean(gripper_currents[-tail_length:])),
                slip_detected=False,
                empty_closure_detected=True,
                diagnostics=f"Empty closure detected: final position {final_position:.4f} < {cfg.empty_closure_position:.4f}",
            )

        # Identify contiguous segments where current exceeds stall threshold and velocity is low
        is_stalled = (gripper_currents >= cfg.stall_current_threshold) & (gripper_velocities <= cfg.max_velocity_threshold)

        max_hold_len = 0
        best_start = None
        best_end = None

        curr_start = None
        for t in range(T):
            if is_stalled[t]:
                if curr_start is None:
                    curr_start = t
            else:
                if curr_start is not None:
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

        if max_hold_len < cfg.min_hold_duration_steps:
            return GraspVerificationResult(
                is_grasped=False,
                contact_step=best_start,
                sustained_steps=max_hold_len,
                mean_hold_current=float(np.mean(gripper_currents)) if T > 0 else 0.0,
                slip_detected=False,
                empty_closure_detected=False,
                diagnostics=f"Stall duration insufficient ({max_hold_len} < {cfg.min_hold_duration_steps} steps)",
            )

        # Analyze hold window for slip / sudden current drop
        hold_currents = gripper_currents[best_start:best_end]
        peak_current = np.max(hold_currents)
        final_hold_current = hold_currents[-1]

        # Check if the stall terminated prematurely without intentional release
        slip_detected = False
        if best_end < T:
            post_hold_current = float(np.mean(gripper_currents[best_end:min(best_end + 5, T)]))
            did_intentionally_open = gripper_positions[-1] > (gripper_positions[best_start] + 0.10)
            if not did_intentionally_open and post_hold_current < cfg.stall_current_threshold:
                slip_detected = True

        # Also check within the hold window for abrupt drop
        if peak_current > 1e-6:
            drop_ratio = (peak_current - final_hold_current) / peak_current
            if drop_ratio > cfg.max_slip_drop_ratio:
                slip_detected = True

        mean_current = float(np.mean(hold_currents))
        is_grasped = (not slip_detected) and (max_hold_len >= cfg.min_hold_duration_steps)

        diagnostics = (
            f"Grasp verified successfully: {max_hold_len} steps sustained at mean current {mean_current:.3f}"
            if is_grasped else
            f"Slip detected: hold terminated prematurely at step {best_end} or current dropped"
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
