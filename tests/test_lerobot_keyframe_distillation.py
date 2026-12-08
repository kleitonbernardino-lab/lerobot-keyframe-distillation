"""
Unit Test Suite for LeRobot Keyframe Distillation & Contact-Stall Grasp Verification.
Genesis AIOS Cleanroom Verification for huggingface/lerobot Issue #618.
"""

import sys
import time
from pathlib import Path
import unittest
import numpy as np

# Ensure cleanroom root is in path
CLEANROOM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CLEANROOM_ROOT))

from lerobot_keyframe_distillation import (
    KeyframeConfig,
    DeterministicKeyframeDistiller,
    KeyframeResult,
    ContactStallConfig,
    ContactStallGraspVerifier,
    GraspVerificationResult,
)


class TestLeRobotKeyframeDistillation(unittest.TestCase):
    """
    Test cases covering deterministic keyframe distillation and contact-stall grasp verification.
    """

    def setUp(self):
        np.random.seed(42)
        self.keyframe_cfg = KeyframeConfig(min_step_interval=2, dt=0.02)
        self.distiller = DeterministicKeyframeDistiller(self.keyframe_cfg)
        self.stall_cfg = ContactStallConfig(
            stall_current_threshold=0.35,
            min_hold_duration_steps=5,
            empty_closure_position=0.02,
        )
        self.verifier = ContactStallGraspVerifier(self.stall_cfg)

    def test_default_configurations(self):
        """Verify default parameters are non-zero and physically sensible."""
        self.assertGreater(self.keyframe_cfg.min_step_interval, 0)
        self.assertGreater(self.keyframe_cfg.gripper_transition_threshold, 0.0)
        self.assertGreater(self.stall_cfg.stall_current_threshold, 0.0)
        self.assertGreater(self.stall_cfg.min_hold_duration_steps, 0)

    def test_keyframe_endpoints_preservation(self):
        """Ensure boundary endpoints (0 and T-1) are always strictly preserved."""
        T = 50
        trajectory = np.linspace(0.0, 1.0, T).reshape(T, 1)
        res = self.distiller.distill(trajectory)
        self.assertIn(0, res.indices)
        self.assertIn(T - 1, res.indices)
        self.assertEqual(res.reasons[0], "ENDPOINT")
        self.assertEqual(res.reasons[T - 1], "ENDPOINT")

    def test_velocity_zero_crossing_detection(self):
        """Verify velocity zero-crossings (direction reversal) are captured."""
        t = np.linspace(0, 2 * np.pi, 100)
        # Sinusoidal trajectory has reversals at pi/2 and 3pi/2 (approx index 25 and 75)
        trajectory = np.sin(t).reshape(-1, 1)
        res = self.distiller.distill(trajectory)
        
        # Check that reversals near index 25 and 75 are included in keyframes
        indices = np.array(res.indices)
        has_near_25 = np.any(np.abs(indices - 25) <= 2)
        has_near_75 = np.any(np.abs(indices - 75) <= 2)
        self.assertTrue(has_near_25, "Velocity zero-crossing at peak not captured")
        self.assertTrue(has_near_75, "Velocity zero-crossing at trough not captured")

    def test_gripper_transition_capture(self):
        """Ensure sudden gripper open/close actuation transitions are identified."""
        T = 100
        trajectory = np.zeros((T, 6))
        gripper = np.ones(T)  # Fully open
        gripper[50:] = 0.0    # Commanded closed at t=50
        
        res = self.distiller.distill(trajectory, gripper=gripper)
        self.assertIn(50, res.indices)
        self.assertEqual(res.reasons[50], "GRIPPER_TRANSITION")

    def test_deterministic_replay_invariance(self):
        """Distilling the exact same teleoperation stream must yield identical keyframe indices."""
        T = 200
        trajectory = np.cumsum(np.random.randn(T, 6) * 0.01, axis=0)
        gripper = np.random.choice([0.0, 1.0], size=T)
        
        res1 = self.distiller.distill(trajectory, gripper=gripper)
        res2 = self.distiller.distill(trajectory, gripper=gripper)
        
        self.assertEqual(res1.indices, res2.indices)
        self.assertEqual(res1.num_keyframes, res2.num_keyframes)
        self.assertEqual(res1.compression_ratio, res2.compression_ratio)
        self.assertEqual(res1.reasons, res2.reasons)

    def test_compression_ratio_guarantee(self):
        """Continuous 500-step teleop must achieve at least 4x compression."""
        T = 500
        t = np.linspace(0, 5, T)
        # Smooth motion profile with a few inflections
        trajectory = np.stack([
            np.sin(t),
            np.cos(0.5 * t),
            t * 0.1,
            np.sin(2.0 * t) * 0.2,
            np.cos(1.5 * t) * 0.2,
            t * 0.05,
        ], axis=1)
        gripper = np.zeros(T)
        gripper[:200] = 1.0
        gripper[200:] = 0.3  # Grasped state
        
        res = self.distiller.distill(trajectory, gripper=gripper)
        self.assertGreaterEqual(res.compression_ratio, 4.0, f"Compression ratio {res.compression_ratio:.2f} < 4.0x")
        self.assertLessEqual(res.num_keyframes, 125)

    def test_direct_proof_grasp_verified(self):
        """Direct Proof: gripper closes on physical object, stops above empty threshold with sustained load."""
        T = 60
        positions = np.ones(T)
        positions[20:] = 0.25  # Block width = 0.25 (stops at t=20)
        
        currents = np.zeros(T)
        currents[:20] = 0.05  # Free motion current
        currents[20:] = 0.65  # Stall current against block
        
        result = self.verifier.verify(positions, currents)
        self.assertTrue(result.is_grasped)
        self.assertFalse(result.empty_closure_detected)
        self.assertFalse(result.slip_detected)
        self.assertIn(result.contact_step, [20, 21])
        self.assertGreaterEqual(result.sustained_steps, 38)
        self.assertAlmostEqual(result.mean_hold_current, 0.65, places=2)

    def test_contrapositive_empty_closure(self):
        """Contrapositive Proof 1: gripper closes completely (empty), grasp must fail."""
        T = 60
        positions = np.ones(T)
        positions[20:] = 0.005  # Fully closed empty (below 0.02 threshold)
        
        currents = np.zeros(T)
        currents[20:] = 0.50  # Motor hits mechanical limit
        
        result = self.verifier.verify(positions, currents)
        self.assertFalse(result.is_grasped)
        self.assertTrue(result.empty_closure_detected)
        self.assertIn("Empty closure detected", result.diagnostics)

    def test_contrapositive_slip_drop(self):
        """Contrapositive Proof 2: load spikes on contact then abruptly drops due to object slipping out."""
        T = 60
        positions = np.ones(T)
        positions[20:] = 0.25
        
        currents = np.zeros(T)
        currents[20:30] = 0.70  # Initial solid contact
        currents[30:] = 0.10   # Object slips away, current plummets
        
        result = self.verifier.verify(positions, currents)
        self.assertFalse(result.is_grasped)
        self.assertTrue(result.slip_detected)
        self.assertIn("Slip detected", result.diagnostics)

    def test_high_frequency_throughput_benchmark(self):
        """1,000 frames must be processed at > 5,000 Hz throughput (latency < 200 ms)."""
        T = 1000
        trajectory = np.random.randn(T, 6)
        gripper = np.random.rand(T)
        currents = np.random.rand(T)
        
        start_t = time.perf_counter()
        k_res = self.distiller.distill(trajectory, gripper=gripper)
        v_res = self.verifier.verify(gripper, currents)
        elapsed = time.perf_counter() - start_t
        
        hz = float(T) / elapsed if elapsed > 0 else 1e6
        self.assertGreater(hz, 5000.0, f"Processing rate {hz:.1f} Hz < 5,000 Hz")
        print(f"\n[BENCHMARK] LeRobot 1,000 frames distilled & verified in {elapsed*1000:.2f} ms ({hz:.1f} Hz)")


if __name__ == "__main__":
    unittest.main()
