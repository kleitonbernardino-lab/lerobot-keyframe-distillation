"""
Unit tests for deterministic keyframe distillation and contact-stall grasp verification.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from lerobot_keyframe_distillation import (
    ContactStallConfig,
    ContactStallGraspVerifier,
    DeterministicKeyframeDistiller,
    KeyframeConfig,
)


class TestLeRobotKeyframeDistillation(unittest.TestCase):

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
        self.assertGreater(self.keyframe_cfg.min_step_interval, 0)
        self.assertGreater(self.keyframe_cfg.gripper_transition_threshold, 0.0)
        self.assertGreater(self.stall_cfg.stall_current_threshold, 0.0)
        self.assertGreater(self.stall_cfg.min_hold_duration_steps, 0)

    def test_keyframe_endpoints_preservation(self):
        T = 50
        trajectory = np.linspace(0.0, 1.0, T).reshape(T, 1)
        res = self.distiller.distill(trajectory)
        self.assertIn(0, res.indices)
        self.assertIn(T - 1, res.indices)
        self.assertEqual(res.reasons[0], "ENDPOINT")
        self.assertEqual(res.reasons[T - 1], "ENDPOINT")

    def test_velocity_zero_crossing_detection(self):
        t = np.linspace(0, 2 * np.pi, 100)
        trajectory = np.sin(t).reshape(-1, 1)
        res = self.distiller.distill(trajectory)
        indices = np.array(res.indices)
        self.assertTrue(np.any(np.abs(indices - 25) <= 2))
        self.assertTrue(np.any(np.abs(indices - 75) <= 2))

    def test_stationary_symmetric_apex_capture(self):
        trajectory = np.array([0.0, 3.0, 4.0, 3.0, 0.0]).reshape(-1, 1)
        distiller = DeterministicKeyframeDistiller(KeyframeConfig(min_step_interval=1, dt=0.02))
        res = distiller.distill(trajectory)
        self.assertIn(2, res.indices)
        self.assertEqual(res.reasons[2], "VELOCITY_ZERO_CROSSING")

    def test_gripper_transition_capture(self):
        T = 100
        trajectory = np.zeros((T, 6))
        gripper = np.ones(T)
        gripper[50:] = 0.0
        res = self.distiller.distill(trajectory, gripper=gripper)
        self.assertIn(50, res.indices)
        self.assertEqual(res.reasons[50], "GRIPPER_TRANSITION")

    def test_deterministic_replay_invariance(self):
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
        T = 500
        t = np.linspace(0, 5, T)
        trajectory = np.stack([
            np.sin(t), np.cos(0.5 * t), t * 0.1,
            np.sin(2.0 * t) * 0.2, np.cos(1.5 * t) * 0.2, t * 0.05,
        ], axis=1)
        gripper = np.zeros(T)
        gripper[:200] = 1.0
        gripper[200:] = 0.3
        res = self.distiller.distill(trajectory, gripper=gripper)
        self.assertGreaterEqual(res.compression_ratio, 4.0)
        self.assertLessEqual(res.num_keyframes, 125)

    def test_direct_proof_grasp_verified(self):
        T = 60
        positions = np.ones(T)
        positions[20:] = 0.25
        currents = np.zeros(T)
        currents[:20] = 0.05
        currents[20:] = 0.65
        result = self.verifier.verify(positions, currents)
        self.assertTrue(result.is_grasped)
        self.assertFalse(result.empty_closure_detected)
        self.assertFalse(result.slip_detected)
        self.assertIn(result.contact_step, [20, 21])
        self.assertGreaterEqual(result.sustained_steps, 38)
        self.assertAlmostEqual(result.mean_hold_current, 0.65, places=2)

    def test_contrapositive_empty_closure(self):
        T = 60
        positions = np.ones(T)
        positions[20:] = 0.005
        currents = np.zeros(T)
        currents[20:] = 0.50
        result = self.verifier.verify(positions, currents)
        self.assertFalse(result.is_grasped)
        self.assertTrue(result.empty_closure_detected)
        self.assertIn("Empty closure detected", result.diagnostics)

    def test_contrapositive_slip_drop(self):
        T = 60
        positions = np.ones(T)
        positions[20:] = 0.25
        currents = np.zeros(T)
        currents[20:30] = 0.70
        currents[30:] = 0.10
        result = self.verifier.verify(positions, currents)
        self.assertFalse(result.is_grasped)
        self.assertTrue(result.slip_detected)
        self.assertIn("Slip detected", result.diagnostics)

    def test_mismatched_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.distiller.distill(np.zeros((10, 6)), gripper=np.zeros(8))
        with self.assertRaises(ValueError):
            self.verifier.verify(np.ones(10), np.ones(9))

    def test_invalid_configs_rejected(self):
        with self.assertRaises(ValueError):
            KeyframeConfig(min_step_interval=0)
        with self.assertRaises(ValueError):
            ContactStallConfig(dt=0.0)

    def test_high_frequency_throughput_benchmark(self):
        T = 10000
        trajectory = np.random.randn(T, 6)
        gripper = np.random.rand(T)
        currents = np.random.rand(T)

        start_t = time.perf_counter()
        self.distiller.distill(trajectory, gripper=gripper)
        self.verifier.verify(gripper, currents)
        elapsed = time.perf_counter() - start_t

        frames_per_sec = float(T) / elapsed if elapsed > 0 else 1e7
        self.assertGreater(frames_per_sec, 50000.0, f"Processing rate {frames_per_sec:.1f} frames/s < 50,000 frames/s")


if __name__ == "__main__":
    unittest.main()
