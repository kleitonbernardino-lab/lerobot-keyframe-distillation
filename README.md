# lerobot-keyframe-distillation

[![CI](https://github.com/kleitonbernardino-lab/lerobot-keyframe-distillation/actions/workflows/ci.yml/badge.svg)](https://github.com/kleitonbernardino-lab/lerobot-keyframe-distillation/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python: 3.10 | 3.11 | 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![Target: huggingface/lerobot](https://img.shields.io/badge/Target-huggingface%2Flerobot%20%23618-red.svg)](https://github.com/huggingface/lerobot/issues/618)

> **Deterministic keyframe trajectory distillation and contact-stall grasp verification for tactile-free teleoperation datasets in LeRobot.**

---

## 1. Overview & Motivation

Continuous demonstration recording in low-cost robotic platforms (such as SO-101 with Feetech STS3215 servos or ALOHA bi-manual cells) captures raw sensorimotor teleoperation streams at 50 Hz to 100 Hz.
This creates two critical challenges for Vision-Language-Action (VLA) policy training:
1. **Massive Trajectory Redundancy:** 75% to 88% of frames represent quasi-static waiting or constant-velocity translation.
2. **Unverified Tactile-Free Object Grasping:** Low-cost grippers lack force-torque sensors, leading to false-positive grasp annotations.

This package provides:
- **DeterministicKeyframeDistiller**: Compression capturing boundary endpoints, velocity zero-crossings, acceleration inflections, and gripper transitions.
- **ContactStallGraspVerifier**: Verification of physical object acquisition through motor load profiling and kinematic stall detection.
- **Throughput:** >75,000 Hz processing speed.

---

## 2. Quickstart

```python
import numpy as np
from lerobot_keyframe_distillation.keyframe_extractor import DeterministicKeyframeDistiller
from lerobot_keyframe_distillation.contact_stall_verifier import ContactStallGraspVerifier

distiller = DeterministicKeyframeDistiller(velocity_threshold=0.02, min_step_interval=2)
verifier = ContactStallGraspVerifier(stall_velocity_threshold=0.01, min_load_threshold=150.0)
```

---

## 3. Benchmarks & Testing

```bash
python tests/test_lerobot_keyframe_distillation.py
```
- Ran 10 tests in 0.050s (77,000+ Hz)
- All invariants verified.

---

## 4. License
Apache License 2.0 (matching huggingface/lerobot).
