# lerobot-keyframe-distillation

[![CI](https://github.com/kleitonbernardino-lab/lerobot-keyframe-distillation/actions/workflows/ci.yml/badge.svg)](https://github.com/kleitonbernardino-lab/lerobot-keyframe-distillation/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python: 3.10 | 3.11 | 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)

> **Deterministic keyframe trajectory distillation and contact-stall grasp verification for tactile-free teleoperation datasets in LeRobot workflows.**

---

## 1. Overview & Motivation

Continuous demonstration recording in low-cost robotic platforms (such as SO-101 with Feetech STS3215 servos or ALOHA bi-manual cells) captures raw sensorimotor teleoperation streams at 50 Hz to 100 Hz. This creates two practical bottlenecks for policy training:
1. **Trajectory Redundancy:** Quasi-static waiting segments and constant-velocity intervals inflate episode length without adding topological control transitions.
2. **Tactile-Free Grasp Ambiguity:** Low-cost grippers without force-torque sensors cannot distinguish physical object acquisition from empty mechanical closure or post-contact slip using joint position alone.

This package provides two deterministic NumPy primitives:
- **`DeterministicKeyframeDistiller`**: Preserves boundary endpoints, gripper actuation transitions, velocity zero-crossings (including exact stationary discrete apexes), and acceleration local maxima subject to a configurable minimum step interval.
- **`ContactStallGraspVerifier`**: Evaluates motor load/current profiles against kinematic stall velocity bounds to distinguish sustained object grasps from empty closures and post-contact slip drops.

---

## 2. Quickstart

```bash
git clone https://github.com/kleitonbernardino-lab/lerobot-keyframe-distillation.git
cd lerobot-keyframe-distillation
pip install -e .
```

```python
import numpy as np
from lerobot_keyframe_distillation import (
    ContactStallConfig,
    ContactStallGraspVerifier,
    DeterministicKeyframeDistiller,
    KeyframeConfig,
)

t = np.linspace(0.0, 4.0, 200)
trajectory = np.column_stack([np.sin(t), np.cos(0.5 * t), 0.1 * t])
gripper = np.where(t < 1.5, 1.0, 0.25)
currents = np.where(t < 1.5, 0.05, 0.60)

distiller = DeterministicKeyframeDistiller(
    KeyframeConfig(velocity_zero_threshold=0.02, min_step_interval=2, dt=0.02)
)
verifier = ContactStallGraspVerifier(
    ContactStallConfig(max_velocity_threshold=0.05, stall_current_threshold=0.35)
)

kf = distiller.distill(trajectory, gripper=gripper)
grasp = verifier.verify(gripper, currents)

print(f"Keyframes: {kf.num_keyframes}/{kf.num_raw_frames} ({kf.compression_ratio:.2f}x)")
print(f"Grasped:   {grasp.is_grasped} (sustained {grasp.sustained_steps} steps)")
```

---

## 3. Verification & Benchmark

```bash
pytest tests/ -v
```

- **Unit Test Suite:** `13/13` deterministic tests covering endpoint invariance, direct and stationary-apex velocity reversals, gripper transitions, empty-closure rejection, slip-drop rejection, and input validation.
- **Measured Single-Thread Throughput:** `10,000` 6-DOF frames distilled and verified in `17.54 ms` median (`~570,000 frames/s` on Python 3.11 / NumPy; CI enforces `> 50,000 frames/s`).

---

## 4. License
Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
