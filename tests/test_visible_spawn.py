import unittest
from types import SimpleNamespace

import numpy as np
import torch

from grasping.visible_spawn import VisibleCuboidSampler
from grasping.visibility_control import TARGET_RGBA, VisibilityControl


class VisibleSpawnTests(unittest.TestCase):
    def setUp(self):
        optical = np.eye(4)
        optical[2, 3] = 1
        k = np.array([[100, 0, 80], [0, 100, 45], [0, 0, 1]])
        self.sampler = VisibleCuboidSampler(
            optical, k, [160, 90], [.20, .06, .10], 0.,
            {"edge_probability": .3, "edge_fraction": .15, "minimum_margin_px": 5,
             "xy_min_m": [-.8, -.45], "xy_max_m": [.8, .45], "yaw_limits_rad": [-1.5, 1.5]},
            ([-.8, -.45], [.8, .45]),
        )

    def test_entire_rotated_block_and_both_bands(self):
        poses = self.sampler.sample(3000, np.random.default_rng(17))
        margins = self.sampler.margins(poses[:, :2], poses[:, 2])
        self.assertGreaterEqual(margins.min(), 5)
        edge = (margins / [160, 90, 160, 90]).min(1) <= .15
        self.assertTrue(.27 < edge.mean() < .33)
        # Center is visible, but the long side crosses the right boundary.
        self.assertLess(self.sampler.margins(np.array([[.72, 0]]), np.array([0.]))[0, 2], 0)
        self.assertGreater(self.sampler.margins(np.array([[.72, 0]]), np.array([np.pi/2]))[0, 2], 0)

    def test_infeasible_band_cannot_emit_a_clipped_pose(self):
        self.sampler.center_z = 1.1
        with self.assertRaisesRegex(ValueError, "No fully visible pose"):
            self.sampler.sample(8, np.random.default_rng(21))
        self.assertEqual(self.sampler.sample_stress(np.random.default_rng(21)), (None, "no_visible_sample"))

    def test_stress_retains_visibility_if_only_interior_is_available(self):
        self.sampler.low = np.array([-.02, -.02])
        self.sampler.high = -self.sampler.low
        self.sampler.settings["edge_probability"] = 1
        pose, band = self.sampler.sample_stress(np.random.default_rng(21))
        self.assertEqual(band, "other_band")
        self.assertGreater(self.sampler.margins(np.array([pose[:2]]), np.array([pose[2]])).min(), 5)

    def test_offscreen_placement_clears_one_border_with_the_entire_block(self):
        self.sampler.intrinsics[:2, :2] *= 6
        rng = np.random.default_rng(7)
        poses = np.array([self.sampler.sample_offscreen(rng, 8) for _ in range(100)])
        margins = self.sampler.margins(poses[:, :2], poses[:, 2])
        self.assertTrue((margins > np.tile(self.sampler.wh - 1, 2) + 8).any(1).all())

    def test_visibility_label_follows_delayed_rgb_across_partial_resets(self):
        pixels = torch.zeros(2, 2, 3, 4, dtype=torch.uint8)
        env = SimpleNamespace(num_envs=2, device="cpu", step_dt=.1, common_step_counter=0,
                              camera=SimpleNamespace(data=SimpleNamespace(output={
                                  "semantic_segmentation": SimpleNamespace(torch=pixels)})),
                              robot=SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(2, 8)))),
                              tcp_pose=lambda: (torch.zeros(2, 3), None))
        gate = VisibilityControl(env, {"minimum_visible_pixels": 3, "wait_duration_s": 5}, max_delay=3)
        delay = torch.tensor([3, 0])
        pixels[:, 0] = torch.tensor(TARGET_RGBA, dtype=torch.uint8)
        gate.observe(env, torch.tensor([True, True]), delay)
        self.assertEqual(gate.visible.tolist(), [True, True])
        pixels.zero_()
        env.common_step_counter += 1
        gate.observe(env, torch.tensor([False, False]), delay)
        self.assertEqual(gate.visible.tolist(), [True, False])
        gate.observe(env, torch.tensor([True, False]), delay)
        self.assertEqual(gate.visible.tolist(), [False, False])
        pixels[0, 0] = torch.tensor(TARGET_RGBA, dtype=torch.uint8)
        for expected in (False, False, False, True):
            env.common_step_counter += 1
            gate.observe(env, torch.tensor([False, False]), delay)
            self.assertEqual(bool(gate.visible[0]), expected)
