import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from grasping.config import load_config
from grasping.hardware_servo import HardwareServo, ToolFloor
from grasping.visible_spawn import VisibleCuboidSampler

PRESET = Path(__file__).resolve().parents[1] / "configs/experiments/c1_v8_f_hardware_servo_fov.json"


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(PRESET)["implementation"]

    def test_tool_floor_matches_hardware_forward_kinematics(self):
        try:
            from rebot_companion.kinematics import tcp_pose
        except ModuleNotFoundError:
            self.skipTest("rebot-companion unavailable")
        settings = self.cfg["hardware_servo"]
        rand = np.random.default_rng(42)
        q = np.array(self.cfg["training_start_joint_positions_rad"]) + rand.normal(0, .8, (40, 6))
        desired = q + rand.uniform(-.025, .025, q.shape)
        points = np.c_[[[0, 0, 0], *settings["tool_points_end_m"]], np.ones(9)]
        expected = [min((points @ tcp_pose(p).matrix.T)[:, 2].min()
                        for p in np.linspace(a, b, 5)) for a, b in zip(q, desired)]
        floor = ToolFloor(settings, torch.tensor(q))
        np.testing.assert_allclose(floor.path_min(torch.tensor(q), torch.tensor(desired)), expected, atol=1e-9)

    def test_command_is_limited_against_feedback_and_reset_clears_delay(self):
        v = torch.zeros(2, 8)
        v[:, :6] = torch.tensor(self.cfg["training_start_joint_positions_rad"])
        v[:, 6:] = torch.tensor([.022, -.022])
        env = SimpleNamespace(arm_ids=list(range(6)), finger_ids=[6, 7], num_envs=2, device="cpu",
                              actions=v[:, :5], cfg=SimpleNamespace(decimation=12), step_dt=.1,
                              robot=SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=v))),
                              opening=torch.tensor([.08, .08]),
                              visibility=SimpleNamespace(enabled=torch.tensor([True, False]), hold_q=v.clone()))
        servo = HardwareServo(env, self.cfg["hardware_servo"])
        servo.reset([0, 1], v)
        servo.command(env, v[:, :6] + 1)
        self.assertFalse(servo.rejected.any())
        torch.testing.assert_close(servo.history[0, 0, :6] - v[0, :6], torch.full((6,), .025))
        self.assertAlmostEqual(env.opening[0].item(), .0448201754, places=7)
        out = v.clone()
        for _ in range(12):
            servo.apply(out)
        torch.testing.assert_close(out[1], v[1])
        servo.reset([0], v[:1])
        torch.testing.assert_close(servo.history[0], servo.joints(v[:1]).expand(4, -1))

    def test_image_grid_covers_full_and_partial_positions(self):
        wh = np.array([224, 126])
        optical = np.eye(4)
        optical[2, 3] = 1
        k = np.array([[200, 0, 112], [0, 200, 63], [0, 0, 1]])
        sampler = VisibleCuboidSampler(optical, k, wh, [.10,.06,.04], 0.,
            dict(self.cfg["camera_visible_spawn"], xy_min_m=[-.7,-.4], xy_max_m=[.7,.4]), ([-.7,-.4],[.7,.4]))
        rng = np.random.default_rng(4)
        draws = [sampler.sample_grid(rng, self.cfg["image_spawn_grid"]) for _ in range(256)]
        poses = np.array([p for p,label in draws])
        m = sampler.margins(poses[:, :2], poses[:, 2])
        centers = (m[:, :2] + wh - 1 - m[:, 2:])/2
        self.assertTrue(((centers >= 0) & (centers < wh)).all())
        self.assertEqual(len(np.unique((centers / wh * [4,3]).astype(int), axis=0)), 12)
        self.assertGreater(sum(label == "grid_partial" for _,label in draws), 20)
        self.assertGreater(sum(label == "grid_full" for _,label in draws), 170)
