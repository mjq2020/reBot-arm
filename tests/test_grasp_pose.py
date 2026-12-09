import math
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from grasping.pose_geometry import grasp_command, intersect_plane, project, scaled_intrinsics
from grasping.pose_network import decode_cells, pose_loss


class GraspPoseTests(unittest.TestCase):
    def test_depth_yaw_and_metric_width_survive_tilt_and_nonuniform_resize(self):
        k = scaled_intrinsics([[1400, 0, 576], [0, 1400, 324], [0, 0, 1]], (1152, 648), (640, 640))
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", [165, 17, -32], degrees=True).as_matrix()
        pose[:3, 3] = [0.32, 0.03, 0.23]
        uv = np.array([430.0, 238.0])
        surface, depth = intersect_plane(uv, 0.027, pose, k)
        cfg = dict(max_opening_m=0.08, preopen_margin_m=0.012, tcp_above_top_m=0.005)
        for yaw in (-1.45, -0.3, 0.0, 1.42):
            short = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            uv_pair, _ = project(np.stack([surface, surface + short * 0.015]), pose, k)
            delta = uv_pair[1] - uv_pair[0]
            angle = math.atan2(delta[1], delta[0])
            for a in (angle, angle + math.pi):
                cmd = grasp_command(uv, a, depth, 0.03, pose, k, cfg)
                np.testing.assert_allclose(cmd["tcp_base_m"], surface + [0, 0, 0.005], atol=1e-10)
                self.assertAlmostEqual(math.cos(2 * (cmd["tool_yaw_rad"] - yaw)), 1.0, places=7)
                self.assertAlmostEqual(cmd["preopen_m"], 0.042)

    def test_single_peak_can_decode_absolute_depth_without_truth(self):
        maps = torch.zeros(1, 7, 160, 160)
        pose = torch.eye(4)[None]
        pose[:, 1, 1] = pose[:, 2, 2] = -1
        pose[:, 2, 3] = 0.25
        index = torch.tensor([80 * 160 + 80])
        out = decode_cells(
            maps, index, pose, torch.tensor([[800.0, 1200.0, 322.0, 322.0]]), torch.tensor([-0.012])
        )
        torch.testing.assert_close(out["uv"], torch.tensor([[322.0, 322.0]]))
        torch.testing.assert_close(out["depth"], torch.tensor([0.212]))
        torch.testing.assert_close(out["xyz"], torch.tensor([[0.0, 0.0, 0.038]]))

    def test_empty_scene_has_no_regression_gradients(self):
        maps = torch.zeros(2, 7, 8, 8, requires_grad=True)
        pose = torch.eye(4).expand(2, 4, 4).clone()
        pose[:, 2, 2] = -1
        b = dict(
            visible=torch.zeros(2, dtype=torch.bool),
            uv=torch.zeros(2, 2),
            pose=pose,
            intrinsics=torch.tensor([[10.0, 10.0, 16.0, 16.0]]).expand(2, 4),
            table_z=torch.zeros(2),
            angle=torch.zeros(2, 2),
            width=torch.zeros(2),
            depth=torch.zeros(2),
        )
        loss, parts = pose_loss(maps, b)
        loss.backward()
        self.assertGreater(parts["heat"].item(), 0.0)
        self.assertEqual(maps.grad[:, 1:].abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
