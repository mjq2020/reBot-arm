import unittest

import numpy as np
import trimesh

from grasping.scanned_grasps import clear_approach, scan_candidate


class ScannedGraspTests(unittest.TestCase):
    def test_ring_target_on_solid_rim_with_vertical_access(self):
        mesh = trimesh.creation.annulus(r_min=0.018, r_max=0.032, height=0.018, sections=64)
        g = scan_candidate(mesh.triangles, ring=True)
        self.assertIsNotNone(g)
        self.assertGreater(g["surface"][0], 0.018)
        self.assertLess(g["surface"][0], 0.032)
        self.assertAlmostEqual(g["width"], 0.014, delta=0.001)
        self.assertTrue(g["yaw_valid"])
        # A filled disk has no space for the inner finger.
        disk = trimesh.creation.cylinder(radius=0.032, height=0.018, sections=64)
        self.assertIsNone(scan_candidate(disk.triangles, ring=True))

    def test_round_can_has_no_unique_closing_yaw(self):
        circle = trimesh.creation.cylinder(radius=0.023, height=0.04, sections=64)
        g = scan_candidate(circle.triangles, round_body=True)
        self.assertIsNotNone(g)
        self.assertFalse(g["yaw_valid"])
        box = trimesh.creation.box([0.04, 0.04, 0.03])
        self.assertTrue(scan_candidate(box.triangles, round_body=True)["yaw_valid"])

    def test_overhang_blocks_one_finger(self):
        core = trimesh.creation.box([0.04, 0.02, 0.02])
        cap = trimesh.creation.box([0.04, 0.042, 0.01])
        cap.apply_translation([0, 0.007, 0.015])
        self.assertTrue(clear_approach(core.triangles, 1, np.zeros(3), -0.010, 0.010))
        self.assertFalse(
            clear_approach(np.concatenate((core.triangles, cap.triangles)), 1, np.zeros(3), -0.010, 0.010)
        )
