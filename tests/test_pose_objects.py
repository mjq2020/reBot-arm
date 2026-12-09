import json
from pathlib import Path
import unittest

import numpy as np
import torch
import trimesh

from grasping.pose_objects import grasp_geometry, split_assets
from grasping.pose_network import pose_loss
from grasping.pose_imaging import augment_frame


class HouseholdPoseTests(unittest.TestCase):
    def setUp(self):
        cfg = Path(__file__).resolve().parents[1] / "configs/experiments/s2_monocular_household_640.json"
        self.cfg = json.loads(cfg.read_text())
        self.cfg["object_library"]["library"] = cfg.parents[2] / self.cfg["object_library"]["library"]

    def test_identity_and_family_split(self):
        spec = self.cfg["object_library"]
        train, val = (split_assets(spec, name) for name in ("train", "val"))
        self.assertFalse({s["id"] for s in train} & {s["id"] for s in val})
        novel = {s["family"] for s in val} - {s["family"] for s in train}
        self.assertEqual(novel, set(spec["heldout_families"]))

    def test_concave_grasp_point_on_actual_solid(self):
        # The centre of the whole L-shaped outline is empty.
        a = trimesh.creation.box([0.02, 0.06, 0.028])
        b = trimesh.creation.box([0.075, 0.018, 0.028])
        a.apply_translation([-0.0275, 0, 0])
        b.apply_translation([0, -0.021, 0])
        geom = grasp_geometry(
            np.concatenate([a.triangles, b.triangles]), dict(id="L", family="l_block"), 0.068
        )
        self.assertAlmostEqual(geom["surface"][1], -0.021)
        self.assertAlmostEqual(geom["width"], 0.018)
        self.assertAlmostEqual(geom["height"], 0.028)

    def test_symmetric_object_has_no_yaw_gradient(self):
        m = torch.zeros(1, 7, 8, 8, requires_grad=True)
        pose = torch.eye(4)[None]
        pose[:, 2, 2] = -1
        b = dict(
            visible=torch.tensor([True]),
            yaw_valid=torch.tensor([False]),
            uv=torch.ones(1, 2),
            pose=pose,
            intrinsics=torch.tensor([[20.0, 20.0, 16.0, 16.0]]),
            table_z=torch.zeros(1),
            angle=torch.ones(1, 2),
            width=torch.tensor([0.035]),
            depth=torch.tensor([0.2]),
        )
        loss, parts = pose_loss(m, b)
        loss.backward()
        self.assertEqual(parts["orientation"].item(), 0.0)
        self.assertEqual(m.grad[:, 3:5].abs().max().item(), 0.0)
        self.assertGreater(m.grad[:, 5].abs().sum().item(), 0.0)

    def test_augmentation_preserves_frame_and_clean_path(self):
        image = np.random.default_rng(14).integers(0, 256, (96, 128, 3), dtype=np.uint8)
        cfg = dict(self.cfg["rgb_augmentation"])
        pose = np.eye(4)
        pose[2, 2], pose[2, 3] = -1, 0.18

        def sample(prob):
            spec = dict(
                cfg,
                identity_probability=prob,
                near_blur_probability=1.0,
                noise_probability=1.0,
                compression_probability=1.0,
            )
            return augment_frame(image, spec, pose, [120, 130, 64, 48], -0.012, np.random.default_rng(3))

        np.testing.assert_array_equal(sample(1.0), image)
        aug = sample(0.0)
        self.assertEqual((aug.dtype, aug.shape), (image.dtype, image.shape))
        self.assertFalse(np.array_equal(aug, image))
