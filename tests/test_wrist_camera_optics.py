import unittest
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom

from grasping.config import load_config
from grasping.scene import configure_wrist_camera


class WristCameraOpticsTests(unittest.TestCase):
    def test_v8_positions_the_lens_in_end_link_not_the_housing_origin(self):
        root = Path(__file__).resolve().parents[1]
        spec = load_config(root / "configs/diagnostics/camera_v8_ov5647_nominal.json")
        for meters_per_unit in (1.0, 0.01):
            with self.subTest(meters_per_unit=meters_per_unit):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
                mount = UsdGeom.Xform.Define(stage, "/end_link/mount")
                mount.AddTransformOp().Set(Gf.Matrix4d(1))
                camera = UsdGeom.Camera.Define(stage, "/end_link/mount/RGB")
                camera.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.03 / meters_per_unit))
                configure_wrist_camera(camera.GetPrim(), spec["implementation"])
                pose = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())).T
                np.testing.assert_allclose(pose[:3, 3] * meters_per_unit, [-0.0731, 0.0005, 0.066], atol=1e-8)
                pitch = np.deg2rad(38)
                np.testing.assert_allclose(-pose[:3, 2], [np.cos(pitch), 0, -np.sin(pitch)], atol=1e-8)
                self.assertAlmostEqual(224 * camera.GetFocalLengthAttr().Get() /
                                       camera.GetHorizontalApertureAttr().Get(), 288.33333, places=3)
