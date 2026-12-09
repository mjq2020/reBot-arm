from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from pxr import Usd, UsdShade

from grasping.config import load_config
from grasping.tabletop_appearance import TabletopAppearance

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "configs/experiments/c1_visible_or_hold_tabletops.json"


class TabletopTests(unittest.TestCase):
    def test_config_and_reset_isolation(self):
        settings = load_config(PRESET)["implementation"]["tabletop_appearance"]
        with self.assertRaisesRegex(ValueError, "weights"):
            load_config(PRESET, ["implementation.tabletop_appearance.weights.plywood=-1"])
        stage = Usd.Stage.CreateInMemory()
        paths = ["/World/A", "/World/B"]
        for path in paths:
            room = stage.DefinePrim(path + "/Room", "Xform")
            room.GetReferences().AddReference(str(ROOT / "assets/tabletop_room/tabletop_room.usda"), "/World")
        tables = TabletopAppearance(SimpleNamespace(stage=stage, env_prim_paths=paths), 42, settings)
        diff, rough, uv = tables.lanes[0]
        nominal_uv = np.array(uv.Get())
        original = diff.GetInput("file").Get().resolvedPath
        untouched = tables.lanes[1][0].GetInput("file").Get().resolvedPath
        top = stage.GetPrimAtPath(paths[0] + "/Room/Table/Top")
        physics = UsdShade.MaterialBindingAPI(top).ComputeBoundMaterial("physics")[0]
        tables.reset(0, np.ones(3), material="plywood")
        self.assertIn("plywood_diff", diff.GetInput("file").Get().resolvedPath)
        self.assertFalse(np.array_equal(uv.Get(), nominal_uv))
        tables.reset(0, np.ones(3), material="graphite_laminate")
        self.assertEqual(tuple(diff.GetInput("scale").Get())[:3], (0., 0., 0.))
        tables.reset(0, np.ones(3), material="honey_wood")
        self.assertEqual(diff.GetInput("file").Get().resolvedPath, original)
        self.assertEqual(tuple(rough.GetInput("scale").Get()), (1., 1., 1., 1.))
        np.testing.assert_array_equal(np.array(uv.Get()), nominal_uv)
        self.assertEqual(tables.lanes[1][0].GetInput("file").Get().resolvedPath, untouched)
        self.assertEqual(tables.current, ["honey_wood", None])
        self.assertEqual(UsdShade.MaterialBindingAPI(top).ComputeBoundMaterial("physics")[0].GetPath(), physics.GetPath())
