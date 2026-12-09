import unittest
from pathlib import Path

import torch

from grasping.config import load_config
from grasping.defocus import NearFocusBlur
from grasping.history import RGBHistory


ROOT = Path(__file__).resolve().parents[1] / "configs/experiments"
PRESET = ROOT / "c1_v8_224x126_300ms_near_focus.json"


class NearFocusTests(unittest.TestCase):
    def test_distance_blends_per_pixel_within_a_single_frame(self):
        settings = load_config(PRESET)["observation"]["near_focus_blur"]
        blur = NearFocusBlur(dict(settings, episode_probability=1), 1, "cpu", 9)
        rgb = torch.zeros(1, 3, 16, 25, dtype=torch.uint8)
        rgb[:, :, 8, 2::5] = 255
        depth = torch.full((1, 16, 25, 1), .05)
        depth[:, :, 5:10] = .13
        depth[:, :, 10:15] = .20
        depth[:, :, 15:20] = float("nan")
        depth[:, :, 20:] = 0
        out = blur.apply(rgb, depth, torch.tensor([True]))
        peaks = out[0, 0, 8, 2::5].tolist()
        self.assertLess(peaks[0], peaks[1])
        self.assertLess(peaks[1], 255)
        self.assertEqual(peaks[2:], [255, 255, 255])

    def test_history_keeps_each_frames_own_optical_condition(self):
        settings = load_config(PRESET)["observation"]["near_focus_blur"]
        blur = NearFocusBlur(dict(settings, episode_probability=1), 2, "cpu", 4)
        rgb = torch.zeros(2, 3, 12, 14, dtype=torch.uint8)
        rgb[:, :, 4:8, 4:8] = 255
        ranges = torch.tensor([.07, .3])[:, None, None, None].expand(2, 24, 28, 1)
        fresh = torch.ones(2, dtype=torch.bool)
        near_far = blur.apply(rgb, ranges, fresh)
        self.assertFalse(torch.equal(near_far[0], rgb[0]))
        self.assertTrue(torch.equal(near_far[1], rgb[1]))
        history = RGBHistory({"image_history_policy_steps": 2}, 2, 12, 14, "cpu")
        history.sample(near_far, 0, fresh)
        clear = blur.apply(rgb, torch.full_like(ranges, float("inf")), ~fresh)
        pair = history.sample(clear, 1, ~fresh)
        self.assertTrue(torch.equal(pair[:, :3], near_far))
        self.assertTrue(torch.equal(pair[:, 3:], rgb))
        blur.settings = dict(settings, episode_probability=0)
        changed = blur.apply(rgb, ranges, torch.tensor([True, False]))
        self.assertTrue(torch.equal(changed, rgb))
        self.assertEqual(blur.enabled.tolist(), [False, True])

    def test_preset_changes_only_focus_and_validates_ranges(self):
        old = load_config(ROOT / "c1_actor2x_224x126_300ms_v8_observation.json")
        new = load_config(PRESET)
        new["observation"].pop("near_focus_blur")
        self.assertEqual(old, new)
        with self.assertRaisesRegex(ValueError, "near_focus"):
            load_config(PRESET, ["observation.near_focus_blur.clear_distance_m=0.04"])
