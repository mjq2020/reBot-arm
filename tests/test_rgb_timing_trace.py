import unittest
from pathlib import Path

import torch

from grasping.config import load_config
from grasping.history import CameraTimingTrace, RGBHistory


PRESET = Path(__file__).resolve().parents[1] / "configs/experiments/c1_v8_224x126_300ms_near_focus_recamera_timing.json"


class CameraTimingTests(unittest.TestCase):
    def test_replay_repeats_the_whole_stack_and_never_crosses_episode_boundaries(self):
        obs = load_config(PRESET)["observation"]
        timing = CameraTimingTrace(obs["rgb_timing_trace"], 2, "cpu", 42)
        history = RGBHistory(obs, 2, 1, 1, "cpu")
        previous = None
        repeats = 0
        for k in range(113):
            fresh = torch.tensor([k == 0, k in (0, 57)])
            ages = timing.at(k, fresh)
            rgb = torch.full((2, 3, 1, 1), k, dtype=torch.uint8)
            stack = history.sample(rgb, k, fresh, frame_ages=ages)[:, ::3, 0, 0].long()
            expected = (k - ages).clamp_min(0)
            if k >= 57:
                expected[1].clamp_min_(57)
            self.assertTrue(torch.equal(stack, expected))
            if k >= 13:
                repeats += int(torch.equal(stack[0], previous[0]))
            previous = stack
        self.assertEqual(repeats, 30)

    def test_latency_is_not_applied_twice(self):
        with self.assertRaisesRegex(ValueError, "already includes"):
            load_config(PRESET, ["implementation.transfer_stress.rgb_delay_probabilities=[0.7,0.3]"])
        with self.assertRaisesRegex(ValueError, "frame ages"):
            load_config(PRESET, ["observation.rgb_timing_trace.frame_ages_steps=[[10,7,4,1],[11,9,5,2]]"])
