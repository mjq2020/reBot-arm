import unittest

import torch

from grasping.first_lift import FirstLift
from grasping.visibility_control import VisibilityControl


class TestFirstLift(unittest.TestCase):
    def test_only_jointly_lifted_distance_is_credited_once(self):
        tracker = FirstLift({"height_m": .01, "weight": 1.}, 1, "cpu")

        def step(grip, lift, tcp, unsupported=True, eligible=True):
            tracker.sample(torch.tensor([grip]), torch.tensor([lift]), torch.tensor([tcp]), torch.tensor([unsupported]))
            return tracker.reward(torch.tensor([eligible])).item()

        self.assertEqual(step(False, .0, .05), 0.)
        self.assertEqual(step(True, .0, .0), 0.)
        self.assertEqual(step(True, .0, .01), 0.)  # empty upward motion
        self.assertEqual(step(True, .005, -.001), 0.)  # rolling/pushing
        self.assertEqual(step(True, .005, .005, False), 0.)  # external support
        self.assertAlmostEqual(step(True, .005, .004), .4)
        self.assertEqual(step(False, .0, .0), 0.)
        self.assertEqual(step(True, .0, .0), 0.)
        self.assertEqual(step(True, .004, .004), 0.)  # regrasp below previous peak
        self.assertAlmostEqual(step(True, .02, .02), .6)
        self.assertEqual(step(True, .03, .03), 0.)
        tracker.reset(torch.tensor([0]))
        self.assertEqual(step(True, .0, .0), 0.)
        self.assertEqual(step(True, .01, .01, eligible=False), 0.)
        self.assertEqual(step(True, .01, .01), 0.)

    def test_reset_one_lane_and_exclude_regrasp_above_height(self):
        tracker = FirstLift({"height_m": .01, "weight": 0.}, 2, "cpu")
        grip = torch.tensor([True, True])
        tracker.sample(grip, torch.tensor([.0, .025]), torch.tensor([.0, .025]), grip)
        tracker.sample(grip, torch.tensor([.02, .05]), torch.tensor([.02, .05]), grip)
        self.assertEqual(tracker.reward(grip).tolist(), [0., 0.])
        torch.testing.assert_close(tracker.peak, torch.tensor([.01, .0]))
        tracker.reset(torch.tensor([1]))
        self.assertEqual(tracker.gripping.tolist(), [True, False])

    def test_conversion_uses_only_visible_bilateral_episodes(self):
        totals = torch.tensor([[12, 5, 1, 0., 10, 7], [0]*6, [8, 0, 2, .01, 1, 0]])
        result = VisibilityControl.metrics(totals)
        self.assertEqual(result["lift_1cm_given_bilateral_rate"], .7)
        self.assertEqual(result["visible_grasp_rate"], 5/12)
