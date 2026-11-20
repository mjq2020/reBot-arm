import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from grasping.model import runner_config
from grasping.object_library import sample_separated_layout
from grasping.pad_contact import inner_pad_pair
from grasping.pregrasp import PregraspReward
from grasping.table_ppo import TableActor, TablePPO, VisibilityPenaltySchedule, learning_rate_at

SPEC = json.loads((Path(__file__).resolve().parents[1] / "configs/grasping_v5.json").read_text())


class TestTableTraining(unittest.TestCase):
    def test_pregrasp_credit_is_bounded_per_object_across_retries(self):
        cfg = dict(progress_range_m=.35, progress_bonus_max=1.4, milestone_bonus=.75,
                   xy_tolerance_m=.02, height_min_m=.04, height_max_m=.08, min_opening_m=.04)
        tracker = PregraspReward(cfg, torch.ones(1, 2, dtype=torch.bool))
        row = torch.tensor([0])

        def step(before, after, *, target=0, height=.06, opening=.05, free=True, eligible=True):
            return torch.stack(tracker.step(row, torch.tensor([target]), torch.tensor([before]), torch.tensor([after]),
                                            torch.tensor([[0., 0., height]]), torch.tensor([opening]),
                                            torch.tensor([free]), torch.tensor([eligible]))).flatten()

        torch.testing.assert_close(step(.30, .20, height=.20), torch.tensor([0., .4]))
        torch.testing.assert_close(step(.20, .06, eligible=False), torch.zeros(2))
        torch.testing.assert_close(step(.20, .06, opening=.02), torch.tensor([0., .56]))
        torch.testing.assert_close(step(.06, .06, free=False), torch.zeros(2))
        torch.testing.assert_close(step(.06, .06), torch.tensor([.75, 0.]))
        tracker.reached_this_attempt.zero_()  # Retry on the same table.
        torch.testing.assert_close(step(.30, .06), torch.zeros(2))
        self.assertTrue(tracker.reached_this_attempt.item())
        torch.testing.assert_close(step(.01, .01, target=1, height=.01), torch.zeros(2))
        torch.testing.assert_close(step(.06, .06, target=1), torch.tensor([.75, 0.]))
        tracker.reset_table(row)
        torch.testing.assert_close(step(.30, .06), torch.tensor([.75, .96]))
        tracker.settings["progress_bonus_max"] = 0.
        tracker.reset_table(row)
        torch.testing.assert_close(step(.30, .06), torch.tensor([.75, 0.]))

    def test_visibility_penalties_use_completed_attempts_and_latch_across_resume(self):
        settings = {"window_updates": 2, "min_attempts": 10, "min_contact_rate": .2}
        schedule = VisibilityPenaltySchedule(settings)
        schedule.observe(1, 1)
        self.assertFalse(schedule.enabled)
        schedule.observe(0, 8)
        restored = VisibilityPenaltySchedule(settings)
        restored.restore(json.loads(json.dumps(schedule.state_dict())))
        restored.observe(1, 2)  # The oldest update has left the window.
        self.assertFalse(restored.enabled)
        restored.observe(1, 8)
        self.assertTrue(restored.enabled)
        restored.observe(0, 100)
        self.assertTrue(restored.enabled)
        self.assertTrue(VisibilityPenaltySchedule(None).enabled)

    def test_inner_pads_reject_false_grasps(self):
        settings = json.loads((Path(__file__).resolve().parents[1] / "configs/grasping_v5_transfer.json").read_text())
        points = torch.tensor([[[-.01, 0., 0.], [-.012, 0., 0.]]]).repeat(7, 1, 1)
        forces = torch.tensor([[[0., 1., 0.], [0., -1., 0.]]]).repeat(7, 1, 1)
        opening = torch.full((7,), .03)
        forces[1, 1] = 0.             # one finger only
        forces[2, 1, 1] = 1.          # both pushed in the same direction
        points[3, 0, 0] = -.05        # rear of finger
        points[4, 0, 1] = .012        # outer face
        opening[5] = .0005            # empty closed jaws
        points[6, 1] = torch.nan      # no reported contact
        self.assertEqual(inner_pad_pair(points, forces, opening, settings["success"]["pad_contact"], .1).tolist(),
                         [True, False, False, False, False, False, False])

    def test_script_has_zero_policy_gradient_and_no_normalizer_weight(self):
        obs = TensorDict({"policy": torch.randn(3, 27), "rgb": torch.zeros(3, 12, 90, 160, dtype=torch.uint8),
                          "policy_active": torch.zeros(3, 1, dtype=torch.bool)}, batch_size=[3])
        cfg = runner_config(SPEC)
        kwargs = dict(cfg["actor"])
        del kwargs["class_name"]
        actor = TableActor(obs, cfg["obs_groups"], "actor", 5, **kwargs)
        torch.testing.assert_close(actor(obs.select("policy", "rgb")), actor(obs))
        act = actor(obs, stochastic_output=True).detach()
        (actor.get_output_log_prob(act) + actor.output_entropy).sum().backward()
        for param in actor.parameters():
            torch.testing.assert_close(param.grad, torch.zeros_like(param))
        actor.update_normalization(obs)
        self.assertEqual(actor.obs_normalizer.count.item(), 0)
        obs["policy_active"][0] = True
        actor.update_normalization(obs)
        self.assertEqual(actor.obs_normalizer.count.item(), 1)
        torch.testing.assert_close(actor.obs_normalizer.mean, obs["policy"][0])

    def test_transferred_actor_keeps_actions_with_fresh_exploration(self):
        obs = TensorDict({"policy": torch.randn(3, 27),
                          "rgb": torch.randint(0, 256, (3, 12, 90, 160), dtype=torch.uint8)}, [3])
        cfg = runner_config(SPEC)
        kwargs = dict(cfg["actor"], retain_c3_features=True)
        del kwargs["class_name"]
        source = TableActor(obs, cfg["obs_groups"], "actor", 5, **kwargs)
        target = TableActor(obs, cfg["obs_groups"], "actor", 5, **kwargs)
        with torch.no_grad():
            source.distribution.std_param.fill_(.1)
            source.obs_normalizer.count.fill_(50000)
            source.obs_normalizer._mean.fill_(.2)
        target.initialize_from_grasp_policy(source.state_dict(), .7)
        torch.testing.assert_close(target(obs), source(obs), rtol=0, atol=0)
        torch.testing.assert_close(target.distribution.std_param, torch.full((5,), .7))
        self.assertEqual(target.obs_normalizer.count.item(), 1024)

    def test_adaptive_kl_counts_only_policy_actions(self):
        cfg = runner_config(SPEC)
        kwargs = dict(cfg["actor"])
        del kwargs["class_name"]
        obs = TensorDict({"policy": torch.zeros(3, 27), "rgb": torch.zeros(3, 12, 90, 160, dtype=torch.uint8),
                          "policy_active": torch.tensor([[True], [False], [True]])}, [3])
        actor = TableActor(obs, cfg["obs_groups"], "actor", 5, **kwargs)
        actor(obs, stochastic_output=True)
        mean = torch.zeros(3, 5)
        std = torch.ones_like(mean)
        new_mean = mean.clone()
        new_mean[:, 0] = torch.tensor([1., 100., 3.])
        contributions = actor.get_kl_divergence((mean, std), (new_mean, std))
        torch.testing.assert_close(contributions.mean(), torch.tensor(2.5))
        obs["policy_active"].zero_()
        actor(obs, stochastic_output=True)
        torch.testing.assert_close(actor.get_kl_divergence((mean, std), (new_mean, std)), torch.zeros(3))

    def test_macro_preserves_table_return_without_policy_discount(self):
        active = torch.tensor([True, False, False, True, False])[:, None, None]
        zeros = torch.zeros(5, 1, 1)
        st = SimpleNamespace(observations={"policy_active": active}, num_transitions_per_env=5,
            dones=torch.tensor([0, 0, 0, 0, 1])[:, None, None], rewards=torch.tensor([5, 0, 5, 5, 15])[:, None, None],
            returns=zeros.clone(), values=zeros.clone(), advantages=zeros.clone())
        alg = SimpleNamespace(storage=st, gamma=.5, lam=1., critic=lambda _: torch.tensor([[99.]]))
        TablePPO.compute_returns(alg, None)
        torch.testing.assert_close(st.returns.flatten(), torch.tensor([13.75, 17.5, 17.5, 12.5, 15.]))
        self.assertTrue(st.advantages[~active].eq(0).all())

    def test_edge_sampling_and_lr_endpoints(self):
        rng = np.random.default_rng(117)
        items = [{"size_m": [.035, .03, .03]}] * 8
        for _ in range(100):
            layout = sample_separated_layout(items, rng, [-.24, -.075], [-.04, .23], edge_band=.15)
            unit = (np.array([p for p, _ in layout]) - [-.24, -.075]) / [.20, .305]
            self.assertTrue(((unit >= 0) & (unit <= 1)).all())
            self.assertLessEqual(np.minimum(unit, 1-unit).min(), .15)
        ppo = SPEC["ppo"]
        self.assertAlmostEqual(learning_rate_at(ppo, 0), .0002)
        self.assertAlmostEqual(learning_rate_at(ppo, 3499), .00005)
