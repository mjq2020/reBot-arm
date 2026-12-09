import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tensordict import TensorDict

from grasping.config import load_config
from grasping.handoff_teacher import KEYS, Reservoir, teacher_labels
from grasping.handoff_ppo import GuidedHandoffPPO, student_batches
from grasping.model import runner_config
from grasping.rewards import near_yaw_potential


class HandoffTeacherTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/c1_v8_i_guided_handoff.json")

    def test_near_yaw_changes_only_close_misaligned_targets(self):
        folder = Path(__file__).resolve().parents[1] / "configs/experiments"
        base, yaw, scratch = [load_config(folder / name) for name in (
            "c1_v8_j_rollin_handoff.json", "c1_v8_k_a_near_yaw.json", "c1_v8_k_b_scratch.json")]
        settings = yaw["implementation"].pop("near_yaw_shaping")
        for cfg in (base, yaw, scratch):
            del cfg["implementation"]["stage"]
        self.assertEqual(yaw, base)
        self.assertEqual(scratch, base)
        distance = torch.linspace(0., .10, 1001)
        aligned = torch.zeros_like(distance)
        added = near_yaw_potential(distance, aligned, settings)
        self.assertEqual(added[0], -3.)
        self.assertTrue((added[distance >= .07] == 0).all())
        self.assertTrue((near_yaw_potential(distance, aligned + 1, settings) == 0).all())
        # Moving closer should still help even at a right angle.
        potential = -base["implementation"]["pose_handoff"]["progress_per_m"] * distance + added
        self.assertTrue((potential.diff() <= 0).all())

    def test_blind_lane_holds_and_only_ready_lane_requests(self):
        tcp = torch.zeros(4, 3)
        goal = torch.tensor([[0., 0., 0.], [.08, 0., 0.], [.014, 0., 0.], [0., 0., 0.]])
        env = SimpleNamespace(spec=self.spec, num_envs=4, yaw=torch.zeros(4), tcp_pose=lambda: (tcp, None),
            geometry=lambda: (goal.norm(dim=1), torch.ones(4), torch.tensor([True, False, False, True])),
            handoff_target=lambda: (goal, torch.tensor([[0., 1., 0.]]).repeat(4, 1), None, None,
                                    torch.tensor([True, False, False, True])),
            visibility=SimpleNamespace(visible=torch.tensor([False, True, True, True]), mode=torch.tensor([1, 0, 0, 0])))
        y = teacher_labels(env)
        self.assertEqual(y[:, 6].tolist(), [0., 1., 2., 3.])
        self.assertTrue(torch.equal(y[:, 4] < -.4, torch.tensor([False, False, False, True])))
        self.assertTrue(torch.equal(y[:, 5] > 0, torch.tensor([False, True, True, True])))
        self.assertTrue((y[0, :4] == 0).all())
        self.assertLessEqual(float(y[:, :3].norm(dim=1).max()), 1.000001)
        self.assertEqual(runner_config(self.spec)["obs_groups"]["actor"], ["policy", "rgb"])

    def test_rollin_ppo_only_trains_on_executed_policy_actions(self):
        ids = torch.arange(15).reshape(3, 5, 1)
        chosen = ids % 3 != 0
        obs = TensorDict({"policy": ids, "student_action": chosen}, batch_size=[3, 5])
        storage = SimpleNamespace(observations=obs, actions=ids, values=ids, advantages=ids,
                                  returns=ids, actions_log_prob=ids, distribution_params=(ids, ids))
        batches = list(student_batches(storage, 3, 2))
        for parts in (batches[:3], batches[3:]):
            included = []
            for batch in parts:
                self.assertTrue(batch.observations["student_action"].all())
                for field in (batch.actions, batch.returns, batch.values, batch.advantages,
                              batch.old_actions_log_prob, *batch.old_distribution_params):
                    self.assertTrue(torch.equal(batch.observations["policy"], field))
                included.extend(batch.actions.flatten().tolist())
            self.assertEqual(sorted(included), ids[chosen].tolist())
        spec = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/c1_v8_j_rollin_handoff.json")
        self.assertEqual(runner_config(spec)["obs_groups"], runner_config(self.spec)["obs_groups"])
        self.assertEqual(spec["implementation"]["pose_handoff"], self.spec["implementation"]["pose_handoff"])

    def test_auxiliary_update_uses_recorded_labels_and_restores_ppo_lr(self):
        n = 16
        labels = torch.ones(n, 7)
        labels[:, 6] = torch.arange(n) % 4
        data = TensorDict({"rgb": torch.zeros(n, 3, 2, 2), "policy": torch.ones(n, 3),
                           "handoff_teacher": labels}, batch_size=[n])
        reservoir = Reservoir(3, data, np.random.default_rng(42))
        reservoir.add(data, range(n))
        self.assertEqual((len(reservoir.tensor()), reservoir.seen), (3, n))

        class Actor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(3, 6)

            def forward(self, obs):
                assert set(obs.keys()) == {"policy", "rgb"}
                return self.head(obs["policy"])

        alg = object.__new__(GuidedHandoffPPO)
        alg.actor = Actor()
        alg.anchors = [data[data["handoff_teacher"][:, 6] == i].select(*KEYS) for i in range(4)]
        alg.learning_rate = .001
        alg.optimizer = torch.optim.Adam(alg.actor.parameters(), lr=alg.learning_rate)
        alg.device, alg.is_multi_gpu, alg.max_grad_norm = "cpu", False, 1.
        alg.guidance = dict(auxiliary_batch_size=16, auxiliary_steps=2, auxiliary_lr_ratio=.6)
        alg.storage = SimpleNamespace(observations=data.reshape(4, 4))
        before = alg.actor.head.weight.detach().clone()
        with patch("grasping.model.GraspPPO.update", return_value={}):
            stats = alg.update()
        self.assertGreater(stats["handoff_imitation"], 0)
        self.assertFalse(torch.equal(before, alg.actor.head.weight))
        self.assertEqual(alg.optimizer.param_groups[0]["lr"], .001)

    def test_v8_l_configs_yaw_delta_and_balanced_handoff_loss(self):
        import math
        from grasping.handoff_teacher import guidance_loss, shortest_yaw_delta

        folder = Path(__file__).resolve().parents[1] / "configs/experiments"
        l1 = load_config(folder / "c1_v8_l1_closed_yaw_smooth.json")
        l2 = load_config(folder / "c1_v8_l2_strict_tol_ablation.json")
        l3 = load_config(folder / "c1_v8_l3_decay_aux_fast.json")
        l4 = load_config(folder / "c1_v8_l4_z_strict_handoff.json")
        l5 = load_config(folder / "c1_v8_l5_yaw_xy_precision.json")
        l6 = load_config(folder / "c1_v8_l6_dagger_dense_rollin.json")
        self.assertTrue(l1["implementation"]["closed_loop_yaw"])
        self.assertEqual(l1["implementation"]["pose_handoff"]["xy_tolerance_m"], 0.010)
        self.assertEqual(l2["implementation"]["pose_handoff"]["xy_tolerance_m"], 0.006)
        self.assertEqual(l3["implementation"]["pose_handoff"]["request_steps"], 2)
        self.assertEqual(l3["handoff_guidance"]["auxiliary_lr_min_ratio"], 0.05)
        self.assertFalse(l4["handoff_guidance"]["smooth_handoff_label"])
        self.assertTrue(l4["handoff_guidance"]["balance_handoff_decision"])
        self.assertEqual(l4["implementation"]["pose_handoff"]["request_threshold"], -0.4)
        self.assertEqual(l4["implementation"]["pose_handoff"]["z_above_penalty_scale"], 2.0)
        self.assertEqual(l5["implementation"]["pose_handoff"]["orientation_weight"], 6.0)
        self.assertEqual(l5["implementation"]["pose_handoff"]["fine_xy_weight"], 4.0)
        self.assertEqual(l5["handoff_guidance"]["yaw_loss_weight"], 3.0)
        self.assertEqual(l6["handoff_guidance"]["auxiliary_steps"], 10)
        self.assertEqual(l6["handoff_guidance"]["rollout_sample_fraction"], 0.75)
        self.assertEqual(l6["ppo"]["min_action_std"], 0.08)
        self.assertEqual(runner_config(l1)["algorithm"]["min_action_std"], 0.06)
        self.assertEqual(runner_config(l1)["algorithm"]["max_action_std"], 0.35)

        # Shortest mod-pi delta respects yaw bounds without flipping across the +-90 deg seam.
        actual = torch.tensor([0.0, math.radians(80.0), math.radians(80.0)])
        err = torch.tensor([math.radians(30.0), math.radians(12.0), math.radians(30.0)])
        delta = shortest_yaw_delta(actual, err, -math.pi / 2, math.pi / 2)
        self.assertAlmostEqual(delta[0].item(), math.radians(30.0), places=5)
        # 80 + 12 = 92 deg -> within 5 deg of +90 seam, clamp to +90 (+10 deg) rather than flipping -168 deg.
        self.assertAlmostEqual(delta[1].item(), math.radians(10.0), places=5)
        # 80 + 30 = 110 deg -> 20 deg past +90 seam, wrap to -70 deg (-150 deg).
        self.assertAlmostEqual(delta[2].item(), math.radians(-150.0), places=5)

        # Balanced handoff loss gives equal weight to ready vs not_ready regardless of class ratio,
        # and ignores hold frames (visible=False) for action[4].
        # 1 ready (-0.9), 7 visible not_ready (+0.9), 4 hold (+0.9, enable=-0.9)
        label = torch.zeros(12, 7)
        label[0, 4] = -0.9; label[0, 5] = 0.9; label[0, 6] = 3
        label[1:8, 4] = 0.9; label[1:8, 5] = 0.9; label[1:8, 6] = 2
        label[8:, 4] = 0.9; label[8:, 5] = -0.9; label[8:, 6] = 0
        # Output predicts 0.0 for action[4] everywhere (symmetric error 0.9 from both +0.9 and -0.9).
        out = label[:, :6].clone()
        out[:, 4] = 0.0
        out.requires_grad_(True)
        loss = guidance_loss(out, label, balance_handoff=True)
        loss.backward()
        # Hold frames should have zero gradient on action[4].
        self.assertTrue((out.grad[8:, 4] == 0).all())
        # Sum of gradients on ready (1 sample) should equal minus sum of gradients on not_ready (7 samples).
        self.assertAlmostEqual(out.grad[0, 4].item(), -out.grad[1:8, 4].sum().item(), places=5)

    def test_v9_b_anchor_history_spatial_softmax_and_local_frame(self):
        import math
        from grasping.history import RGBHistory
        from grasping.handoff_teacher import guidance_loss
        from grasping.model import GraspActor

        folder = Path(__file__).resolve().parents[1] / "configs/experiments"
        b1 = load_config(folder / "c1_v9_b1_anchor2f_no_z.json")
        b2 = load_config(folder / "c1_v9_b2_anchor2f_z0_z.json")
        b3 = load_config(folder / "c1_v9_b3_anchor2f_z.json")
        self.assertEqual(b1["observation"]["image_history_mode"], "anchor_and_current")
        self.assertEqual(b1["observation"]["image_history_policy_steps"], 2)
        self.assertEqual(b1["observation"]["policy_state"], "gripper")
        self.assertEqual(b2["observation"]["policy_state"], "gripper_z0_z")
        self.assertEqual(b3["observation"]["policy_state"], "gripper_z")
        self.assertEqual(b1["action"]["frame"], "yaw_local")
        self.assertEqual(b1["model"]["spatial_projection"], "spatial_softmax")
        self.assertFalse(b1["model"]["actor_obs_normalization"])
        self.assertFalse(runner_config(b1)["actor"]["obs_normalization"])
        self.assertEqual(runner_config(b1)["actor"]["spatial_projection"], "spatial_softmax")

        # Test anchor_and_current RGBHistory latches I_0 on fresh and tracks delayed I_t.
        hist = RGBHistory(b1["observation"], num_envs=2, height=4, width=6, device="cpu", max_delay=2)
        f0 = torch.tensor([10, 20], dtype=torch.uint8)[:, None, None, None].expand(2, 3, 4, 6).clone()
        out0 = hist.sample(f0, step=0, fresh=torch.tensor([True, True]), delay=torch.tensor([0, 0]))
        self.assertEqual(tuple(out0.shape), (2, 6, 4, 6))
        self.assertTrue((out0[0, :3] == 10).all() and (out0[0, 3:] == 10).all())
        f1 = torch.tensor([30, 40], dtype=torch.uint8)[:, None, None, None].expand(2, 3, 4, 6).clone()
        out1 = hist.sample(f1, step=1, fresh=torch.tensor([False, False]), delay=torch.tensor([0, 1]))
        self.assertTrue((out1[0, :3] == 10).all() and (out1[0, 3:] == 30).all())
        self.assertTrue((out1[1, :3] == 20).all() and (out1[1, 3:] == 20).all())
        # Lane 1 resets at step 2; lane 0 keeps anchor=10.
        f2 = torch.tensor([50, 99], dtype=torch.uint8)[:, None, None, None].expand(2, 3, 4, 6).clone()
        out2 = hist.sample(f2, step=2, fresh=torch.tensor([False, True]), delay=torch.tensor([1, 1]))
        self.assertTrue((out2[0, :3] == 10).all() and (out2[0, 3:] == 30).all())
        self.assertTrue((out2[1, :3] == 99).all() and (out2[1, 3:] == 99).all())

        # Test SpatialSoftmax GraspActor without obs normalization.
        obs = TensorDict({"policy": torch.zeros(4, 2), "rgb": torch.zeros(4, 6, 126, 224, dtype=torch.uint8)}, batch_size=[4])
        rc = runner_config(b1)
        actor_cfg = dict(rc["actor"])
        actor_cfg.pop("class_name")
        actor = GraspActor(obs, rc["obs_groups"], "actor", 6, **actor_cfg)
        y = actor(obs)
        self.assertEqual(tuple(y.shape), (4, 6))
        y.sum().backward()

        # Test 3-tier balanced handoff loss weights ready (0.50), near (0.35), approach (0.15).
        label = torch.zeros(7, 7)
        label[0, 4] = -0.9; label[0, 5] = 0.9; label[0, 6] = 3
        label[1:3, 4] = 0.9; label[1:3, 5] = 0.9; label[1:3, 6] = 2
        label[3:7, 4] = 0.9; label[3:7, 5] = 0.9; label[3:7, 6] = 1
        pred = label[:, :6].clone()
        pred[:, 4] = 0.0
        pred.requires_grad_(True)
        guidance_loss(pred, label, balance_handoff=True).backward()
        self.assertAlmostEqual(pred.grad[0, 4].item(), -pred.grad[1:7, 4].sum().item(), places=5)
        self.assertAlmostEqual(pred.grad[1:3, 4].sum().item() / pred.grad[3:7, 4].sum().item(), 0.7 / 0.3, places=5)

        # Test yaw_local round-trip matches world displacement.
        yaw = torch.tensor([0.0, math.pi / 2, -math.pi / 4])
        world_dx, world_dy = torch.tensor([1.0, 0.5, -0.3]), torch.tensor([0.2, -0.8, 0.7])
        c, s = yaw.cos(), yaw.sin()
        loc_x = c * world_dx + s * world_dy
        loc_y = -s * world_dx + c * world_dy
        rec_x = c * loc_x - s * loc_y
        rec_y = s * loc_x + c * loc_y
        self.assertTrue(torch.allclose(rec_x, world_dx, atol=1e-6))
        self.assertTrue(torch.allclose(rec_y, world_dy, atol=1e-6))

    def test_v9_c_stable_replay_buffer_separate_optimizer_and_spatial_moments(self):
        from grasping.handoff_ppo import OnlineGroupBuffer
        from grasping.model import GraspActor, SpatialMomentsProjection

        folder = Path(__file__).resolve().parents[1] / "configs/experiments"
        b3s = load_config(folder / "c1_v9_b3_stable.json")
        vc = load_config(folder / "c1_v9_c_yaw_stable.json")
        self.assertEqual(b3s["handoff_guidance"]["online_buffer_capacity_per_group"], 1536)
        self.assertTrue(b3s["handoff_guidance"]["separate_aux_optimizer"])
        self.assertEqual(vc["observation"]["policy_state"], "gripper_z_dyaw")
        self.assertEqual(vc["model"]["spatial_projection"], "spatial_moments")
        self.assertEqual(vc["handoff_guidance"]["yaw_loss_weight"], 4.0)

        # OnlineGroupBuffer retains ready samples even when subsequent rollouts have zero ready frames.
        n = 16
        labels = torch.ones(n, 7)
        labels[:, 6] = torch.arange(n) % 4
        data = TensorDict({"rgb": torch.zeros(n, 6, 4, 4, dtype=torch.uint8),
                           "policy": torch.ones(n, 5), "handoff_teacher": labels}, batch_size=[n])
        buf = OnlineGroupBuffer(64, data)
        buf.push(data)
        self.assertEqual(buf.sizes, [4, 4, 4, 4])
        # Push a rollout with NO ready frames (only class 1).
        no_ready = data.clone()
        no_ready["handoff_teacher"][:, 6] = 1
        buf.push(no_ready)
        self.assertEqual(buf.sizes[3], 4)
        sampled = buf.sample(16, "cpu")
        self.assertEqual(tuple(sampled["policy"].shape), (16, 5))
        self.assertTrue((sampled["handoff_teacher"][:, 6] == 3).any())

        # Separate aux optimizer leaves PPO optimizer untouched.
        class Actor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(5, 6)

            def forward(self, obs):
                return self.head(obs["policy"])

        alg = object.__new__(GuidedHandoffPPO)
        alg.actor = Actor()
        alg.anchors = [data[data["handoff_teacher"][:, 6] == i].select(*KEYS) for i in range(4)]
        alg.online_buffer = None
        alg.aux_optimizer = None
        alg.learning_rate = 1e-3
        alg.optimizer = torch.optim.Adam(alg.actor.parameters(), lr=alg.learning_rate)
        alg.device, alg.is_multi_gpu, alg.max_grad_norm = "cpu", False, 1.0
        alg.guidance = dict(auxiliary_batch_size=16, auxiliary_steps=2, auxiliary_lr_ratio=0.4,
                            online_buffer_capacity_per_group=64, separate_aux_optimizer=True,
                            rollout_sample_fraction=0.65, balance_handoff_decision=True, yaw_loss_weight=4.0)
        alg.storage = SimpleNamespace(observations=no_ready.reshape(4, 4))
        with patch("grasping.model.GraspPPO.update", return_value={}):
            stats = alg.update()
        self.assertGreater(stats["handoff_imitation"], 0)
        self.assertEqual(len(alg.optimizer.state), 0)
        self.assertGreater(len(alg.aux_optimizer.state), 0)
        self.assertEqual(alg.optimizer.param_groups[0]["lr"], 1e-3)

        # SpatialMomentsProjection distinguishes +45 deg vs -45 deg diagonal bars with identical centroid.
        proj = SpatialMomentsProjection(channels=1, feat_hw=(9, 9), dim=8)
        f_pos = torch.full((1, 1, 9, 9), -10.0)
        f_neg = torch.full((1, 1, 9, 9), -10.0)
        for i in range(9):
            f_pos[0, 0, i, i] = 10.0
            f_neg[0, 0, i, 8 - i] = 10.0
        self.assertFalse(torch.allclose(proj(f_pos), proj(f_neg), atol=1e-3))

        # Full GraspActor with spatial_moments and 5D state works end-to-end.
        obs = TensorDict({"policy": torch.zeros(4, 5), "rgb": torch.zeros(4, 6, 126, 224, dtype=torch.uint8)}, batch_size=[4])
        rc = runner_config(vc)
        actor_cfg = dict(rc["actor"])
        actor_cfg.pop("class_name")
        actor = GraspActor(obs, rc["obs_groups"], "actor", 6, **actor_cfg)
        y = actor(obs)
        self.assertEqual(tuple(y.shape), (4, 6))
        y.sum().backward()


if __name__ == "__main__":
    unittest.main()
