import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from pxr import Usd, UsdGeom
from tensordict import TensorDict

from grasping.approach import ApproachReward
from grasping.config import load_config
from grasping.history import RGBHistory
from grasping.model import GraspActor, runner_config


class TestPolicyExpansion(unittest.TestCase):
    def test_chunked_visual_backward_matches_full_minibatch(self):
        torch.manual_seed(19)
        rgb = torch.randint(256, (7, 12, 48, 80), dtype=torch.uint8)
        obs = TensorDict({"rgb": rgb, "policy": torch.randn(7, 27)}, [7])
        actor = GraspActor(obs, {"actor": ["policy", "rgb"]}, "actor", 6)
        actions = actor(obs)
        actions.square().mean().backward()
        reference = {n: v.grad.clone() for n, v in actor.named_parameters() if v.grad is not None}
        actor.zero_grad(set_to_none=True)
        actor.visual_microbatch_size = 3
        chunked = actor(obs)
        torch.testing.assert_close(chunked, actions)
        chunked.square().mean().backward()
        for name, value in actor.named_parameters():
            if name in reference:
                torch.testing.assert_close(value.grad, reference[name], atol=1e-7, rtol=1e-4)

    def test_double_capacity_preserves_actions_and_activates_new_units(self):
        torch.manual_seed(47)
        presets = Path(__file__).resolve().parents[1] / "configs/experiments"
        old, wide = [load_config(presets / f"c1_visible_or_hold_tabletops_sim2real_moderate{suffix}.json")
                     for suffix in ("", "_actor2x")]
        obs = TensorDict({"rgb": torch.randint(256, (8, 12, 90, 160), dtype=torch.uint8),
                          "policy": torch.randn(8, 27)}, [8])

        def actor(spec):
            runner = runner_config(spec)
            args = runner["actor"].copy()
            args.pop("class_name")
            return GraspActor(obs, runner["obs_groups"], "actor", 6, **args)

        teacher, student = actor(old), actor(wide)
        teacher.obs_normalizer.update(obs["policy"] * 3 + 2)
        student.initialize_wider_actor(teacher.state_dict(), old, wide)
        actions = student(obs)
        torch.testing.assert_close(actions, teacher(obs), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(student.distribution.std_param, teacher.distribution.std_param)
        n = old["model"]["actor_hidden_dims"][-1]
        optim = torch.optim.SGD(student.parameters(), lr=.01)
        actions.square().mean().backward()
        self.assertGreater(student.mlp[-1].weight.grad[:, n:].abs().sum().item(), 0.)
        optim.step()
        optim.zero_grad()
        student(obs).square().mean().backward()
        self.assertGreater(student.encoder[0].weight.grad[24:].abs().sum().item(), 0.)
        with self.assertRaisesRegex(ValueError, "adaptive_pool_hw"):
            student.initialize_wider_actor(teacher.state_dict(), old,
                                           {**wide, "model": {**wide["model"], "adaptive_pool_hw": [10, 6]}})

    def test_old_actions_match_and_finer_grid_can_learn(self):
        torch.manual_seed(32)
        rgb = torch.randint(256, (2, 12, 90, 160), dtype=torch.uint8)
        state = torch.randn(2, 27)

        def make_actor(version, images):
            path = Path(__file__).resolve().parents[1] / f"configs/grasping_v{version}.json"
            cfg = runner_config(json.loads(path.read_text()))
            args = cfg["actor"].copy()
            args.pop("class_name")
            obs = TensorDict({"rgb": images, "policy": state}, [len(images)])
            return GraspActor(obs, cfg["obs_groups"], "actor", 5, **args), obs

        teacher, previous = make_actor(3, rgb[:, -6:])
        actor, current = make_actor(4, rgb)
        actor.initialize_from_c3(teacher.state_dict())
        out = actor(current)
        torch.testing.assert_close(out, teacher(previous), atol=1e-5, rtol=1e-5)
        out.sum().backward()
        self.assertGreater(actor.encoder[6].fine[-1].weight.grad.abs().sum().item(), 0.)


class TestHistory(unittest.TestCase):
    def test_camera_skew_with_partial_same_step_reset(self):
        cfg = {"image_history_policy_steps": 4}
        history = RGBHistory(cfg, 3, 1, 1, "cpu", max_delay=4)
        delay = torch.tensor([1, 0, 4])
        for t in range(12):
            frame = torch.full((3, 3, 1, 1), t, dtype=torch.uint8)
            obs = history.sample(frame, t, torch.full((3,), t == 0), delay)
            for lane, lag in enumerate(delay.tolist()):
                self.assertEqual(obs[lane, ::3, 0, 0].tolist(), [max(0, t-lag-age) for age in (3, 2, 1, 0)])
        reset = history.sample(torch.full_like(frame, 90), t, torch.tensor([True, False, True]), delay)
        self.assertTrue(reset[0].eq(90).all())
        self.assertTrue(torch.equal(reset[1], obs[1]))
        after = history.sample(torch.full_like(frame, 80), t+1, torch.zeros(3, dtype=torch.bool), delay)
        self.assertTrue(after[0].eq(90).all())
        self.assertTrue(after[2].eq(90).all())

    def test_temporal_order_and_reset_inside_same_step(self):
        for ages in ([1, 0], [6, 3, 1, 0]):
            cfg = {"image_history_policy_steps": len(ages), "image_history_offsets": ages}
            history = RGBHistory(cfg, 2, 1, 1, "cpu")
            for step in range(15):
                image = torch.full((2, 3, 1, 1), step, dtype=torch.uint8)
                fresh = torch.tensor([step == 0, step in (0, 7)])
                obs = history.sample(image, step, fresh)
                self.assertEqual(obs[0, ::3, 0, 0].tolist(), [max(0, step - t) for t in ages])
                self.assertEqual(obs[1, ::3, 0, 0].tolist(), [max(7 if step >= 7 else 0, step - t) for t in ages])
                repeated = history.sample(image, step, torch.tensor([False, False]))
                self.assertTrue(torch.equal(obs, repeated))
            fresh = history.sample(torch.full_like(image, 51), step, torch.tensor([True, False]))
            self.assertTrue(fresh[0].eq(51).all())
            self.assertTrue(torch.equal(fresh[1], obs[1]))
            self.assertEqual(obs[0, -1, 0, 0].item(), 14)


class TestApproach(unittest.TestCase):
    def setUp(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, "/Env/Room/Wrist/Mount")
        UsdGeom.Camera.Define(stage, "/Env/Room/Wrist/Mount/RGB")
        env = self.env = SimpleNamespace(num_envs=1, device="cpu", ee_id=0, contact_threshold=.1, extras={"log": {}})
        env.scene = SimpleNamespace(stage=stage, env_prim_paths=["/Env"])
        camera_cfg = SimpleNamespace(prim_path="{ENV_REGEX_NS}/Room/Wrist/Mount/RGB", width=160, height=90)
        intr = torch.tensor([[[80., 0., 80.], [0., 80., 45.], [0., 0., 1.]]])
        env.camera = SimpleNamespace(cfg=camera_cfg, data=SimpleNamespace(intrinsic_matrices=SimpleNamespace(torch=intr)))
        pose = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]])
        env.robot = SimpleNamespace(data=SimpleNamespace(body_link_pose_w=SimpleNamespace(torch=pose[:, None])))
        env.object = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose.clone())))
        self.target_point = torch.tensor([[0., 0., -.01]])
        self.contacts = torch.zeros(1, 2)
        env.tcp_pose = lambda: (pose[:, :3], pose[:, 3:])
        env.grasp_reference_world = lambda: self.target_point
        env.finger_forces = lambda: self.contacts
        env.target = torch.zeros(1, dtype=torch.long)
        env.was_grasped = torch.tensor([False])
        env.opening = torch.tensor([.06])
        env.items = [{"size_m": [.03, .03, .03], "family": "cuboid"}]
        env.vertices = torch.tensor([[[-.015, -.015, 0.], [.015, .015, 0.]]])
        cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/grasping_v4.json").read_text())
        self.guidance = ApproachReward(env, cfg["reward"]["approach"])

    def step(self, aperture_change=0., dz=0.):
        self.guidance.before_action(self.env)
        self.env.opening += aperture_change
        self.env.tcp_pose()[0][:, 2] += dz
        return self.guidance.reward(self.env).item()

    def test_reopening_wait_and_contact(self):
        self.assertEqual(self.step(.002), 0.)
        self.assertEqual(self.step(-.002), 0.)  # Open, then commit to closing.
        self.assertLess(self.step(.002), 0.)
        self.guidance.reset(slice(None))
        for _ in range(4):
            self.assertEqual(self.step(), 0.)
        self.assertLess(self.step(), 0.)
        self.contacts[0, 0] = .5  # A single obstructed fingertip can back out.
        self.assertEqual(self.step(.004), 0.)

    def test_offscreen_descent_and_escape(self):
        self.target_point[0, 0] = .20
        down = self.step(dz=-.004)
        up = self.step(dz=.004)
        self.assertLess(down, up)
        self.assertLess(up, 0.)
        self.guidance.visibility_penalty_scale = 0.
        self.assertEqual(self.step(dz=-.004), 0.)
        self.assertEqual(self.env.extras["log"]["Approach/blind_descent_fraction"].item(), 1.)
        self.target_point[0, 0] = 0.
        self.assertEqual(self.step(), 0.)
        self.assertEqual(self.step(-.002), 0.)
        self.assertLess(self.step(.002), 0.)  # Reopening is still penalized.


if __name__ == "__main__":
    unittest.main()
