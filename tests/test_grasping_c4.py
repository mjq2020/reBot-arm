import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from pxr import Usd, UsdGeom
from tensordict import TensorDict

from grasping.approach import ApproachReward
from grasping.history import RGBHistory
from grasping.model import GraspActor, runner_config


class TestPolicyExpansion(unittest.TestCase):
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
