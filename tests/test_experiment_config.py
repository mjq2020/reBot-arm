import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from grasping.config import load_config
from grasping.object_library import sample_separated_layout
from grasping.model import GraspActor, runner_config
from tensordict import TensorDict
from grasping.rewards import attempt_reward, grasp_potential

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/grasping_v1.json"


class ExperimentTests(unittest.TestCase):
    def test_height_only_variant(self):
        original = load_config(BASE)
        raised = load_config(ROOT / "configs/experiments/c1_20cm.json")
        self.assertEqual(raised["implementation"]["start_height_above_table_m"], .20)
        derived = raised["implementation"]["training_start_joint_positions_rad"]
        # Previously validated at 20 cm with unchanged XY and wrist orientation.
        np.testing.assert_allclose(derived, [0, -1.83112316, -1.79171904, 1.53139588, 0, .00009989], atol=2e-7)
        for key in ("training_start_joint_positions_rad", "start_height_above_table_m"):
            raised["implementation"].pop(key)
            original["implementation"].pop(key)
        self.assertEqual(raised, original)
        with self.assertRaisesRegex(ValueError, "workspace"):
            load_config(BASE, ["implementation.start_height_above_table_m=0.4"])

    def test_configuration_errors_before_sim(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            load_config(BASE, ["reward.typo=12"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loop.json"
            path.write_text('{"extends": "loop.json"}')
            with self.assertRaisesRegex(ValueError, "Circular"):
                load_config(path)

    def test_launcher_precedence(self):
        for script in ["train_grasping.py", "start_grasping_training.py"]:
            result = subprocess.check_output([sys.executable, ROOT / "scripts" / script, "--config", BASE,
                                              "--set", "ppo.num_envs=4", "--num-envs", "8",
                                              "--set", "ppo.num_mini_batches=2", "--set", "ppo.save_interval=3",
                                              "--set", "ppo.initial_max_iterations=7", "--seed", "5",
                                              "--print-config"], text=True)
            preview = json.loads(result)
            ppo = preview["spec"]["ppo"]
            self.assertEqual((ppo["num_envs"], ppo["num_mini_batches"], ppo["save_interval"]), (8, 2, 3))
            self.assertEqual((preview["seed"], preview["iterations"]), (5, 7))

    def test_c1_rewards_and_priority(self):
        distance, grip, lift = torch.tensor([.08]), torch.tensor([True]), torch.tensor([.025])
        settings = load_config(BASE)["reward"]
        phi = grasp_potential(distance, grip, lift, settings["potential"], .05)
        torch.testing.assert_close(phi, torch.exp(torch.tensor([-1.])) + 1)
        unsafe, lost, success = torch.eye(4, dtype=torch.bool)[:3]
        timeout = ~(unsafe | lost | success)
        actions = torch.ones((4, 5))
        def rewards(config):
            return attempt_reward(config, phi, torch.ones(4), actions, -actions, .1,
                                  ~timeout, timeout, unsafe, lost | unsafe, success | lost)
        baseline = torch.tensor([-5., -2., 10., -1.]) - 1. - .005 - .01 + timeout * .99 * phi
        torch.testing.assert_close(rewards(settings), baseline)
        changed = load_config(BASE, ["reward.stable_grasp_terminal=20", "reward.time_cost_per_s=-0.15"])["reward"]
        torch.testing.assert_close(rewards(changed), baseline + success * 10. - .01)

    def test_model_size_overrides_reach_the_actor(self):
        spec = load_config(BASE, ["model.conv_channels=[8,12,16]", "model.visual_embedding_dim=32",
                                  "model.actor_hidden_dims=[64]", "model.critic_hidden_dims=[80]"])
        config = runner_config(spec)
        obs = TensorDict({"policy": torch.zeros(2, 27), "rgb": torch.zeros(2, 6, 72, 128)}, [2])
        kwargs = config["actor"].copy()
        kwargs.pop("class_name")
        actor = GraspActor(obs, config["obs_groups"], "actor", 5, **kwargs)
        self.assertEqual((actor.encoder[0].out_channels, actor.visual_dim), (8, 32))
        self.assertEqual(config["critic"]["hidden_dims"], [80])
        self.assertEqual(tuple(actor(obs).shape), (2, 5))

    def test_yaw_range_applies_to_edge_layout(self):
        items = [{"size_m": [.03, .04, .02]}] * 3
        layout = sample_separated_layout(items, np.random.default_rng(42), [-.2, -.1], [.2, .1],
                                         edge_band=.15, yaw_range=(.3, .3))
        self.assertEqual([yaw for _, yaw in layout], [.3] * len(items))
