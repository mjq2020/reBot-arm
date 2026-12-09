import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from rsl_rl.algorithms import PPO

from grasping.config import load_config
from grasping.object_library import sample_separated_layout
from grasping.model import GraspActor, GraspPPO, runner_config
from tensordict import TensorDict
from grasping.rewards import attempt_reward, grasp_potential

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/grasping_v1.json"


class ExperimentTests(unittest.TestCase):
    def test_mesh_handoff_library_and_rollout_contract(self):
        preset = load_config(ROOT / "configs/experiments/c1_v8_h_mesh_handoff.json")
        household = preset["household_training"]
        objects = json.loads((ROOT / household["library"]).read_text())["objects"]
        train = {o["id"] for o in objects if o["split"] == "train"}
        holdout = {o["id"] for o in objects if o["split"] == "holdout"}
        self.assertTrue(train.isdisjoint(holdout))
        self.assertGreater(len(train), 1)
        self.assertTrue(holdout)
        self.assertEqual(len(train) + len(holdout), len(objects))
        self.assertEqual(household["count_curriculum_policy_steps"], [[0, 1]])
        self.assertEqual(preset["action"]["components"][4], "request_handoff")
        self.assertEqual(preset["ppo"]["initial_max_iterations"], 10000)
        aperture = preset["implementation"]["pose_handoff"]["open_aperture_m"]
        for item in objects:
            label = item["handoff_label"]
            self.assertTrue((ROOT / item["usd"]).is_file())
            self.assertTrue(0 < label["width_m"] < aperture)
            self.assertTrue(np.isfinite(label["surface"]).all())
            self.assertAlmostEqual(np.linalg.norm(label["axis"]), 1.)

    def test_v8_single_mesh_pool_preserves_policy_and_separates_holdout(self):
        presets = ROOT / "configs/experiments"
        baseline = load_config(presets / "c1_v8_224x126_300ms_near_focus_recamera_timing.json")
        spec = load_config(presets / "c1_v8_recamera_single_objects.json")
        for key in ("action", "model", "reward", "ppo", "observation", "success"):
            self.assertEqual(spec[key], baseline[key])
        pool = spec["household_training"]
        self.assertEqual(pool["count_curriculum_policy_steps"], [[0, 1]])
        self.assertEqual(spec["implementation"]["visibility_control"]["empty_probability"], 0)
        objects = json.loads((ROOT / pool["library"]).read_text())["objects"]
        sets = [{r["source_identity"] for r in objects if r["split"] == split} for split in ("train", "holdout")]
        self.assertEqual([len(s) for s in sets], [18, 12])
        self.assertTrue(sets[0].isdisjoint(sets[1]))
        self.assertTrue(all(max(r["size_m"]) < .08 and r["mass_kg"] > 0 for r in objects))

    def test_square_camera_presets_only_change_the_frame_spacing(self):
        presets = ROOT / "configs/experiments"
        a, b = [load_config(presets / f"c1_actor2x_320_{ms}ms.json") for ms in (100, 300)]
        for spec, spacing in ((a, 100), (b, 300)):
            obs = spec["observation"]
            self.assertEqual(obs["training_image_size_wh"], [320, 320])
            self.assertEqual(obs["camera_render_size_wh"], [576, 324])
            ages_ms = [step * 1000 / spec["timing"]["policy_hz"] for step in obs.pop("image_history_offsets")]
            self.assertEqual(ages_ms, [3 * spacing, 2 * spacing, spacing, 0])
        self.assertEqual(a, b)

    def test_single_cube_color_preset_preserves_pose_and_grasp_settings(self):
        presets = ROOT / "configs/experiments"
        ref = load_config(presets / "c1_cosine_64env_wide_4frame_segmented.json")
        path = presets / "c1_cosine_64env_wide_4frame_segmented_color.json"
        varied = load_config(path)
        colors = varied["implementation"]["cube_color_randomization"]
        self.assertTrue(colors["enabled"])
        colors["enabled"] = False
        self.assertEqual(varied, ref)
        with self.assertRaisesRegex(ValueError, "saturation"):
            load_config(path, ["implementation.cube_color_randomization.saturation=[0.9,0.2]"])

    def test_segmented_ycb_changes_only_the_object_pool(self):
        presets = ROOT / "configs/experiments"
        baseline = load_config(presets / "c1_cosine_64env_wide_4frame_segmented.json")
        varied = load_config(presets / "c1_cosine_64env_wide_4frame_segmented_ycb.json")
        settings = varied.pop("household_training")
        self.assertEqual(varied, baseline)
        self.assertEqual(settings["count_curriculum_policy_steps"], [[0, 1]])
        library = json.loads((ROOT / settings["library"]).read_text())["objects"]
        self.assertTrue(all(item["split"] == "train" for item in library))
        self.assertEqual(len({item["id"] for item in library}), len(library))
        self.assertTrue(any(item["source"] == "YCB" for item in library))
        cube = next(item for item in library if item["id"] == "c1_cube")
        self.assertEqual(cube["size_m"], baseline["implementation"]["object_size_xyz_m"])
        self.assertEqual(cube["mass_kg"], baseline["implementation"]["object_mass_kg"])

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

    def test_visibility_initialization_preserves_motor_actions(self):
        preset = ROOT / "configs/experiments/c1_rect_sim2real_visible_or_hold.json"
        spec = load_config(preset)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            load_config(preset, ["implementation.visibility_control.empty_probability=0.9"])
        obs = TensorDict({"policy": torch.randn(2, 27),
                          "rgb": torch.randint(256, (2, 12, 90, 160), dtype=torch.uint8)}, [2])
        cfg = runner_config(spec)
        kwargs = cfg["actor"].copy()
        kwargs.pop("class_name")
        original = GraspActor(obs, cfg["obs_groups"], "actor", 5, **kwargs).eval()
        gated = GraspActor(obs, cfg["obs_groups"], "actor", 6, **kwargs).eval()
        gated.initialize_visibility_control(original.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(gated(obs)[:, :5], original(obs))
            torch.testing.assert_close(gated(obs)[:, 5], torch.full((2,), .2))

    def test_c1_cosine_uses_global_update_and_resumes_old_checkpoints(self):
        preset = ROOT / "configs/experiments/c1_cosine.json"
        spec = load_config(preset, ["ppo.initial_max_iterations=3"])
        cfg = runner_config(spec)["algorithm"]
        cfg.pop("class_name")

        def make_ppo():
            return GraspPPO(torch.nn.Linear(1, 1), torch.nn.Linear(1, 1), None, **cfg)

        def optimizer_rate(alg):
            rate = alg.optimizer.param_groups[0]["lr"]
            self.assertEqual(alg.learning_rate, rate)
            return rate

        high, low = spec["ppo"]["learning_rate"], spec["ppo"]["min_learning_rate"]
        expected = [high, (high + low) / 2, low, low]
        with patch.object(PPO, "update", optimizer_rate):
            alg = make_ppo()
            np.testing.assert_allclose([alg.update() for _ in expected], expected)
            # Old checkpoints provide the completed update and may carry an adaptive LR.
            saved = alg.save()
            saved["iter"] = 0
            saved["optimizer_state_dict"]["param_groups"][0]["lr"] = 0.000865
            resumed = make_ppo()
            resumed.load(saved, None, True)
            np.testing.assert_allclose([resumed.update() for _ in expected[1:]], expected[1:])
            fresh = make_ppo()
            fresh.load(saved, {"actor": True, "critic": True}, True)
            self.assertAlmostEqual(fresh.update(), high)

    def test_yaw_range_applies_to_edge_layout(self):
        items = [{"size_m": [.03, .04, .02]}] * 3
        layout = sample_separated_layout(items, np.random.default_rng(42), [-.2, -.1], [.2, .1],
                                         edge_band=.15, yaw_range=(.3, .3))
        self.assertEqual([yaw for _, yaw in layout], [.3] * len(items))
