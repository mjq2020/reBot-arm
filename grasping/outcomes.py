"""Collect the first physical outcome for each independently sampled tabletop."""

import json
from pathlib import Path

import torch
from tensordict import TensorDict


@torch.inference_mode()
def evaluate_outcomes(env, spec, args, out):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from grasping.model import runner_config

    if not args.resume or args.eval_episodes < 1 or not hasattr(env, "pool"):
        raise ValueError("diagnose-outcomes requires a household checkpoint and a positive episode count")
    env.validation_mode = True
    env.count_max = max(limit for _, limit in env.settings["count_curriculum_policy_steps"])
    runner = OnPolicyRunner(RslRlVecEnvWrapper(env, clip_actions=1.), runner_config(spec),
                            device=env.device, log_dir=None)
    runner.load(args.resume, map_location=env.device)
    policy = runner.get_inference_policy(env.device)
    labels = ("pending", "success", "lost", "unsafe", "timeout")
    rows = []
    while len(rows) < args.eval_episodes:
        obs, _ = env.reset()
        result = torch.zeros_like(env.target)
        steps = torch.zeros_like(result)
        target = env.target.clone()
        bilateral = torch.zeros_like(env.success)
        lifted = torch.zeros_like(bilateral)
        near = torch.zeros_like(bilateral)
        blind = torch.zeros_like(bilateral)
        for step in range(1, env.max_episode_length + 1):
            obs, *_ = env.step(policy(TensorDict(obs, batch_size=[env.num_envs])))
            active = result == 0
            # Contact sensor history starts with the latest physics tick.
            contact = (env.finger_forces(history=True)[:, :env.cfg.decimation] > .1).all(-1).any(-1)
            bilateral |= active & contact
            lifted |= active & env.was_grasped
            tcp = env.tcp_pose()[0]
            delta = env.grasp_reference_world() - tcp
            near |= active & (delta[:, :2].norm(dim=-1) <= .012) & (delta[:, 2].abs() <= .015)
            if env.approach is not None:
                blind |= active & env.approach.outside & (env.approach.previous_z - tcp[:, 2] > .001)
            terminal = torch.where(env.unsafe, 3, torch.where(env.lost, 2, torch.where(env.success, 1, 0)))
            if step == env.max_episode_length:
                terminal = torch.where(terminal == 0, 4, terminal)
            result = torch.where(active, terminal, result)
            steps[active] = step
            target = torch.where(active, env.target, target)
            if result.all():
                break
        values = torch.stack((result, steps, target, bilateral, lifted, near, blind), dim=1).tolist()
        batch = []
        for i, (status, duration, index, touched, raised, close, descended) in enumerate(values):
            if len(rows) + len(batch) >= args.eval_episodes:
                break
            item = env.items[index]
            batch.append({"case": len(rows) + len(batch), "items": env.records[i]["ids"], "result": labels[status],
                          "steps": duration, "final_target": item["id"], "family": item["family"],
                          "bilateral_contact": bool(touched), "grasped_lift_1cm": bool(raised),
                          "reached_near": bool(close), "offscreen_misaligned_descent": bool(descended)
                          if env.approach is not None else None})
        rows.extend(batch)
        print(f"Recorded {len(rows)}/{args.eval_episodes} random-table attempts", flush=True)
    (out / "outcomes.json").write_text(json.dumps({"checkpoint": str(Path(args.resume).resolve()),
        "seed": args.seed, "split": env.settings["split"], "max_objects": env.count_max, "trials": rows}, indent=2))
