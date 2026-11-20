"""Initialize the RGB actor from completed physical grasps in the household simulator."""

import json

import torch
from tensordict import TensorDict


def collect(env, batches):
    sequences = []
    accepted = []
    for batch in range(batches):
        obs, _ = env.reset()
        point = env.grasp_reference_world().clone()
        quat = env.object.data.root_link_pose_w.torch[:, 3:]
        angle = torch.atan2(2 * (quat[:, 3] * quat[:, 2] + quat[:, 0] * quat[:, 1]),
                            1 - 2 * (quat[:, 1].square() + quat[:, 2].square()))
        long_y = torch.tensor([env.items[i]["size_m"][1] > env.items[i]["size_m"][0]
                               for i in env.target.tolist()], device=env.device)
        angle = (angle + long_y * (torch.pi / 2) + torch.pi / 2) % torch.pi - torch.pi / 2
        phase = torch.zeros_like(env.target)
        done = torch.zeros_like(env.success)
        length = torch.zeros_like(phase)
        passed = torch.zeros_like(done)
        frames, states, labels = [], [], []
        for step in range(160):
            tcp = env.tcp_pose()[0]
            yaw_error = angle - env.yaw
            aligned = ((point[:, :2] - tcp[:, :2]).norm(dim=-1) < .012) & (yaw_error.abs() < .1)
            height = tcp[:, 2] - point[:, 2]
            phase[(phase == 0) & aligned & ((height - .15).abs() < .015)] = 1
            phase[(phase == 1) & aligned & ((height - .003).abs() < .012)] = 2
            phase[(phase == 2) & (env.finger_forces() > .1).all(-1)] = 3
            goal = point.clone()
            goal[:, 2] += torch.where(phase == 0, .15, torch.where(phase == 3, .13, .003))
            action = torch.empty_like(env.actions)
            action[:, :3] = ((goal - tcp) / .01).clamp(-1, 1)
            action[:, 3] = (yaw_error / .0872664626).clamp(-1, 1)
            action[:, 4] = torch.where(phase >= 2, -1., 1.)
            frames.append(obs["rgb"].cpu())
            states.append(obs["policy"].cpu())
            labels.append(action.cpu())
            obs, *_ = env.step(action)
            length += ~done
            passed |= ~done & env.success & ~env.unsafe & ~env.lost
            done |= env.unsafe | env.lost | env.success
            if done.all():
                break
        frames, states, labels = (torch.stack(x, dim=1) for x in (frames, states, labels))
        for i in passed.nonzero().flatten().tolist():
            n = int(length[i])
            sequences.append((frames[i, :n].clone(), states[i, :n].clone(), labels[i, :n].clone()))
        accepted.append(int(passed.sum()))
        print(f"Expert batch {batch + 1}: {accepted[-1]}/{env.num_envs} stable grasps", flush=True)
    return sequences, accepted


def train(env, spec, out, batches):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from grasping.model import runner_config

    env.validation_mode = True
    runner = OnPolicyRunner(RslRlVecEnvWrapper(env, clip_actions=1.), runner_config(spec),
                            log_dir=None, device=env.device)
    with torch.no_grad():
        sequences, accepted = collect(env, batches)
    if len(sequences) < 2:
        raise RuntimeError(f"Too few stable demonstrations to split: {accepted}")
    # Split whole grasps. Successive images of the same approach must stay together.
    order = torch.randperm(len(sequences)).tolist()
    n_val = max(1, len(order) // 5)
    def assemble(indices):
        return [torch.cat([sequences[i][column] for i in indices]) for column in range(3)]
    train_rgb, train_state, train_action = assemble(order[n_val:])
    val_rgb, val_state, val_action = assemble(order[:n_val])
    del sequences
    actor = runner.alg.actor
    actor.train()
    actor.update_normalization(TensorDict({"policy": train_state.to(env.device)}, [len(train_state)]))
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.0003)
    def loss(rgb, state, actions, ids):
        obs = TensorDict({"rgb": rgb[ids].to(env.device), "policy": state[ids].to(env.device)}, [len(ids)])
        return torch.nn.functional.mse_loss(actor(obs), actions[ids].to(env.device))
    best = float("inf")
    errors = []
    for epoch in range(8):
        for ids in torch.randperm(len(train_state)).split(96):
            optimizer.zero_grad()
            loss(train_rgb, train_state, train_action, ids).backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
            optimizer.step()
        with torch.no_grad():
            val = sum(float(loss(val_rgb, val_state, val_action, ids)) * len(ids)
                      for ids in torch.arange(len(val_state)).split(96)) / len(val_state)
        errors.append(val)
        if val < best:
            best = val
            torch.save({**runner.alg.save(), "iter": 0, "infos": {"imitation_epoch": epoch + 1}},
                       out / "model_0.pt")
    result = {"physics_attempts": batches * env.num_envs, "stable_per_batch": accepted,
              "train_trajectories": len(order) - n_val, "validation_trajectories": n_val,
              "train_steps": len(train_state), "validation_steps": len(val_state),
              "heldout_action_mse": errors, "best_epoch": errors.index(best) + 1}
    (out / "imitation.json").write_text(json.dumps(result, indent=2))
    print("Imitation", json.dumps(result), flush=True)
