"""Training-only handoff demonstrations and balanced visual imitation."""

import json
import math

import numpy as np
import torch
from isaaclab.utils.math import quat_apply
from tensordict import TensorDict
from torch.nn import functional as F

from grasping.visibility_control import VISIBLE


GROUPS = ("hold", "approach", "near", "ready")
KEYS = ("policy", "rgb", "handoff_teacher")


def shortest_yaw_delta(actual_yaw, signed_err, yaw_min, yaw_max, seam_tol_rad=math.radians(5.0)):
    """Shortest mod-pi yaw step from measured wrist yaw within [yaw_min, yaw_max]."""
    t1 = actual_yaw + signed_err
    alt = torch.where(t1 > 0, t1 - math.pi, t1 + math.pi)
    in_bounds = (t1 >= yaw_min) & (t1 <= yaw_max)
    clamped = t1.clamp(yaw_min, yaw_max)
    seam_ok = (t1 - clamped).abs() <= seam_tol_rad
    alt_in_bounds = (alt >= yaw_min) & (alt <= yaw_max)
    target = torch.where(in_bounds, t1, torch.where(seam_ok | ~alt_in_bounds, clamped, alt))
    return target - actual_yaw


def teacher_labels(env):
    cfg = env.spec["handoff_guidance"]
    local_frame = env.spec["action"].get("frame") == "yaw_local"
    use_measured_yaw = bool(cfg.get("measured_yaw_teacher") or env.spec["implementation"].get("closed_loop_yaw") or local_frame)
    use_smooth_handoff = bool(cfg.get("smooth_handoff_label"))
    goal, axis, _, _, free_yaw = env.handoff_target()
    tcp, wrist = env.tcp_pose()
    error = goal - tcp
    distance = error.norm(dim=1)
    if use_smooth_handoff or use_measured_yaw:
        err_g, _, alignment, signed_yaw, required_gap, measured_gap, free_yaw_g, ready = env.geometry_details()
    else:
        _, alignment, ready = env.geometry()
    xy = error[:, :2].norm(dim=1)
    # Travel over the object before descending. At the goal, the label is the
    # handoff geometry test, including measured opening and actual wrist yaw.
    blend = ((xy - .004) / .024).clamp(0, 1)
    turn = ((.96 - alignment) / .45).clamp(0, 1)
    error[:, 2] += cfg["hover_height_m"] * torch.maximum(blend, turn)
    translation = error / env.spec["action"]["translation_norm_limit_m_per_policy_step"]
    translation /= translation.norm(dim=1, keepdim=True).clamp_min(1)
    yaw_step = env.spec["action"]["yaw_limit_rad_per_policy_step"]
    if use_measured_yaw:
        unit_y = torch.zeros_like(tcp)
        unit_y[:, 1] = 1.
        jaw = quat_apply(wrist, unit_y)
        actual_yaw = torch.atan2(-jaw[:, 0], jaw[:, 1])
        if local_frame:
            cos_y, sin_y = actual_yaw.cos(), actual_yaw.sin()
            tx, ty = translation[:, 0].clone(), translation[:, 1].clone()
            translation[:, 0] = cos_y * tx + sin_y * ty
            translation[:, 1] = -sin_y * tx + cos_y * ty
        yaw_min, yaw_max = env.spec["implementation"]["yaw_range_rad"]
        delta_yaw = shortest_yaw_delta(actual_yaw, signed_yaw, yaw_min, yaw_max)
        yaw_command = (delta_yaw / yaw_step).clamp(-1, 1)
    else:
        yaw = torch.remainder(torch.atan2(-axis[:, 0], axis[:, 1]) + torch.pi/2, torch.pi) - torch.pi/2
        yaw_command = ((yaw - env.yaw) / yaw_step).clamp(-1, 1)
    visible = env.visibility.visible & (env.visibility.mode == VISIBLE)
    ready = ready & visible
    labels = translation.new_zeros(env.num_envs, 7)
    labels[:, :3] = translation * visible[:, None]
    labels[:, 3] = torch.where(visible & ~free_yaw, yaw_command, 0.)
    if use_smooth_handoff:
        miss = env.pose_miss_ratio(err_g, signed_yaw, required_gap, measured_gap, free_yaw_g)
        not_ready_score = 0.1 + 0.8 * ((miss - 1.0) / 2.5).clamp(0.0, 1.0)
        labels[:, 4] = torch.where(ready, -.9, torch.where(visible, not_ready_score, .9))
    else:
        labels[:, 4] = torch.where(ready, -.9, .9)
    labels[:, 5] = torch.where(visible, .9, -.9)
    labels[:, 6] = torch.where(ready, 3, torch.where(visible, 1 + (distance < cfg["near_distance_m"]).long(), 0))
    return labels


class Reservoir:
    """A bounded uniform sample from one action category and lane split, kept in host RAM."""

    def __init__(self, capacity, example, rng):
        self.capacity = capacity
        self.rng = rng
        self.seen = 0
        self.data = {k: torch.empty((capacity, *example[k].shape[1:]), dtype=example[k].dtype) for k in KEYS}

    def add(self, obs, lanes):
        slots = {}
        for lane in lanes:
            slot = self.seen if self.seen < self.capacity else self.rng.integers(self.seen + 1)
            self.seen += 1
            if slot < self.capacity:
                slots[int(slot)] = lane
        if slots:
            ids = torch.tensor(list(slots.values()), device=obs["policy"].device)
            destinations = torch.tensor(list(slots))
            for k in KEYS:
                self.data[k][destinations] = obs[k][ids].cpu()

    def tensor(self):
        n = min(self.seen, self.capacity)
        return TensorDict({k: t[:n] for k, t in self.data.items()}, batch_size=[n])


def guidance_loss(output, label, *, balance_handoff=False, yaw_weight=1.0):
    visible = label[:, 5] > 0
    vis_denom = visible.sum().clamp_min(1)
    if yaw_weight == 1.0:
        motion = F.smooth_l1_loss(output[:, :4], label[:, :4], reduction="none").mean(1)
        motion = (motion * visible).sum() / vis_denom
    else:
        xyz = F.smooth_l1_loss(output[:, :3], label[:, :3], reduction="none").mean(1)
        yaw = F.smooth_l1_loss(output[:, 3], label[:, 3], reduction="none")
        motion = ((3.0 * xyz + yaw_weight * yaw) / (3.0 + yaw_weight) * visible).sum() / vis_denom
    if not balance_handoff:
        decision = F.smooth_l1_loss(output[:, 4:6], label[:, 4:6], reduction="none").mean(0)
        return motion + decision[0] + decision[1]
    enable = F.smooth_l1_loss(output[:, 5], label[:, 5], reduction="mean")
    handoff_err = F.smooth_l1_loss(output[:, 4], label[:, 4], reduction="none")
    is_ready = visible & (label[:, 6] == 3)
    is_near = visible & (label[:, 6] == 2)
    is_approach = visible & (label[:, 6] == 1)
    not_ready = visible & ~is_ready
    if is_ready.any() and not_ready.any():
        if is_near.any() and is_approach.any():
            neg_loss = 0.7 * handoff_err[is_near].mean() + 0.3 * handoff_err[is_approach].mean()
        else:
            neg_loss = handoff_err[not_ready].mean()
        handoff = 0.5 * handoff_err[is_ready].mean() + 0.5 * neg_loss
    elif visible.any():
        handoff = handoff_err[visible].mean()
    else:
        handoff = handoff_err.mean() * 0.0
    return motion + handoff + enable


def sample_groups(groups, count):
    return torch.cat([g[torch.randint(len(g), (count // len(groups),), device=g.device)] for g in groups])


def balanced_error(actor, groups, device, *, request_threshold=-.4, balance_handoff=False):
    with torch.no_grad():
        errors, match = [], []
        for data in groups:
            group_errors, group_match = [], []
            for batch in data.split(96):
                batch = batch.to(device)
                label = batch["handoff_teacher"]
                output = actor(batch)
                group_errors.append((guidance_loss(output, label, balance_handoff=balance_handoff).item(), len(batch)))
                decisions = (output[:, 4] < request_threshold) & (output[:, 5] > 0)
                correct = torch.where(label[:, 6] == 0, output[:, 5] <= 0,
                                      (output[:, 5] > 0) & (decisions == (label[:, 6] == 3)))
                group_match.append(int(correct.sum()))
            errors.append(sum(e*n for e,n in group_errors)/len(data))
            match.append(sum(group_match)/len(data))
    return sum(errors)/len(errors), dict(zip(GROUPS, match))


def pretrain(env, spec, outdir, checkpoint=None):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from grasping.model import runner_config

    cfg = spec["handoff_guidance"]
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.)
    runner = OnPolicyRunner(wrapped, runner_config(spec), log_dir=None, device=env.device)
    actor = runner.alg.actor
    if checkpoint is not None:
        source = torch.load(checkpoint, map_location=env.device, weights_only=True)
        actor.load_state_dict(source["actor_state_dict"])
        del source
    with torch.no_grad():
        actor.mlp[-1].weight[4:6].zero_()
        actor.mlp[-1].bias[4:6].zero_()
        actor.distribution.std_param[:4] = cfg["motion_std"]
        actor.distribution.std_param[4:] = cfg["decision_std"]
    lanes = np.arange(env.num_envs)
    validation_lanes = lanes % 5 == 0
    rng = np.random.default_rng(env.cfg.seed + 2719)
    example = wrapped.get_observations()
    banks = [[Reservoir(cfg[k], example, rng) for _ in GROUPS]
             for k in ("train_capacity_per_group", "validation_capacity_per_group")]
    stats = {}
    # Whole camera/robot installations are assigned to training or validation.
    # Only the 19 training identities are available to this process.
    for scene, steps in (("reference", cfg["reference_steps"]), ("random", cfg["random_steps"])):
        fixed = scene == "reference"
        env.reference_layout = fixed
        env.fixed_reset_xy = np.array([-.10, .08]) if fixed else None
        env.fixed_ids = [item["id"] for item in env.items] if fixed else None
        obs, _ = env.reset()
        start = env.handoff_counts.clone()
        with torch.no_grad():
            for k in range(steps):
                labels = obs["handoff_teacher"]
                kinds = labels[:, 6].long().cpu().numpy()
                sample = ((k + lanes) % cfg["sample_stride"] == 0) | (kinds == 3)
                for split, split_banks in enumerate(banks):
                    keep = sample & (validation_lanes == bool(split))
                    for group, bank in enumerate(split_banks):
                        bank.add(obs, lanes[keep & (kinds == group)])
                obs, _, _, _, _ = env.step(labels[:, :6])
                if (k+1) % 150 == 0:
                    print("Handoff teacher", scene, k+1, "frames", [s.seen for s in banks[0]], flush=True)
        stats[scene] = dict(zip(env.count_names, (env.handoff_counts - start).long().tolist()))
        (outdir / "teacher-rollouts.json").write_text(json.dumps(stats, indent=2))
    train, val = [[b.tensor() for b in split] for split in banks]
    if any(len(g) < 2 for g in train + val):
        raise RuntimeError(f"Missing imitation class: {[[len(g) for g in split] for split in (train,val)]}")
    # Refresh inherited normalization with the collected proprioception. No teacher
    # channels enter the actor or its running statistics.
    actor.update_normalization(torch.cat([g.select("policy") for g in train]).to(env.device))
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg["pretrain_lr"], weight_decay=.0001)
    anchors = [g[torch.randperm(len(g))[:cfg["anchor_samples_per_group"]]].to_dict() for g in train]
    torch.save(anchors, outdir / "teacher-anchors.pt")
    request_threshold = spec["implementation"]["pose_handoff"]["request_threshold"]
    balance_handoff = bool(cfg.get("balance_handoff_decision"))
    yaw_weight = float(cfg.get("yaw_loss_weight", 1.0))
    best = float("inf")
    curve = []
    for step in range(cfg["pretrain_steps"] + 1):
        if step % 100 == 0 or step == cfg["pretrain_steps"]:
            error, decisions = balanced_error(
                actor, val, env.device, request_threshold=request_threshold, balance_handoff=balance_handoff)
            curve.append(dict(step=step, balanced_loss=error, decision_accuracy=decisions))
            if error < best:
                best, best_step = error, step
                torch.save({**runner.alg.save(), "iter": 0, "infos": {"imitation_step": step}}, outdir / "actor.pt")
            (outdir / "imitation.json").write_text(json.dumps(dict(teacher=stats, train_counts=[len(g) for g in train],
                validation_counts=[len(g) for g in val], best_step=best_step, validation=curve), indent=2))
            print("Handoff imitation", curve[-1], flush=True)
        if step == cfg["pretrain_steps"]:
            break
        batch = sample_groups(train, cfg["pretrain_batch_size"]).to(env.device)
        loss = guidance_loss(actor(batch), batch["handoff_teacher"],
                             balance_handoff=balance_handoff, yaw_weight=yaw_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        opt.step()
