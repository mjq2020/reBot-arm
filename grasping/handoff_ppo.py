"""PPO on student-only actions, with separate small supervised actor updates."""

from functools import partial
import math

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from grasping.handoff_teacher import GROUPS, KEYS, guidance_loss, sample_groups
from grasping.model import GraspPPO


def gather_observations(obs, indices):
    if "rgb" not in obs.keys() or obs["rgb"].device == indices.device:
        return obs[indices]
    batch = obs.exclude("rgb")[indices]
    batch["rgb"] = obs["rgb"][indices.cpu()].to(indices.device)
    return batch


class OnlineGroupBuffer:
    """Per-class sliding FIFO replay buffer in host RAM for smooth online DAgger updates."""

    def __init__(self, capacity_per_group, example):
        self.capacity = int(capacity_per_group)
        self.max_push = max(32, self.capacity // 8)
        self.data = [
            {k: torch.empty((self.capacity, *example[k].shape[1:]), dtype=example[k].dtype) for k in KEYS}
            for _ in range(len(GROUPS))
        ]
        self.sizes = [0] * len(GROUPS)
        self.cursors = [0] * len(GROUPS)

    def push(self, rollout):
        kinds = rollout["handoff_teacher"][:, 6]
        for g in range(len(GROUPS)):
            ids = (kinds == g).nonzero().flatten()
            n = int(ids.numel())
            if n == 0:
                continue
            if n > self.max_push:
                perm = torch.randperm(n, device=ids.device)[:self.max_push]
                ids = ids[perm]
                n = self.max_push
            batch = gather_observations(rollout, ids)
            cur = self.cursors[g]
            cap = self.capacity
            first = min(n, cap - cur)
            for k in KEYS:
                src = batch[k].detach().cpu()
                self.data[g][k][cur:cur + first].copy_(src[:first])
                if first < n:
                    self.data[g][k][:n - first].copy_(src[first:])
            self.cursors[g] = (cur + n) % cap
            self.sizes[g] = min(cap, self.sizes[g] + n)

    def sample(self, count, device):
        available = [g for g, sz in enumerate(self.sizes) if sz > 0]
        if not available:
            return None
        sizes = [count // len(available) + int(i < count % len(available)) for i in range(len(available))]
        parts = []
        for g, n in zip(available, sizes):
            if n <= 0:
                continue
            idx = torch.randint(self.sizes[g], (n,))
            parts.append(TensorDict({k: self.data[g][k][idx].to(device, non_blocking=True) for k in KEYS}, batch_size=[n]))
        return torch.cat(parts)


class GuidedHandoffPPO(GraspPPO):
    def __init__(self, *args, guidance, **kwargs):
        super().__init__(*args, **kwargs)
        self.guidance = guidance
        self.anchors = None
        self.online_buffer = None
        self.aux_optimizer = None

    def load_anchors(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if len(saved) != len(GROUPS):
            raise ValueError("Expected hold, approach, near and ready demonstrations")
        groups = [TensorDict(d, batch_size=[len(d["rgb"])]) for d in saved]
        for i, g in enumerate(groups):
            if (not len(g) or g["handoff_teacher"].shape[1:] != (7,)
                    or not (g["handoff_teacher"][:, 6] == i).all()
                    or g["rgb"].shape[1:] != self.storage.observations["rgb"].shape[2:]):
                raise ValueError(f"Incompatible handoff demonstration group {i}")
        self.anchors = groups

    def update(self):
        # The base update resets the write index, leaving the just-consumed rollout
        # available until the next collection. Teacher actions never enter PPO ratios.
        stats = super().update()
        if self.anchors is None:
            raise RuntimeError("Guided handoff training needs the demonstrations from imitation pretraining")
        rollout = self.storage.observations.select(*KEYS).flatten(0, 1)
        buf_cap = self.guidance.get("online_buffer_capacity_per_group")
        if buf_cap:
            if getattr(self, "online_buffer", None) is None:
                self.online_buffer = OnlineGroupBuffer(buf_cap, self.anchors[0])
            self.online_buffer.push(rollout)
            groups = None
        else:
            kinds = rollout["handoff_teacher"][:, 6]
            groups = [(kinds == i).nonzero().flatten() for i in range(len(GROUPS))]
            groups = [ids for ids in groups if ids.numel()]
        batch_total = self.guidance["auxiliary_batch_size"]
        rollout_frac = float(self.guidance.get("rollout_sample_fraction", 0.5))
        anchor_count = max(4, (round(batch_total * (1.0 - rollout_frac)) // 4) * 4)
        rollout_count = max(1, batch_total - anchor_count)
        lr = self.learning_rate
        ratio = self.guidance["auxiliary_lr_ratio"]
        min_ratio = self.guidance.get("auxiliary_lr_min_ratio")
        if min_ratio is not None:
            max_iters = (self.cosine_settings["initial_max_iterations"]
                         if getattr(self, "cosine_settings", None) else 10000)
            update_idx = max(0, getattr(self, "next_update", 1) - 1)
            progress = min(1.0, update_idx / max(1, max_iters - 1))
            ratio = min_ratio + 0.5 * (ratio - min_ratio) * (1.0 + math.cos(math.pi * progress))
        balance_handoff = bool(self.guidance.get("balance_handoff_decision"))
        yaw_weight = float(self.guidance.get("yaw_loss_weight", 1.0))
        separate_opt = bool(self.guidance.get("separate_aux_optimizer"))
        aux_lr = lr * ratio
        if separate_opt:
            if getattr(self, "aux_optimizer", None) is None:
                self.aux_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=aux_lr, weight_decay=1e-4)
            else:
                for group in self.aux_optimizer.param_groups:
                    group["lr"] = aux_lr
            opt = self.aux_optimizer
        else:
            opt = self.optimizer
        total = 0.
        try:
            if not separate_opt:
                self.set_learning_rate(aux_lr)
            for _ in range(self.guidance["auxiliary_steps"]):
                if buf_cap:
                    online = self.online_buffer.sample(rollout_count, self.device)
                else:
                    # Sample index bins without making large copies of the RGB rollout.
                    sizes = [rollout_count // len(groups) + int(i < rollout_count % len(groups)) for i in range(len(groups))]
                    indices = torch.cat([ids[torch.randint(len(ids), (n,), device=ids.device)]
                                         for ids, n in zip(groups, sizes)])
                    online = gather_observations(rollout, indices)
                anchor_batch = sample_groups(self.anchors, anchor_count).to(self.device)
                samples = torch.cat([online, anchor_batch]) if online is not None else anchor_batch
                mean = self.actor(samples.select("policy", "rgb"))
                loss = guidance_loss(mean, samples["handoff_teacher"], balance_handoff=balance_handoff, yaw_weight=yaw_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                opt.step()
                total += loss.detach().item()
        finally:
            if not separate_opt:
                self.set_learning_rate(lr)
        stats["handoff_imitation"] = total / self.guidance["auxiliary_steps"]
        return stats


def student_batches(storage, num_mini_batches, num_epochs=8):
    # GAE is computed on the original trajectories. After taking over, a student
    # cannot return to the teacher until a terminal/reset boundary.
    obs = storage.observations.flatten(0, 1)
    ids = obs["student_action"].flatten().nonzero().flatten()
    if ids.numel() < 2 * num_mini_batches:
        raise ValueError("Too few independent policy steps for the configured PPO minibatches")
    fields = {name: getattr(storage, source).flatten(0, 1) for name, source in (
        ("actions", "actions"), ("values", "values"), ("advantages", "advantages"),
        ("returns", "returns"), ("old_actions_log_prob", "actions_log_prob"))}
    params = [p.flatten(0, 1) for p in storage.distribution_params]
    for _ in range(num_epochs):
        shuffled = ids[torch.randperm(len(ids), device=ids.device)]
        for subset in shuffled.tensor_split(num_mini_batches):
            yield RolloutStorage.Batch(observations=gather_observations(obs, subset), **{k: v[subset] for k, v in fields.items()},
                                       old_distribution_params=tuple(p[subset] for p in params))


class RollinHandoffPPO(GuidedHandoffPPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, normalize_advantage_per_mini_batch=True, **kwargs)
        self.storage.mini_batch_generator = partial(student_batches, self.storage)

    def store_rollout_rgb_on_host(self):
        # Keep the exact uint8 frames and use the same GPU sample indices for
        # PPO and imitation. Only the large, non-normalized RGB field moves.
        observations = self.storage.observations
        fields = dict(observations.items())
        fields["rgb"] = torch.empty_like(fields["rgb"], device="cpu", pin_memory=True)
        self.storage.observations = TensorDict(fields, batch_size=observations.batch_size)
        del observations
        torch.cuda.empty_cache()

    def update(self):
        stats = super().update()
        stats["student_action_fraction"] = self.storage.observations["student_action"].float().mean().item()
        return stats
