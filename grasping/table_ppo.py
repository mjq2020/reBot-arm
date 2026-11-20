"""PPO credits table returns across fixed motions while only learning grasp actions."""
import math
from collections import deque

import torch

from grasping.model import GraspActor, GraspPPO


class VisibilityPenaltySchedule:
    """Delay the two visibility costs until enough completed attempts make contact."""

    def __init__(self, settings):
        self.settings = settings
        self.enabled = settings is None
        self.window = deque(maxlen=settings["window_updates"] if settings else 0)

    def observe(self, contacts, attempts):
        if self.enabled:
            return
        self.window.append((contacts, attempts))
        n = sum(a for _, a in self.window)
        if n >= self.settings["min_attempts"] and sum(c for c, _ in self.window) >= n * self.settings["min_contact_rate"]:
            self.enabled = True
            self.window.clear()

    def state_dict(self):
        return {"settings": self.settings, "enabled": self.enabled, "window": list(self.window)}

    def restore(self, state):
        if state["settings"] == self.settings:
            self.enabled = state["enabled"]
            self.window.clear()
            self.window.extend(state["window"])


def learning_rate_at(ppo, iteration):
    progress = min(1., max(0., iteration / max(1, ppo["initial_max_iterations"] - 1)))
    return ppo["min_learning_rate"] + .5 * (ppo["learning_rate"] - ppo["min_learning_rate"]) * (
        1 + math.cos(math.pi * progress))


class TableActor(GraspActor):
    @torch.no_grad()
    def initialize_from_grasp_policy(self, state, action_std):
        self.load_state_dict(state, strict=True)
        # Keep the learned action means and proprioceptive scale. Adapt those
        # moments to clearing trajectories and restore exploration for all axes.
        self.obs_normalizer.count.clamp_(max=1024)
        self.distribution.std_param.fill_(action_std)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        if stochastic_output:
            self.active = obs["policy_active"].squeeze(-1)
        return super().forward(obs, masks, hidden_state, stochastic_output)

    def get_output_log_prob(self, outputs):
        return torch.where(self.active, super().get_output_log_prob(outputs), 0.)

    @property
    def output_entropy(self):
        return torch.where(self.active, super().output_entropy, 0.)

    def get_kl_divergence(self, old_params, new_params):
        # PPO averages this vector, then averages across ranks. Weight only
        # actual policy choices, including minibatches with no local choices.
        kl = super().get_kl_divergence(old_params, new_params)
        active = self.active[:kl.shape[0]]
        count = active.sum()
        ranks = 1
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(count)
            ranks = torch.distributed.get_world_size()
        return torch.where(active, kl, 0.) * (kl.numel() * ranks / count.clamp_min(1))

    def update_normalization(self, obs):
        norm = self.obs_normalizer
        if not self.obs_normalization or not norm.training:
            return
        values = torch.cat([obs[k] for k in self.obs_groups], -1)[obs["policy_active"].squeeze(-1)]
        # All ranks enter the collective, even when an entire local rollout
        # occurred during fixed motions. Only the small proprio vector is gathered.
        moments = torch.cat((values.new_tensor([len(values)]), values.sum(0), values.square().sum(0)))
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(moments)
        n = moments[0]
        if n == 0:
            return
        mean, second = (moments[1:] / n).chunk(2)
        variance = (second - mean.square()).clamp_min(0)
        norm.count.add_(n.long())
        rate = n / norm.count
        change = mean - norm._mean
        norm._var.add_(rate * (variance - norm._var + (1-rate) * change.square()))
        norm._mean.add_(rate * change)
        norm._std.copy_(norm._var.clamp_min(0).sqrt())


class TablePPO(GraspPPO):
    def compute_returns(self, obs):
        # A macro has no choices. Count elapsed time in policy decisions for
        # discounting and GAE, including across a rollout boundary via the critic.
        st = self.storage
        active = st.observations["policy_active"]
        next_value = self.critic(obs).detach()
        advantage = torch.zeros_like(next_value)
        for i in reversed(range(st.num_transitions_per_env)):
            continuation = (~st.dones[i].bool()).float()
            discount = continuation * torch.where(active[i], self.gamma, 1.)
            trace = torch.where(active[i], self.lam, 1.)
            advantage = st.rewards[i] - st.values[i] + discount * (next_value + trace * advantage)
            st.returns[i] = st.values[i] + advantage
            next_value = st.values[i]
        raw = st.returns - st.values
        chosen = raw[active]
        st.advantages.zero_()
        if chosen.numel():
            st.advantages[active] = (chosen - chosen.mean()) / (chosen.std(unbiased=False) + 1e-8)
