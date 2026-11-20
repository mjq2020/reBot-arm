"""Small visual actor and PPO with correct terminal-observation bootstrapping."""

import torch
from torch import nn
from tensordict import TensorDict
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.models.cnn_model import CNNModel
from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_nn_activation


class WristProjection(nn.Module):
    """Keep the trained spatial features and learn a correction on the finer grid."""

    def __init__(self, channels, pool_hw, dim):
        super().__init__()
        self.coarse = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(64 * 16, dim, bias=False))
        self.fine = nn.Sequential(nn.AdaptiveAvgPool2d(pool_hw), nn.Flatten(),
                                  nn.Linear(channels * pool_hw[0] * pool_hw[1], dim))

    def forward(self, features):
        return self.coarse(features[:, :64]) + self.fine(features)


class GraspActor(MLPModel):
    _get_obs_dim = CNNModel._get_obs_dim

    def __init__(self, obs, obs_groups, obs_set, output_dim, conv_channels=(16, 32, 64),
                 adaptive_pool_hw=(4, 4), retain_c3_features=False, visual_embedding_dim=128,
                 conv_kernel_sizes=(5, 3, 3), conv_strides=(2, 2, 2), activation="elu", **kwargs):
        self.visual_dim = visual_embedding_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, activation=activation, **kwargs)
        c3 = conv_channels[-1]
        h, w = adaptive_pool_hw
        projection = ([WristProjection(c3, (h, w), self.visual_dim)] if retain_c3_features else
                      [nn.AdaptiveAvgPool2d((h, w)), nn.Flatten(), nn.Linear(c3 * h * w, self.visual_dim)])
        layers = []
        channels = obs["rgb"].shape[1]
        for outputs, kernel, stride in zip(conv_channels, conv_kernel_sizes, conv_strides, strict=True):
            layers.extend([nn.Conv2d(channels, outputs, kernel, stride=stride, padding=kernel // 2),
                           resolve_nn_activation(activation)])
            channels = outputs
        self.encoder = nn.Sequential(*layers, *projection, resolve_nn_activation(activation))

    def _get_latent_dim(self):
        return self.obs_dim + self.visual_dim

    def get_latent(self, obs, masks=None, hidden_state=None):
        state = super().get_latent(obs, masks, hidden_state)
        visual = self.encoder(obs["rgb"].float() / 255.0 - .5)
        return torch.cat((state, visual), dim=-1)

    @torch.no_grad()
    def initialize_from_c3(self, state):
        if not isinstance(self.encoder[6], WristProjection) or state["encoder.0.weight"].shape != (16, 6, 5, 5):
            raise ValueError("Expected the two-frame C3 source and a policy configured to retain its visual features")
        for index in (0, 2, 4):
            source = state[f"encoder.{index}.weight"]
            outputs, inputs = source.shape[:2]
            layer = self.encoder[index]
            layer.weight[:outputs].zero_()
            # The original observations occupy the most recent two frames.
            channels = slice(-inputs, None) if index == 0 else slice(0, inputs)
            layer.weight[:outputs, channels].copy_(source)
            layer.bias[:outputs].copy_(state[f"encoder.{index}.bias"])
        projection = self.encoder[6]
        projection.coarse[-1].weight.copy_(state["encoder.8.weight"])
        projection.fine[-1].weight.zero_()
        projection.fine[-1].bias.copy_(state["encoder.8.bias"])
        for prefix in ("mlp", "obs_normalizer", "distribution"):
            getattr(self, prefix).load_state_dict({k.split(".", 1)[1]: v for k, v in state.items()
                                                  if k.startswith(prefix + ".")})


class GraspPPO(PPO):
    def process_env_step(self, obs, rewards, dones, extras):
        # RSL-RL 5.5 uses V(s_t) for timeout bootstrap. We have final observations,
        # so add gamma*V(s_terminal) ourselves and suppress that approximation.
        forwarded = dict(extras)
        timeouts = forwarded.pop("time_outs", None)
        if timeouts is not None and timeouts.any():
            final = TensorDict(extras["final_obs"], batch_size=[obs.batch_size[0]]).to(self.device)
            rewards = rewards + self.gamma * self.critic(final).squeeze(-1).detach() * timeouts
        super().process_env_step(obs, rewards, dones, forwarded)


def runner_config(spec):
    p = spec["ppo"]
    names = ("learning_rate", "schedule", "gamma", "lam", "clip_param", "entropy_coef",
             "value_loss_coef", "use_clipped_value_loss", "num_learning_epochs", "num_mini_batches",
             "desired_kl", "max_grad_norm")
    model = spec["model"]
    table = bool(spec.get("table_training"))
    return {
        "num_steps_per_env": p["num_steps_per_env"], "save_interval": p["save_interval"],
        "logger": "tensorboard", "check_for_nan": True,
        "obs_groups": {"actor": ["policy", "rgb"], "critic": ["critic", "table_state"] if table else ["critic"]},
        "actor": {"class_name": "grasping.table_ppo:TableActor" if table else "grasping.model:GraspActor", "hidden_dims": model["actor_hidden_dims"],
                  **{k: model[k] for k in ("conv_channels", "conv_kernel_sizes", "conv_strides",
                                           "adaptive_pool_hw", "visual_embedding_dim")},
                  "retain_c3_features": spec["model"].get("retain_c3_features", False),
                  "activation": model["activation"], "obs_normalization": True,
                  "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": spec["model"].get("initial_action_std", .5)}},
        "critic": {"class_name": "MLPModel", "hidden_dims": model["critic_hidden_dims"], "activation": model["activation"],
                   "obs_normalization": True},
        "algorithm": {"class_name": "grasping.table_ppo:TablePPO" if table else "grasping.model:GraspPPO", **{k: p[k] for k in names}},
    }
