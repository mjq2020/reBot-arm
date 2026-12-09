"""Small visual actor and PPO with correct terminal-observation bootstrapping."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from tensordict import TensorDict
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.models.cnn_model import CNNModel
from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_nn_activation

from grasping.config import learning_rate_at


class WristProjection(nn.Module):
    """Keep the trained spatial features and learn a correction on the finer grid."""

    def __init__(self, channels, pool_hw, dim):
        super().__init__()
        self.coarse = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(64 * 16, dim, bias=False))
        self.fine = nn.Sequential(nn.AdaptiveAvgPool2d(pool_hw), nn.Flatten(),
                                  nn.Linear(channels * pool_hw[0] * pool_hw[1], dim))

    def forward(self, features):
        return self.coarse(features[:, :64]) + self.fine(features)


class SpatialSoftmaxProjection(nn.Module):
    """Sub-pixel spatial keypoints (u, v) per channel combined with global average appearance features."""

    def __init__(self, channels, feat_hw, dim):
        super().__init__()
        h, w = feat_hw
        ys = torch.linspace(-1.0, 1.0, h)
        xs = torch.linspace(-1.0, 1.0, w)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coords", torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=-1))
        self.proj = nn.Linear(channels * 3, dim)

    def forward(self, features):
        b, c, h, w = features.shape
        weights = torch.softmax(features.reshape(b, c, h * w), dim=-1)
        keypoints = torch.matmul(weights, self.coords).reshape(b, c * 2)
        pooled = features.mean(dim=(2, 3))
        return self.proj(torch.cat((keypoints, pooled), dim=-1))


class SpatialMomentsProjection(nn.Module):
    """First-order spatial centroid (mu_x, mu_y), second-order covariance (var_x, var_y, cov_xy) and GAP."""

    def __init__(self, channels, feat_hw, dim):
        super().__init__()
        h, w = feat_hw
        ys = torch.linspace(-1.0, 1.0, h)
        xs = torch.linspace(-1.0, 1.0, w)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        gx = grid_x.reshape(-1)
        gy = grid_y.reshape(-1)
        basis = torch.stack((gx, gy, gx * gx, gy * gy, gx * gy), dim=-1)
        self.register_buffer("moments_basis", basis)
        self.proj = nn.Linear(channels * 6, dim)

    def forward(self, features):
        b, c, h, w = features.shape
        weights = torch.softmax(features.reshape(b, c, h * w), dim=-1)
        m = torch.matmul(weights, self.moments_basis)
        mu_x, mu_y = m[..., 0], m[..., 1]
        var_x = (m[..., 2] - mu_x * mu_x).clamp_min(0.0)
        var_y = (m[..., 3] - mu_y * mu_y).clamp_min(0.0)
        cov_xy = m[..., 4] - mu_x * mu_y
        pooled = features.mean(dim=(2, 3))
        return self.proj(torch.cat((mu_x, mu_y, var_x, var_y, cov_xy, pooled), dim=-1))


class GraspActor(MLPModel):
    _get_obs_dim = CNNModel._get_obs_dim

    def __init__(self, obs, obs_groups, obs_set, output_dim, conv_channels=(16, 32, 64),
                 adaptive_pool_hw=(4, 4), retain_c3_features=False, spatial_projection="avg_pool",
                 visual_embedding_dim=128, conv_kernel_sizes=(5, 3, 3), conv_strides=(2, 2, 2),
                 activation="elu", visual_microbatch_size=0, **kwargs):
        self.visual_dim = visual_embedding_dim
        if type(visual_microbatch_size) is not int or visual_microbatch_size < 0:
            raise ValueError("visual_microbatch_size must be a nonnegative integer")
        self.visual_microbatch_size = visual_microbatch_size
        super().__init__(obs, obs_groups, obs_set, output_dim, activation=activation, **kwargs)
        c3 = conv_channels[-1]
        h, w = adaptive_pool_hw
        layers = []
        channels = obs["rgb"].shape[1]
        feat_h, feat_w = obs["rgb"].shape[-2:]
        for outputs, kernel, stride in zip(conv_channels, conv_kernel_sizes, conv_strides, strict=True):
            pad = kernel // 2
            layers.extend([nn.Conv2d(channels, outputs, kernel, stride=stride, padding=pad),
                           resolve_nn_activation(activation)])
            channels = outputs
            feat_h = (feat_h + 2 * pad - kernel) // stride + 1
            feat_w = (feat_w + 2 * pad - kernel) // stride + 1
        if retain_c3_features:
            projection = [WristProjection(c3, (h, w), self.visual_dim)]
        elif spatial_projection == "spatial_softmax":
            projection = [SpatialSoftmaxProjection(c3, (feat_h, feat_w), self.visual_dim)]
        elif spatial_projection == "spatial_moments":
            projection = [SpatialMomentsProjection(c3, (feat_h, feat_w), self.visual_dim)]
        elif spatial_projection == "avg_pool":
            projection = [nn.AdaptiveAvgPool2d((h, w)), nn.Flatten(), nn.Linear(c3 * h * w, self.visual_dim)]
        else:
            raise ValueError(f"Unknown spatial_projection: {spatial_projection!r}")
        self.encoder = nn.Sequential(*layers, *projection, resolve_nn_activation(activation))

    def _get_latent_dim(self):
        return self.obs_dim + self.visual_dim

    def get_latent(self, obs, masks=None, hidden_state=None):
        state = super().get_latent(obs, masks, hidden_state)
        rgb = obs["rgb"]
        if self.visual_microbatch_size and torch.is_grad_enabled() and rgb.shape[0] > self.visual_microbatch_size:
            # Recompute one visual chunk at a time during backward while PPO still
            # reduces one loss and takes one optimizer step for the full minibatch.
            visual = torch.cat([checkpoint(self._encode_rgb, chunk, use_reentrant=False, preserve_rng_state=False)
                                for chunk in rgb.split(self.visual_microbatch_size)])
        else:
            visual = self._encode_rgb(rgb)
        return torch.cat((state, visual), dim=-1)

    def _encode_rgb(self, rgb):
        return self.encoder(rgb.float() / 255.0 - .5)

    @torch.no_grad()
    def initialize_wider_actor(self, source, source_spec, target_spec):
        """Embed a narrower sequential CNN and MLP while preserving its six actions."""
        old_model, new_model = source_spec["model"], target_spec["model"]
        for key in ("conv_kernel_sizes", "conv_strides", "adaptive_pool_hw", "activation"):
            if old_model[key] != new_model[key]:
                raise ValueError(f"Actor widening requires matching {key}")
        if (source_spec["observation"] != target_spec["observation"]
                or source_spec["action"]["components"] != target_spec["action"]["components"]
                or old_model.get("retain_c3_features") or new_model.get("retain_c3_features")):
            raise ValueError("Actor widening requires matching observations, actions and sequential encoders")
        target = self.state_dict()
        if source.keys() != target.keys():
            raise ValueError("Actor widening requires the same layers in both policies")
        for name, new in target.items():
            old = source[name]
            if old.shape == new.shape:
                new.copy_(old)
                continue
            if (not name.startswith(("encoder.", "mlp.")) or old.ndim != new.ndim
                    or old.ndim not in (1, 2, 4) or old.shape[2:] != new.shape[2:]
                    or any(a > b for a, b in zip(old.shape, new.shape))):
                raise ValueError(f"Incompatible tensor for actor widening: {name} {old.shape} -> {new.shape}")
            # Keep independently initialized new outputs. Old outputs initially
            # ignore new inputs, including the added channels after spatial pooling.
            if old.ndim > 1:
                new[:old.shape[0], old.shape[1]:].zero_()
            new[tuple(slice(0, length) for length in old.shape)].copy_(old)

    @torch.no_grad()
    def initialize_visibility_control(self, source):
        # Keep the five pretrained motor outputs, including their exploration scales.
        # Only the extra motion-enable output is new. Normalizer/encoder shape mismatches
        # still fail strict loading, as they do for the original policy.
        target = self.state_dict()
        final = f"mlp.{len(self.mlp)-1}"
        state = dict(source)
        for name in (final + ".weight", final + ".bias", "distribution.std_param"):
            old, new = state[name], target[name]
            if old.shape[0] != 5 or new.shape[0] != 6 or old.shape[1:] != new.shape[1:]:
                raise ValueError("Visibility initialization requires a matching five-action motor policy")
            new[:5].copy_(old)
            if name.endswith("weight"):
                new[-1].zero_()
            if name.endswith("bias"):
                new[-1].fill_(.2)
            state[name] = new
        self.load_state_dict(state)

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
    def __init__(self, *args, cosine_settings=None, min_action_std=None, max_action_std=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cosine_settings = cosine_settings
        self.min_action_std = min_action_std
        self.max_action_std = max_action_std
        self.next_update = 0

    def set_learning_rate(self, rate):
        self.learning_rate = rate
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    def load(self, loaded_dict, load_cfg, strict):
        resumed = super().load(loaded_dict, load_cfg, strict)
        if resumed and "iter" in loaded_dict:
            self.next_update = loaded_dict["iter"] + 1
        return resumed

    def update(self):
        if self.cosine_settings is not None:
            self.set_learning_rate(learning_rate_at(self.cosine_settings, self.next_update))
        losses = super().update()
        if self.min_action_std is not None or self.max_action_std is not None:
            with torch.no_grad():
                self.actor.distribution.std_param.clamp_(min=self.min_action_std, max=self.max_action_std)
        self.next_update += 1
        return losses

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
    algorithm = {k: p[k] for k in names}
    if p.get("min_action_std") is not None:
        algorithm["min_action_std"] = p["min_action_std"]
    if p.get("max_action_std") is not None:
        algorithm["max_action_std"] = p["max_action_std"]
    if p["schedule"] == "cosine":
        algorithm["cosine_settings"] = {k: p[k] for k in (
            "schedule", "learning_rate", "min_learning_rate", "initial_max_iterations")}
    alg_class = "grasping.table_ppo:TablePPO" if table else "grasping.model:GraspPPO"
    if spec.get("handoff_guidance"):
        algorithm["guidance"] = spec["handoff_guidance"]
        alg_class = "grasping.handoff_ppo:GuidedHandoffPPO"
    if spec.get("handoff_rollin"):
        alg_class = "grasping.handoff_ppo:RollinHandoffPPO"
    return {
        "num_steps_per_env": p["num_steps_per_env"], "save_interval": p["save_interval"],
        "logger": "tensorboard", "check_for_nan": True,
        "obs_groups": {"actor": ["policy", "rgb"], "critic": ["critic", "table_state"] if table else ["critic"]},
        "actor": {"class_name": "grasping.table_ppo:TableActor" if table else "grasping.model:GraspActor", "hidden_dims": model["actor_hidden_dims"],
                  "visual_microbatch_size": p.get("visual_microbatch_size", 0),
                  **{k: model[k] for k in ("conv_channels", "conv_kernel_sizes", "conv_strides",
                                           "adaptive_pool_hw", "visual_embedding_dim")},
                  "retain_c3_features": spec["model"].get("retain_c3_features", False),
                  "spatial_projection": spec["model"].get("spatial_projection", "avg_pool"),
                  "activation": model["activation"],
                  "obs_normalization": spec["model"].get("actor_obs_normalization", True),
                  "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": spec["model"].get("initial_action_std", .5)}},
        "critic": {"class_name": "MLPModel", "hidden_dims": model["critic_hidden_dims"], "activation": model["activation"],
                   "obs_normalization": True},
        "algorithm": {"class_name": alg_class, **algorithm},
    }
