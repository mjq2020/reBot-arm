"""Read experiment JSON without importing Isaac Sim or initializing CUDA."""

import json
import math
from pathlib import Path


def _json(text):
    def invalid(value):
        raise ValueError(f"Invalid JSON numeric value: {value}")
    return json.loads(text, parse_constant=invalid)


def _replace(mapping, key, value, path):
    if key not in mapping:
        raise ValueError(f"Unknown configuration key: {path}")
    old = mapping[key]
    if isinstance(old, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be an object")
        for name, item in value.items():
            _replace(old, name, item, f"{path}.{name}")
    else:
        numeric = type(old) in (int, float) and type(value) in (int, float)
        if old is not None and not numeric and type(value) is not type(old):
            raise ValueError(f"{path} must have type {type(old).__name__}")
        mapping[key] = value


def _read(path, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError(f"Circular configuration inheritance: {path}")
    data = _json(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    base = data.pop("extends", None)
    if base is None:
        if "ppo" in data:
            data["ppo"].setdefault("min_learning_rate", None)
            data["ppo"].setdefault("min_action_std", None)
            data["ppo"].setdefault("max_action_std", None)
        if "implementation" in data:
            data["implementation"].setdefault("closed_loop_yaw", None)
            data["implementation"].setdefault("random_observation_pose", None)
        if "observation" in data:
            data["observation"].setdefault("image_history_mode", None)
            data["observation"].setdefault("policy_state", None)
            data["observation"].setdefault("gripper_state_noise_std", None)
        if "model" in data:
            data["model"].setdefault("spatial_projection", None)
            data["model"].setdefault("actor_obs_normalization", None)
        if "household_training" in data:
            data["household_training"].setdefault("object_yaw_limits_rad", [-math.pi, math.pi])
        return data
    spec = _read(path.parent / base, (*parents, path))
    if isinstance(spec.get("handoff_guidance"), dict):
        for k in ("measured_yaw_teacher", "smooth_handoff_label", "balance_handoff_decision",
                  "auxiliary_lr_min_ratio", "yaw_loss_weight", "rollout_sample_fraction",
                  "online_buffer_capacity_per_group", "separate_aux_optimizer"):
            spec["handoff_guidance"].setdefault(k, None)
    if isinstance(spec.get("implementation", {}).get("pose_handoff"), dict):
        for k in ("shaped_false_request", "near_false_request_base_cost", "near_false_request_slope",
                  "z_above_penalty_scale", "privileged_critic",
                  "yaw_distance_scale_m", "yaw_far_floor",
                  "fine_xy_weight", "fine_xy_scale_m", "fine_z_weight", "fine_z_scale_m"):
            spec["implementation"]["pose_handoff"].setdefault(k, None)
    for key, value in data.items():
        if key == "household_training" and key not in spec and isinstance(value, dict):
            spec[key] = value
            value.setdefault("object_yaw_limits_rad", [-math.pi, math.pi])
        else:
            _replace(spec, key, value, key)
    return spec


def load_config(path, overrides=()):
    spec = _read(path)
    for setting in overrides:
        name, sep, raw = setting.partition("=")
        if not sep:
            raise ValueError(f"Expected path=JSON, got {setting!r}")
        value = _json(raw)
        keys = name.split(".")
        group = spec
        for key in keys[:-1]:
            group = group.get(key)
            if not isinstance(group, dict):
                raise ValueError(f"Unknown configuration path: {name}")
        _replace(group, keys[-1], value, name)
    reward = spec.get("reward", {})
    first_lift = reward.get("first_lift")
    if first_lift is None:
        reward.pop("first_lift", None)
    else:
        if (not isinstance(first_lift, dict) or set(first_lift) != {"weight", "height_m"}
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in first_lift.values())
                or first_lift["weight"] < 0 or not 0 < first_lift["height_m"] < spec["success"]["lift_height_m"]):
            raise ValueError("first_lift requires a nonnegative weight and a height below the stable grasp height")
        if not (spec.get("household_training", {}).get("enabled") and spec["implementation"].get("visibility_control")):
            raise ValueError("first_lift requires the single-object camera-gated household task")
    guide = spec.get("handoff_guidance")
    if guide is None:
        spec.pop("handoff_guidance", None)
    else:
        counts = ("reference_steps", "random_steps", "train_capacity_per_group", "validation_capacity_per_group",
                  "sample_stride", "pretrain_steps", "pretrain_batch_size", "anchor_samples_per_group",
                  "auxiliary_steps", "auxiliary_batch_size")
        scales = ("near_distance_m", "hover_height_m", "pretrain_lr", "auxiliary_lr_ratio", "motion_std", "decision_std")
        opt_bools = ("measured_yaw_teacher", "smooth_handoff_label", "balance_handoff_decision",
                     "separate_aux_optimizer")
        opt_keys = (*opt_bools, "auxiliary_lr_min_ratio", "yaw_loss_weight", "rollout_sample_fraction",
                    "online_buffer_capacity_per_group")
        for k in opt_keys:
            if guide.get(k) is None:
                guide.pop(k, None)
        required_guide = set(counts + scales)
        if (not spec.get("household_training") or not spec["implementation"].get("pose_handoff")
                or not isinstance(guide, dict) or not required_guide.issubset(guide)
                or not set(guide).issubset(required_guide | set(opt_keys))
                or any(type(guide[k]) is not int or guide[k] < 1 for k in counts)
                or any(type(guide[k]) not in (float, int) or not 0 < guide[k] <= 1 for k in scales)
                or any(k in guide and type(guide[k]) is not bool for k in opt_bools)
                or ("online_buffer_capacity_per_group" in guide and (
                    type(guide["online_buffer_capacity_per_group"]) is not int
                    or guide["online_buffer_capacity_per_group"] < 32))
                or ("auxiliary_lr_min_ratio" in guide and (
                    type(guide["auxiliary_lr_min_ratio"]) not in (float, int)
                    or not 0 <= guide["auxiliary_lr_min_ratio"] <= guide["auxiliary_lr_ratio"]))
                or ("yaw_loss_weight" in guide and (
                    type(guide["yaw_loss_weight"]) not in (float, int)
                    or not math.isfinite(guide["yaw_loss_weight"]) or guide["yaw_loss_weight"] <= 0))
                or ("rollout_sample_fraction" in guide and (
                    type(guide["rollout_sample_fraction"]) not in (float, int)
                    or not 0 < guide["rollout_sample_fraction"] < 1))
                or guide["pretrain_batch_size"] % 4 or guide["auxiliary_batch_size"] % 8):
            raise ValueError("Invalid mesh handoff guidance settings")
    rollin = spec.get("handoff_rollin")
    if rollin is None:
        spec.pop("handoff_rollin", None)
    else:
        fractions = rollin.get("lane_fractions") if isinstance(rollin, dict) else None
        if (not guide or not isinstance(fractions, list) or len(fractions) != 4
                or set(rollin) != {"lane_fractions", "near_distance_m", "far_distance_m"}
                or any(type(p) not in (float, int) or not 0 < p < 1 for p in fractions)
                or not math.isclose(sum(fractions), 1)
                or any(type(rollin[k]) not in (float, int) for k in ("near_distance_m", "far_distance_m"))
                or not 0 < rollin["near_distance_m"] < rollin["far_distance_m"] < .20):
            raise ValueError("Invalid teacher roll-in fractions or handover distances")
    obs = spec["observation"]
    for key in ("camera_render_size_wh", "image_history_offsets", "near_focus_blur", "rgb_timing_trace",
                "image_history_mode", "policy_state", "gripper_state_noise_std"):
        if obs.get(key) is None:
            obs.pop(key, None)
    if "image_history_mode" in obs and obs["image_history_mode"] not in ("sliding", "anchor_and_current"):
        raise ValueError("observation.image_history_mode must be 'sliding' or 'anchor_and_current'")
    if obs.get("image_history_mode") == "anchor_and_current" and obs["image_history_policy_steps"] != 2:
        raise ValueError("anchor_and_current requires observation.image_history_policy_steps == 2")
    if "policy_state" in obs and obs["policy_state"] not in ("full", "gripper", "gripper_z", "gripper_z0_z", "gripper_z_dyaw"):
        raise ValueError("observation.policy_state must be one of full, gripper, gripper_z, gripper_z0_z, gripper_z_dyaw")
    if "gripper_state_noise_std" in obs and (
            type(obs["gripper_state_noise_std"]) not in (int, float)
            or not math.isfinite(obs["gripper_state_noise_std"]) or obs["gripper_state_noise_std"] < 0):
        raise ValueError("observation.gripper_state_noise_std must be finite and nonnegative")
    model = spec.get("model", {})
    for key in ("spatial_projection", "actor_obs_normalization"):
        if model.get(key) is None:
            model.pop(key, None)
    if "spatial_projection" in model and model["spatial_projection"] not in ("avg_pool", "spatial_softmax", "spatial_moments"):
        raise ValueError("model.spatial_projection must be 'avg_pool', 'spatial_softmax' or 'spatial_moments'")
    if "actor_obs_normalization" in model and type(model["actor_obs_normalization"]) is not bool:
        raise ValueError("model.actor_obs_normalization must be boolean")
    if spec["action"].get("frame") not in ("robot_base", "yaw_local"):
        raise ValueError("action.frame must be 'robot_base' or 'yaw_local'")
    blur = obs.get("near_focus_blur")
    if blur is not None:
        keys = {"episode_probability", "full_blur_distance_m", "clear_distance_m", "sigma_px"}
        if (not isinstance(blur, dict) or set(blur) != keys
                or not all(type(v) in (int, float) and math.isfinite(v) for v in blur.values())
                or not 0 <= blur["episode_probability"] <= 1
                or not 0 < blur["full_blur_distance_m"] < blur["clear_distance_m"]
                or not 0 < blur["sigma_px"] <= 4):
            raise ValueError("Invalid near_focus_blur probability, focus distances or sigma_px (0, 4]")
    render_size = obs.get("camera_render_size_wh")
    if render_size is not None and (not isinstance(render_size, list) or len(render_size) != 2
                                    or any(type(x) is not int or x < 1 for x in render_size)):
        raise ValueError("observation.camera_render_size_wh must contain two positive integers")
    impl = spec["implementation"]
    for key in ("image_spawn_grid", "hardware_servo", "pose_handoff", "near_yaw_shaping",
                "closed_loop_yaw", "random_observation_pose"):
        if impl.get(key) is None:
            impl.pop(key, None)
    if "closed_loop_yaw" in impl and type(impl["closed_loop_yaw"]) is not bool:
        raise ValueError("implementation.closed_loop_yaw must be boolean")
    rop = impl.get("random_observation_pose")
    if rop is not None:
        req = {"xy_offset_min_m", "xy_offset_max_m", "height_above_table_range_m", "yaw_range_rad"}
        if (not isinstance(rop, dict) or not req.issubset(rop)
                or not set(rop).issubset(req | {"bank_size"})
                or any(not isinstance(rop[k], list) or len(rop[k]) != 2
                       or any(type(v) not in (int, float) or not math.isfinite(v) for v in rop[k]) for k in req)
                or rop["xy_offset_min_m"][0] > rop["xy_offset_max_m"][0]
                or rop["xy_offset_min_m"][1] > rop["xy_offset_max_m"][1]
                or not 0 < rop["height_above_table_range_m"][0] <= rop["height_above_table_range_m"][1]
                or rop["yaw_range_rad"][0] > rop["yaw_range_rad"][1]
                or ("bank_size" in rop and (type(rop["bank_size"]) is not int or rop["bank_size"] < 1))):
            raise ValueError("Invalid implementation.random_observation_pose settings")
    if "ppo" in spec:
        for key in ("min_action_std", "max_action_std"):
            if spec["ppo"].get(key) is None:
                spec["ppo"].pop(key, None)
        min_std = spec["ppo"].get("min_action_std")
        max_std = spec["ppo"].get("max_action_std")
        if min_std is not None and (type(min_std) not in (int, float) or not math.isfinite(min_std) or min_std <= 0):
            raise ValueError("ppo.min_action_std must be positive and finite")
        if max_std is not None and (type(max_std) not in (int, float) or not math.isfinite(max_std) or max_std <= 0):
            raise ValueError("ppo.max_action_std must be positive and finite")
        if min_std is not None and max_std is not None and min_std >= max_std:
            raise ValueError("ppo.min_action_std must be less than ppo.max_action_std")
    handoff = impl.get("pose_handoff")
    near_yaw = impl.get("near_yaw_shaping")
    if near_yaw is not None and (not handoff or not isinstance(near_yaw, dict)
            or set(near_yaw) != {"weight", "full_distance_m", "end_distance_m"}
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in near_yaw.values())
            or near_yaw["weight"] <= 0 or not 0 < near_yaw["full_distance_m"] < near_yaw["end_distance_m"]):
        raise ValueError("Near yaw shaping requires a handoff task, positive weight and ordered distances")
    if handoff is not None:
        required = {"center_offset_z_m", "xy_tolerance_m", "z_tolerance_m", "yaw_tolerance_deg",
                    "open_aperture_m", "pad_margin_m", "request_threshold", "request_steps",
                    "close_duration_s", "lift_distance_m", "lift_timeout_s", "progress_per_m",
                    "orientation_weight", "correct_bonus", "false_request_cost"}
        opt_bools = ("shaped_false_request", "privileged_critic")
        opt_nonneg = ("near_false_request_base_cost", "near_false_request_slope", "z_above_penalty_scale",
                      "yaw_distance_scale_m", "yaw_far_floor",
                      "fine_xy_weight", "fine_xy_scale_m", "fine_z_weight", "fine_z_scale_m")
        opt_handoff = set(opt_bools + opt_nonneg)
        for k in opt_handoff:
            if handoff.get(k) is None:
                handoff.pop(k, None)
        if (not impl.get("hardware_servo") or not required.issubset(handoff)
                or not set(handoff).issubset(required | opt_handoff)
                or any(type(handoff[k]) not in (int, float) or not math.isfinite(handoff[k]) for k in required)
                or min(handoff[k] for k in required if k != "request_threshold") <= 0
                or any(k in handoff and type(handoff[k]) is not bool for k in opt_bools)
                or any(k in handoff and (type(handoff[k]) not in (int, float) or not math.isfinite(handoff[k]) or handoff[k] < 0)
                       for k in opt_nonneg)
                or not -1 < handoff["request_threshold"] < 1 or type(handoff["request_steps"]) is not int
                or not 0 < handoff["yaw_tolerance_deg"] < 90 or handoff["open_aperture_m"] > .08
                or handoff["lift_distance_m"] <= spec["success"]["lift_height_m"]
                or spec["action"]["components"][4:] != ["request_handoff", "enable_motion"]):
            raise ValueError("Invalid pose handoff configuration")
        household = spec.get("household_training")
        if household:
            for name in ("surface_to_tcp_m", "minimum_tcp_above_table_m"):
                value = household.get(name)
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < .1:
                    raise ValueError(f"Mesh handoff requires a positive {name} below 0.1 m")
    grid = impl.get("image_spawn_grid")
    if grid is not None:
        if (not impl.get("visibility_control") or not impl.get("transfer_stress")
                or set(grid) != {"cells_wh", "proposals", "partial_probability"}
                or len(grid["cells_wh"]) != 2 or any(type(x) is not int or not 1 <= x <= 32 for x in grid["cells_wh"])
                or type(grid["proposals"]) is not int or grid["proposals"] < math.prod(grid["cells_wh"])
                or not 0 <= grid["partial_probability"] <= 1):
            raise ValueError("Invalid image_spawn_grid cells, proposals or partial probability")
    servo = impl.get("hardware_servo")
    if servo is not None:
        def vector(v, size):
            return isinstance(v, list) and len(v) == size and all(type(x) in (int, float) and math.isfinite(x) for x in v)
        if (not impl.get("visibility_control") or spec["timing"]["policy_hz"] != 10
                or not 0 < servo.get("finger_stiffness_n_m", 400.) <= 20000
                or set(servo) - {"finger_stiffness_n_m"} != {"tracking_gains", "arm_target_speed_rad_s", "aperture_target_speed_m_s",
                                  "model_joint_min_rad", "model_joint_max_rad", "floor_base_z_m", "tool_points_end_m",
                                  "servo_updates_per_policy_step"}
                or not vector(servo["model_joint_min_rad"], 6) or not vector(servo["model_joint_max_rad"], 6)
                or any(a >= b for a,b in zip(servo["model_joint_min_rad"], servo["model_joint_max_rad"]))
                or not all(0 < servo[k] < 5 for k in ("arm_target_speed_rad_s", "aperture_target_speed_m_s", "floor_base_z_m"))
                or type(servo["servo_updates_per_policy_step"]) is not int or not 1 <= servo["servo_updates_per_policy_step"] <= spec["timing"]["decimation"]
                or len(servo["tool_points_end_m"]) != 8 or not all(vector(p, 3) for p in servo["tool_points_end_m"])
                or len(servo["tracking_gains"]) != 7
                or not all(vector(g, 4) and min(g) >= 0 and 0 < sum(g) <= 1 for g in servo["tracking_gains"])):
            raise ValueError("Invalid 10 Hz hardware_servo profile")
    if impl.get("observation_pitch_rad") is not None:
        pitch = impl["observation_pitch_rad"]
        low = impl.get("pitch_schedule_vertical_below_z_m", .94)
        high = impl.get("pitch_schedule_observation_z_m", 1.03)
        if not all(type(n) in (int, float) and math.isfinite(n) for n in (pitch, low, high)) or low >= high:
            raise ValueError("Observation pitch must be finite and pitch schedule heights must increase")
    optics = impl.get("camera_optics")
    if optics is not None:
        required = {"optical_center_in_end_m", "focal_length_mm", "sensor_window_mm"}
        if not isinstance(optics, dict) or set(optics) != required:
            raise ValueError(f"camera_optics requires {sorted(required)}")
        for key, size in (("optical_center_in_end_m", 3), ("sensor_window_mm", 2)):
            values = optics[key]
            if (not isinstance(values, list) or len(values) != size
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                raise ValueError(f"camera_optics.{key} requires {size} finite numbers")
        focal = optics["focal_length_mm"]
        if type(focal) not in (int, float) or not math.isfinite(focal) or min(focal, *optics["sensor_window_mm"]) <= 0:
            raise ValueError("Camera focal length and sensor window must be positive")
    if impl.get("tabletop_appearance") is not None:
        from grasping.tabletop_appearance import validate_tabletops
        validate_tabletops(impl["tabletop_appearance"])
    settings = impl.get("visibility_control")
    if settings is not None:
        household = spec.get("household_training")
        if household and "reset_render_frames" in household:
            frames = household["reset_render_frames"]
            if type(frames) is not int or frames < 1:
                raise ValueError("reset_render_frames must be a positive integer")
        if household and (not household.get("enabled") or household.get("count_curriculum_policy_steps") != [[0, 1]]
                          or spec.get("table_training") or household.get("domain_randomization")
                          or (settings.get("empty_probability") != 0 and handoff is None) or impl.get("cube_color_randomization", {}).get("enabled")):
            raise ValueError("Camera-gated mesh training requires one tabletop object and mesh appearance sampling")
        if (not impl.get("camera_visible_spawn") or not impl.get("sim_to_real")
                or spec["action"]["components"][-1] != "enable_motion" or len(spec["action"]["components"]) != 6):
            raise ValueError("visibility_control requires a camera-sampled single target and enable_motion action")
        for key in ("empty_probability", "offscreen_probability", "offscreen_margin_px", "false_enable_cost",
                    "blind_motion_cost", "visible_wait_cost", "wait_duration_s", "minimum_visible_pixels"):
            val = settings.get(key)
            if type(val) not in (float, int) or not math.isfinite(val) or val < 0:
                raise ValueError(f"visibility_control.{key} must be finite and nonnegative")
        if (settings["empty_probability"] + settings["offscreen_probability"] >= 1
                or not 1 / spec["timing"]["policy_hz"] <= settings["wait_duration_s"] <= spec["task"]["policy_timeout_s"]
                or not 0 < settings["minimum_visible_pixels"] <= math.prod(render_size or obs["training_image_size_wh"])
                or type(settings["minimum_visible_pixels"]) is not int
                or not -1 < settings["enable_threshold"] < 1):
            raise ValueError("Invalid visibility_control probabilities, horizon, pixel count or enable threshold")
    transfer = impl.get("sim_to_real")
    stress = impl.get("transfer_stress")
    trace = obs.get("rgb_timing_trace")
    if trace is not None:
        anchor_mode = obs.get("image_history_mode") == "anchor_and_current"
        frames = obs["image_history_policy_steps"]
        if (not isinstance(trace, dict) or trace.get("policy_hz") != spec["timing"]["policy_hz"]
                or (not anchor_mode and trace.get("history_offsets") != obs.get("image_history_offsets"))):
            raise ValueError("rgb_timing_trace must match the policy rate and requested frame offsets")
        ages = trace.get("frame_ages_steps")
        if (not isinstance(ages, list) or not ages
                or any(not isinstance(row, list) or (not anchor_mode and len(row) != frames) or not row
                       or any(type(x) is not int or x < 0 for x in row)
                       or any(a <= b for a, b in zip(row, row[1:])) for row in ages)
                or any(any(now > prev + 1 for prev, now in zip(ages[i-1], row))
                       for i, row in enumerate(ages))):
            raise ValueError("Invalid rgb_timing_trace frame ages or backwards capture time")
        if ((stress and stress.get("rgb_delay_probabilities") != [1])
                or (transfer and transfer.get("rgb_one_step_delay_probability"))):
            raise ValueError("rgb_timing_trace already includes capture and delivery delay")
    if stress is not None:
        if not transfer or not settings or not isinstance(stress, dict):
            raise ValueError("transfer_stress expects the single-target sim_to_real environment")
        probs = stress.get("rgb_delay_probabilities")
        if (not isinstance(probs, list) or not probs or
                any(type(p) not in (float, int) or not math.isfinite(p) or p < 0 for p in probs)
                or not math.isclose(sum(probs), 1., abs_tol=1e-8)):
            raise ValueError("rgb_delay_probabilities must sum to one over nonnegative frame delays")
        angle = stress.get("camera_local_x_probe_deg", 0)
        if type(angle) not in (int, float) or not math.isfinite(angle) or angle < 0:
            raise ValueError("camera_local_x_probe_deg must be finite and nonnegative")
        if type(stress.get("allow_visible_band_fallback")) is not bool:
            raise ValueError("allow_visible_band_fallback must be boolean")
        if transfer.get("rgb_one_step_delay_probability"):
            raise ValueError("Use rgb_delay_probabilities alone when transfer_stress is enabled")
    if transfer is not None:
        if not isinstance(transfer, dict) or not transfer:
            raise ValueError("implementation.sim_to_real must be null or a nonempty settings object")
        for key, value in transfer.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"sim_to_real.{key} must be finite and nonnegative")
            if key.endswith("_fraction") and value >= 1:
                raise ValueError(f"sim_to_real.{key} must be less than 1")
        if transfer.get("rgb_one_step_delay_probability", 0) > 1:
            raise ValueError("rgb_one_step_delay_probability must be in [0, 1]")
    colors = impl.get("cube_color_randomization", {})
    if colors.get("enabled"):
        for key in ("saturation", "value"):
            bounds = colors.get(key)
            if (not isinstance(bounds, list) or len(bounds) != 2
                    or not all(type(v) in (float, int) for v in bounds)
                    or not 0 <= bounds[0] <= bounds[1] <= 1):
                raise ValueError(f"cube_color_randomization.{key} requires two ordered values in [0, 1]")
    if impl.get("start_height_above_table_m") is not None:
        from grasping.start_pose import set_start_height
        set_start_height(impl, spec["scripted_cycle"]["table_top_world_z_m"])
    return spec


def add_config_options(parser):
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="PATH=JSON",
                        help="Override an existing JSON field, repeatable; quote string values as JSON")
    parser.add_argument("--print-config", action="store_true",
                        help="Print effective experiment settings and exit without starting Isaac Sim")


def learning_rate_at(ppo, iteration):
    """Planned rate at a zero-based global PPO update, including updates before resume."""
    schedule = ppo.get("schedule", "cosine")
    if schedule == "fixed":
        return ppo["learning_rate"]
    if schedule != "cosine":
        raise ValueError("An adaptive learning rate cannot be computed from the iteration alone")
    progress = min(1., max(0., iteration / max(1, ppo["initial_max_iterations"] - 1)))
    return ppo["min_learning_rate"] + .5 * (ppo["learning_rate"] - ppo["min_learning_rate"]) * (
        1 + math.cos(math.pi * progress))


def resolve_training_args(args, spec, *, detached=False):
    ppo = spec["ppo"]
    if args.iterations is None:
        args.iterations = ppo["initial_max_iterations"]
    if args.num_envs is None:
        args.num_envs = 2 if getattr(args, "mode", "train") == "validate-clear" else ppo["num_envs"]
    if args.save_interval is None:
        args.save_interval = ppo["save_interval"]
    if args.mini_batches is None:
        args.mini_batches = ppo["num_mini_batches"]
    for name in ("iterations", "num_envs", "save_interval", "mini_batches"):
        val = getattr(args, name)
        if type(val) is not int or val < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(ppo["learning_rate"]) or ppo["learning_rate"] <= 0:
        raise ValueError("ppo.learning_rate must be positive and finite")
    if ppo["schedule"] not in ("adaptive", "fixed", "cosine"):
        raise ValueError("ppo.schedule must be adaptive, fixed, or cosine")
    if ppo["schedule"] == "cosine":
        floor = ppo.get("min_learning_rate")
        if type(floor) not in (int, float) or not 0 <= floor <= ppo["learning_rate"]:
            raise ValueError("ppo.min_learning_rate must be between zero and ppo.learning_rate for cosine")
        if type(ppo["initial_max_iterations"]) is not int or ppo["initial_max_iterations"] < 1:
            raise ValueError("ppo.initial_max_iterations must be a positive integer for cosine")
    for field in ("num_steps_per_env", "num_learning_epochs"):
        if type(ppo[field]) is not int or ppo[field] < 1:
            raise ValueError(f"ppo.{field} must be a positive integer")
    if getattr(args, "mode", "train") == "train":
        samples = args.num_envs * ppo["num_steps_per_env"]
        if samples < args.mini_batches:
            raise ValueError("Per-rank rollout size must be at least the number of minibatches")
    if args.seed is None:
        if not ppo["seeds"] or type(ppo["seeds"][0]) is not int:
            raise ValueError("ppo.seeds must contain an integer seed")
        args.seed = ppo["seeds"][0]
    perf = spec.get("performance", {})
    for name, default in (("fabric", detached), ("fast_control", detached),
                          ("render_hz", 10 if detached else spec["timing"]["render_hz"])):
        if getattr(args, name) is None:
            setattr(args, name, perf.get(name, default))
    if args.render_hz not in (10, 30):
        raise ValueError("render_hz must be 10 or 30")
    spec["performance"] = {k: getattr(args, k) for k in ("fabric", "fast_control", "render_hz")}
    ppo.update(num_envs=args.num_envs, save_interval=args.save_interval, num_mini_batches=args.mini_batches)
    if spec["reward"]["potential"]["reach_distance_scale_m"] <= 0 or spec["success"]["lift_height_m"] <= 0:
        raise ValueError("Reach distance scale and lift height must be positive")
    image_size = spec["observation"]["training_image_size_wh"]
    if len(image_size) != 2 or any(type(x) is not int or x < 1 for x in image_size):
        raise ValueError("observation.training_image_size_wh must contain two positive integers")
    if "household_training" in spec:
        yaw = spec["household_training"]["object_yaw_limits_rad"]
        if len(yaw) != 2 or yaw[0] > yaw[1]:
            raise ValueError("object_yaw_limits_rad must be [minimum, maximum]")
    if len(spec["implementation"]["training_start_joint_positions_rad"]) != 6:
        raise ValueError("The B601-DM requires six start joint angles")


def preview(args, spec):
    return json.dumps({"spec": spec, "seed": args.seed, "iterations": args.iterations}, indent=2)
