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
        if "household_training" in data:
            data["household_training"].setdefault("object_yaw_limits_rad", [-math.pi, math.pi])
        return data
    spec = _read(path.parent / base, (*parents, path))
    for key, value in data.items():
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
    impl = spec["implementation"]
    if impl.get("start_height_above_table_m") is not None:
        from grasping.start_pose import set_start_height
        set_start_height(impl, spec["scripted_cycle"]["table_top_world_z_m"])
    return spec


def add_config_options(parser):
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="PATH=JSON",
                        help="Override an existing JSON field, repeatable; quote string values as JSON")
    parser.add_argument("--print-config", action="store_true",
                        help="Print effective experiment settings and exit without starting Isaac Sim")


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
