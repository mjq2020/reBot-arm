"""Select a tested SG2002 model together with its training-time normalization."""
import hashlib
import json
import math
from pathlib import Path


# The first I export predates the stage field in policy.json. Identify each
# exported pair by content, since several firmware releases contain the same pair.
MODELS = {
    "i-1200": ("C1_V8_I_guided_mesh_handoff", 1200,
               "67155f64fa58755fd0dcc1563b02a9679cb365bee9dffb14844f6f1b845171ee",
               "1a0a283f52b143066582c0c0d8ddb61378454dc4cbaefdbd0a5ad422c8565049"),
    "i-4300": ("C1_V8_I_guided_mesh_handoff", 4300,
               "e007b231613debe6a8c4d3a8373bdc308f1b8d7a501df2068093294316ccd382",
               "63266ab453afffcd5aa761e8d2d84ad97400fb8552c0bed06ce4be78ced4de4e"),
    "k-b-2300": ("C1_V8_K_B_scratch", 2300,
                 "3176f7f95a426bc22dc100a1cdb56c75b51f08aa5aea44ceff504789eb053874",
                 "69d7f4fc2c00fdd8e713d40628a43c55e1b4a0fc42ff4e783633db157c95e939"),
}
RELEASES = Path("/userdata/rebot-grasp/releases")


def installed_models(root):
    """Prefer the active release, then look for other packaged model pairs."""
    found = {}
    dirs = [root, *sorted(RELEASES.glob("*/"))]
    names = {entry[2]: name for name, entry in MODELS.items()}
    for directory in dirs:
        settings = directory / "settings.json"
        if settings.is_file() and (directory / "policy.json").is_file() and (directory / "wrist.cvimodel").is_file():
            try:
                name = names.get(json.loads(settings.read_text())["model_sha256"])
            except (KeyError, ValueError):
                continue
            if name:
                found.setdefault(name, directory)
    return found


def load_profile(root, model=None, threshold=None, steps=None, descent_mm=None, model_path=None):
    config = json.loads((root / "settings.json").read_text())
    directory = root
    if model is not None and model_path is not None:
        raise ValueError("Choose either --model or --model-path")
    if model is not None:
        directory = installed_models(root).get(model)
        if directory is None:
            raise ValueError(f"Model {model} is not installed")
        stage, iteration, digest, _ = MODELS[model]
        config.update(source_stage=stage, source_iteration=iteration, model_sha256=digest)
    binary = directory / "wrist.cvimodel"
    if model_path is not None:
        binary = Path(model_path).expanduser().absolute()
        if binary.is_dir():
            binary = binary / "wrist.cvimodel"
        directory = binary.parent.resolve()
        binary = directory / binary.name
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    if model_path is None and digest != config["model_sha256"]:
        raise ValueError(f"Model checksum mismatch in {directory}")
    settings = directory / "settings.json"
    if model_path is not None and binary.name == "wrist.cvimodel" and settings.is_file():
        expected = json.loads(settings.read_text()).get("model_sha256")
        if expected is not None and digest != expected:
            raise ValueError(f"Model checksum mismatch in {directory}")
    data = (directory / "policy.json").read_bytes()
    manifest = json.loads(data)
    known = next((entry for entry in MODELS.values() if entry[2] == digest), None)
    if known and (hashlib.sha256(data).hexdigest() != known[3] or manifest.get("source_iteration") != known[1]):
        raise ValueError(f"Model normalization manifest mismatch in {directory}")
    if model_path is not None:
        if not isinstance(manifest, dict) or (
            (manifest.get("width"), manifest.get("height")) != (224, 126)
            or manifest.get("policy_hz") != config["hz"]
            or manifest.get("history_steps") != [9, 6, 3, 0]
            or manifest.get("components") != ["delta_x", "delta_y", "delta_z", "delta_yaw", "request_handoff", "enable_motion"]
        ):
            raise ValueError(f"Incompatible wrist policy.json in {directory}")
        for key in ("state_mean", "state_scale"):
            values = manifest.get(key)
            if not isinstance(values, list) or len(values) != 27 or not all(
                isinstance(v, (float, int)) and math.isfinite(v) and (key != "state_scale" or v > 0) for v in values
            ):
                raise ValueError(f"Invalid {key} in {directory / 'policy.json'}")
        config.update(model_sha256=digest, source_stage=known[0] if known else manifest.get("source_stage"),
                      source_iteration=manifest.get("source_iteration"))
    config["model_path"] = str(binary)
    if threshold is not None:
        if not -1 <= threshold <= 1:
            raise ValueError("handoff-threshold must be finite and between -1 and 1")
        config["request_threshold"] = threshold
    if steps is not None:
        if steps < 1:
            raise ValueError("handoff-steps must be a positive integer")
        config["request_steps"] = steps
    if descent_mm is not None:
        if not 0 <= descent_mm <= 85:  # Same maximum vertical displacement as Loop.vertical.
            raise ValueError("descent-mm must be finite and between 0 and 85")
        config["descent"] = descent_mm / 1000
    return config, manifest, binary


def profile_summary(config, manifest):
    name = next((n for n, v in MODELS.items() if v[2] == config["model_sha256"]), "custom")
    return dict(model=name, model_path=config["model_path"], stage=config.get("source_stage"),
                iteration=manifest.get("source_iteration"),
                model_sha256=config["model_sha256"], handoff_threshold=config["request_threshold"],
                handoff_steps=config["request_steps"], descent_mm=1000 * config["descent"])
