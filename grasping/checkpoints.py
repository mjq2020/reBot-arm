"""Resolve the actor layout and initialization recorded for a full-table run."""
import json
from pathlib import Path


def configure_table_checkpoint(spec, init_weights=None, resume=None):
    table = spec.get("table_training")
    if not table:
        return
    path = init_weights or resume
    if path is None:
        if table.get("initialization") == "pretrained_actor":
            raise ValueError("This table configuration requires --init-weights or --resume")
        return
    checkpoint = Path(path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    saved = json.loads(checkpoint.with_name("resolved-config.json").read_text())["spec"]
    if saved["observation"] != spec["observation"] or saved["action"] != spec["action"]:
        raise ValueError("Source and target policies require matching observations and action conventions")
    if init_weights:
        table["initialization"] = "pretrained_actor"
    else:
        if not saved.get("table_training"):
            raise ValueError("Use --init-weights to transfer a grasp-only policy to full-table training")
        table["initialization"] = saved["table_training"]["initialization"]
    spec["model"]["retain_c3_features"] = saved["model"].get("retain_c3_features", False)
    if resume and (saved["table_training"] != table or saved["model"] != spec["model"]):
        raise ValueError("Full-table resume requires a matching full-table checkpoint")
