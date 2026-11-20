"""Read training progress without starting Isaac Sim or touching the GPU."""

import json
from pathlib import Path
import sys
import time

root = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (root / "logs/grasping/latest").resolve()
result = {"run": str(run), "ranks": []}
launch = run / "launch.json"
if launch.exists():
    info = json.loads(launch.read_text())
    result["pid"] = info["pid"]
    result["launcher_alive"] = Path(f"/proc/{info['pid']}").exists()
for path in sorted(run.glob("rank_*/progress.json")):
    item = json.loads(path.read_text())
    item["age_seconds"] = round(time.time() - item["updated_at"], 1)
    result["ranks"].append(item)
result["checkpoints"] = [p.name for p in sorted(run.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)]
print(json.dumps(result, indent=2, ensure_ascii=False))
