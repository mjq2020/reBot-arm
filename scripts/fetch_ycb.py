"""Restore the YCB source files recorded in assets/ycb/source.json."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "assets/ycb"


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify local files without downloading")
    args = parser.parse_args()
    entries = json.loads((ROOT / "source.json").read_text())["files"]
    for entry in entries:
        dest = ROOT / entry["path"]
        if matches(dest, entry):
            continue
        if args.check_only:
            parser.exit(1, f"Missing or incorrect checksum: {dest}\n")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            print(f"Fetching {entry['path']}", flush=True)
            with urlopen(entry["url"], timeout=90) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            if not matches(tmp, entry):
                raise ValueError(f"Checksum mismatch: {entry['path']}")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Verified {len(entries)} YCB source files.")


if __name__ == "__main__":
    main()
