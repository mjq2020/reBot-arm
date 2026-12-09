"""Capture one stationary policy observation from rebot-vision and armd for inference replay."""
import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

from rebot_companion import snapshot
from rebot import _ws
from policy_observation import policy_state


def read_json(url):
    with urllib.request.urlopen(url, timeout=2) as response:
        return json.load(response)


def capture(video_url, manifest, arm_url):
    ages = [round(1000 * step / manifest["policy_hz"]) for step in manifest["history_steps"]]
    stamps, packets = [], []
    deadline = time.monotonic() + 8
    with _ws.connect(video_url, timeout=3) as sock:
        while not stamps or stamps[-1] - stamps[0] < max(ages) + 80:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out collecting a complete frame history")
            parsed = snapshot.split_message(sock.recv(timeout=remaining))
            if parsed is None:
                continue
            packet, stamp = parsed
            if not packets and not snapshot.is_idr(packet):
                continue
            if stamps and stamp <= stamps[-1]:
                raise ValueError("Camera timestamps must increase")
            packets.append(packet)
            stamps.append(stamp)
        status = read_json(arm_url + "/api/v1/observation")

    width, height = manifest["width"], manifest["height"]
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "h264", "-i", "pipe:0",
           "-vf", f"scale={width}:{height}:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    decoded = subprocess.run(cmd, input=b"".join(packets), stdout=subprocess.PIPE, check=True, timeout=12).stdout
    nbytes = width * height * 3
    if len(decoded) != nbytes * len(stamps):
        raise ValueError("Decoded frames do not match device timestamps")
    images, selected = [], []
    for age in ages:
        index = min(range(len(stamps)), key=lambda i: abs(stamps[-1] - stamps[i] - age))
        if abs(stamps[-1] - stamps[index] - age) > 55:
            raise ValueError("Incomplete camera history")
        frame = decoded[index*nbytes:(index+1)*nbytes]
        images.extend(frame[channel::3] for channel in range(3))
        selected.append(stamps[index])
    return b"".join(images), selected, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--arm-url", required=True)
    parser.add_argument("--video-url", required=True)
    parser.add_argument("--base-in-sim", type=float, nargs=3, default=[-.43,.08,.772])
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    url = args.arm_url.rstrip("/")
    schema = read_json(url + "/api/v1/observation/schema")
    before = read_json(url + "/api/v1/observation")
    rgb, stamps, after = capture(args.video_url, manifest, url)
    if before["epoch_id"] != after["epoch_id"] or any(abs(a-b)>.02 for a,b in zip(before["positions"],after["positions"])):
        raise ValueError("Arm moved during capture")
    if max(map(abs, after["velocities"])) > .08:
        raise ValueError("The reset observation requires a stationary arm")
    state, values = policy_state(manifest, schema, after, args.base_in_sim, [0.] * 5, 0.)
    args.directory.mkdir(parents=True, exist_ok=True)
    (args.directory/"camera.rgb").write_bytes(rgb)
    (args.directory/"camera.state").write_bytes(state)
    (args.directory/"capture.json").write_text(json.dumps(dict(frame_times_ms=stamps, state=values,
                                                              observation=after, base_in_sim=args.base_in_sim), indent=2))


if __name__ == "__main__":
    main()
