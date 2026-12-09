"""Board-local image history and TPU process. Communicates over private stdin/stdout."""

from collections import deque
import json
from pathlib import Path
import signal
import struct
import subprocess
import ctypes as ct
import sys
import threading
import time

from infer import WristActor


def main(model):
    manifest = json.loads(model.with_name("policy.json").read_text())
    actor = WristActor(model, manifest)
    stop = threading.Event()
    size = manifest["width"] * manifest["height"] * 3
    native = ct.CDLL(str(Path(__file__).with_name("libplanar_rgb.so")))
    native.expand_planar_rgb.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_ulong]
    camera = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("board_camera.py")),
            str(manifest["width"]),
            str(manifest["height"]),
        ],
        stdout=subprocess.PIPE,
    )
    history = deque(maxlen=40)
    errors = []
    ages = [n / manifest["policy_hz"] for n in manifest["history_steps"]]

    def capture():
        try:
            while True:
                data = camera.stdout.read(size + 8)
                if len(data) != size + 8:
                    if stop.is_set():
                        return
                    raise EOFError("Camera process disconnected")
                if stop.is_set():
                    # Drain any in-flight pipe write so the camera can release its buffers.
                    continue
                (stamp,) = struct.unpack_from("<d", data)
                if history and stamp <= history[-1][0]:
                    raise ValueError("Non-increasing VPSS timestamp")
                floats = ct.create_string_buffer(4 * size)
                native.expand_planar_rgb(data[8:], floats, size)
                history.append((stamp, floats))
        except Exception as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=capture, daemon=True)
    thread.start()
    try:
        print("READY", flush=True)
        for line in sys.stdin:
            if errors:
                raise RuntimeError(errors[0])
            state = bytes.fromhex(line.strip())
            ring = list(history)
            out = {"input_status": "warming"}
            if ring:
                stamp = ring[-1][0]
                selected = [min(ring, key=lambda f: abs(stamp - age - f[0])) for age in ages]
                out = {
                    "input_status": "camera history gap",
                    "capture_age": round(time.monotonic() - stamp, 3),
                    "history_error": round(
                        max(abs(stamp - age - f[0]) for age, f in zip(ages, selected)), 3
                    ),
                }
                if 0 <= time.monotonic() - stamp < 0.35 and all(
                    abs(stamp - age - f[0]) <= 0.075 for age, f in zip(ages, selected)
                ):
                    out = dict(stamp=stamp, oldest_stamp=min(f[0] for f in selected),
                               raw=actor.predict_frames([f[1] for f in selected], state))
            print(json.dumps(out), flush=True)
    finally:
        stop.set()
        camera.terminate()
        try:
            camera.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            camera.kill()
            camera.wait()
        thread.join(1.0)
        camera.stdout.close()
        actor.close()


if __name__ == "__main__":

    def terminate(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    main(Path(sys.argv[1]))
