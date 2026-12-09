"""Board-local wrist RGB history and TPU inference, with optional frame-time telemetry."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import threading
import time
from urllib.request import urlopen

from infer import WristActor
from local_camera import Camera
from policy_observation import policy_state


def read_api(path):
    with urlopen("http://127.0.0.1:8765/api/v1/" + path, timeout=.35) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sync-state", action="store_true")
    parser.add_argument("--state-time", choices=["latest", "image"], default="latest")
    parser.add_argument("--origin", nargs=3, type=float, default=[-.43, .08, .772])
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    schema = read_api("observation/schema")
    ages = [round(n * 1000 / manifest["policy_hz"]) for n in manifest["history_steps"]]
    # The installed 7 fps stream quantizes a requested timestamp by ~71 ms.
    tolerance_ms = min(75, min((a-b)/2 for a, b in zip(ages, ages[1:]))) if len(ages) > 1 else 0
    stop = threading.Event()
    lock = threading.Lock()
    history = deque()
    telemetry = deque(maxlen=50)
    failures = []
    camera = Camera(manifest["width"], manifest["height"])
    actor = WristActor(args.model, manifest)

    def capture():
        try:
            while not stop.is_set():
                stamp, frame, _ = camera.read()
                with lock:
                    if history and stamp <= history[-1][0]:
                        continue
                    history.append((stamp, frame))
                    while history[0][0] < stamp - max(ages) - 100:
                        history.popleft()
        except Exception as exc:
            failures.append(str(exc))

    def sample_state():
        try:
            while not stop.is_set():
                start_ms = time.time() * 1000
                obs = read_api("observation")
                # armd's timestamp is relative to service startup. Frame timestamps
                # are Unix ms. Estimate feedback time using this board's clock only.
                sample_ms = (start_ms + time.time() * 1000) / 2 - max(obs["feedback_age_ms"])
                with lock:
                    telemetry.append((sample_ms, obs))
                stop.wait(.035)
        except Exception as exc:
            failures.append(str(exc))

    threads = [threading.Thread(target=capture, daemon=True)]
    if args.sync_state:
        threads.append(threading.Thread(target=sample_state, daemon=True))
    for thread in threads:
        thread.start()
    try:
        print("READY", flush=True)
        last_sent = None
        for line in sys.stdin:
            received = time.monotonic()
            request = json.loads(line)
            prev, fraction = request[:2]
            if failures:
                raise RuntimeError(failures[0])
            with lock:
                frames, states = list(history), list(telemetry)
            if not frames or frames[-1][0] - frames[0][0] < max(ages) - tolerance_ms:
                print('{"warming":true}', flush=True)
                continue
            stamp = frames[-1][0]
            history_frames = [min(frames, key=lambda f: abs(stamp - age - f[0])) for age in ages]
            times = [v[0] for v in history_frames]
            if len(set(times)) != len(times) or any(abs(stamp - a - t) > tolerance_ms for a, t in zip(ages, times)):
                print(json.dumps({"gap": times}), flush=True)
                continue
            skew = None
            if args.sync_state:
                if not states:
                    print('{"warming":true}', flush=True)
                    continue
                sample_ms, image_obs = min(states, key=lambda item: abs(item[0] - stamp))
                skew = sample_ms - stamp
                current_ms, current_obs = states[-1]
                if time.time() * 1000 - current_ms > 180 or not current_obs["feedback_valid"] or current_obs["fault"]:
                    raise RuntimeError("Current arm feedback is stale or faulted")
                if abs(skew) > 70:
                    print(json.dumps({"state_gap_ms": skew}), flush=True)
                    continue
                obs = current_obs if args.state_time == "latest" else image_obs
            else:
                obs = read_api("observation")
            state, values = policy_state(manifest, schema, obs, args.origin, prev, fraction)
            raw = actor.predict(b"".join(v[1] for v in history_frames), state)
            sent = time.time() * 1000
            signature = None
            if len(request) > 2 and request[2] == 0:
                signature = {k: manifest[k] for k in ("width", "height", "policy_hz", "history_steps", "components")}
            print(json.dumps(dict(raw=raw, stamp=stamp, frame_times=times,
                                  age_ms=sent-stamp, sent_wall_ms=sent, image_state_skew_ms=skew,
                                  processing_ms=(time.monotonic()-received)*1000,
                                  state_skew_ms=(current_ms - stamp if args.sync_state and args.state_time == "latest" else skew),
                                  repeated_image=(stamp == last_sent), decision=(request[2] if len(request) > 2 else None),
                                  signature=signature,
                                  q=obs["positions"], xyz=obs["tcp"]["xyz_m"], jaw=obs["gripper"]["opening_m"],
                                  torque=obs["torques"][6], state=values, fault=obs["fault"])), flush=True)
            last_sent = stamp
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=1)
        if not threads[0].is_alive():
            camera.close()
        actor.close()


if __name__ == "__main__":
    main()
