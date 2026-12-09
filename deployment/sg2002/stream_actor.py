"""Predict wrist actions on the TPU for a stream of timestamped planar RGB and normalized state."""
import json
import struct
import sys
from jpeg_frame import JpegFrame
import ctypes as ct
from pathlib import Path

from infer import WristActor


def serve(model, manifest, reader, writer):
    actor = WristActor(model, manifest)
    ages = [round(1000 * n / manifest["policy_hz"]) for n in manifest["history_steps"]]
    jpeg = JpegFrame(manifest["width"], manifest["height"])
    cache = {}
    native = ct.CDLL(str(Path(__file__).with_name("libplanar_rgb.so").resolve()))
    native.expand_planar_rgb.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_ulong]
    native.expand_planar_rgb.restype = None
    last_stamp = 0
    try:
        print("READY", file=writer, flush=True)
        while state := reader.read(4 * actor.state_size):
            times, selected = [], []
            for age in ages:
                stamp, size = struct.unpack("<QI", reader.read(12))
                if not 0 < size <= actor.frame_bytes + 1024:
                    raise ValueError("Invalid compressed frame size")
                data = reader.read(size)
                if len(data) != size:
                    raise EOFError("Truncated JPEG")
                if stamp not in cache:
                    pixels = jpeg.decode_rgb(data)
                    floats = ct.create_string_buffer(4 * len(pixels))
                    native.expand_planar_rgb(pixels, floats, len(pixels))
                    cache[stamp] = floats.raw
                selected.append(cache[stamp])
                times.append(stamp)
            newest = times[-1]
            if newest <= last_stamp or any(abs(newest-age-t)>60 for age,t in zip(ages,times)):
                raise ValueError("Incomplete or out-of-order camera history")
            last_stamp = newest
            cache = {s:f for s,f in cache.items() if s >= newest - max(ages) - 120}
            actions = actor.predict(b"".join(selected), state)
            print(json.dumps(dict(stamps=times, actions=actions)), file=writer, flush=True)
    finally:
        actor.close()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: stream_actor.py MODEL MANIFEST")
    serve(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), sys.stdin.buffer, sys.stdout)
