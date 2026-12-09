"""Run the exported wrist actor on the SG2002 TPU. This program only returns predictions."""
import argparse
import ctypes as ct
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path


_FLOAT_BYTES = [struct.pack("<f", n) for n in range(256)]
_BYTE_TABLES = [bytes(raw[i] for raw in _FLOAT_BYTES) for i in range(4)]


def planar_float32(pixels):
    packed = bytearray(len(pixels) * 4)
    for i, table in enumerate(_BYTE_TABLES):
        packed[i::4] = pixels.translate(table)
    return bytes(packed)


class WristActor:
    def __init__(self, model, manifest):
        self.frame_bytes = manifest["width"] * manifest["height"] * 3
        self.frame_count = len(manifest["history_steps"])
        self.state_size = len(manifest["state_mean"])
        self.action_size = len(manifest["components"])
        self.lib = ct.CDLL("libcviruntime.so")
        ptr, num = ct.c_void_p, ct.c_int32
        signatures = {
            "RegisterModel": (num, [ct.c_char_p, ct.POINTER(ptr)]),
            "GetInputOutputTensors": (num, [ptr, ct.POINTER(ptr), ct.POINTER(num), ct.POINTER(ptr), ct.POINTER(num)]),
            "GetTensorByName": (ptr, [ct.c_char_p, ptr, num]),
            "TensorSize": (ct.c_size_t, [ptr]),
            "TensorCount": (ct.c_size_t, [ptr]),
            "TensorPtr": (ptr, [ptr]),
            "Forward": (num, [ptr, ptr, num, ptr, num]),
            "CleanupModel": (num, [ptr]),
        }
        for name, (ret, args) in signatures.items():
            fn = getattr(self.lib, "CVI_NN_" + name)
            fn.restype, fn.argtypes = ret, args
        self.model = ptr()
        self.inputs, self.outputs = ptr(), ptr()
        self.nin, self.nout = num(), num()
        self.check(self.lib.CVI_NN_RegisterModel(bytes(model), ct.byref(self.model)), "register")
        try:
            self.check(self.lib.CVI_NN_GetInputOutputTensors(self.model, ct.byref(self.inputs), ct.byref(self.nin),
                                                             ct.byref(self.outputs), ct.byref(self.nout)), "get tensors")
            self.rgb = self.buffer(b"rgb", self.inputs, self.nin, self.frame_count * self.frame_bytes)
            self.state = self.buffer(b"proprio_normalized", self.inputs, self.nin, self.state_size)
            if self.nout.value != 1:
                raise ValueError("Expected exactly one action output")
            self.actions = self.buffer(None, self.outputs, self.nout, self.action_size)
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(code, operation):
        if code != 0:
            raise RuntimeError(f"TPU {operation} returned {code}")

    def buffer(self, name, group, size, elements):
        tensor = self.lib.CVI_NN_GetTensorByName(name, group, size)
        if not tensor:
            raise ValueError(f"Missing tensor {name!r}")
        if self.lib.CVI_NN_TensorSize(tensor) != 4 * elements or self.lib.CVI_NN_TensorCount(tensor) != elements:
            raise ValueError(f"Unexpected tensor layout for {name!r}")
        data = self.lib.CVI_NN_TensorPtr(tensor)
        if not data:
            raise ValueError(f"No host buffer for {name!r}")
        return data

    def predict(self, rgb_float32, normalized_state):
        if len(rgb_float32) != 4 * self.frame_bytes * self.frame_count:
            raise ValueError("Unexpected image stack size")
        ct.memmove(self.rgb, rgb_float32, len(rgb_float32))
        return self._forward(normalized_state)

    def predict_frames(self, frames, normalized_state):
        size = 4 * self.frame_bytes
        if len(frames) != self.frame_count or any(len(frame) != size for frame in frames):
            raise ValueError("Unexpected image stack size")
        for i, frame in enumerate(frames):
            ct.memmove(self.rgb + i * size, frame, size)
        return self._forward(normalized_state)

    def _forward(self, normalized_state):
        if len(normalized_state) != 4 * self.state_size:
            raise ValueError("Unexpected state vector size")
        ct.memmove(self.state, normalized_state, len(normalized_state))
        self.check(self.lib.CVI_NN_Forward(self.model, self.inputs, self.nin, self.outputs, self.nout), "forward")
        raw = struct.unpack("<" + "f" * self.action_size, ct.string_at(self.actions, self.action_size * 4))
        if not all(map(math.isfinite, raw)):
            raise ValueError("Non-finite action")
        return raw

    def close(self):
        if self.model:
            self.lib.CVI_NN_CleanupModel(self.model)
            self.model = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("rgb", type=Path, help="stack of raw uint8 planar RGB frames, oldest first")
    parser.add_argument("state", type=Path, help="normalized little-endian float32 values")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or sys.byteorder != "little":
        parser.error("expected little-endian float32 and at least one run")
    manifest = json.loads(args.manifest.read_text())
    data = args.rgb.read_bytes()
    t = time.monotonic()
    rgb = planar_float32(data)
    prepare_ms = (time.monotonic() - t) * 1000
    state = args.state.read_bytes()
    actor = WristActor(args.model, manifest)
    try:
        times = []
        for _ in range(args.runs):
            t = time.monotonic()
            actions = actor.predict(rgb, state)
            times.append((time.monotonic() - t) * 1000)
        result = json.dumps(dict(actions=actions, runs=len(times), median_ms=statistics.median(times),
                                 max_ms=max(times), prepare_stack_ms=prepare_ms))
        if args.output:
            args.output.write_text(result + "\n")
        print(result)
    finally:
        actor.close()


if __name__ == "__main__":
    main()
