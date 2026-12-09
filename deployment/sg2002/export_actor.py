"""Export a batch-one wrist policy for TPU-MLIR, including the exact irregular average pool."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from grasping.model import GraspActor, runner_config


def averaging_matrix(size, bins):
    weights = torch.zeros(size, bins)
    for i in range(bins):
        start, end = i * size // bins, math.ceil((i + 1) * size / bins)
        weights[start:end, i] = 1 / (end - start)
    return weights


class ExportActor(nn.Module):
    def __init__(self, actor, example):
        super().__init__()
        self.conv = actor.encoder[:6]
        self.project = actor.encoder[7:]
        self.head = actor.mlp
        self.channels, self.height, self.width = self.conv(example)[0].shape
        self.out_h, self.out_w = actor.encoder[6].output_size
        self.register_buffer("pool_x", averaging_matrix(self.width, self.out_w))
        self.register_buffer("pool_y", averaging_matrix(self.height, self.out_h))

    def forward(self, rgb, proprio_normalized):
        x = self.conv(rgb / 255.0 - 0.5)
        x = (x.reshape(-1, self.width) @ self.pool_x).reshape(self.channels, self.height, self.out_w)
        x = (x.transpose(1, 2).reshape(-1, self.height) @ self.pool_y).reshape(self.channels, self.out_w, self.out_h)
        visual = self.project(x.transpose(1, 2).reshape(1, self.channels, self.out_h, self.out_w))
        return self.head(torch.cat((proprio_normalized, visual), dim=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    spec = json.loads(args.checkpoint.with_name("input-config.json").read_text())
    w, h = spec["observation"]["training_image_size_wh"]
    frames = spec["observation"]["image_history_policy_steps"]
    torch.manual_seed(42)
    rgb = torch.randint(0, 256, (1, frames * 3, h, w), dtype=torch.uint8)
    obs = TensorDict({"rgb": rgb, "policy": torch.zeros(1, 27)}, [1])
    cfg = runner_config(spec)
    kw = cfg["actor"].copy()
    kw.pop("class_name")
    actor = GraspActor(obs, cfg["obs_groups"], "actor", 6, **kw).eval()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    actor.load_state_dict(ck["actor_state_dict"])
    with torch.no_grad():
        export = ExportActor(actor, rgb.float()).eval()
        norm = actor.obs_normalizer
        z = torch.randn(1, 27)
        torch.onnx.export(export, (rgb.float(), z), str(out/"actor.onnx"), dynamo=False,
                          input_names=["rgb", "proprio_normalized"], output_names=["actions"],
                          opset_version=13)
        sess = ort.InferenceSession(str(out/"actor.onnx"), providers=["CPUExecutionProvider"])
        max_diff = 0.
        for i in range(12):
            rgb.random_(256)
            z.normal_()
            obs["policy"] = norm._mean + z * (norm._std + norm.eps)
            ref = actor(obs).numpy()
            inputs = {"rgb": rgb.float().numpy(), "proprio_normalized": z.numpy()}
            result = sess.run(None, inputs)[0]
            np.testing.assert_allclose(ref, result, atol=2e-5, rtol=2e-5)
            max_diff = max(max_diff, float(np.abs(ref-result).max()))
            if i == 0:
                np.savez(out/"inputs.npz", **inputs)
                np.savez(out/"reference.npz", actions=ref)
                inputs["rgb"].astype("uint8").tofile(out/"test.rgb")
                z.numpy().tofile(out/"test.state")
        manifest = dict(width=w, height=h, history_steps=spec["observation"]["image_history_offsets"],
                        policy_hz=spec["timing"]["policy_hz"], components=spec["action"]["components"],
                        state_mean=norm._mean.flatten().tolist(), state_scale=(norm._std+norm.eps).flatten().tolist(),
                        source_iteration=ck["iter"], source_stage=spec["implementation"]["stage"],
                        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                        max_pytorch_onnx_error=max_diff)
        (out/"policy.json").write_text(json.dumps(manifest, indent=2))
        print(max_diff, flush=True)


if __name__ == "__main__":
    main()
