"""Export Depth Anything V2 Metric Indoor Small for local ONNX mapping."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import DepthAnythingForDepthEstimation

ROOT = Path(__file__).resolve().parents[1]
MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
REVISION = "8078d68a9c75a972131914f6afd0c1723be0da7f"


class DepthOutput(torch.nn.Module):
    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pixels):
        image = (pixels.to(torch.float32) / 255 - self.mean) / self.std
        return self.model(pixel_values=image, return_dict=True).predicted_depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Local directory with the pinned Hugging Face model files")
    parser.add_argument("--output", type=Path, default=ROOT / "assets" / "depth-anything-v2-indoor-small.onnx")
    args = parser.parse_args()
    model = DepthAnythingForDepthEstimation.from_pretrained(
        str(args.checkpoint) if args.checkpoint else MODEL, revision=None if args.checkpoint else REVISION,
        attn_implementation="eager", use_safetensors=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.onnx.export(
        DepthOutput(model).eval(), torch.zeros((1, 3, 252, 448), dtype=torch.uint8), str(args.output),
        input_names=["rgb"], output_names=["depth"], opset_version=17, dynamo=False,
    )
    print(args.output)


if __name__ == "__main__":
    main()
