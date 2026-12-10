"""Export the ADE20K BiSeNetV2 checkpoint to the project's ONNX model."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch

ROOT = Path(__file__).resolve().parents[1]
REVISION = "817d0621694d81efc10b8ab8d529e689953fded2"
SOURCE = f"https://raw.githubusercontent.com/CoinCheung/BiSeNet/{REVISION}/lib/models/bisenetv2.py"
WEIGHTS = "https://github.com/CoinCheung/BiSeNet/releases/download/0.1.0/model_final_v2_ade20k.pth"
SOURCE_SHA = "c67cb04995daedee1de09dcacd432d0666962f4b201ee4b78b359856b41f2a44"
WEIGHTS_SHA = "ef1020210359e362bc73e696fb6826e91b44d44e18912647585d4ee2e94c3ccd"

# ADE20K train IDs: floor, road, sidewalk, rug, path. Stairs are excluded.
GROUND_IDS = (3, 6, 11, 28, 52)


def input_file(name: str, url: str, sha: str, cache: Path | None, temporary: Path) -> Path:
    path = cache / name if cache is not None else temporary / name
    if not path.is_file():
        with urlopen(url, timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Upstream checksum mismatch: {name}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch: {name}")
    return path


class GroundScores(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("ground_ids", torch.tensor(GROUND_IDS))
        self.register_buffer("other_ids", torch.tensor([i for i in range(150) if i not in GROUND_IDS]))
        self.register_buffer("mean", torch.tensor([0.49343230, 0.46819794, 0.43106043]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.25680755, 0.25506608, 0.27422913]).view(1, 3, 1, 1))

    def forward(self, image):
        image = (image.to(torch.float32) / 255 - self.mean) / self.std
        probabilities = self.model(image)[0].softmax(dim=1)
        ground = probabilities.index_select(1, self.ground_ids).sum(dim=1)
        obstacle = probabilities.index_select(1, self.other_ids).amax(dim=1)
        semantic_score, semantic_id = probabilities.max(dim=1)
        return ground, obstacle, probabilities[:, 12], semantic_id.to(torch.uint8), semantic_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Optional directory with the verified source and weights")
    parser.add_argument("--output", type=Path, default=ROOT / "assets" / "bisenetv2-ade20k.onnx")
    args = parser.parse_args()
    if args.cache is not None:
        args.cache.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vrchat-bisenet-export-") as tmp:
        source = input_file("bisenetv2.py", SOURCE, SOURCE_SHA, args.cache, Path(tmp))
        weights = input_file("model_final_v2_ade20k.pth", WEIGHTS, WEIGHTS_SHA, args.cache, Path(tmp))
        spec = importlib.util.spec_from_file_location("bisenet_reference", source)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)

        class FullCheckpointModel(reference.BiSeNetV2):
            def load_pretrain(self):
                pass

        model = FullCheckpointModel(150, aux_mode="eval")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        missing, extra = model.load_state_dict(state, strict=False)
        if missing or any(not key.startswith("aux") for key in extra):
            raise ValueError(f"Incompatible checkpoint: missing {missing}, unexpected {extra}")
        torch.set_num_threads(3)
        scores = GroundScores(model).eval()
        torch.onnx.export(
            scores, torch.zeros((1, 3, 288, 512), dtype=torch.uint8), str(args.output),
            input_names=["rgb"], output_names=["ground", "obstacle", "person", "semantic_id", "semantic_score"],
            opset_version=17, dynamo=False,
        )
    print(args.output)


if __name__ == "__main__":
    main()
