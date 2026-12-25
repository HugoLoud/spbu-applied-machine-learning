"""Re-evaluate the supplied validation-selected weights or classify a photo."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from .data import NAMES, Samples, images, labels, pipeline, prepare
from .engine import run_epoch
from .models import MODELS, build
from .train import load


def photo(path: Path) -> torch.Tensor:
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        image = ImageOps.fit(image, (96, 96), method=Image.Resampling.BILINEAR)
        return pipeline(0)(np.asarray(image)).unsqueeze(0)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("reference"))
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.image:
        x = photo(args.image)
    else:
        prepare()
        y = labels("test")
        test = DataLoader(Samples(images("test"), np.arange(len(y)), y), batch_size=16)
    for name in MODELS:
        model, _ = build(name, False)
        state = load(args.weights / name / "best.pt")
        model.load_state_dict(state["model"])
        model.to(memory_format=torch.channels_last).eval()
        print(f"{name}, epoch {state['epoch']}", flush=True)
        if args.image:
            scores, ids = model(x).softmax(1)[0].topk(3)
            for score, index in zip(scores, ids, strict=True):
                print(f"  {NAMES[int(index)]:10s} {score:.2%}")
        else:
            stats, _ = run_epoch(model, test, "cpu")
            print(
                f"  Accuracy {stats['accuracy']:.4%}, Macro F1 {stats['macro_f1']:.6f}"
            )


if __name__ == "__main__":
    main()
