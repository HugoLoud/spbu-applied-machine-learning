"""Run from the repository root with python -m hw1.train."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from .data import prepare
from .engine import run_epoch
from .models import MODELS, build, optimizer_for, unfreeze
from .protocol import ExperimentData, PseudoLabels
from .report import render


def save(state: dict, path: Path) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def fit(name: str, cfg: dict, out: Path, smoke: bool, device: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    data = ExperimentData(cfg, smoke)
    net, groups = build(name, not smoke)
    net.to(device=device, memory_format=torch.channels_last)
    opt = optimizer_for(groups, cfg["head_lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    stages = [s for s, n in enumerate(cfg["epochs_per_stage"]) for _ in range(n)]
    checkpoint = out / "last.pt"
    log = []
    best, stale = -1.0, 0
    pseudo = PseudoLabels.empty()
    if checkpoint.exists():
        state = load(checkpoint)
        if state["config"] != cfg:
            raise ValueError("Configuration changed. Choose a new --output directory.")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        log, stale, best = state["log"], state["stale"], state["best"]
        pseudo = PseudoLabels(state["chosen"], state["targets"])
        print(f"Resuming {name} after epoch {len(log)}")
    for i in range(len(log), len(stages)):
        if stale >= cfg["patience"]:
            break
        start = perf_counter()
        torch.manual_seed(seed + i)
        stage = stages[i]
        unfreeze(groups, stage)
        level = min(stage + 1, 4)
        if stage >= 4 and stage != stages[i - 1]:
            pseudo = data.relabel(net, out / f"round_{stage - 3}.npz")
        rates = {
            f"lr_{j}": g["lr"] if j <= stage else 0.0
            for j, g in enumerate(opt.param_groups)
        }
        train_stats, _ = run_epoch(net, data.training(level, pseudo), device, opt)
        stats, _ = run_epoch(net, data.validation, device)
        scheduler.step(stats["loss"])
        row = dict(
            epoch=i + 1,
            stage=stage + 1,
            augmentation=level,
            pseudo=len(pseudo.positions),
            **rates,
            seconds=round(perf_counter() - start, 2),
        )
        for prefix, values in (("train", train_stats), ("val", stats)):
            row.update({f"{prefix}_{key}": v for key, v in values.items()})
        log.append(row)
        if stats["accuracy"] > best:
            best, stale = stats["accuracy"], 0
            save({"model": net.state_dict(), "epoch": i + 1}, out / "best.pt")
        elif stage == 5:
            stale += 1
        if stage == 3 and stages[i + 1] == 4:
            save({"model": net.state_dict(), "epoch": i + 1}, out / "supervised.pt")
        save(
            dict(
                config=cfg,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                log=log,
                stale=stale,
                best=best,
                chosen=pseudo.positions,
                targets=pseudo.targets,
            ),
            checkpoint,
        )
        print(
            f"{name} {i + 1}/{len(stages)} val={stats['accuracy']:.3f} "
            f"pseudo={len(pseudo.positions)} time={row['seconds']}s",
            flush=True,
        )

    evaluate(net, data, out, log, name)


def evaluate(
    net: nn.Module, data: ExperimentData, out: Path, log: list[dict], name: str
) -> None:
    cfg = data.cfg
    device = cfg["device"]
    smoke = data.smoke
    test = data.test()
    results = {}
    for tag in ("supervised", "best", "last"):
        saved = load(out / f"{tag}.pt")
        net.load_state_dict(saved["model"])
        stats, cm = run_epoch(net, test, device)
        results[tag] = dict(
            epoch=saved.get("epoch", len(log)), **stats, matrix=cm.tolist()
        )
    (out / "results.json").write_text(
        json.dumps(
            dict(config=cfg, smoke=smoke, device=device, history=log, test=results),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(name, "best test accuracy", results["best"]["accuracy"], flush=True)


def validate(cfg: dict) -> None:
    lengths = cfg["epochs_per_stage"]
    if len(lengths) != 6 or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError("Provide six positive epoch counts.")
    for key in ("threads", "batch_size", "class_cap", "patience", "head_lr"):
        if cfg[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if not 1 <= cfg["unlabeled"] <= 100000:
        raise ValueError("Invalid candidate pool size.")
    if not 0 <= cfg["threshold"] <= 1 or not 0 < cfg["pseudo_weight"] <= 1:
        raise ValueError("Invalid threshold or sample weight.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "both"), default="both")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg["device"] = args.device
    validate(cfg)
    if args.smoke:
        cfg.update(unlabeled=32, threshold=0.0, epochs_per_stage=[1] * 6)
    else:
        prepare()
    torch.set_num_threads(cfg["threads"])
    out = args.output / ("smoke" if args.smoke else "stl10")
    for name in MODELS if args.model == "both" else [args.model]:
        fit(name, cfg, out / name, args.smoke, args.device)
    render(out)


if __name__ == "__main__":
    main()
