"""One training pass, evaluation and confidence filtering."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def metrics(matrix: np.ndarray) -> dict[str, float]:
    hits = np.diag(matrix)
    totals = matrix.sum(0) + matrix.sum(1)
    return {
        "accuracy": float(hits.sum() / matrix.sum()),
        "macro_f1": float((2 * hits / totals.clip(min=1)).mean()),
    }


def run_epoch(
    net: nn.Module,
    loader: DataLoader,
    device: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[dict, np.ndarray]:
    net.train(optimizer is not None)
    if optimizer is not None:
        for module in net.modules():
            if isinstance(module, nn.BatchNorm2d) and not module.weight.requires_grad:
                module.eval()
    matrix = torch.zeros((10, 10), dtype=torch.long, device=device)
    total = torch.zeros(2, device=device)
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, weight in loader:
            x, y = x.to(device), y.to(device)
            weight = weight.to(device, dtype=torch.float32)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            losses = nn.functional.cross_entropy(logits, y, reduction="none")
            numerator = (losses * weight).sum()
            if optimizer is not None:
                (numerator / weight.sum()).backward()
                optimizer.step()
            total[0] += numerator.detach()
            total[1] += weight.sum()
            indices = y * 10 + logits.argmax(1)
            matrix += torch.bincount(indices, minlength=100).reshape(10, 10)
    cm = matrix.cpu().numpy()
    return {"loss": float(total[0] / total[1]), **metrics(cm)}, cm


@torch.inference_mode()
def predict(net: nn.Module, loader: DataLoader, device: str) -> torch.Tensor:
    net.eval()
    return torch.cat([net(x.to(device)).softmax(1).cpu() for x, _, _ in loader])


def select(
    prob: torch.Tensor, threshold: float, cap: int
) -> tuple[torch.Tensor, torch.Tensor]:
    scores, labels = prob.max(1)
    blocks = []
    for k in range(10):
        ids = torch.where((labels == k) & (scores >= threshold))[0]
        blocks.append(ids[scores[ids].argsort(descending=True)[:cap]])
    chosen = torch.cat(blocks)
    return chosen, labels[chosen]
