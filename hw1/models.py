"""Feature groups are ordered from the classifier to the input."""

import torch
from torch import nn
from torchvision import models

MODELS = ("mobilenet_v3_small", "shufflenet_v2_x0_5")


def build(name: str, pretrained: bool) -> tuple[nn.Module, list[nn.Module]]:
    weights = "DEFAULT" if pretrained else None
    if name == MODELS[0]:
        net = models.mobilenet_v3_small(weights=weights)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 10)
        f = net.features
        groups = [net.classifier, f[9:], f[4:9], f[:4]]
    elif name == MODELS[1]:
        net = models.shufflenet_v2_x0_5(weights=weights)
        net.fc = nn.Linear(net.fc.in_features, 10)
        groups = [
            net.fc,
            nn.Sequential(net.stage4, net.conv5),
            net.stage3,
            nn.Sequential(net.conv1, net.stage2),
        ]
    else:
        raise ValueError(name)
    return net, groups


def unfreeze(groups: list[nn.Module], stage: int) -> None:
    for depth, block in enumerate(groups):
        # Frozen batch normalization must also keep its running statistics.
        active = depth <= stage
        block.requires_grad_(active)
        block.train(active)


def optimizer_for(groups: list[nn.Module], lr: float) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        [
            {"params": block.parameters(), "lr": lr * factor}
            for block, factor in zip(groups, (1, 0.2, 0.08, 0.02), strict=True)
        ],
        weight_decay=0.01,
    )
