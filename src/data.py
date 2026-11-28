from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def make_loaders(root: str, batch_size: int, num_workers: int, seed: int):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    Path(root).mkdir(parents=True, exist_ok=True)
    train = datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
    test = datasets.CIFAR10(root=root, train=False, download=True, transform=transform)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train), generator=generator).tolist()
    train_set = Subset(train, indices[:45000])
    val_set = Subset(train, indices[45000:])
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return DataLoader(train_set, shuffle=True, **common), DataLoader(val_set, shuffle=False, **common), DataLoader(test, shuffle=False, **common)
