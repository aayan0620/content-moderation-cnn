"""Datasets and preprocessing.

Two sources are supported:

* ``folder``: your own labeled images laid out as ``root/<label>/<image>``
  (any format Pillow reads). Images are converted to RGB and resized.
* ``fashion-mnist``: a public, benign stand-in dataset used for the demo
  results in the README, so the whole pipeline can be reproduced without
  handling sensitive media.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@dataclass
class DataSpec:
    labels: list[str]
    in_channels: int
    image_size: int
    mean: tuple[float, ...]
    std: tuple[float, ...]


FASHION_SPEC = DataSpec(
    labels=["tshirt_top", "trouser", "pullover", "dress", "coat",
            "sandal", "shirt", "sneaker", "bag", "ankle_boot"],
    in_channels=1, image_size=28, mean=(0.2860,), std=(0.3530,))

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def eval_transform(spec: DataSpec) -> transforms.Compose:
    steps = []
    if spec.in_channels == 3:
        steps.append(transforms.Lambda(lambda im: im.convert("RGB")))
    else:
        steps.append(transforms.Grayscale(1))
    steps += [transforms.Resize((spec.image_size, spec.image_size)),
              transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)]
    return transforms.Compose(steps)


def train_transform(spec: DataSpec, augment: bool) -> transforms.Compose:
    if not augment:
        return eval_transform(spec)
    steps = []
    if spec.in_channels == 3:
        steps.append(transforms.Lambda(lambda im: im.convert("RGB")))
    else:
        steps.append(transforms.Grayscale(1))
    steps += [
        transforms.Resize((spec.image_size, spec.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
    ]
    if spec.in_channels == 3:
        steps.append(transforms.ColorJitter(0.2, 0.2, 0.2))
    steps += [transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std),
              transforms.RandomErasing(p=0.25, scale=(0.02, 0.1))]
    return transforms.Compose(steps)


class _WithTransform(Dataset):
    """Apply a transform to a Subset whose base dataset returns PIL images."""

    def __init__(self, subset: Subset, transform):
        self.subset, self.transform = subset, transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        img, label = self.subset[i]
        return self.transform(img), label


def _split(n: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_val = int(n * val_fraction)
    return perm[n_val:], perm[:n_val]


def load(source: str, root: str, *, augment: bool = True, val_fraction: float = 0.1,
         train_limit: int | None = None, image_size: int = 64, seed: int = 0):
    """Return (spec, train_ds, val_ds, test_ds)."""
    if source == "fashion-mnist":
        spec = FASHION_SPEC
        base = datasets.FashionMNIST(root, train=True, download=True)
        test_base = datasets.FashionMNIST(root, train=False, download=True)
        train_idx, val_idx = _split(len(base), val_fraction, seed)
        if train_limit:
            train_idx = train_idx[:train_limit]
        train = _WithTransform(Subset(base, train_idx), train_transform(spec, augment))
        val = _WithTransform(Subset(base, val_idx), eval_transform(spec))
        test = _WithTransform(Subset(test_base, range(len(test_base))), eval_transform(spec))
        return spec, train, val, test

    if source == "folder":
        # Expect root/train/<label>/* and root/test/<label>/*; validation is
        # carved out of train.
        base = datasets.ImageFolder(f"{root}/train")
        test_base = datasets.ImageFolder(f"{root}/test")
        if test_base.classes != base.classes:
            raise ValueError("train/ and test/ must contain the same label folders")
        spec = DataSpec(labels=base.classes, in_channels=3, image_size=image_size,
                        mean=IMAGENET_MEAN, std=IMAGENET_STD)
        train_idx, val_idx = _split(len(base), val_fraction, seed)
        if train_limit:
            train_idx = train_idx[:train_limit]
        train = _WithTransform(Subset(base, train_idx), train_transform(spec, augment))
        val = _WithTransform(Subset(base, val_idx), eval_transform(spec))
        test = _WithTransform(Subset(test_base, range(len(test_base))), eval_transform(spec))
        return spec, train, val, test

    raise ValueError(f"unknown data source: {source}")


def loader(ds: Dataset, batch_size: int, shuffle: bool, workers: int = 2) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      persistent_workers=workers > 0)
