"""ImageNet-100 dataset loading, one-time feature caching, and synthetic initialization (No DSA)."""

import os
import random
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from utils import IMAGENET_MEAN, IMAGENET_STD


def build_deterministic_transform(image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet / DINOv2 preprocessing without DSA."""
    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_imagenet100(
    data_dir: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    expected_classes: int = 100,
) -> Tuple[datasets.ImageFolder, datasets.ImageFolder, DataLoader, DataLoader]:
    """Load ImageNet-100 train and val splits in standard ImageFolder layout."""
    transform = build_deterministic_transform(image_size)
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(
            f"Expected 'train/' and 'val/' subdirectories under {data_dir}."
        )

    train_set = datasets.ImageFolder(train_dir, transform=transform)
    val_set = datasets.ImageFolder(val_dir, transform=transform)

    if len(train_set.classes) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} classes in {train_dir}, found {len(train_set.classes)}."
        )
    if train_set.class_to_idx != val_set.class_to_idx:
        raise ValueError(
            "Class folder mapping mismatch between train/ and val/ splits."
        )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_set, val_set, train_loader, val_loader


@torch.no_grad()
def extract_or_load_features(
    backbone: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cache_path: str = "",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract real dataset features once and optionally cache them on disk."""
    if cache_path and os.path.isfile(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        return cached["features"], cached["labels"]

    feats, labels = [], []
    backbone.eval()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        feat = backbone(images)
        feats.append(feat.cpu())
        labels.append(targets.cpu())

    all_feats = torch.cat(feats, dim=0)
    all_labels = torch.cat(labels, dim=0)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save({"features": all_feats, "labels": all_labels}, cache_path)

    return all_feats, all_labels


def group_indices_by_class(dataset: datasets.ImageFolder, num_classes: int) -> Dict[int, List[int]]:
    """Map each class id to its list of dataset sample indices."""
    class_to_indices: Dict[int, List[int]] = {c: [] for c in range(num_classes)}
    for idx, (_, label) in enumerate(dataset.samples):
        class_to_indices[label].append(idx)
    return class_to_indices


def init_synthetic_data(
    train_set: datasets.ImageFolder,
    num_classes: int,
    ipc: int,
    image_size: int,
    init_mode: str,
    device: torch.device,
    real_train_feat: torch.Tensor = None,
    real_train_labels: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Initialize synthetic images S_syn in R^{(C * ipc) x 3 x H x W} and labels Y_syn.

    Modes:
      - "real": randomly sample `ipc` real images per class (recommended default)
      - "centroid": select the `ipc` real images closest to each class feature centroid
      - "noise": standard normal Gaussian noise
    """
    syn_labels_list = []
    for c in range(num_classes):
        syn_labels_list.extend([c] * ipc)
    syn_y = torch.tensor(syn_labels_list, dtype=torch.long, device=device)

    if init_mode == "noise":
        syn_x = torch.randn(num_classes * ipc, 3, image_size, image_size, device=device)
        return syn_x.detach().requires_grad_(True), syn_y

    class_to_indices = group_indices_by_class(train_set, num_classes)
    syn_imgs = []

    if init_mode == "real":
        for c in range(num_classes):
            indices = class_to_indices[c]
            if len(indices) < ipc:
                raise ValueError(f"Class {c} has only {len(indices)} images, fewer than ipc={ipc}.")
            chosen = random.sample(indices, ipc)
            for idx in chosen:
                img, _ = train_set[idx]
                syn_imgs.append(img)

    elif init_mode == "centroid":
        if real_train_feat is None or real_train_labels is None:
            raise ValueError("Centroid initialization requires cached real_train_feat and real_train_labels.")
        feats_cpu = real_train_feat.detach().cpu()
        labels_cpu = real_train_labels.detach().cpu()
        for c in range(num_classes):
            cls_mask = torch.nonzero(labels_cpu == c, as_tuple=False).squeeze(1)
            cls_feats = F.normalize(feats_cpu[cls_mask], dim=-1)
            centroid = F.normalize(cls_feats.mean(dim=0, keepdim=True), dim=-1)
            sims = (cls_feats @ centroid.t()).squeeze(1)
            topk_local = torch.topk(sims, k=ipc, largest=True).indices.tolist()
            for loc_i in topk_local:
                dataset_idx = int(cls_mask[loc_i].item())
                img, _ = train_set[dataset_idx]
                syn_imgs.append(img)
    else:
        raise ValueError(f"Unsupported init_mode: {init_mode}")

    syn_x = torch.stack(syn_imgs, dim=0).to(device).detach().requires_grad_(True)
    return syn_x, syn_y
