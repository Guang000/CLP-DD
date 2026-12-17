"""Utility functions: seeding, normalization bounds, logging, and visualization."""

import json
import os
import random
from typing import Tuple

import numpy as np
import torch
from torchvision.utils import make_grid, save_image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_norm_bounds(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return channel-wise (min, max) bounds in ImageNet-normalized pixel space."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    min_val = (0.0 - mean) / std
    max_val = (1.0 - mean) / std
    return min_val, max_val


@torch.no_grad()
def clamp_normalized_images_(images: torch.Tensor) -> None:
    """In-place clamp normalized images into valid [0, 1] RGB range."""
    min_val, max_val = get_norm_bounds(images.device)
    images.data.copy_(torch.max(torch.min(images.data, max_val), min_val))


def denormalize_images(images: torch.Tensor) -> torch.Tensor:
    """Convert ImageNet-normalized tensor (N, 3, H, W) back to [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0.0, 1.0)


@torch.no_grad()
def save_synthetic_grid(
    syn_x: torch.Tensor,
    save_path: str,
    max_images: int = 100,
    nrow: int = 10,
) -> None:
    """Save a grid preview of distilled synthetic images."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imgs = denormalize_images(syn_x[:max_images].detach().cpu())
    grid = make_grid(imgs, nrow=nrow, padding=2)
    save_image(grid, save_path)


def save_json(data: dict, save_path: str) -> None:
    """Write dictionary to a formatted JSON file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
