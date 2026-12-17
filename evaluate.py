"""Linear-probe evaluation utilities and standalone evaluation script for CLP-DD."""

import argparse
import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone import FrozenDINOv2
from data import extract_or_load_features, load_imagenet100
from solver import solve_closed_form_probe
from utils import set_seed


@torch.no_grad()
def eval_closed_form_probe(
    syn_feat: torch.Tensor,
    syn_y: torch.Tensor,
    val_feat: torch.Tensor,
    val_y: torch.Tensor,
    num_classes: int,
    ridge_lambda: float = 1e-2,
    solver_mode: str = "sample",
    normalize_anchors: bool = True,
) -> float:
    """Evaluate synthetic features via closed-form ridge linear probing."""
    syn_y_onehot = F.one_hot(syn_y, num_classes=num_classes).to(syn_feat.dtype)
    w_star = solve_closed_form_probe(
        syn_feat=syn_feat,
        syn_y_onehot=syn_y_onehot,
        ridge_lambda=ridge_lambda,
        solver_mode=solver_mode,
    )
    x_eval = F.normalize(val_feat, dim=-1) if normalize_anchors else val_feat
    w_eval = F.normalize(w_star, dim=0) if normalize_anchors else w_star
    logits = x_eval @ w_eval
    acc = (logits.argmax(dim=-1) == val_y).float().mean().item() * 100.0
    return acc


def eval_sgd_linear_probe(
    syn_feat: torch.Tensor,
    syn_y: torch.Tensor,
    val_feat: torch.Tensor,
    val_y: torch.Tensor,
    num_classes: int,
    steps: int = 1000,
    lr: float = 0.1,
    weight_decay: float = 1e-4,
) -> float:
    """
    Standard downstream cross-entropy linear probe trained on frozen features
    of the distilled dataset and evaluated on real validation features.
    """
    device = syn_feat.device
    feat_dim = syn_feat.shape[1]

    head = nn.Linear(feat_dim, num_classes).to(device)
    optimizer = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    syn_x = syn_feat.detach()
    syn_t = syn_y.detach()

    head.train()
    for _ in range(steps):
        optimizer.zero_grad()
        logits = head(syn_x)
        loss = F.cross_entropy(logits, syn_t)
        loss.backward()
        optimizer.step()
        scheduler.step()

    head.eval()
    with torch.no_grad():
        val_logits = head(val_feat.detach())
        acc = (val_logits.argmax(dim=-1) == val_y).float().mean().item() * 100.0
    return acc


def evaluate_checkpoint(
    ckpt_path: str,
    data_dir: str,
    model_name: str = "dinov2_vits14",
    num_classes: int = 100,
    image_size: int = 224,
    ridge_lambda: float = 1e-2,
    normalize_feat: bool = True,
    normalize_anchors: bool = True,
    batch_size: int = 128,
    num_workers: int = 4,
    cache_dir: str = "./cache",
    device_str: str = "cuda",
) -> Dict[str, float]:
    """Load a saved synthetic dataset checkpoint and run both closed-form and SGD linear probes."""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    syn_x = ckpt["images"].to(device)
    syn_y = ckpt["labels"].to(device)

    _, _, _, val_loader = load_imagenet100(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        expected_classes=num_classes,
    )

    backbone = FrozenDINOv2(model_name=model_name, normalize_feat=normalize_feat).to(device)
    val_cache = os.path.join(cache_dir, f"imagenet100_val_{model_name}_norm{int(normalize_feat)}.pt")
    val_feat, val_y = extract_or_load_features(backbone, val_loader, device, cache_path=val_cache)
    val_feat = val_feat.to(device)
    val_y = val_y.to(device)

    with torch.no_grad():
        syn_feat = backbone(syn_x)

    ridge_acc = eval_closed_form_probe(
        syn_feat=syn_feat,
        syn_y=syn_y,
        val_feat=val_feat,
        val_y=val_y,
        num_classes=num_classes,
        ridge_lambda=ridge_lambda,
        solver_mode="auto",
        normalize_anchors=normalize_anchors,
    )
    sgd_acc = eval_sgd_linear_probe(
        syn_feat=syn_feat,
        syn_y=syn_y,
        val_feat=val_feat,
        val_y=val_y,
        num_classes=num_classes,
    )
    return {"closed_form_acc": ridge_acc, "sgd_linear_probe_acc": sgd_acc}


def main():
    parser = argparse.ArgumentParser(description="Standalone evaluation for CLP-DD synthetic dataset")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to saved .pt synthetic dataset")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to ImageNet-100 root")
    parser.add_argument("--model_name", type=str, default="dinov2_vits14")
    parser.add_argument("--num_classes", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--ridge_lambda", type=float, default=1e-2)
    parser.add_argument("--no_norm_feat", action="store_true")
    parser.add_argument("--no_norm_anchors", action="store_true")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    set_seed(args.seed)
    results = evaluate_checkpoint(
        ckpt_path=args.ckpt,
        data_dir=args.data_dir,
        model_name=args.model_name,
        num_classes=args.num_classes,
        image_size=args.image_size,
        ridge_lambda=args.ridge_lambda,
        normalize_feat=not args.no_norm_feat,
        normalize_anchors=not args.no_norm_anchors,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
        device_str=args.device,
    )
    print(f"Closed-Form Ridge Linear Probe Acc : {results['closed_form_acc']:.2f}%")
    print(f"SGD Cross-Entropy Linear Probe Acc : {results['sgd_linear_probe_acc']:.2f}%")


if __name__ == "__main__":
    main()
