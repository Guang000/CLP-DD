"""Configuration and CLI argument parser for CLP-DD (DINOv2, ImageNet-100, No DSA)."""

import argparse
from dataclasses import dataclass


@dataclass
class CLPDDConfig:
    # Data
    data_dir: str = "./data/imagenet-100"
    num_classes: int = 100
    image_size: int = 224
    ipc: int = 1
    init_mode: str = "real"  # "real", "centroid", "noise"
    cache_dir: str = "./cache"
    num_workers: int = 4

    # Backbone
    model_name: str = "dinov2_vits14"  # dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14
    normalize_feat: bool = True
    grad_checkpoint: bool = False
    syn_chunk_size: int = 0  # 0 means forward all synthetic images at once

    # CLP-DD Solver & Outer Objective
    solver_mode: str = "sample"  # "sample" (N x N push-through), "feature" (d x d), "auto"
    ridge_lambda: float = 1e-2
    outer_loss: str = "class_anchor"  # "class_anchor" (temperature-scaled CE) or "mse"
    temperature: float = 0.1
    normalize_anchors: bool = True

    # Optimization (No DSA)
    iterations: int = 2000
    lr: float = 1e-2
    weight_decay: float = 0.0
    optimizer: str = "adam"  # "adam" or "sgd"
    scheduler: str = "cosine"  # "none" or "cosine"
    real_batch_size: int = 512
    feat_batch_size: int = 128
    clamp_pixels: bool = True

    # Logging & Checkpointing
    eval_every: int = 100
    save_vis_every: int = 500
    save_dir: str = "./outputs"
    seed: int = 42
    device: str = "cuda"


def parse_args() -> CLPDDConfig:
    parser = argparse.ArgumentParser(
        description="CLP-DD: Closed-Form Linear-Probe Dataset Distillation on DINOv2 (ImageNet-100, No DSA)"
    )

    # Data
    parser.add_argument("--data_dir", type=str, required=True, help="Root path to ImageNet-100 (containing train/ and val/)")
    parser.add_argument("--num_classes", type=int, default=100, help="Number of classes (100 for ImageNet-100)")
    parser.add_argument("--image_size", type=int, default=224, help="Input image resolution (must be divisible by 14 for DINOv2)")
    parser.add_argument("--ipc", type=int, default=1, help="Synthetic images per class")
    parser.add_argument("--init_mode", type=str, default="real", choices=["real", "centroid", "noise"], help="Synthetic image initialization")
    parser.add_argument("--cache_dir", type=str, default="./cache", help="Directory to cache extracted real features")
    parser.add_argument("--num_workers", type=int, default=4)

    # Backbone
    parser.add_argument(
        "--model_name",
        type=str,
        default="dinov2_vits14",
        choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"],
        help="Frozen DINOv2 model variant from torch.hub",
    )
    parser.add_argument("--no_norm_feat", action="store_true", help="Disable L2 normalization on backbone features")
    parser.add_argument("--grad_checkpoint", action="store_true", help="Enable gradient checkpointing on synthetic forward pass")
    parser.add_argument("--syn_chunk_size", type=int, default=0, help="Chunk size for synthetic forward pass (0 = full batch)")

    # CLP-DD Core
    parser.add_argument("--solver_mode", type=str, default="sample", choices=["sample", "feature", "auto"], help="Closed-form ridge solver formulation")
    parser.add_argument("--ridge_lambda", type=float, default=1e-2, help="Ridge regularization strength lambda")
    parser.add_argument("--outer_loss", type=str, default="class_anchor", choices=["class_anchor", "mse"], help="Outer discriminative objective")
    parser.add_argument("--temperature", type=float, default=0.1, help="Softmax temperature tau for class-anchor CE loss")
    parser.add_argument("--no_norm_anchors", action="store_true", help="Do not L2-normalize classifier columns in class-anchor loss")

    # Optimization
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine"])
    parser.add_argument("--real_batch_size", type=int, default=512, help="Number of cached real features sampled per meta-step")
    parser.add_argument("--feat_batch_size", type=int, default=128, help="Batch size for one-time real feature extraction")
    parser.add_argument("--no_clamp", action="store_true", help="Disable clamping synthetic pixels to ImageNet-normalized [0, 1] range")

    # Output & Misc
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--save_vis_every", type=int, default=500)
    parser.add_argument("--save_dir", type=str, default="./outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()
    if args.image_size % 14 != 0:
        raise ValueError(f"DINOv2 patch size is 14; image_size must be divisible by 14, got {args.image_size}.")

    return CLPDDConfig(
        data_dir=args.data_dir,
        num_classes=args.num_classes,
        image_size=args.image_size,
        ipc=args.ipc,
        init_mode=args.init_mode,
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
        model_name=args.model_name,
        normalize_feat=not args.no_norm_feat,
        grad_checkpoint=args.grad_checkpoint,
        syn_chunk_size=args.syn_chunk_size,
        solver_mode=args.solver_mode,
        ridge_lambda=args.ridge_lambda,
        outer_loss=args.outer_loss,
        temperature=args.temperature,
        normalize_anchors=not args.no_norm_anchors,
        iterations=args.iterations,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        real_batch_size=args.real_batch_size,
        feat_batch_size=args.feat_batch_size,
        clamp_pixels=not args.no_clamp,
        eval_every=args.eval_every,
        save_vis_every=args.save_vis_every,
        save_dir=args.save_dir,
        seed=args.seed,
        device=args.device,
    )
