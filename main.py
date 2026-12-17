"""Main distillation script for CLP-DD on DINOv2 (ImageNet-100, No DSA)."""

import os
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

from backbone import FrozenDINOv2
from config import parse_args
from data import extract_or_load_features, init_synthetic_data, load_imagenet100
from evaluate import eval_closed_form_probe, eval_sgd_linear_probe
from solver import clp_dd_step_loss
from utils import clamp_normalized_images_, save_json, save_synthetic_grid, set_seed


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    run_name = (
        f"in100_{cfg.model_name}_ipc{cfg.ipc}_{cfg.outer_loss}"
        f"_lam{cfg.ridge_lambda}_tau{cfg.temperature}_seed{cfg.seed}"
    )
    out_dir = os.path.join(cfg.save_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)
    save_json(asdict(cfg), os.path.join(out_dir, "config.json"))

    eval_norm_anchors = (cfg.outer_loss == "class_anchor") and cfg.normalize_anchors

    print(f"=== CLP-DD (No DSA) | Run: {run_name} | Device: {device} ===")

    # 1. Load ImageNet-100
    print(f"[1/4] Loading ImageNet-100 from {cfg.data_dir} ...")
    train_set, _, train_loader, val_loader = load_imagenet100(
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        batch_size=cfg.feat_batch_size,
        num_workers=cfg.num_workers,
        expected_classes=cfg.num_classes,
    )

    # 2. Load frozen DINOv2 backbone
    print(f"[2/4] Loading frozen backbone {cfg.model_name} ...")
    backbone = FrozenDINOv2(
        model_name=cfg.model_name,
        normalize_feat=cfg.normalize_feat,
        grad_checkpoint=cfg.grad_checkpoint,
        syn_chunk_size=cfg.syn_chunk_size,
    ).to(device)

    # 3. Extract / load cached real features (no DSA)
    print("[3/4] Extracting/loading cached real train & val features ...")
    train_cache = os.path.join(cfg.cache_dir, f"imagenet100_train_{cfg.model_name}_norm{int(cfg.normalize_feat)}.pt")
    val_cache = os.path.join(cfg.cache_dir, f"imagenet100_val_{cfg.model_name}_norm{int(cfg.normalize_feat)}.pt")

    real_train_feat, real_train_y = extract_or_load_features(backbone, train_loader, device, cache_path=train_cache)
    real_val_feat, real_val_y = extract_or_load_features(backbone, val_loader, device, cache_path=val_cache)

    real_train_feat = real_train_feat.to(device)
    real_train_y = real_train_y.to(device)
    real_val_feat = real_val_feat.to(device)
    real_val_y = real_val_y.to(device)
    n_train = real_train_feat.shape[0]
    print(f"      Cached real train: {tuple(real_train_feat.shape)}, val: {tuple(real_val_feat.shape)}")

    # 4. Initialize synthetic images
    print(f"[4/4] Initializing synthetic set (IPC={cfg.ipc}, mode={cfg.init_mode}, No DSA) ...")
    syn_x, syn_y = init_synthetic_data(
        train_set=train_set,
        num_classes=cfg.num_classes,
        ipc=cfg.ipc,
        image_size=cfg.image_size,
        init_mode=cfg.init_mode,
        device=device,
        real_train_feat=real_train_feat,
        real_train_labels=real_train_y,
    )
    syn_y_onehot = F.one_hot(syn_y, num_classes=cfg.num_classes).float()
    save_synthetic_grid(syn_x, os.path.join(out_dir, "vis", "init.png"))

    # Optimizer & scheduler
    if cfg.optimizer == "adam":
        optimizer = torch.optim.Adam([syn_x], lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.SGD([syn_x], lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.iterations)
        if cfg.scheduler == "cosine"
        else None
    )

    best_acc = -1.0
    best_step = 0
    history = []
    start_time = time.time()

    # Initial evaluation before distillation
    with torch.no_grad():
        init_syn_feat = backbone(syn_x)
        init_acc = eval_closed_form_probe(
            syn_feat=init_syn_feat,
            syn_y=syn_y,
            val_feat=real_val_feat,
            val_y=real_val_y,
            num_classes=cfg.num_classes,
            ridge_lambda=cfg.ridge_lambda,
            solver_mode=cfg.solver_mode,
            normalize_anchors=eval_norm_anchors,
        )
    print(f"Iter [   0/{cfg.iterations}] | Init Closed-Form Val Acc: {init_acc:.2f}%")

    # Main distillation loop (No DSA)
    for step in range(1, cfg.iterations + 1):
        optimizer.zero_grad()

        # Forward synthetic images directly through frozen DINOv2
        syn_feat = backbone(syn_x)

        # Sample a mini-batch of real cached features
        batch_size = min(cfg.real_batch_size, n_train)
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        batch_real_feat = real_train_feat[idx]
        batch_real_y = real_train_y[idx]

        loss = clp_dd_step_loss(
            syn_feat=syn_feat,
            syn_y_onehot=syn_y_onehot,
            real_feat=batch_real_feat,
            real_y=batch_real_y,
            num_classes=cfg.num_classes,
            ridge_lambda=cfg.ridge_lambda,
            solver_mode=cfg.solver_mode,
            outer_loss=cfg.outer_loss,
            temperature=cfg.temperature,
            normalize_anchors=cfg.normalize_anchors,
        )
        loss.backward()
        optimizer.step()

        if cfg.clamp_pixels:
            clamp_normalized_images_(syn_x)

        if scheduler is not None:
            scheduler.step()

        if step % cfg.eval_every == 0 or step == cfg.iterations:
            with torch.no_grad():
                eval_syn_feat = backbone(syn_x)
                val_acc = eval_closed_form_probe(
                    syn_feat=eval_syn_feat,
                    syn_y=syn_y,
                    val_feat=real_val_feat,
                    val_y=real_val_y,
                    num_classes=cfg.num_classes,
                    ridge_lambda=cfg.ridge_lambda,
                    solver_mode=cfg.solver_mode,
                    normalize_anchors=eval_norm_anchors,
                )

            elapsed = time.time() - start_time
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Iter [{step:4d}/{cfg.iterations}] | Loss: {loss.item():.5f} | "
                f"Val Acc: {val_acc:.2f}% | LR: {lr_now:.2e} | Time: {elapsed:.1f}s"
            )
            history.append({"step": step, "loss": float(loss.item()), "val_acc": val_acc, "elapsed_sec": elapsed})

            if val_acc > best_acc:
                best_acc = val_acc
                best_step = step
                torch.save(
                    {
                        "images": syn_x.detach().cpu(),
                        "labels": syn_y.detach().cpu(),
                        "step": step,
                        "val_acc": best_acc,
                        "config": asdict(cfg),
                    },
                    os.path.join(out_dir, "best_syn.pt"),
                )

        if cfg.save_vis_every > 0 and step % cfg.save_vis_every == 0:
            save_synthetic_grid(syn_x, os.path.join(out_dir, "vis", f"step_{step:04d}.png"))

    # Save final checkpoint and run SGD linear probe on best synthetic set
    torch.save(
        {
            "images": syn_x.detach().cpu(),
            "labels": syn_y.detach().cpu(),
            "step": cfg.iterations,
            "val_acc": history[-1]["val_acc"] if history else init_acc,
            "config": asdict(cfg),
        },
        os.path.join(out_dir, "last_syn.pt"),
    )

    best_ckpt = torch.load(os.path.join(out_dir, "best_syn.pt"), map_location="cpu", weights_only=True)
    with torch.no_grad():
        best_syn_feat = backbone(best_ckpt["images"].to(device))
    final_sgd_acc = eval_sgd_linear_probe(
        syn_feat=best_syn_feat,
        syn_y=best_ckpt["labels"].to(device),
        val_feat=real_val_feat,
        val_y=real_val_y,
        num_classes=cfg.num_classes,
    )

    summary = {
        "init_closed_form_acc": init_acc,
        "best_closed_form_acc": best_acc,
        "best_step": best_step,
        "best_sgd_linear_probe_acc": final_sgd_acc,
        "total_time_sec": time.time() - start_time,
        "history": history,
    }
    save_json(summary, os.path.join(out_dir, "metrics.json"))
    print(
        f"=== Finished | Best Closed-Form Acc: {best_acc:.2f}% (step {best_step}) | "
        f"SGD Linear Probe Acc: {final_sgd_acc:.2f}% ==="
    )


if __name__ == "__main__":
    main()
