# Closed-Form Linear-Probe Dataset Distillation for Pre-trained Vision Models (NeurIPS 2026)

[![arXiv](https://img.shields.io/badge/arXiv-2605.07194-b31b1b.svg)](https://arxiv.org/abs/2605.07194) [![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-007ec6.svg)](#)

A closed-form dataset distillation framework for the frozen-backbone linear-probing setting that solves the inner linear probe exactly with a sample-space kernel ridge solver and optimizes synthetic images through a discriminative outer objective, without NTK approximations or inner-loop trajectories.

## 📢 News

* **Dec 2026:** Official code for **DINOv2 on ImageNet-100 (without DSA)** has been released!
* **Sep 2026:** Our paper has been accepted to NeurIPS 2026!
* **May 2026:** Preprint was released.

## 🎯 Key Contributions

* **Closed-Form Bilevel Formulation for Linear Probing** Introduces CLP-DD, a dataset distillation framework tailored to modern visual transfer learning, where a frozen pre-trained encoder is followed by lightweight linear probing. Unlike trajectory-based gradient matching or NTK-style closed-form methods designed for from-scratch training, CLP-DD exploits the fact that frozen-feature linear probing admits an exact closed-form solution determined directly by the pre-trained features, with no infinite-width approximation and no inner-loop trajectory.
* **Sample-Space Kernel Ridge Solver** Computes the linear probe induced by the synthetic set in closed form via a sample-space kernel ridge solver, keeping the inner problem exact and efficient even when the feature dimension is large.
* **Discriminative Outer Objective with Learned Class Anchors** Updates the synthetic images by evaluating the induced classifier on real features through a temperature-scaled softmax cross-entropy, where the classifier columns act as learned class anchors in feature space.
* **The Outer Objective is Decisive** Shows that pairing the closed-form inner solver with a standard MSE outer loss substantially underperforms trajectory-based methods, while the discriminative outer loss closes most of the gap, identifying the outer objective as the key design choice in closed-form distillation.
* **Strong Results across Pre-trained Backbones** On ImageNet-100 with four pre-trained backbones, CLP-DD substantially improves over LGM without DSA and approaches LGM with DSA, while avoiding costly inner-loop unrolling.

## 📁 Repository Structure

```text
CLP-DD/
├── main.py                         # Main distillation loop, logging, and checkpointing
├── config.py                       # CLI argument definitions and validation
├── backbone.py                     # Frozen DINOv2 wrapper (supports gradient checkpointing)
├── data.py                         # ImageNet-100 loader, feature caching, and synthetic init
├── solver.py                       # Sample-space kernel ridge solver & outer objectives
├── evaluate.py                     # Standalone evaluation (Closed-Form & SGD Linear Probe)
├── utils.py                        # Seeding, pixel clamping, and image grid visualization
├── scripts/
│   └── run_imagenet100_dinov2.sh   # Example launch script for ImageNet-100 + DINOv2
└── requirements.txt
```

## 🛠️ Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/<your-username>/CLP-DD.git
cd CLP-DD
pip install -r requirements.txt
```

> **Note:** DINOv2 backbones (`dinov2_vits14`, `dinov2_vitb14`, `dinov2_vitl14`, `dinov2_vitg14`) are loaded automatically via `torch.hub` (`facebookresearch/dinov2`).

## 📦 Dataset Preparation

Organize **ImageNet-100** in the standard `torchvision.datasets.ImageFolder` layout:

```text
/path/to/imagenet-100/
├── train/
│   ├── n01440764/
│   └── ... (100 class folders)
└── val/
    ├── n01440764/
    └── ... (100 class folders)
```

On the first run, frozen DINOv2 features for the training and validation splits are extracted once and cached under `cache/` for fast subsequent experiments.

## 🚀 Usage

### 1. Dataset Distillation (ImageNet-100, DINOv2, No DSA)

You can run the provided shell script directly:

```bash
bash scripts/run_imagenet100_dinov2.sh /path/to/imagenet-100
```

Or invoke `main.py` with custom arguments:

```bash
python main.py \
  --data_dir /path/to/imagenet-100 \
  --model_name dinov2_vits14 \
  --num_classes 100 \
  --ipc 1 \
  --iterations 2000 \
  --lr 1e-2 \
  --ridge_lambda 1e-2 \
  --temperature 0.1 \
  --outer_loss ce \
  --solver_mode sample \
  --save_dir ./outputs/in100_dinov2_vits14_ipc1
```

Key options:

* `--model_name`: Frozen DINOv2 backbone (`dinov2_vits14`, `dinov2_vitb14`, `dinov2_vitl14`, `dinov2_vitg14`).
* `--ipc`: Number of synthetic images per class.
* `--outer_loss`: Outer objective (`ce` for temperature-scaled class-anchor cross-entropy; `mse` for ablation).
* `--solver_mode`: Inner ridge solver (`sample` for $N \times N$ sample-space kernel ridge, `feature` for $D \times D$ primal solver, or `auto`).
* `--init_mode`: Synthetic image initialization (`real`, `centroid`, or `noise`).

Distilled checkpoints (`best_syn.pt`, `last_syn.pt`), evaluation logs (`metrics.json`), and synthetic image grids are saved to `--save_dir`.

### 2. Standalone Evaluation

Evaluate a saved distilled checkpoint under both **Closed-Form Ridge Probe** and standard **SGD Cross-Entropy Linear Probe**:

```bash
python evaluate.py \
  --ckpt ./outputs/in100_dinov2_vits14_ipc1/best_syn.pt \
  --data_dir /path/to/imagenet-100 \
  --model_name dinov2_vits14
```

## Citing CLP-DD

If you find this project useful for your research, please use the following BibTeX entry.

```bibtex
@article{peng2026clpdd,
  title={Closed-Form Linear-Probe Dataset Distillation for Pre-trained Vision Models},
  author={Peng, Bincheng and Li, Guang and Liu, Ping and Ogawa, Takahiro and Haseyama, Miki},
  journal={arXiv preprint arXiv:2605.07194},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).