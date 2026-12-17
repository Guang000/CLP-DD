"""Core CLP-DD closed-form linear-probe solver and class-anchor outer objective."""

import torch
import torch.nn.functional as F


def solve_closed_form_probe(
    syn_feat: torch.Tensor,
    syn_y_onehot: torch.Tensor,
    ridge_lambda: float = 1e-2,
    solver_mode: str = "sample",
) -> torch.Tensor:
    """
    Solve the ridge-regularized inner linear-probe problem analytically:

        min_W  0.5 * || X_syn W - Y_syn ||_F^2 + 0.5 * lambda * || W ||_F^2

    Formulations:
      - "sample" (push-through identity, O(N^3), ideal when N << d):
            W* = X_syn^T (X_syn X_syn^T + lambda I_N)^{-1} Y_syn
      - "feature" (primal, O(d^3), ideal when d < N):
            W* = (X_syn^T X_syn + lambda I_d)^{-1} X_syn^T Y_syn
      - "auto": choose "sample" if N <= d else "feature".

    Args:
        syn_feat: Synthetic feature matrix X_syn of shape (N, d).
        syn_y_onehot: One-hot targets Y_syn of shape (N, C).
        ridge_lambda: Positive ridge regularization parameter lambda.
        solver_mode: "sample", "feature", or "auto".

    Returns:
        W_star: Optimal linear classifier weights of shape (d, C).
    """
    if ridge_lambda <= 0.0:
        raise ValueError(f"ridge_lambda must be strictly positive, got {ridge_lambda}.")

    n_samples, feat_dim = syn_feat.shape
    mode = solver_mode
    if mode == "auto":
        mode = "sample" if n_samples <= feat_dim else "feature"

    # Perform linear solve in fp32 for numerical stability even under mixed precision
    x_fp32 = syn_feat.float()
    y_fp32 = syn_y_onehot.float()

    if mode == "sample":
        # Sample-space kernel matrix K_syn = X_syn X_syn^T in R^{N x N}
        k_syn = x_fp32 @ x_fp32.t()
        eye_n = torch.eye(n_samples, device=x_fp32.device, dtype=x_fp32.dtype)
        alpha = torch.linalg.solve(k_syn + ridge_lambda * eye_n, y_fp32)
        w_star = x_fp32.t() @ alpha
    elif mode == "feature":
        # Feature-space covariance matrix X_syn^T X_syn in R^{d x d}
        cov = x_fp32.t() @ x_fp32
        eye_d = torch.eye(feat_dim, device=x_fp32.device, dtype=x_fp32.dtype)
        rhs = x_fp32.t() @ y_fp32
        w_star = torch.linalg.solve(cov + ridge_lambda * eye_d, rhs)
    else:
        raise ValueError(f"Unknown solver_mode: {solver_mode}")

    return w_star.to(syn_feat.dtype)


def compute_outer_loss(
    w_star: torch.Tensor,
    real_feat: torch.Tensor,
    real_y: torch.Tensor,
    num_classes: int,
    outer_loss: str = "class_anchor",
    temperature: float = 0.1,
    normalize_anchors: bool = True,
) -> torch.Tensor:
    """
    Evaluate induced linear probe W* on real features to obtain the outer meta-loss.

    Args:
        w_star: Induced classifier weights of shape (d, C).
        real_feat: Batch of real features of shape (M, d).
        real_y: Ground-truth class indices of shape (M,).
        num_classes: Total number of classes C.
        outer_loss:
            - "class_anchor": Treat columns of W* as learned class anchors and
              apply temperature-scaled softmax cross-entropy.
            - "mse": Mean squared error against one-hot real labels (ablation).
        temperature: Temperature tau for class-anchor cross-entropy.
        normalize_anchors: Whether to L2-normalize real features and W* columns
            before computing anchor logits.

    Returns:
        Scalar outer meta-loss tensor with gradients flowing through W* to S_syn.
    """
    if outer_loss == "class_anchor":
        if temperature <= 0.0:
            raise ValueError(f"temperature must be strictly positive, got {temperature}.")
        x_eval = F.normalize(real_feat, dim=-1) if normalize_anchors else real_feat
        w_eval = F.normalize(w_star, dim=0) if normalize_anchors else w_star
        logits = (x_eval @ w_eval) / temperature
        return F.cross_entropy(logits, real_y)

    if outer_loss == "mse":
        real_y_onehot = F.one_hot(real_y, num_classes=num_classes).to(real_feat.dtype)
        preds = real_feat @ w_star
        return F.mse_loss(preds, real_y_onehot)

    raise ValueError(f"Unknown outer_loss: {outer_loss}")


def clp_dd_step_loss(
    syn_feat: torch.Tensor,
    syn_y_onehot: torch.Tensor,
    real_feat: torch.Tensor,
    real_y: torch.Tensor,
    num_classes: int,
    ridge_lambda: float = 1e-2,
    solver_mode: str = "sample",
    outer_loss: str = "class_anchor",
    temperature: float = 0.1,
    normalize_anchors: bool = True,
) -> torch.Tensor:
    """End-to-end differentiable CLP-DD inner solve + outer objective."""
    w_star = solve_closed_form_probe(
        syn_feat=syn_feat,
        syn_y_onehot=syn_y_onehot,
        ridge_lambda=ridge_lambda,
        solver_mode=solver_mode,
    )
    return compute_outer_loss(
        w_star=w_star,
        real_feat=real_feat,
        real_y=real_y,
        num_classes=num_classes,
        outer_loss=outer_loss,
        temperature=temperature,
        normalize_anchors=normalize_anchors,
    )
