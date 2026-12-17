"""Frozen DINOv2 encoder wrapper for CLP-DD (No DSA)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class FrozenDINOv2(nn.Module):
    """Frozen pre-trained DINOv2 backbone with optional gradient checkpointing."""

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        normalize_feat: bool = True,
        grad_checkpoint: bool = False,
        syn_chunk_size: int = 0,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.normalize_feat = normalize_feat
        self.grad_checkpoint = grad_checkpoint
        self.syn_chunk_size = syn_chunk_size

        self.encoder = torch.hub.load("facebookresearch/dinov2", model_name)
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True):
        # Always keep the frozen backbone in eval mode
        super().train(False)
        self.encoder.eval()
        return self

    def _encode_chunk(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        if self.normalize_feat:
            feat = F.normalize(feat, dim=-1)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode images into feature matrix X in R^{N x d}.
        Supports chunked gradient checkpointing when IPC is large.
        """
        if self.syn_chunk_size > 0 and x.shape[0] > self.syn_chunk_size:
            chunks = torch.split(x, self.syn_chunk_size, dim=0)
            feats = []
            for chunk in chunks:
                if self.grad_checkpoint and chunk.requires_grad:
                    feat = checkpoint(self._encode_chunk, chunk, use_reentrant=False)
                else:
                    feat = self._encode_chunk(chunk)
                feats.append(feat)
            return torch.cat(feats, dim=0)

        if self.grad_checkpoint and x.requires_grad:
            return checkpoint(self._encode_chunk, x, use_reentrant=False)
        return self._encode_chunk(x)
