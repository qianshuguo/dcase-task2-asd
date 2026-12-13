"""Fusion head: SSLAM multi-view features -> one embedding per clip.

    x (B, V, 8, 8, 768)
      -> TokenPrep: LayerNorm + view/time/band tags + flatten   (B, N, 768)
      -> [optional Linear 768 -> proj_dim, off by default]
      -> 1-layer Transformer encoder (pre-norm)                  (B, N, d)
      -> LayerNorm, then pooling = embedding
           pool="all"      : mean over all N tokens                 (B, d)
           pool="per_view" : mean over the tokens of each view,
                             then concat the V view vectors          (B, V*d)
      -> machine classifier  (B, n_machines)   for CE
      -> fault detector      (B,)              for BCE (logit, no sigmoid)

    loss = CE(machine) + lam * BCE(pseudo fault)

After training only the embedding is used: train normals -> memory bank,
test clips -> kNN distance to the bank -> anomaly score.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from token_prep import DIM, TokenPrep


class FusionHead(nn.Module):
    def __init__(self, n_views: int = 7, mode: str = "448", n_machines: int = 7,
                 n_layers: int = 1, n_heads: int = 6, ff_mult: int = 2,
                 dropout: float = 0.1, proj_dim: int | None = None,
                 pool: str = "all"):
        super().__init__()
        if pool not in ("all", "per_view"):
            raise ValueError(f"unknown pool {pool!r}")
        self.pool = pool
        self.n_views = n_views
        self.prep = TokenPrep(n_views, mode)

        d = proj_dim or DIM
        if d % n_heads:
            raise ValueError(f"dim {d} must be divisible by n_heads {n_heads}")
        # Optional down-projection (off by default, only for the overfitting/speed ablation).
        self.proj = nn.Linear(DIM, d) if proj_dim else nn.Identity()

        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=ff_mult * d,
            dropout=dropout, activation="relu", batch_first=True,
            norm_first=True)                       # LayerNorm before attention / FFN
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)            # pre-norm stack needs a final norm

        self.emb_dim = d * n_views if pool == "per_view" else d
        self.classifier = nn.Sequential(nn.Linear(self.emb_dim, 256), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(256, n_machines))
        self.fault = nn.Sequential(nn.Linear(self.emb_dim, 128), nn.ReLU(),
                                   nn.Dropout(dropout), nn.Linear(128, 1))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """(B, V, 8, 8, 768) -> (B, emb_dim). This is what goes into the memory bank."""
        tokens = self.proj(self.prep(x))           # (B, N, d)
        tokens = self.out_norm(self.encoder(tokens))
        if self.pool == "all":
            return tokens.mean(1)                  # (B, d)
        # tokens are ordered view-major (TokenPrep flattens V first), so each view's
        # tokens form one contiguous block of N / V
        B, N, d = tokens.shape
        per_view = tokens.reshape(B, self.n_views, N // self.n_views, d).mean(2)  # (B, V, d)
        return per_view.reshape(B, self.n_views * d)                              # (B, V*d)

    def forward(self, x: torch.Tensor):
        emb = self.embed(x)
        return self.classifier(emb), self.fault(emb).squeeze(1), emb


def head_loss(machine_logits: torch.Tensor, fault_logit: torch.Tensor,
              machine: torch.Tensor, fault: torch.Tensor, lam: float):
    """CE on machine type + lam * BCE on pseudo fault (1 = pseudo fault, 0 = normal/room)."""
    ce = F.cross_entropy(machine_logits, machine)
    bce = F.binary_cross_entropy_with_logits(fault_logit, fault.float())
    return ce + lam * bce, ce.detach(), bce.detach()
