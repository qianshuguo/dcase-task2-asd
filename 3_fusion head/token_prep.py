"""Step 1 of the fusion head: add position tags and flatten to a token sequence.

Input  : SSLAM features from 2_multiview/extract_sslam.py, (B, V, 8, 8, 768)
         V views x 8 time segments x 8 frequency bands x 768 dims
Output : (B, n_tokens, 768), ready for nn.TransformerEncoder(batch_first=True)

What it does:
    1. LayerNorm on every 768-dim vector, so all views are on the same scale.
    2. Add learnable tags: view_tag[v] + time_tag[t] + band_tag[b].
       Which row a cell uses is fixed by its (view, time, band) index;
       the numbers inside each row are learned during training.
    3. Flatten in the order view -> time -> band.

Token modes (for the token-count experiment):
    "448": keep everything           V*8*8 tokens, tags: view + time + band
    "56" : average over time first   V*8   tokens, tags: view + band
    "7"  : average over time & band  V     tokens, tags: view
(With 7 views the counts are 448 / 56 / 7; with fewer views they scale down.)

Token order for "448": token = v*64 + t*8 + b
"""

from __future__ import annotations

import torch
import torch.nn as nn

N_TIME, N_BANDS, DIM = 8, 8, 768


class TokenPrep(nn.Module):
    def __init__(self, n_views: int = 7, mode: str = "448", dim: int = DIM,
                 tag_std: float = 0.02):
        super().__init__()
        if mode not in ("448", "56", "7"):
            raise ValueError(f"mode must be '448', '56' or '7', got {mode!r}")
        self.n_views, self.mode = n_views, mode
        self.norm = nn.LayerNorm(dim)

        # One row per view / time segment / band. Random small start, learned.
        self.view_tag = nn.Parameter(torch.randn(n_views, dim) * tag_std)
        self.time_tag = (nn.Parameter(torch.randn(N_TIME, dim) * tag_std)
                         if mode == "448" else None)
        self.band_tag = (nn.Parameter(torch.randn(N_BANDS, dim) * tag_std)
                         if mode in ("448", "56") else None)

    def n_tokens(self) -> int:
        return {"448": self.n_views * N_TIME * N_BANDS,
                "56": self.n_views * N_BANDS,
                "7": self.n_views}[self.mode]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, V, 8, 8, 768) -> (B, n_tokens, 768)"""
        B, V, T, F, D = x.shape
        if (V, T, F) != (self.n_views, N_TIME, N_BANDS):
            raise ValueError(f"expected (B, {self.n_views}, 8, 8, D), got {tuple(x.shape)}")
        x = x.float()

        if self.mode == "448":
            x = self.norm(x)                                       # (B, V, 8, 8, D)
            x = (x + self.view_tag[:, None, None, :]               # same tag for a whole view
                   + self.time_tag[None, :, None, :]               # same tag for a time segment
                   + self.band_tag[None, None, :, :])              # same tag for a band
            return x.reshape(B, V * T * F, D)

        if self.mode == "56":
            x = self.norm(x.mean(2))                               # (B, V, 8, D) time averaged
            x = x + self.view_tag[:, None, :] + self.band_tag[None, :, :]
            return x.reshape(B, V * F, D)

        x = self.norm(x.mean((2, 3)))                              # (B, V, D)
        return x + self.view_tag[None, :, :]
