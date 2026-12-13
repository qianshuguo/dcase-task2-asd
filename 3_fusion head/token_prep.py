"""LayerNorm the SSLAM features, add view / time / band tags, flatten to tokens.

x: (B, V, 8, 8, 768) = views x time segments x frequency bands x dim
-> (B, V*64, 768), token order v*64 + t*8 + b
"""

import torch
import torch.nn as nn

N_TIME, N_BANDS, DIM = 8, 8, 768


class TokenPrep(nn.Module):
    def __init__(self, n_views=7, dim=DIM, tag_std=0.02):
        super().__init__()
        self.n_views = n_views
        self.norm = nn.LayerNorm(dim)
        # learned tags, one row per view / time segment / band
        self.view_tag = nn.Parameter(torch.randn(n_views, dim) * tag_std)
        self.time_tag = nn.Parameter(torch.randn(N_TIME, dim) * tag_std)
        self.band_tag = nn.Parameter(torch.randn(N_BANDS, dim) * tag_std)

    def forward(self, x):
        B, V, T, F, D = x.shape
        assert (V, T, F) == (self.n_views, N_TIME, N_BANDS), x.shape
        x = self.norm(x.float())
        x = (x + self.view_tag[:, None, None, :]
               + self.time_tag[None, :, None, :]
               + self.band_tag[None, None, :, :])
        return x.reshape(B, V * T * F, D)
