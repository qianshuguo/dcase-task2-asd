"""Fusion head: 448 SSLAM tokens -> one embedding per clip.

TokenPrep -> 1-layer pre-norm Transformer -> LayerNorm -> pooling
    pool="all":      mean of all tokens            -> 768
    pool="per_view": mean per view, then concat    -> V*768
Two small heads are only used for the training loss:
    machine classifier (CE) and pseudo-fault detector (BCE).
After training only embed() is used (kNN against the normal train clips).
"""

import torch.nn as nn
import torch.nn.functional as F

from token_prep import DIM, TokenPrep


class FusionHead(nn.Module):
    def __init__(self, n_views=7, n_classes=7, n_layers=1, n_heads=6, ff_mult=2,
                 dropout=0.1, pool="all", head_layers=2):
        super().__init__()
        assert pool in ("all", "per_view")
        self.pool = pool
        self.n_views = n_views
        self.prep = TokenPrep(n_views)
        layer = nn.TransformerEncoderLayer(d_model=DIM, nhead=n_heads, dim_feedforward=ff_mult * DIM,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(DIM)   # pre-norm layers leave the output un-normalised

        self.emb_dim = DIM * n_views if pool == "per_view" else DIM
        assert head_layers in (1, 2)
        if head_layers == 1:   # a single linear projection
            self.classifier = nn.Linear(self.emb_dim, n_classes)
            self.fault = nn.Linear(self.emb_dim, 1)
        else:
            self.classifier = nn.Sequential(nn.Linear(self.emb_dim, 256), nn.ReLU(),
                                            nn.Dropout(dropout), nn.Linear(256, n_classes))
            self.fault = nn.Sequential(nn.Linear(self.emb_dim, 128), nn.ReLU(),
                                       nn.Dropout(dropout), nn.Linear(128, 1))

    def embed(self, x):
        tokens = self.out_norm(self.encoder(self.prep(x)))   # (B, V*64, 768)
        if self.pool == "all":
            return tokens.mean(1)
        B = tokens.shape[0]
        # tokens are view-major, so each view is one block of 64
        return tokens.reshape(B, self.n_views, -1, DIM).mean(2).reshape(B, -1)

    def forward(self, x):
        emb = self.embed(x)
        return self.classifier(emb), self.fault(emb).squeeze(1), emb


def head_loss(class_logits, fault_logit, cls, fault, lam):
    ce = F.cross_entropy(class_logits, cls)
    bce = F.binary_cross_entropy_with_logits(fault_logit, fault.float())
    return ce + lam * bce, ce.detach(), bce.detach()
