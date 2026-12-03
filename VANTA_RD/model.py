"""Experimental stacked RN blocks; one token/value per original feature."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import torch
from torch import nn

_spec = importlib.util.spec_from_file_location(
    "_vanta_rd_rn", Path(__file__).resolve().parents[1] / "VANTA_RN/model.py"
)
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot import RN")
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
RN = _module.NormalizedFeatureAttentionRegressor


def aggregate(q, k, values):
    summary = (k * values.unsqueeze(-1)).sum(dim=1)
    return (q * summary.unsqueeze(1)).sum(dim=-1) / math.sqrt(values.shape[1])


class ContextBlock(nn.Module):
    """Affine Q/K maps of contextual scalars, not original input embeddings."""

    def __init__(self, features, width, gamma_init=0.1):
        super().__init__()
        self.query_weight = nn.Parameter(torch.empty(features, width))
        self.key_weight = nn.Parameter(torch.empty(features, width))
        self.query_bias = nn.Parameter(torch.zeros(features, width))
        self.key_bias = nn.Parameter(torch.zeros(features, width))
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        nn.init.normal_(self.query_weight, mean=0., std=.2)
        nn.init.normal_(self.key_weight, mean=0., std=.2)

    def project(self, z):
        q = z.unsqueeze(-1) * self.query_weight + self.query_bias
        k = z.unsqueeze(-1) * self.key_weight + self.key_bias
        return RN.smooth_l2_normalize(q), RN.smooth_l2_normalize(k)

    def forward(self, z):
        q, k = self.project(z)
        return z + self.gamma * aggregate(q, k, z)


class DeepFeatureAttentionRegressor(RN):
    """Depth 1 is RN exactly. Later layers consume contextual scalar features.

    First block retains RN's original categorical embeddings and tokenization.
    Swish is parameter-free SiLU, applied after all non-final blocks only.
    Identity means no additional activation; the RN operator remains nonlinear.
    All blocks have distinct trainable Q/K parameters and scalar gates.
    """

    MODEL_VERSION = "VANTA-RD-v0.1"

    def __init__(self, *args, depth=4, inter_map="identity", **kwargs):
        if not isinstance(depth, int) or depth < 1:
            raise ValueError("Depth must be a positive integer")
        if inter_map not in ("identity", "swish"):
            raise ValueError("Unsupported inter-block map")
        super().__init__(*args, **kwargs)
        self.depth = depth
        self.inter_map = inter_map
        self.blocks = nn.ModuleList(
            ContextBlock(self.num_features, self.latent_dim,
                         gamma_init=float(self.gamma.detach()))
            for _ in range(depth - 1)
        )
        self.activation = nn.SiLU() if inter_map == "swish" else nn.Identity()

    def representation(self, x_numeric, x_categorical):
        q, k, v = self.project(x_numeric, x_categorical)
        z = v + self.gamma * aggregate(q, k, v)
        for block in self.blocks:
            z = block(self.activation(z))
        return z

    def forward(self, x_numeric, x_categorical, return_attention=False):
        if return_attention:
            raise ValueError("Stacked models have multiple interaction matrices; inspect each block separately")
        return self.readout(self.representation(x_numeric, x_categorical)).squeeze(-1)
