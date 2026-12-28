"""
GridTempoNet: Topology-Invariant Spatio-Temporal Anomaly Detector for Cross-Utility Smart Grids.

Partitioned into L = 4 explicit semantic layer groups for VeriGrid-FL's per-layer adaptive norm
envelope (Constraint C1):
  Group 0: Input Feature Projection & Temporal-Mixing Block 1 (local PMU/SCADA KCL & ramp patterns)
  Group 1: Feature-Channel Mixing Block 2 & Attention Pooling (cross-channel cyber-physical couplings)
  Group 2: Latent Representation Bottleneck (compact cyber-physical manifold embedding)
  Group 3: Anomaly Scoring Classifier Head (primary concentration target for stealthy backdoors)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


class GridTempoNet(nn.Module):
    """
    Topology-Invariant Spatio-Temporal Mixer Anomaly Detector (22,651 params, stateless LayerNorm).
    Uses pure dense temporal-mixing and feature-mixing blocks (MKL/BLAS-vectorized on CPU)
    partitioned into L = 4 explicit semantic layer groups for VeriGrid-FL's per-layer norm envelope (C1):
      Group 0: Input Feature Projection & Temporal-Mixing Block 1 (local PMU/SCADA KCL & ramp patterns)
      Group 1: Feature-Channel Mixing Block 2 & Attention Pooling (cross-channel cyber-physical couplings)
      Group 2: Latent Cyber-Physical Bottleneck (compact representation embedding)
      Group 3: Anomaly Scoring Classifier Head (primary concentration target for stealthy backdoors)
    """
    def __init__(self, in_features: int = 16, seq_len: int = 8, d_model: int = 64, bottleneck_dim: int = 32):
        super().__init__()
        # Group 0: Feature Embedding + Temporal Mixing
        self.in_proj = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.temp_norm = nn.LayerNorm(d_model)
        self.temp_mlp = nn.Sequential(
            nn.Linear(seq_len, seq_len * 2),
            nn.GELU(),
            nn.Linear(seq_len * 2, seq_len),
        )
        # Group 1: Channel Mixing + Temporal Attention Pooling
        self.chan_norm = nn.LayerNorm(d_model)
        self.chan_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.attn_pool = nn.Linear(d_model, 1)

        # Group 2: Latent Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Linear(d_model * 2, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        # Group 3: Anomaly Scoring Head
        self.head = nn.Linear(bottleneck_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W=8, F=16)
        h = self.in_proj(x)                                            # (B, W, D)
        # Residual temporal mixing across the W=8 synchronized PMU/SCADA frames
        h = h + self.temp_mlp(self.temp_norm(h).transpose(1, 2)).transpose(1, 2)
        # Residual channel mixing across electrical & KCL features
        h = h + self.chan_mlp(self.chan_norm(h))
        # Concatenate attention-weighted pooling + max-deviation pooling
        w_attn = torch.softmax(self.attn_pool(h), dim=1)               # (B, W, 1)
        p_attn = (h * w_attn).sum(dim=1)                               # (B, D)
        p_max = h.max(dim=1).values                                    # (B, D)
        z = self.bottleneck(torch.cat([p_attn, p_max], dim=-1))        # (B, bottleneck_dim)
        return self.head(z)

    def get_layer_group_slices(self) -> List[Tuple[int, int]]:
        """Return exact (start, end) slices in flattened parameter vector for L = 4 semantic groups."""
        groups = [
            list(self.in_proj.parameters()) + list(self.temp_norm.parameters()) + list(self.temp_mlp.parameters()),
            list(self.chan_norm.parameters()) + list(self.chan_mlp.parameters()) + list(self.attn_pool.parameters()),
            list(self.bottleneck.parameters()),
            list(self.head.parameters()),
        ]
        slices = []
        offset = 0
        for g_params in groups:
            sz = sum(p.numel() for p in g_params)
            slices.append((offset, offset + sz))
            offset += sz
        return slices

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def model_to_vector(model: nn.Module) -> np.ndarray:
    """Flatten all trainable parameters into a contiguous float32 numpy vector."""
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()]).astype(np.float32)


def vector_to_model(model: nn.Module, vec: np.ndarray) -> None:
    """Load flattened float32 vector back into model parameters in-place."""
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            sz = p.numel()
            chunk = torch.from_numpy(vec[offset : offset + sz].reshape(p.shape)).to(p.device, dtype=p.dtype)
            p.copy_(chunk)
            offset += sz


def stochastic_fixed_point_quantize(
    grad: np.ndarray,
    bits: int = 12,
    clip_bound: float | None = None,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Stochastic fixed-point quantization matching VeriGrid-FL's Bulletproofs integer encoding:
      g_hat = round_stoch(Q * clip(g, -B_inf, B_inf)) in [-2^(b-1)+1, 2^(b-1)-1].
    Returns (dequantized float32 update for FL training, scale factor Q).
    """
    max_int = (1 << (bits - 1)) - 1
    if clip_bound is None:
        clip_bound = max(float(np.max(np.abs(grad))), 1e-6)
    scale = max_int / clip_bound
    clipped = np.clip(grad, -clip_bound, clip_bound)
    scaled = clipped * scale
    if rng is None:
        q_int = np.rint(scaled)
    else:
        floor_v = np.floor(scaled)
        prob = scaled - floor_v
        q_int = floor_v + (rng.random(scaled.shape) < prob).astype(np.float32)
    q_int = np.clip(q_int, -max_int, max_int)
    dequant = (q_int / scale).astype(np.float32)
    return dequant, float(scale)
