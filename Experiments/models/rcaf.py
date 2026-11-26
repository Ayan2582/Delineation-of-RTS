"""Residual cross-modality attention fusion (rcaf_fpn), after Li et al., "A Multiscale Vision
Transformer-Based Multimodal GeoAI Model for Mapping Arctic Permafrost Thaw", IEEE JSTARS 18, 2025.

One backbone per modality: Swin-V2-B on RGB (the query stream) and one Swin-V2-T per auxiliary band
(NIR, NDVI; single band, stem = RGB weights summed, i.e. the band repeated to 3 channels). At every
level C2-C5:

    A_k   = P_k(F_aux_k)                      1x1 conv + GN: aux channels -> RGB channels
    F'_k  = CrossAttn_k(Q = F_rgb, K/V = A_k)  eqs. (1)-(2)
    F''   = GN(Conv1x1(F_rgb + sum_k A_k + sum_k F'_k))   eq. (3)

F'' goes to the FPN and a cascade Mask R-CNN head. Differences from the paper:
  * Swin-V2 instead of MViTv2 (timm's MViTv2 needs one fixed input size; our chips vary).
  * K/V are average-pooled by model.rcaf_kv_pool per level (8/4/2/1 for C2-C5): full attention at
    C2 would be ~65k x 65k tokens at input_scale 2. Q stays at full resolution, so F' does too.
  * The attention output projection is zero-initialised: at the start F' = 0 and F'' is the
    residual sum, so the frozen pretrained branches' features reach the head unchanged.
  * K/V tokens that are pure padding (0 in every input band, as in models/gate.py) are masked out.

Two-phase training (paper, Sec. IV-B): configs/rcaf_{rgb,nir,ndvi}.yaml train each modality alone;
rcaf_e8.yaml loads their backbones (model.branch_init, load_branches below, called by train.py) and
freezes them (model.freeze_branches).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    """Q from the RGB map, K/V from one (projected) aux map; output has the RGB map's shape."""

    def __init__(self, channels: int, heads: int, kv_pool: int = 1):
        super().__init__()
        if channels % heads:
            raise ValueError(f"{channels} channels do not split into {heads} heads")
        self.heads, self.kv_pool = heads, int(kv_pool)
        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv = nn.LayerNorm(channels)
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(channels, 2 * channels)
        self.out = nn.Linear(channels, channels)
        nn.init.zeros_(self.out.weight)                  # F' = 0 at initialisation
        nn.init.zeros_(self.out.bias)

    def forward(self, rgb, aux, valid=None):
        """rgb, aux: (B, C, H, W); valid: (B, 1, H, W) in {0, 1} at this level, or None."""
        b, c, h, w = rgb.shape
        if self.kv_pool > 1:
            aux = F.avg_pool2d(aux, self.kv_pool, self.kv_pool, ceil_mode=True)
            if valid is not None:
                valid = F.max_pool2d(valid, self.kv_pool, self.kv_pool, ceil_mode=True)
        q = self.q(self.norm_q(rgb.flatten(2).transpose(1, 2)))                    # (B, Nq, C)
        k, v = self.kv(self.norm_kv(aux.flatten(2).transpose(1, 2))).chunk(2, -1)  # (B, Nk, C)
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)        # (B, h, N, d)
        mask = None
        if valid is not None:
            mask = valid.flatten(1).bool()[:, None, None, :]                        # (B, 1, 1, Nk)
            mask = mask | ~mask.any(-1, keepdim=True)    # an all-padding map attends everywhere (no NaN)
        o = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
        o = self.out(o.transpose(1, 2).flatten(2))                                   # (B, Nq, C)
        return o.transpose(1, 2).reshape(b, c, h, w)


class AuxBranch(nn.Module):
    """One auxiliary modality: a pretrained multiscale backbone + per-level projection to RGB widths."""

    def __init__(self, body: nn.Module, rgb_channels, gn_groups: int = 32):
        super().__init__()
        self.body = body
        self.proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(a, r, 1, bias=False), nn.GroupNorm(gn_groups, r))
            for a, r in zip(body.out_channels_list, rgb_channels))

    def forward(self, x, no_grad: bool = False):
        if no_grad:
            with torch.no_grad():
                feats = self.body(x)
        else:
            feats = self.body(x)
        return [p(f) for p, f in zip(self.proj, feats)]


class ResidualCrossModalFusion(nn.Module):
    """Eq. (3) at every level. Out channels = the RGB branch's channels."""

    def __init__(self, rgb_channels, n_aux: int, head_dim: int = 64, kv_pools=(8, 4, 2, 1),
                 gn_groups: int = 32):
        super().__init__()
        if len(kv_pools) != len(rgb_channels):
            raise ValueError(f"model.rcaf_kv_pool needs one entry per level ({len(rgb_channels)}), got {kv_pools}")
        self.attn = nn.ModuleList(
            nn.ModuleList(CrossModalAttention(c, max(2, c // head_dim), p) for _ in range(n_aux))
            for c, p in zip(rgb_channels, kv_pools))
        self.fuse = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.GroupNorm(gn_groups, c), nn.ReLU(inplace=True))
            for c in rgb_channels)
        self.out_channels_list = list(rgb_channels)
        self.last_cross = None     # per level, sum_k F'_k (detached), for the smoke test / diagnostics

    def forward(self, rgb, aux, valid=None):
        """rgb: [C2..C5]; aux: one [C2..C5] list per aux modality (already projected);
        valid: (B, 1, H, W) input validity or None."""
        outs, cross = [], []
        for lvl, (f_rgb, attns, fuse) in enumerate(zip(rgb, self.attn, self.fuse)):
            v = None if valid is None else F.interpolate(valid, size=f_rgb.shape[-2:], mode="nearest")
            f_aux = [a[lvl] for a in aux]
            x_cross = sum(att(f_rgb, a, v) for att, a in zip(attns, f_aux))
            cross.append(x_cross.detach())
            outs.append(fuse(f_rgb + sum(f_aux) + x_cross))
        self.last_cross = cross
        return outs


def load_branches(model: nn.Module, paths: dict) -> None:
    """Copy each phase-1 (unimodal) checkpoint's optical backbone into this model's branch.

    paths: {"rgb": best.pth, <aux band>: best.pth, ...}. "rgb" fills backbone.swin; an aux band fills
    backbone.aux[i].body, i = its position in streams.terrain (backbone.aux_names). The unimodal runs
    are single_fpn models, so their backbone lives under backbone.swin.* in both cases.
    """
    bb = model.backbone
    names = list(getattr(bb, "aux_names", []))
    if not names:
        raise ValueError("model.branch_init is for rcaf_fpn models")
    if set(paths) != {"rgb", *names}:   # train.py builds without ImageNet/Satlas weights when branch_init is set
        raise ValueError(f"model.branch_init needs exactly rgb + {names}, got {sorted(paths)}")
    for branch, path in paths.items():
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        state = state.get("model", state)
        src = {k.removeprefix("backbone.swin."): v for k, v in state.items() if k.startswith("backbone.swin.")}
        if not src:
            raise ValueError(f"{path}: no backbone.swin.* weights (is it a unimodal rcaf_* run?)")
        dst = bb.swin if branch == "rgb" else bb.aux[names.index(branch)].body
        missing, unexpected = dst.load_state_dict(src, strict=False)
        if missing or unexpected:
            raise ValueError(f"{branch} from {path}: missing {missing[:5]}..., unexpected {unexpected[:5]}...")
        print(f"branch {branch}: {len(src)} tensors from {path}")
