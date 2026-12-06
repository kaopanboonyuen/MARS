# ------------------------------------------------------------------------------
# MARS-CarDD: reference implementation of
#   "MARS: Mask Attention Refinement with Sequential Quadtree Nodes"
#
# If you use this code, please cite:
#
#   @inproceedings{panboonyuen2023mars,
#     title     = {MARS: Mask Attention Refinement with Sequential Quadtree Nodes},
#     author    = {Panboonyuen, Teerapong},
#     booktitle = {ICIAP},
#     address   = {Università degli Studi di Udine, Italy},
#     pages     = {28--38},
#     year      = {2023},
#     publisher = {Springer Nature Switzerland}
#   }
#
# Project page: https://kaopanboonyuen.github.io/MARS/
# ------------------------------------------------------------------------------
"""MARS refinement head: Mask Attention Refinement with Sequential Quadtree Nodes.

Pipeline (per RoI), following the MARS paper (built on the Mask Transfiner design):
  1. a coarse 28x28 mask is predicted by the standard mask head;
  2. an incoherent-region detector marks cells whose labels are ambiguous at low resolution;
  3. *sequential quadtree nodes* from all levels (28/56/112) are collected into one sequence,
     together with 7x7 coarse reference tokens;
  4. a **node encoder** embeds (FPN feature, coarse logit, position, level);
  5. a **sequence encoder** applies multi-head self-attention across all nodes (global spatial and
     inter-scale reasoning) with channel re-calibration (the *mask attention refinement* gate);
  6. a two-layer MLP **pixel decoder** predicts the mask label of every node;
  7. labels are propagated down the quadtree to obtain the final 112x112 mask.
"""
import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from .quadtree import build_quadtree, gt_pyramid, node_centers, propagate

_STRIDE = {"0": 4, "1": 8, "2": 16, "3": 32}


# ----------------------------------------------------------------------------- sampling
def sample_fpn_points(feat: torch.Tensor, img_idx: torch.Tensor, rois: torch.Tensor,
                      uv: torch.Tensor, stride: int) -> torch.Tensor:
    """Bilinearly sample FPN features at RoI-relative points.

    feat [B,C,H,W]; img_idx [R]; rois [R,4] (xyxy, in the resized-image frame); uv [R,N,2] in [0,1].
    Returns [R,N,C] (float32).
    """
    R, N, _ = uv.shape
    B, C, H, W = feat.shape
    x = rois[:, 0:1] + uv[..., 0] * (rois[:, 2:3] - rois[:, 0:1])
    y = rois[:, 1:2] + uv[..., 1] * (rois[:, 3:4] - rois[:, 1:2])
    grid = torch.stack([(x / stride) / W * 2 - 1, (y / stride) / H * 2 - 1], dim=-1).float()
    out = torch.zeros(R, N, C, device=feat.device, dtype=torch.float32)
    for b in range(B):
        sel = (img_idx == b).nonzero(as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        o = F.grid_sample(feat[b:b + 1].float(), grid[sel].unsqueeze(0), mode="bilinear",
                          padding_mode="border", align_corners=False)  # [1,C,n,N]
        out[sel] = o[0].permute(1, 2, 0)
    return out


def sample_coarse(coarse: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """coarse [R,1,S,S] (float) sampled at uv [R,N,2] -> [R,N]."""
    grid = (uv * 2 - 1).unsqueeze(1).to(coarse.dtype)
    return F.grid_sample(coarse, grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0, 0]


# ----------------------------------------------------------------------------- modules
class IncoherentRegionDetector(nn.Module):
    """Predicts which coarse cells are incoherent (contain mixed foreground/background)."""

    def __init__(self, in_ch: int = 256, mid: int = 64):
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, mid, 1)
        self.net = nn.Sequential(
            nn.Conv2d(mid + 1, mid, 3, padding=1), nn.GroupNorm(8, mid), nn.ReLU(True),
            nn.Conv2d(mid, mid, 3, padding=1), nn.GroupNorm(8, mid), nn.ReLU(True),
            nn.Conv2d(mid, 1, 1),
        )

    def forward(self, feat: torch.Tensor, coarse_logit: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.reduce(feat))
        p = coarse_logit.sigmoid().to(x.dtype)
        return self.net(torch.cat([x, p], dim=1))


class NodeEncoder(nn.Module):
    """Embeds a node from [FPN feature | coarse logit | Fourier position] + level embedding."""

    def __init__(self, feat_dim: int, dim: int, num_freqs: int = 8, num_levels: int = 4):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(num_freqs)) * math.pi, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(feat_dim + 1 + 4 * num_freqs, dim), nn.ReLU(True), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.level = nn.Embedding(num_levels, dim)

    def pos_enc(self, uv: torch.Tensor) -> torch.Tensor:
        a = uv.unsqueeze(-1) * self.freqs  # [R,N,2,F]
        return torch.cat([a.sin(), a.cos()], dim=-1).flatten(-2)  # [R,N,4F]

    def forward(self, feat, coarse, uv, level_id: int):
        x = torch.cat([feat.float(), coarse.float().unsqueeze(-1), self.pos_enc(uv.float())], dim=-1)
        return self.norm(self.mlp(x)) + self.level.weight[level_id]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, attn_drop: float = 0.0):
        super().__init__()
        assert dim % heads == 0
        self.h, self.attn_drop = heads, attn_drop
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
        R, N, D = x.shape
        q, k, v = self.qkv(x).reshape(R, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_valid[:, None, None, :],
            dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj(o.transpose(1, 2).reshape(R, N, D))


class MaskAttentionRefinement(nn.Module):
    """Channel re-calibration over the node sequence (squeeze-and-excitation on valid nodes)."""

    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim // reduction), nn.ReLU(True),
                                nn.Linear(dim // reduction, dim), nn.Sigmoid())

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor) -> torch.Tensor:
        m = key_valid.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        return x * self.fc(pooled).unsqueeze(1)


class SequenceEncoderLayer(nn.Module):
    """Pre-norm transformer layer + mask-attention (channel) refinement."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(ffn_dim, dim))
        self.mar = MaskAttentionRefinement(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_valid):
        x = x + self.drop(self.attn(self.n1(x), key_valid))
        x = x + self.drop(self.ffn(self.n2(x)))
        return x + self.mar(self.n3(x), key_valid)


class MARSRefiner(nn.Module):
    def __init__(self, feat_dim: int = 256, dim: int = 256, num_layers: int = 3, num_heads: int = 8,
                 ffn_dim: int = 1024, dropout: float = 0.0, max_nodes: int = 64, inc_thr: float = 0.5,
                 inc_pos_weight: float = 2.0, refine_loss: str = "bce",
                 sizes: Sequence[int] = (28, 56, 112), level_fpn: Sequence[str] = ("2", "1", "0"),
                 ref_fpn: str = "3", ref_size: int = 7):
        super().__init__()
        assert refine_loss in ("bce", "l1")
        self.sizes, self.level_fpn, self.ref_fpn, self.ref_size = tuple(sizes), tuple(level_fpn), ref_fpn, ref_size
        self.max_nodes, self.inc_thr, self.inc_pos_weight, self.refine_loss = max_nodes, inc_thr, inc_pos_weight, refine_loss
        self.detector = IncoherentRegionDetector(feat_dim)
        self.node_enc = NodeEncoder(feat_dim, dim, num_levels=len(sizes) + 1)
        self.layers = nn.ModuleList([SequenceEncoderLayer(dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)
        self.decoder = nn.Sequential(nn.Linear(dim, dim // 2), nn.ReLU(True), nn.Linear(dim // 2, 1))  # 2-layer MLP

    def forward(self, features: Dict[str, torch.Tensor], rois: torch.Tensor, img_idx: torch.Tensor,
                coarse_logit: torch.Tensor, gt_hi: Optional[torch.Tensor] = None):
        """rois [R,4]; img_idx [R]; coarse_logit [R,1,S0,S0]; gt_hi [R,S_L,S_L] bool (training only).

        Training -> dict of losses. Eval -> refined mask probabilities [R,1,S_L,S_L].
        """
        R, S0, SL = rois.shape[0], self.sizes[0], self.sizes[-1]
        coarse = coarse_logit.float().detach()  # refinement does not back-propagate into the coarse head
        box5 = torch.cat([img_idx[:, None].to(rois.dtype), rois], dim=1)

        # (1) incoherent-region detection at the coarsest level
        s0 = _STRIDE[self.level_fpn[0]]
        f0 = roi_align(features[self.level_fpn[0]], box5, (S0, S0), spatial_scale=1.0 / s0, sampling_ratio=2, aligned=True)
        inc_logit = self.detector(f0, coarse)

        losses = {}
        if self.training:
            assert gt_hi is not None
            pyr, inc_gt = gt_pyramid(gt_hi, self.sizes)
            score = inc_gt.float() + 0.1 * torch.rand_like(inc_gt.float())  # random tie-break when > max_nodes
            nodes = build_quadtree(score, inc_gt, self.max_nodes, self.sizes)
            pw = torch.tensor(self.inc_pos_weight, device=rois.device)
            losses["loss_mars_inc"] = F.binary_cross_entropy_with_logits(
                inc_logit.squeeze(1).float(), inc_gt.float(), pos_weight=pw)
        else:
            prob = inc_logit.float().sigmoid().squeeze(1)
            nodes = build_quadtree(prob, prob >= self.inc_thr, self.max_nodes, self.sizes)

        # (2) sequence = [7x7 coarse references] + [nodes of every quadtree level]
        g = (torch.arange(self.ref_size, device=rois.device, dtype=torch.float32) + 0.5) / self.ref_size
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        uv_ref = torch.stack([xx, yy], dim=-1).reshape(1, -1, 2).expand(R, -1, -1)
        f_ref = roi_align(features[self.ref_fpn], box5, (self.ref_size,) * 2,
                          spatial_scale=1.0 / _STRIDE[self.ref_fpn], sampling_ratio=2, aligned=True)
        toks = [self.node_enc(f_ref.flatten(2).transpose(1, 2), sample_coarse(coarse, uv_ref), uv_ref, len(self.sizes))]
        valids = [torch.ones(R, uv_ref.shape[1], dtype=torch.bool, device=rois.device)]
        for l, S in enumerate(self.sizes):
            uv = node_centers(nodes.idx[l], S)
            f = sample_fpn_points(features[self.level_fpn[l]], img_idx, rois, uv, _STRIDE[self.level_fpn[l]])
            toks.append(self.node_enc(f, sample_coarse(coarse, uv), uv, l))
            valids.append(nodes.valid[l])
        x, key_valid = torch.cat(toks, dim=1), torch.cat(valids, dim=1)

        # (3) sequence encoder + pixel decoder
        for layer in self.layers:
            x = layer(x, key_valid)
        n_ref = uv_ref.shape[1]
        logits = self.decoder(self.norm(x[:, n_ref:])).squeeze(-1).float()
        node_logits = list(torch.split(logits, [i.shape[1] for i in nodes.idx], dim=1))

        if self.training:
            total = 0.0
            for l in range(len(self.sizes)):
                tgt = pyr[l].reshape(R, -1).gather(1, nodes.idx[l])
                v = nodes.valid[l].float()
                per = (F.binary_cross_entropy_with_logits(node_logits[l], tgt, reduction="none")
                       if self.refine_loss == "bce" else (node_logits[l].sigmoid() - tgt).abs())
                total = total + (per * v).sum() / v.sum().clamp(min=1.0)
            losses["loss_mars_refine"] = total / len(self.sizes)
            return losses
        return propagate(coarse, node_logits, nodes, SL).sigmoid()
