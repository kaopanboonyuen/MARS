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
"""Sequential quadtree utilities for MARS.

A RoI mask is represented at three resolutions (default 28 -> 56 -> 112). A *node* is a
cell of one of these grids. Level-0 nodes are the "incoherent" 28x28 cells (cells whose
112x112 patch contains both foreground and background); the four children of a node at
level l are the 2x2 cells of level l+1 that cover it. All nodes of all levels are put in
one sequence for the transformer. Everything uses static shapes: level-0 keeps the top-K
cells (K = `max_nodes`), level 1 has 4K nodes, level 2 has 16K nodes, plus a boolean
`valid` flag per node.
"""
from typing import List, NamedTuple, Sequence, Tuple

import torch
import torch.nn.functional as F


class QuadtreeNodes(NamedTuple):
    idx: List[torch.Tensor]    # per level: [R, N_l] flat index into the (S_l x S_l) grid
    valid: List[torch.Tensor]  # per level: [R, N_l] bool
    sizes: Tuple[int, ...]


def children_indices(idx: torch.Tensor, size: int) -> torch.Tensor:
    """[R,K] flat indices in a (size x size) grid -> [R,4K] flat indices in the (2size x 2size) grid."""
    iy = torch.div(idx, size, rounding_mode="floor")
    ix = idx % size
    dy = torch.tensor([0, 0, 1, 1], device=idx.device, dtype=idx.dtype)
    dx = torch.tensor([0, 1, 0, 1], device=idx.device, dtype=idx.dtype)
    cy = iy.unsqueeze(-1) * 2 + dy
    cx = ix.unsqueeze(-1) * 2 + dx
    return (cy * (2 * size) + cx).reshape(idx.shape[0], -1)


def expand_valid(valid: torch.Tensor) -> torch.Tensor:
    return valid.unsqueeze(-1).expand(-1, -1, 4).reshape(valid.shape[0], -1)


def node_centers(idx: torch.Tensor, size: int) -> torch.Tensor:
    """Normalised (u=x, v=y) cell centres in [0,1] relative to the RoI: [R,N,2]."""
    iy = torch.div(idx, size, rounding_mode="floor").float()
    ix = (idx % size).float()
    return torch.stack([(ix + 0.5) / size, (iy + 0.5) / size], dim=-1)


def build_quadtree(score: torch.Tensor, eligible: torch.Tensor, k0: int,
                   sizes: Sequence[int]) -> QuadtreeNodes:
    """score/eligible: [R,S0,S0]. Keeps the k0 highest-score cells; `valid` = eligible."""
    R = score.shape[0]
    flat = score.reshape(R, -1)
    k = min(k0, flat.shape[1])
    top = flat.topk(k, dim=1).indices
    valid0 = eligible.reshape(R, -1).long().gather(1, top).bool()
    idx, valid = [top], [valid0]
    for l in range(1, len(sizes)):
        idx.append(children_indices(idx[-1], sizes[l - 1]))
        valid.append(expand_valid(valid[-1]))
    return QuadtreeNodes(idx, valid, tuple(sizes))


def gt_pyramid(gt_hi: torch.Tensor, sizes: Sequence[int]):
    """gt_hi: [R,H,H] bool at the finest level.

    Returns (labels per level: list of [R,S,S] float, incoherent map at level 0: [R,S0,S0] bool).
    """
    g = gt_hi.float().unsqueeze(1)
    H = g.shape[-1]
    labels = []
    for s in sizes:
        labels.append(g.squeeze(1) if s == H else (F.adaptive_avg_pool2d(g, s) >= 0.5).float().squeeze(1))
    f = H // sizes[0]
    mx = F.max_pool2d(g, f)
    mn = -F.max_pool2d(-g, f)
    inc0 = (mx != mn).squeeze(1)
    return labels, inc0


def propagate(coarse_logit: torch.Tensor, node_logits: List[torch.Tensor], nodes: QuadtreeNodes,
              out_size: int) -> torch.Tensor:
    """Quadtree label propagation (coarse -> fine). Returns refined logits [R,1,out,out].

    Coherent regions keep the (bilinearly up-sampled) coarse prediction; incoherent nodes are
    overwritten level by level with their refined labels (finer levels override coarser ones).
    """
    R = coarse_logit.shape[0]
    coarse_logit = coarse_logit.float()
    base = F.interpolate(coarse_logit, size=(out_size, out_size), mode="bilinear", align_corners=False)
    val = has = None
    for l, S in enumerate(nodes.sizes):
        if l == 0:
            val = coarse_logit.new_zeros(R, 1, S, S)
            has = coarse_logit.new_zeros(R, 1, S, S)
        else:
            val = F.interpolate(val, scale_factor=2, mode="nearest")
            has = F.interpolate(has, scale_factor=2, mode="nearest")
        fv, fh = val.reshape(R, -1), has.reshape(R, -1)
        idx, valid = nodes.idx[l], nodes.valid[l]
        new = node_logits[l].float()
        fv = fv.scatter(1, idx, torch.where(valid, new, fv.gather(1, idx)))
        fh = fh.scatter(1, idx, torch.maximum(fh.gather(1, idx), valid.float()))
        val, has = fv.view(R, 1, S, S), fh.view(R, 1, S, S)
    assert nodes.sizes[-1] == out_size, "finest quadtree level must equal out_size"
    return torch.where(has > 0.5, val, base)
