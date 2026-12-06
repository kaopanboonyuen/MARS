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
"""CPU-friendly unit/smoke tests:  pytest -q tests/"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mars.config import load_config
from mars.models.build import build_model
from mars.models.quadtree import (build_quadtree, children_indices, gt_pyramid, node_centers, propagate)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = (28, 56, 112)


def test_children_map_back_to_parent():
    idx = torch.tensor([[0, 29, 783]])
    ch = children_indices(idx, 28).view(1, 3, 4)
    for k in range(3):
        for c in ch[0, k].tolist():
            cy, cx = divmod(c, 56)
            assert (cy // 2) * 28 + cx // 2 == idx[0, k].item()
    assert len({c for c in ch.flatten().tolist()}) == 12  # children are unique


def test_node_centers_in_unit_square():
    uv = node_centers(torch.arange(56 * 56).view(1, -1), 56)
    assert uv.min() > 0 and uv.max() < 1


def _disc(R=2, S=112):
    yy, xx = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
    return ((yy - S / 2) ** 2 + (xx - S / 2) ** 2 < (S / 3) ** 2).unsqueeze(0).repeat(R, 1, 1)


def test_gt_pyramid_and_incoherent_ring():
    gt = _disc()
    labels, inc0 = gt_pyramid(gt, SIZES)
    assert [l.shape[-1] for l in labels] == list(SIZES)
    assert inc0.any() and not inc0[:, 0, 0].any()          # boundary ring only
    assert inc0.float().mean() < 0.35


def test_propagate_with_perfect_labels_recovers_gt():
    gt = _disc(R=1)
    labels, inc0 = gt_pyramid(gt, SIZES)
    nodes = build_quadtree(inc0.float(), inc0, 784, SIZES)  # keep every incoherent cell
    node_logits = []
    for l in range(3):
        tgt = labels[l].reshape(1, -1).gather(1, nodes.idx[l])
        node_logits.append((tgt * 2 - 1) * 20)               # confident logits
    coarse = (labels[0].unsqueeze(1) * 2 - 1) * 20
    out = propagate(coarse, node_logits, nodes, 112).sigmoid() > 0.5
    assert (out[0, 0] == gt[0]).float().mean() > 0.995


def _tiny_cfg(name="mars_r50"):
    return load_config([f"{ROOT}/configs/base.yaml", f"{ROOT}/configs/{name}.yaml", f"{ROOT}/configs/smoke.yaml"],
                       ["model.box_score_thresh=0.0", "model.mars.max_nodes=8"])


def _batch(device="cpu"):
    imgs, tgts = [], []
    for _ in range(2):
        imgs.append(torch.rand(3, 160, 192, device=device))
        m = torch.zeros(1, 160, 192, dtype=torch.uint8, device=device)
        m[0, 40:110, 50:140] = 1
        tgts.append({"boxes": torch.tensor([[50., 40., 140., 110.]], device=device),
                     "labels": torch.tensor([1], device=device), "masks": m})
    return imgs, tgts


@pytest.mark.parametrize("name", ["mars_r50", "mask_rcnn_r50"])
def test_train_step_and_inference(name):
    torch.manual_seed(0)
    model = build_model(_tiny_cfg(name), pretrained=False)
    imgs, tgts = _batch()
    model.train()
    losses = model(imgs, tgts)
    assert all(torch.isfinite(v) for v in losses.values()), losses
    if name == "mars_r50":
        assert {"loss_mask_coarse", "loss_mars_refine", "loss_mars_inc"} <= set(losses)
    sum(losses.values()).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    model.eval()
    with torch.no_grad():
        outs = model(imgs)
    for o in outs:
        assert o["masks"].shape[1:] == (1, 160, 192)
        assert o["masks"].shape[0] == o["boxes"].shape[0]
        if o["masks"].numel():
            assert 0.0 <= float(o["masks"].min()) and float(o["masks"].max()) <= 1.0


def test_coarse_only_ablation_runs():
    model = build_model(_tiny_cfg("mars_r50"), pretrained=False).eval()
    model.roi_heads.use_refiner = False
    with torch.no_grad():
        outs = model(_batch()[0])
    assert all("masks" in o for o in outs)
