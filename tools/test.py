#!/usr/bin/env python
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
"""Evaluate a checkpoint on a CarDD split (COCO bbox/segm AP).

    python tools/test.py --ckpt runs/mars_r50/best.pth --split test
    python tools/test.py --ckpt runs/mars_r50/best.pth --split test --no_refine   # ablation: coarse mask only
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from mars.config import _to_cfg, load_config
from mars.data.cardd import build_loader
from mars.engine.evaluator import evaluate
from mars.models.build import build_model
from mars.utils import save_json, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--opts", nargs="*", default=[], help="config overrides, e.g. data.root=/path/to/CarDD_COCO")
    ap.add_argument("--no_refine", action="store_true", help="evaluate the coarse 28x28 masks only (MARS ablation)")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default=None, help="output json (default: next to the checkpoint)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = _to_cfg(ck["cfg"])
    for o in args.opts:  # apply overrides on top of the config stored in the checkpoint
        k, v = o.split("=", 1)
        import yaml
        node, parts = cfg, k.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(v)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg, pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    if args.no_refine and hasattr(model.roi_heads, "use_refiner"):
        model.roi_heads.use_refiner = False
    loader = build_loader(cfg, args.split, False, batch_size=cfg.eval.batch_size)
    st = evaluate(model, loader, device, loader.dataset.label_to_cat, cfg.eval.mask_thr, args.amp,
                  torch.float16, cfg.aug.min_size_test)
    tag = f"{args.split}{'_norefine' if args.no_refine else ''}"
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"metrics_{tag}.json")
    save_json(st, out)

    print(f"\n== {cfg.name} | split={args.split} | {st['num_images']} images | {st['fps']:.1f} img/s ==")
    print(f"{'':10s}{'AP':>7s}{'AP50':>7s}{'AP75':>7s}{'APs':>7s}{'APm':>7s}{'APl':>7s}")
    for t in ("bbox", "segm"):
        r = st[t]
        print(f"{t:10s}" + "".join(f"{r[k]:7.2f}" for k in ("AP", "AP50", "AP75", "APs", "APm", "APl")))
    print("per-class segm AP:", {k: round(v, 2) for k, v in st["segm"]["per_class_AP"].items()})
    print("saved ->", out)


if __name__ == "__main__":
    main()
