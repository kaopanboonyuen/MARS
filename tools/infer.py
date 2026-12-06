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
"""Run MARS inference on an image or a folder of images.

    python tools/infer.py --ckpt runs/mars_r50/best.pth --input car.jpg --output outputs/
    python tools/infer.py --ckpt runs/mars_r50/best.pth --input folder/ --score_thr 0.5 --save_json

Writes `<name>_vis.jpg` (masks + boxes + labels) and, with --save_json, `<name>.json`
(COCO-style RLE masks).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from pycocotools import mask as mask_util

from mars.config import _to_cfg
from mars.models.build import build_model
from mars.visualize import draw_predictions

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--score_thr", type=float, default=0.5)
    ap.add_argument("--mask_thr", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save_json", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = _to_cfg(ck["cfg"])
    device = torch.device(args.device)
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["model"])
    model.transform.min_size = (cfg.aug.min_size_test,)
    model.to(device).eval()
    names = cfg.data.class_names

    paths = (sorted(p for p in glob.glob(os.path.join(args.input, "**", "*"), recursive=True)
                    if p.lower().endswith(EXTS)) if os.path.isdir(args.input) else [args.input])
    os.makedirs(args.output, exist_ok=True)
    for p in paths:
        img = Image.open(p).convert("RGB")
        out = model([TF.to_tensor(img).to(device)])[0]
        keep = out["scores"] >= args.score_thr
        boxes = out["boxes"][keep].cpu().numpy()
        labels = out["labels"][keep].cpu().numpy()
        scores = out["scores"][keep].cpu().numpy()
        masks = (out["masks"][keep][:, 0] > args.mask_thr).cpu().numpy()
        stem = os.path.splitext(os.path.basename(p))[0]
        vis = draw_predictions(np.array(img), boxes, labels, scores, masks, names)
        Image.fromarray(vis).save(os.path.join(args.output, f"{stem}_vis.jpg"), quality=95)
        if args.save_json:
            res = []
            for b, l, s, m in zip(boxes, labels, scores, masks):
                rle = mask_util.encode(np.asfortranarray(m.astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("ascii")
                res.append({"category": names[int(l) - 1], "score": float(s),
                            "bbox_xyxy": [float(v) for v in b], "segmentation": rle})
            with open(os.path.join(args.output, f"{stem}.json"), "w") as f:
                json.dump(res, f)
        print(f"{p}: {len(boxes)} damage instance(s)")


if __name__ == "__main__":
    main()
