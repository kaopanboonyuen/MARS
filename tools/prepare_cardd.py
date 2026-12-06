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
"""Convert the HuggingFace CarDD mirror (FiftyOne format) into a plain COCO folder.

    python tools/prepare_cardd.py --out data/cardd_hf

Source: https://huggingface.co/datasets/harpreetsahota/CarDD  (loaded with fiftyone's HF loader)
Fields used: `segmentations` (fiftyone Detections with per-instance masks cropped to the box).
Categories (ids 1..6): dent, scratch, crack, glass shatter, lamp broken, tire flat.

IMPORTANT: that mirror has ~2,817 images, i.e. only the CarDD *train* split. This script therefore
creates a seeded train/val/test split of those images (default 80/10/10) and writes
`splits.json`, so that every user obtains exactly the same split. Numbers on this split are NOT
comparable with the official CarDD test split. For the official protocol download CarDD from
https://cardd-ustc.github.io/ and use `configs/data_official.yaml` instead.

CarDD: Wang, Li, Wu, IEEE T-ITS 24(7):7202-7214, 2023 (non-commercial research use only).
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

CLASSES = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]


def det_to_full_mask(det, W: int, H: int) -> np.ndarray:
    """Paste a fiftyone Detection's box-cropped mask into a full-image uint8 mask."""
    m = det.get_mask() if hasattr(det, "get_mask") else det.mask
    if m is None:
        return np.zeros((H, W), np.uint8)
    bx, by, bw, bh = det.bounding_box
    x0, y0 = int(round(bx * W)), int(round(by * H))
    x1, y1 = int(round((bx + bw) * W)), int(round((by + bh) * H))
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    m = cv2.resize(np.asarray(m).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((H, W), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xb > xa and yb > ya:
        canvas[ya:yb, xa:xb] = m[ya - y0:yb - y0, xa - x0:xb - x0]
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="harpreetsahota/CarDD")
    ap.add_argument("--out", default="data/cardd_hf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.10)
    ap.add_argument("--test_ratio", type=float, default=0.10)
    ap.add_argument("--max_samples", type=int, default=None, help="debug: only convert N images")
    args = ap.parse_args()

    import fiftyone.utils.huggingface as fouh  # imported lazily: only needed for data preparation

    ds = fouh.load_from_hub(args.repo)
    if args.max_samples:
        ds = ds.take(args.max_samples, seed=args.seed)
    print(ds)

    img_out = os.path.join(args.out, "images")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "annotations"), exist_ok=True)

    images, anns, ann_id = [], [], 1
    tag_split = {}
    for img_id, s in enumerate(ds.iter_samples(progress=True), start=1):
        name = os.path.basename(s.filepath)
        dst = os.path.join(img_out, name)
        if not os.path.exists(dst):
            shutil.copy2(s.filepath, dst)
        with Image.open(dst) as im:  # PIL size == what the training code sees (no EXIF rotation)
            W, H = im.size
        images.append({"id": img_id, "file_name": name, "width": W, "height": H})
        for t in ("train", "val", "test"):
            if t in (s.tags or []):
                tag_split[img_id] = t
        dets = s["segmentations"].detections if s["segmentations"] is not None else []
        for d in dets:
            if d.label not in CLASSES:
                raise ValueError(f"unexpected label '{d.label}'")
            m = det_to_full_mask(d, W, H)
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            rle = mask_util.encode(np.asfortranarray(m))
            rle["counts"] = rle["counts"].decode("ascii")
            x, y, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            anns.append({"id": ann_id, "image_id": img_id, "category_id": CLASSES.index(d.label) + 1,
                         "segmentation": rle, "area": float(m.sum()), "bbox": [x, y, x2 - x, y2 - y], "iscrowd": 0})
            ann_id += 1

    ids = [im["id"] for im in images]
    if len(tag_split) == len(ids):  # the dataset itself carries split tags
        split = {k: [i for i in ids if tag_split[i] == k] for k in ("train", "val", "test")}
    else:
        rng = np.random.RandomState(args.seed)
        perm = rng.permutation(len(ids)).tolist()
        n_val, n_test = int(len(ids) * args.val_ratio), int(len(ids) * args.test_ratio)
        pick = lambda sl: sorted(ids[j] for j in perm[sl])
        split = {"test": pick(slice(0, n_test)), "val": pick(slice(n_test, n_test + n_val)),
                 "train": pick(slice(n_test + n_val, None))}

    cats = [{"id": i + 1, "name": n, "supercategory": "damage"} for i, n in enumerate(CLASSES)]
    by_img = {}
    for a in anns:
        by_img.setdefault(a["image_id"], []).append(a)
    for name, sid in split.items():
        sset = set(sid)
        coco = {"info": {"description": "CarDD (HF mirror) re-split", "seed": args.seed, "url": "https://cardd-ustc.github.io/"},
                "licenses": [], "categories": cats,
                "images": [im for im in images if im["id"] in sset],
                "annotations": [a for i in sid for a in by_img.get(i, [])]}
        with open(os.path.join(args.out, "annotations", f"{name}.json"), "w") as f:
            json.dump(coco, f)
        print(f"{name:5s}: {len(coco['images']):5d} images, {len(coco['annotations']):5d} instances")
    with open(os.path.join(args.out, "splits.json"), "w") as f:
        json.dump({"seed": args.seed, **split}, f)


if __name__ == "__main__":
    main()
