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
"""COCO-style bbox / segm evaluation (pycocotools): AP, AP50, AP75, APs/m/l and per-class AP."""
import time
from typing import Dict

import numpy as np
import torch
from pycocotools import mask as mask_util
from pycocotools.cocoeval import COCOeval

_KEYS = ["AP", "AP50", "AP75", "APs", "APm", "APl"]


@torch.no_grad()
def predict_coco(model, loader, device, label_to_cat: Dict[int, int], mask_thr: float = 0.5,
                 amp: bool = False, amp_dtype=torch.float16, min_size_test: int = None):
    model.eval()
    old_min = model.transform.min_size
    if min_size_test:
        model.transform.min_size = (min_size_test,)
    bbox_res, segm_res, t0, n = [], [], time.time(), 0
    try:
        for images, targets in loader:
            images = [im.to(device, non_blocking=True) for im in images]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                outputs = model(images)
            for out, t in zip(outputs, targets):
                n += 1
                image_id = int(t["image_id"])
                boxes = out["boxes"].float().cpu().numpy()
                scores = out["scores"].float().cpu().numpy()
                labels = out["labels"].cpu().numpy()
                masks = (out["masks"][:, 0] > mask_thr).cpu().numpy().astype(np.uint8)
                for k in range(len(scores)):
                    x1, y1, x2, y2 = boxes[k].tolist()
                    cat = label_to_cat[int(labels[k])]
                    bbox_res.append({"image_id": image_id, "category_id": cat,
                                     "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(scores[k])})
                    rle = mask_util.encode(np.asfortranarray(masks[k]))
                    rle["counts"] = rle["counts"].decode("ascii")
                    segm_res.append({"image_id": image_id, "category_id": cat,
                                     "segmentation": rle, "score": float(scores[k])})
    finally:
        model.transform.min_size = old_min
    fps = n / max(time.time() - t0, 1e-9)
    return bbox_res, segm_res, fps


def coco_eval(coco_gt, results, iou_type: str) -> Dict:
    if len(results) == 0:
        return {k: 0.0 for k in _KEYS} | {"per_class_AP": {}}
    dt = coco_gt.loadRes(results)
    E = COCOeval(coco_gt, dt, iou_type)
    E.evaluate()
    E.accumulate()
    E.summarize()
    out = {k: float(E.stats[i]) * 100 for i, k in enumerate(_KEYS)}
    prec = E.eval["precision"]  # [T,R,K,A,M]
    per_class = {}
    for k, cid in enumerate(E.params.catIds):
        p = prec[:, :, k, 0, 2]
        p = p[p > -1]
        per_class[coco_gt.cats[cid]["name"]] = float(p.mean() * 100) if p.size else 0.0
    out["per_class_AP"] = per_class
    return out


def evaluate(model, loader, device, label_to_cat, mask_thr=0.5, amp=False, amp_dtype=torch.float16,
             min_size_test=None, save_prefix: str = None) -> Dict:
    coco_gt = loader.dataset.coco
    bbox_res, segm_res, fps = predict_coco(model, loader, device, label_to_cat, mask_thr, amp, amp_dtype, min_size_test)
    if save_prefix:
        import json
        with open(save_prefix + "_segm.json", "w") as f:
            json.dump(segm_res, f)
    return {"bbox": coco_eval(coco_gt, bbox_res, "bbox"), "segm": coco_eval(coco_gt, segm_res, "segm"),
            "fps": fps, "num_images": len(loader.dataset)}
