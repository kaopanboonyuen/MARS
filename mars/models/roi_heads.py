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
"""RoI heads that plug the MARS refinement head into torchvision's Mask R-CNN."""
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torchvision.models.detection.roi_heads import RoIHeads, fastrcnn_loss
from torchvision.ops import roi_align

from .mars_head import MARSRefiner


class MARSRoIHeads(RoIHeads):
    """Box branch = Faster R-CNN. Mask branch = coarse 28x28 head + MARS quadtree refinement.

    Training loss (paper):  L = l1*L_detect + l2*L_coarse + l3*L_refine + l4*L_inc
    with (l1,l2,l3,l4) = (0.75, 0.75, 0.8, 0.5). L_detect is applied to the RoI box losses
    (classification + regression); RPN losses keep weight 1.
    """

    def __init__(self, *, mars: Dict, loss_weights: Dict, train_rois_per_img: int = 12,
                 use_refiner: bool = True, **roi_kwargs):
        super().__init__(**roi_kwargs)
        self.refiner = MARSRefiner(**mars)
        self.loss_weights = dict(loss_weights)
        self.train_rois_per_img = train_rois_per_img
        self.use_refiner = use_refiner  # set False at test time for the "coarse only" ablation
        self.mask_size = self.refiner.sizes[-1]

    # ------------------------------------------------------------------ helpers
    def _coarse_logits(self, features, props: List[torch.Tensor], image_shapes, labels: torch.Tensor):
        x = self.mask_head(self.mask_roi_pool(features, props, image_shapes))
        logits = self.mask_predictor(x)  # [R, num_classes, 28, 28]
        return logits[torch.arange(logits.shape[0], device=logits.device), labels].unsqueeze(1)

    def _project_gt(self, props, matched, targets) -> torch.Tensor:
        out = []
        for boxes, midx, t in zip(props, matched, targets):
            if boxes.shape[0] == 0:
                continue
            gt = t["masks"].to(boxes.dtype).unsqueeze(1)
            rois = torch.cat([midx[:, None].to(boxes.dtype), boxes], dim=1)
            m = roi_align(gt, rois, (self.mask_size, self.mask_size), 1.0, 2, True)[:, 0]
            out.append(m >= 0.5)
        return torch.cat(out)

    def _zero_mask_losses(self):
        params = (list(self.mask_head.parameters()) + list(self.mask_predictor.parameters())
                  + list(self.refiner.parameters()))
        z = sum(p.sum() for p in params) * 0.0
        return {"loss_mask_coarse": z, "loss_mars_refine": z, "loss_mars_inc": z}

    # ------------------------------------------------------------------ train
    def _mask_train(self, features, proposals, matched_idxs, labels, image_shapes, targets):
        mp, mi, ml, ii = [], [], [], []
        for i in range(len(proposals)):
            pos = torch.where(labels[i] > 0)[0]
            if pos.numel() > self.train_rois_per_img:
                pos = pos[torch.randperm(pos.numel(), device=pos.device)[: self.train_rois_per_img]]
            mp.append(proposals[i][pos])
            mi.append(matched_idxs[i][pos])
            ml.append(labels[i][pos])
            ii.append(torch.full_like(pos, i))
        if sum(p.shape[0] for p in mp) == 0:
            return self._zero_mask_losses()
        rois, lab, img_idx = torch.cat(mp), torch.cat(ml), torch.cat(ii)
        coarse = self._coarse_logits(features, mp, image_shapes, lab)
        gt_hi = self._project_gt(mp, mi, targets)
        gt_c = (F.adaptive_avg_pool2d(gt_hi.float().unsqueeze(1), coarse.shape[-1]) >= 0.5).float()
        w = self.loss_weights
        losses = {"loss_mask_coarse": w["coarse"] * F.binary_cross_entropy_with_logits(coarse.float(), gt_c)}
        r = self.refiner(features, rois, img_idx, coarse, gt_hi)
        losses["loss_mars_refine"] = w["refine"] * r["loss_mars_refine"]
        losses["loss_mars_inc"] = w["inc"] * r["loss_mars_inc"]
        return losses

    # ------------------------------------------------------------------ inference
    def _mask_infer(self, features, result: List[Dict], image_shapes) -> None:
        boxes = [r["boxes"] for r in result]
        counts = [b.shape[0] for b in boxes]
        M, dev = self.mask_size, features["0"].device
        if sum(counts) == 0:
            for r in result:
                r["masks"] = torch.zeros((0, 1, M, M), device=dev)
            return
        lab = torch.cat([r["labels"] for r in result])
        img_idx = torch.cat([torch.full((c,), i, dtype=torch.long, device=dev) for i, c in enumerate(counts)])
        coarse = self._coarse_logits(features, boxes, image_shapes, lab)
        if self.use_refiner:
            prob = self.refiner(features, torch.cat(boxes), img_idx, coarse, None)
        else:
            prob = F.interpolate(coarse.float().sigmoid(), size=(M, M), mode="bilinear", align_corners=False)
        for r, m in zip(result, prob.split(counts)):
            r["masks"] = m  # [n,1,M,M] probabilities; torchvision pastes them into the full image

    def forward(self, features, proposals, image_shapes, targets: Optional[List[Dict]] = None):
        if self.training:
            if targets is None:
                raise ValueError("targets are required in training mode")
            proposals, matched_idxs, labels, reg_targets = self.select_training_samples(proposals, targets)
        box_feats = self.box_head(self.box_roi_pool(features, proposals, image_shapes))
        class_logits, box_regression = self.box_predictor(box_feats)

        result, losses = [], {}
        if self.training:
            l_cls, l_box = fastrcnn_loss(class_logits, box_regression, labels, reg_targets)
            w = self.loss_weights["detect"]
            losses = {"loss_classifier": w * l_cls, "loss_box_reg": w * l_box}
            losses.update(self._mask_train(features, proposals, matched_idxs, labels, image_shapes, targets))
        else:
            boxes, scores, lbls = self.postprocess_detections(class_logits, box_regression, proposals, image_shapes)
            result = [{"boxes": b, "scores": s, "labels": l} for b, s, l in zip(boxes, scores, lbls)]
            self._mask_infer(features, result, image_shapes)
        return result, losses
