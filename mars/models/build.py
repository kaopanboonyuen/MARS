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
"""Model factory: `mars` (this work) and `mask_rcnn` (torchvision baseline, same backbone/schedule)."""
import torch
from torchvision.models import ResNet18_Weights, ResNet50_Weights, ResNet101_Weights
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

from .roi_heads import MARSRoIHeads

_IMAGENET = {
    "resnet18": ResNet18_Weights.IMAGENET1K_V1,
    "resnet50": ResNet50_Weights.IMAGENET1K_V1,
    "resnet101": ResNet101_Weights.IMAGENET1K_V1,
}


def build_model(cfg, pretrained: bool = True) -> MaskRCNN:
    m = cfg.model
    weights = _IMAGENET[m.backbone] if (pretrained and m.init in ("imagenet", "coco")) else None
    if pretrained and m.init == "coco":
        weights = None  # COCO checkpoint already contains backbone weights; loaded below
    backbone = resnet_fpn_backbone(backbone_name=m.backbone, weights=weights, trainable_layers=m.trainable_layers)
    model = MaskRCNN(
        backbone,
        num_classes=cfg.data.num_classes + 1,  # + background
        min_size=tuple(cfg.aug.min_size_train),
        max_size=cfg.aug.max_size,
        box_detections_per_img=m.box_detections_per_img,
        box_score_thresh=m.box_score_thresh,
    )

    if m.name == "mars":
        old = model.roi_heads
        mars = {k: v for k, v in m.mars.items() if k != "train_rois_per_img"}
        model.roi_heads = MARSRoIHeads(
            mars=mars, loss_weights=m.loss_weights, train_rois_per_img=m.mars.train_rois_per_img,
            box_roi_pool=old.box_roi_pool, box_head=old.box_head, box_predictor=old.box_predictor,
            fg_iou_thresh=0.5, bg_iou_thresh=0.5, batch_size_per_image=512, positive_fraction=0.25,
            bbox_reg_weights=None, score_thresh=old.score_thresh, nms_thresh=old.nms_thresh,
            detections_per_img=old.detections_per_img, mask_roi_pool=old.mask_roi_pool,
            mask_head=old.mask_head, mask_predictor=old.mask_predictor)
    elif m.name != "mask_rcnn":
        raise ValueError(f"unknown model.name '{m.name}'")

    if pretrained and m.init == "coco":
        if m.backbone != "resnet50":
            raise ValueError("COCO initialisation is only available for resnet50")
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
        sd = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=True)
        own = model.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}  # drops class-specific layers
        model.load_state_dict(keep, strict=False)
    return model
