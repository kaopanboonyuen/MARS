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
"""CarDD (COCO-format) dataset + loaders.

CarDD:  X. Wang, W. Li, Z. Wu, "CarDD: A New Dataset for Vision-Based Car Damage Detection",
IEEE Trans. Intelligent Transportation Systems, 24(7):7202-7214, 2023. doi:10.1109/TITS.2023.3258480
Dataset licence: non-commercial research/education only (see https://cardd-ustc.github.io/).
"""
import os
import random
from typing import Dict, List

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from ..utils import worker_init_fn


class CarDDDataset(Dataset):
    def __init__(self, cfg, split: str, train: bool):
        root = cfg.data.root
        self.img_dir = os.path.join(root, cfg.data.img_dir_pattern.format(split=split))
        ann_file = os.path.join(root, cfg.data.ann_pattern.format(split=split))
        if not os.path.isfile(ann_file):
            raise FileNotFoundError(f"{ann_file} not found. Run tools/prepare_cardd.py or fix data.* in the config.")
        self.coco = COCO(ann_file)
        self.cat_ids = sorted(self.coco.getCatIds())
        self.cat_to_label = {c: i + 1 for i, c in enumerate(self.cat_ids)}  # 0 = background
        self.label_to_cat = {v: k for k, v in self.cat_to_label.items()}
        self.class_names = [self.coco.cats[c]["name"] for c in self.cat_ids]
        ids = sorted(self.coco.imgs.keys())
        if train:  # images without a valid instance are useless for the mask branch
            ids = [i for i in ids if len(self.coco.getAnnIds(imgIds=i, iscrowd=False)) > 0]
        self.ids, self.train = ids, train
        self.hflip = cfg.aug.hflip if train else 0.0
        cj = cfg.aug.color_jitter
        self.jitter = T.ColorJitter(*cj) if (train and cj) else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img_id = self.ids[i]
        info = self.coco.imgs[img_id]
        img = Image.open(os.path.join(self.img_dir, info["file_name"])).convert("RGB")
        if (img.width, img.height) != (info["width"], info["height"]):
            raise ValueError(f"{info['file_name']}: image size {img.size} != annotation size "
                             f"{(info['width'], info['height'])} (EXIF rotation?)")
        W, H = img.size
        img_t = TF.to_tensor(img)

        target: Dict = {"image_id": torch.tensor(img_id)}
        if self.train:
            boxes, labels, masks = [], [], []
            for a in self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id, iscrowd=False)):
                x, y, w, h = a["bbox"]
                if w < 1 or h < 1:
                    continue
                m = self.coco.annToMask(a)
                if m.sum() == 0:
                    continue
                boxes.append([x, y, x + w, y + h])
                labels.append(self.cat_to_label[a["category_id"]])
                masks.append(torch.from_numpy(m))
            boxes_t = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            masks_t = torch.stack(masks) if masks else torch.zeros((0, H, W), dtype=torch.uint8)
            if self.hflip > 0 and random.random() < self.hflip:
                img_t = img_t.flip(-1)
                masks_t = masks_t.flip(-1)
                boxes_t[:, [0, 2]] = W - boxes_t[:, [2, 0]]
            if self.jitter is not None:
                img_t = self.jitter(img_t)
            target.update(boxes=boxes_t, labels=torch.tensor(labels, dtype=torch.int64),
                          masks=masks_t.to(torch.uint8))
        return img_t, target


def collate(batch):
    return tuple(zip(*batch))


def build_loader(cfg, split: str, train: bool, distributed: bool = False, batch_size: int = None) -> DataLoader:
    ds = CarDDDataset(cfg, split, train)
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    sampler = None
    if train and distributed:
        sampler = DistributedSampler(ds, shuffle=True, seed=cfg.seed, drop_last=True)
    bs = batch_size or (cfg.solver.batch_size_per_gpu if train else cfg.eval.batch_size)
    return DataLoader(
        ds, batch_size=bs, shuffle=(train and sampler is None), sampler=sampler,
        num_workers=cfg.data.num_workers, collate_fn=collate, drop_last=train,
        pin_memory=True, worker_init_fn=worker_init_fn, generator=g,
        persistent_workers=cfg.data.num_workers > 0)
