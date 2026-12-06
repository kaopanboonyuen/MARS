#!/usr/bin/env bash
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
# End-to-end: data -> train -> test -> inference.   Usage: bash scripts/run_all.sh [mars_r50|mars_r101|mask_rcnn_r50|...]
set -euo pipefail
CFG=${1:-mars_r50}
NGPU=${NGPU:-$(python -c "import torch;print(max(torch.cuda.device_count(),1))")}

python tools/prepare_cardd.py --out data/cardd_hf                       # 1) HF -> COCO (+ seeded split)

torchrun --nproc_per_node="$NGPU" tools/train.py \
    --config configs/base.yaml configs/${CFG}.yaml                      # 2) train (+ val selection + final test)

python tools/test.py --ckpt runs/${CFG}/best.pth --split test           # 3) test
python tools/test.py --ckpt runs/${CFG}/best.pth --split test --no_refine   #    ablation: coarse masks only

python tools/infer.py --ckpt runs/${CFG}/best.pth \
    --input data/cardd_hf/images --output runs/${CFG}/demo --score_thr 0.5  # 4) inference demo
