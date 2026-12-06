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
# Report mean +- std over several seeds (recommended for any comparison table).
set -euo pipefail
CFG=${1:-mars_r50}
for SEED in 0 1 2; do
  torchrun --nproc_per_node="${NGPU:-1}" tools/train.py \
      --config configs/base.yaml configs/${CFG}.yaml \
      --opts seed=${SEED} output_dir=runs/${CFG}_seed${SEED}
done
python - <<PY
import json, numpy as np
v=[json.load(open(f"runs/${CFG}_seed{s}/final_test_metrics.json"))["segm"] for s in (0,1,2)]
for k in ("AP","AP50","AP75"):
    a=np.array([x[k] for x in v]); print(f"segm {k}: {a.mean():.2f} +- {a.std(ddof=1):.2f}  {a.round(2).tolist()}")
PY
