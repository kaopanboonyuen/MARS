# 🚌 **MARS: Mask Attention Refinement with Sequential Quadtree Nodes for Car Damage Instance Segmentation**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Welcome to the official repository for **MARS**—an innovative deep learning model tailored for precise car damage instance segmentation. Leveraging advanced self-attention mechanisms with sequential quadtree nodes, MARS delivers superior segmentation masks, surpassing state-of-the-art methods like Mask R-CNN, PointRend, and Mask Transfiner.

This project is the result of cutting-edge **AI research** conducted by **Dr. Kao (Teerapong Panboonyuen)** and his team at **MARSAIL (Motor AI Recognition Solution Artificial Intelligence Laboratory)**, a pioneering AI research lab specializing in automotive image analysis and deep learning solutions.

![MARSAIL](https://github.com/kaopanboonyuen/kaopanboonyuen.github.io/raw/main/files/MARS/MARSAIL.png)
![MARS in Action](img/featured.png)

## 🛠️ **Project Overview**

In the realm of car insurance, accurately assessing vehicle damage is crucial. Traditional models often struggle with complex images and fine segmentation tasks. **MARS** (Mask Attention Refinement with Sequential Quadtree Nodes) addresses these challenges by recalibrating channel weights using a quadtree transformer, enhancing segmentation accuracy.

### **Key Achievements:**
- **+1.3 maskAP** improvement with the R50-FPN backbone.
- **+2.3 maskAP** improvement with the R101-FPN backbone on the Thai car-damage dataset.

**MARS** was showcased at the **International Conference on Image Analysis and Processing 2023 (ICIAP 2023)** in Udine, Italy, drawing attention to its innovative approach in the field of automotive damage detection.

## 👥 **Author & Research Lead**

- **Teerapong Panboonyuen (Kao Panboonyuen)**, AI Research Lead at **MARSAIL**  
- **MARSAIL (Motor AI Recognition Solution Artificial Intelligence Laboratory)**: A cutting-edge lab focusing on deep learning for automotive solutions, led by **Dr. Kao**, dedicated to advancing AI-powered vehicle image analysis.

## 📄 **Publications**

If you're interested in exploring the academic work behind MARS, please check out the following publication:

- **MARS: Mask Attention Refinement with Sequential Quadtree Nodes for Car Damage Instance Segmentation**
  - **ACM:** [Link](https://dl.acm.org/doi/10.1007/978-3-031-51023-6_3)  
  - **ArXiv:** [Link](https://arxiv.org/pdf/2305.04743)  
  - **Springer (PDF):** [Link](https://link.springer.com/chapter/10.1007/978-3-031-51023-6_3)  
  - **Code:** [GitHub Repository](https://github.com/kaopanboonyuen/MARS)

## Status (please read)

* The paper evaluates its method using a private dataset containing images of real customer vehicles in Thailand. Since these images are sensitive and may contain personally identifiable information, we take data privacy and protection under Thailand's Personal Data Protection Act (PDPA) very seriously. Therefore, the original dataset cannot be publicly shared or redistributed. To ensure compliance with data protection requirements and avoid potential privacy risks, this repository uses the publicly available CarDD dataset (6 classes) instead of the private Thai car-damage dataset (4 classes) used in the paper.

## Method ↔ code

| Paper component | Where |
|---|---|
| Coarse mask + multi-scale FPN, Faster R-CNN box branch | `mars/models/build.py` (torchvision Mask R-CNN) |
| Incoherent-region detection (`L_Inc`, BCE) | `IncoherentRegionDetector` in `mars/models/mars_head.py` |
| Sequential quadtree nodes (28→56→112, parent/child indexing, label propagation) | `mars/models/quadtree.py` |
| Node encoder (feature + coarse logit + position + level) | `NodeEncoder` |
| Sequence encoder: multi-head self-attention over all quadtree nodes + 7×7 references | `MultiHeadSelfAttention`, `SequenceEncoderLayer` |
| Mask attention refinement (channel re-calibration) | `MaskAttentionRefinement` |
| Pixel decoder (2-layer MLP) | `MARSRefiner.decoder` |
| Loss `λ1·L_detect + λ2·L_coarse + λ3·L_refine + λ4·L_inc`, λ = {0.75, 0.75, 0.8, 0.5} | `mars/models/roi_heads.py`, `configs/base.yaml` |

Deliberate choices / deviations you should know about:

1. **`L_Refine`**: the paper text says L1; the default here is BCE-with-logits (`model.mars.refine_loss: bce`),
   because L1 on probabilities gives weak gradients. Set `refine_loss=l1` for the literal paper loss.
2. **Quadtree expansion**: top-`max_nodes` incoherent 28×28 cells per RoI, then *all* four children at each finer
   level (fixed shapes, 64+256+1024 nodes by default). Training uses GT-derived incoherent cells, inference uses
   the detector (`inc_thr`).
3. `L_detect` weights the RoI box losses; RPN losses keep weight 1.
4. Hyper-parameters not given in the paper (schedule, LR, augmentation, transformer width/depth) are
   Mask R-CNN / Transfiner-style defaults in `configs/base.yaml`.

## Install

```bash
pip install -r requirements.txt     # torch>=2.3, torchvision>=0.18
pytest -q tests/                    # unit + smoke tests (CPU ok)
```

## Data

**Option A — HuggingFace mirror** (<https://huggingface.co/datasets/harpreetsahota/CarDD>, FiftyOne format):

```bash
python tools/prepare_cardd.py --out data/cardd_hf
```

That mirror has ~2,817 images (the CarDD *train* split only), so the script makes a **seeded 80/10/10
train/val/test split** and writes `data/cardd_hf/splits.json`. Results on this split are *not* comparable with
the official CarDD test set.

**Option B — official CarDD** (<https://cardd-ustc.github.io/>, also on Kaggle; accept the licence): use the
official 2816/810/374 split:

```bash
python tools/train.py --config configs/base.yaml configs/mars_r50.yaml configs/data_official.yaml \
       --opts data.root=/path/to/CarDD_COCO
```

## Train / test / inference

```bash
bash scripts/run_all.sh mars_r50                              # data -> train -> test -> demo
# or step by step:
torchrun --nproc_per_node=4 tools/train.py --config configs/base.yaml configs/mars_r50.yaml
python tools/test.py  --ckpt runs/mars_r50/best.pth --split test
python tools/test.py  --ckpt runs/mars_r50/best.pth --split test --no_refine   # coarse-only ablation
python tools/infer.py --ckpt runs/mars_r50/best.pth --input car.jpg --output outputs/ --save_json
```

Baselines with identical data/schedule: `configs/mask_rcnn_r50.yaml`, `mask_rcnn_r101.yaml`; MARS-R101:
`configs/mars_r101.yaml`. Resume with `--resume`. Model selection uses the validation split only; the test split is
evaluated once at the end. Metrics (COCO bbox/segm AP, AP50, AP75, APs/m/l, per-class AP) go to
`runs/<name>/final_test_metrics.json`.

## Layout

```
configs/   base + per-model + data configs     tools/   prepare_cardd, train, test, infer
mars/      models (quadtree, head, roi_heads, build), data, engine (evaluator), utils
tests/     quadtree + train/infer smoke tests  scripts/ run_all.sh, run_seeds.sh
```

## 🌐 **Live Demos**

Experience MARS in action: [Visit GitHub Pages](https://kaopanboonyuen.github.io/MARS)

## 📂 **Datasets**

Our models were trained on both public and private datasets:

* **Public Dataset:** [Download here](https://drive.google.com/file/d/1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx/view)
* **Private Dataset:** Access restricted due to licensing agreements with our partner **THAIVIVAT INSURANCE PCL.**

## 🔍 **Citation**

If you find our work helpful, please consider citing it:

```bibtex
@inproceedings{panboonyuen2023mars,
  title={MARS: Mask Attention Refinement with Sequential Quadtree Nodes for Car Damage Instance Segmentation},
  author={Panboonyuen, Teerapong, et al.},
  booktitle={International Conference on Image Analysis and Processing},
  year={2023},
  organization={Springer}
}
```

If you're utilizing the public dataset **Car Damage Detection (CarDD)**, which includes 4,000 high-resolution images and over 9,000 well-annotated instances across six damage categories (dent, scratch, crack, glass shatter, lamp broken, and tire flat), please make sure to cite the following paper:

```bibtex
@article{wang2023cardd,
  title={Cardd: A new dataset for vision-based car damage detection},
  author={Wang, Xinkuang and Li, Wenjing and Wu, Zhongcheng},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  volume={24},
  number={7},
  pages={7202--7214},
  year={2023},
  publisher={IEEE}
}
```

## 📜 **License**

This project is licensed under the MIT License. For more details, see the [LICENSE](LICENSE) file.

## 📧 **Contact**

For inquiries or collaborations, feel free to reach out:

* **Author:** [Teerapong Panboonyuen (Kao Panboonyuen)](https://kaopanboonyuen.github.io)
* **Email:** [panboonyuen.kao@gmail.com](mailto:panboonyuen.kao@gmail.com)
* **MARSAIL (Motor AI Recognition Solution Artificial Intelligence Laboratory):** [MARSAIL](https://kaopanboonyuen.github.io/MARS/)

![](https://github.com/kaopanboonyuen/kaopanboonyuen.github.io/raw/main/files/MARS/MARSAIL.png)
![MARS Demo 4](img/MARS_003.png)