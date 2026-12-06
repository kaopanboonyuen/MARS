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
"""Train MARS (or the Mask R-CNN baseline) on CarDD.

    python tools/train.py --config configs/base.yaml configs/mars_r50.yaml
    torchrun --nproc_per_node=4 tools/train.py --config configs/base.yaml configs/mars_r50.yaml
    python tools/train.py --config configs/base.yaml configs/mars_r50.yaml --opts seed=1 solver.epochs=12

The model is selected on the *validation* split; the test split is evaluated once, at the end,
with the best checkpoint.
"""
import argparse
import bisect
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from mars.config import cfg_to_dict, load_config
from mars.data.cardd import build_loader
from mars.engine.evaluator import evaluate
from mars.models.build import build_model
from mars.utils import (barrier, collect_env, get_logger, init_distributed, is_main, save_json,
                        seed_everything)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--opts", nargs="*", default=[], help="overrides, e.g. solver.epochs=12")
    ap.add_argument("--resume", action="store_true", help="resume from <output_dir>/last.pth")
    ap.add_argument("--no_test", action="store_true")
    return ap.parse_args()


def main():
    args = parse()
    cfg = load_config(args.config, args.opts)
    rank, world, local_rank = init_distributed()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    out = cfg.get("output_dir") or os.path.join("runs", cfg.name)
    seed_everything(cfg.seed + rank, cfg.deterministic)
    if is_main():
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg_to_dict(cfg), f, sort_keys=False)
        save_json(collect_env(), os.path.join(out, "env.json"))
    barrier()
    log = get_logger("mars", os.path.join(out, "train.log"))
    log.info(f"world_size={world} device={device} out={out}")

    # ---- data / model / optimiser
    train_loader = build_loader(cfg, "train", True, distributed=world > 1)
    val_loader = build_loader(cfg, "val", False, batch_size=cfg.eval.batch_size) if is_main() else None
    label_to_cat = train_loader.dataset.label_to_cat
    model = build_model(cfg).to(device)
    net = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
              find_unused_parameters=cfg.solver.find_unused_parameters) if world > 1 else model

    s = cfg.solver
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    global_bs = s.batch_size_per_gpu * world
    base_lr = s.base_lr * global_bs / s.ref_batch_size  # linear scaling rule
    opt = torch.optim.SGD([{"params": decay, "weight_decay": s.weight_decay},
                           {"params": no_decay, "weight_decay": 0.0}], lr=base_lr, momentum=s.momentum)
    use_amp = bool(s.amp) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if s.amp_dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    def lr_at(epoch, gi):
        lr = base_lr * s.gamma ** bisect.bisect_right(s.milestones, epoch)
        if gi < s.warmup_iters:
            lr *= s.warmup_factor + (1 - s.warmup_factor) * gi / s.warmup_iters
        return lr

    start_epoch, gi, best = 0, 0, -1.0
    last = os.path.join(out, "last.pth")
    if args.resume and os.path.isfile(last):
        ck = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, gi, best = ck["epoch"], ck["global_iter"], ck["best"]
        log.info(f"resumed from {last} at epoch {start_epoch}")

    log.info(f"train images={len(train_loader.dataset)}  iters/epoch={len(train_loader)}  lr={base_lr:.5f}")
    params = [p for p in model.parameters() if p.requires_grad]

    for epoch in range(start_epoch, s.epochs):
        model.train()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        meter, t0 = defaultdict(float), time.time()
        for it, (images, targets) in enumerate(train_loader):
            lr = lr_at(epoch, gi)
            for g in opt.param_groups:
                g["lr"] = lr
            images = [im.to(device, non_blocking=True) for im in images]
            targets = [{k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in t.items()}
                       for t in targets]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss_dict = net(images, targets)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                if world > 1:
                    raise FloatingPointError(f"non-finite loss: { {k: float(v) for k, v in loss_dict.items()} }")
                log.warning("non-finite loss, skipping iteration")
                opt.zero_grad(set_to_none=True)
                gi += 1
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if s.clip_grad > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, s.clip_grad)
            scaler.step(opt)
            scaler.update()
            gi += 1
            for k, v in loss_dict.items():
                meter[k] += float(v)
            meter["loss"] += float(loss)
            if (it + 1) % s.log_period == 0:
                n = s.log_period
                msg = " ".join(f"{k}={v / n:.4f}" for k, v in meter.items())
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0
                log.info(f"ep {epoch + 1}/{s.epochs} it {it + 1}/{len(train_loader)} lr={lr:.5f} {msg} "
                         f"mem={mem:.1f}G {(time.time() - t0) / (it + 1):.2f}s/it")
                meter.clear()

        if is_main():
            if (epoch + 1) % cfg.eval.period == 0 or epoch + 1 == s.epochs:
                st = evaluate(model, val_loader, device, label_to_cat, cfg.eval.mask_thr, use_amp, amp_dtype,
                              cfg.aug.min_size_test)
                log.info(f"[val] epoch {epoch + 1}: segm AP={st['segm']['AP']:.2f} AP50={st['segm']['AP50']:.2f} "
                         f"AP75={st['segm']['AP75']:.2f} | bbox AP={st['bbox']['AP']:.2f}")
                save_json(st, os.path.join(out, f"val_epoch{epoch + 1:03d}.json"))
                if st["segm"]["AP"] > best:
                    best = float(st["segm"]["AP"])
                    torch.save({"model": model.state_dict(), "cfg": cfg_to_dict(cfg), "epoch": epoch + 1,
                                "val_segm_AP": best}, os.path.join(out, "best.pth"))
                    log.info(f"new best val segm AP {best:.2f} -> best.pth")
        if is_main():  # saved AFTER validation so that `best` is up to date when resuming
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch + 1, "global_iter": gi, "best": best, "cfg": cfg_to_dict(cfg)}, last)
        barrier()

    if is_main() and not args.no_test and os.path.isfile(os.path.join(out, "best.pth")):
        ck = torch.load(os.path.join(out, "best.pth"), map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        test_loader = build_loader(cfg, "test", False, batch_size=cfg.eval.batch_size)
        st = evaluate(model, test_loader, device, label_to_cat, cfg.eval.mask_thr, use_amp, amp_dtype,
                      cfg.aug.min_size_test, save_prefix=os.path.join(out, "test_predictions"))
        save_json(st, os.path.join(out, "final_test_metrics.json"))
        log.info(f"[test] best epoch {ck['epoch']}: segm AP={st['segm']['AP']:.2f} AP50={st['segm']['AP50']:.2f} "
                 f"AP75={st['segm']['AP75']:.2f} | bbox AP={st['bbox']['AP']:.2f} | {st['fps']:.1f} img/s")
    barrier()


if __name__ == "__main__":
    main()
