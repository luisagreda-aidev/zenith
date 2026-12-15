#!/usr/bin/env python3
"""
Phase 2: Zenith Frontier v5 Multigrid — 224x224 Specialist Assault on MedViTV2-L (162.9M)
=========================================================================================
Takes the pretrained `<300K` `Zenith-MedFound-v5` backbone (trained ONLY on official `train`
splits of MedMNIST+ across 28->64->128->224) and fine-tunes a specialist `<300K`-param model
(546x smaller than MedViTV2-L!) for a target dataset at full `224x224` resolution:

1. Progressive 2-stage specialist fine-tuning (`128x128` warm adapt -> `224x224` diagnostic polish)
   with differential LR (gentle backbone adaptation + fast head adaptation), Deep Supervision
   across all Stage-4 loops, fused AdamW, BF16 AMP, fused EMA, and Top-2 Val Model Soup!
2. Multi-seed audit (`seeds = 42, 43, 44`):
   - Strictly selects best TTA (`raw 224²`, `D4 224²`, or `Multi-Scale 160²+224² D4`) on `val` ONLY.
   - Audits official held-out `test` ONCE per seed.
   - Reports BOTH Single-Model (`<= 298K` params, `547x` smaller!) Mean ± Std AND 3-Seed
     Ensemble (`<= 894K` params, still `182x` smaller!) transparently.
3. Optional matched-parameter `ConvNeXtMultigridBaseline` (`~300K` params at `224x224`) control
   for our Anti-Self-Deception Gate!
"""

import argparse
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from benchmarks.medmnist_2d.frontier_multigrid.multigrid_data import (
    MEDMNIST_224_BENCHMARKS,
    MEDVITV2L_PARAMS,
    MedMNISTPlusDataset,
    apply_mixup_cutmix_gpu,
    augment_medical_gpu,
    compute_medmnist_metrics,
    evaluate_multigrid_split,
)
from benchmarks.medmnist_2d.frontier_multigrid.pretrain_medfound import (
    FusedModelEMA,
    atomic_write_json,
    deep_supervision_soft_loss,
)
from zenith_core.frontier.architectures import count_parameters
from zenith_core.frontier.multigrid_v5 import (
    ConvNeXtMultigridBaseline,
    ZenithMultigridV5Net,
    calibrate_multigrid_base_dim,
)


def adaptive_finetune_schedule(n_train: int) -> Tuple[int, int, int]:
    """Return `(epochs_128_scratch, epochs_224, batch_size)` tailored to dataset size at 224x224."""
    if n_train < 2_500:       # breastmnist (546), retinamnist (1080)
        return 15, 75, 48
    if n_train < 15_000:      # pneumoniamnist (4708), dermamnist (7007), bloodmnist (11959)
        return 12, 48, 128
    if n_train < 40_000:      # organcmnist (13000), organsmnist (13940), organamnist (34581)
        return 8, 36, 192
    # pathmnist (89996), octmnist (97477), chestmnist (78468), tissuemnist (165466)
    return 6, 24, 256


def train_single_specialist(
    dataset: MedMNISTPlusDataset,
    ckpt: Optional[Dict],
    seed: int,
    device: torch.device,
    status_cb=None,
    is_baseline_convnext: bool = False,
    epochs_scale: float = 1.0,
    use_compile: bool = False,
    domain_rand: bool = False,
    max_params: int = 298_000,
    save_ckpt_dir: Optional[str] = None,
    save_probs_dir: Optional[str] = None,
    batch_size_cap: int = 0,
    deterministic: bool = False,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        use_compile = False

    ep128_base, ep224_base, bs = adaptive_finetune_schedule(dataset.n_train)
    # Foundation checkpoint already trained through 28->64->128->224: fine-tune DIRECTLY at 224x224!
    use_128_warmup = ckpt is None
    ep128 = max(int(round(ep128_base * epochs_scale)), 2) if use_128_warmup else 0
    ep224 = max(int(round(ep224_base * epochs_scale)), 4)

    if is_baseline_convnext:
        cn_dim = int(ckpt["base_dim"]) if (ckpt is not None and ckpt.get("arch") == "convnext") else 22
        model: torch.nn.Module = ConvNeXtMultigridBaseline(
            in_channels=3, num_classes=dataset.n_classes, base_dim=cn_dim, dropout=0.15
        ).to(device)
        if ckpt is not None and ckpt.get("arch") == "convnext":
            model.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=True)
            heads_sd = ckpt.get("heads_state_dict", {})
            prefix = f"{dataset.name}."
            if dataset.name in heads_sd and isinstance(heads_sd[dataset.name], dict):
                model.classifier.load_state_dict(heads_sd[dataset.name], strict=True)
            else:
                extracted = {k[len(prefix):]: v for k, v in heads_sd.items() if k.startswith(prefix)}
                if extracted:
                    model.classifier.load_state_dict(extracted, strict=True)
            lr_head = 1.2e-3
            lr_backbone = 5.0e-4
            model_label = "convnext_medfound_300k"
        else:
            lr_head = 2.0e-3
            lr_backbone = 2.0e-3
            model_label = "convnext_300k_224"
    else:
        if ckpt is not None:
            base_dim = int(ckpt["base_dim"])
            stage_loops = tuple(ckpt["stage_loops"])
            test_extra = int(ckpt["test_extra_loops"])
        else:
            base_dim, _ = calibrate_multigrid_base_dim(max_params=max_params, num_classes=14)
            stage_loops = (2, 3, 4, 4)
            test_extra = 2

        is_v55 = base_dim >= 40
        if is_v55:
            bs = min(bs, 128)
        model = ZenithMultigridV5Net(
            in_channels=3,
            num_classes=dataset.n_classes,
            base_dim=base_dim,
            stage_loops=stage_loops,
            test_extra_loops=test_extra,
            drop_path_rate=0.16 if (is_v55 and dataset.n_train < 15_000) else (0.12 if (is_v55 or dataset.n_train < 15_000) else 0.08),
            dropout=0.22 if (is_v55 and dataset.n_train < 15_000) else (0.18 if dataset.n_train < 15_000 else 0.12),
            is_multilabel=dataset.is_multilabel,
        ).to(device)
        if ckpt is not None:
            model.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=True)
            heads_sd = ckpt.get("heads_state_dict", {})
            prefix = f"{dataset.name}."
            if dataset.name in heads_sd and isinstance(heads_sd[dataset.name], dict):
                model.classifier.load_state_dict(heads_sd[dataset.name], strict=True)
            else:
                extracted = {k[len(prefix):]: v for k, v in heads_sd.items() if k.startswith(prefix)}
                if extracted:
                    model.classifier.load_state_dict(extracted, strict=True)
            lr_head = 1.0e-3 if is_v55 else 1.2e-3
            lr_backbone = 4.0e-4 if is_v55 else 5.0e-4
        else:
            lr_head = 2.0e-3 if is_v55 else 2.5e-3
            lr_backbone = lr_head
        model_label = "zenith_v55_1m2" if is_v55 else "zenith_v5_multigrid"

    params = count_parameters(model)
    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_ok and amp_dtype == torch.float16))
    eval_bs = min(192, max(batch_size_cap, 64)) if batch_size_cap > 0 else 192
    eval_tta_bs = min(160, max(batch_size_cap, 64)) if batch_size_cap > 0 else 160

    # Differential parameter groups (gentle backbone fine-tuning + fast head adaptation)
    if ckpt is not None:
        param_groups = [
            {"params": list(model.backbone.parameters()), "lr": lr_backbone},
            {"params": list(model.classifier.parameters()), "lr": lr_head},
        ]
    else:
        param_groups = [{"params": list(model.parameters()), "lr": lr_head}]

    adam_kw = {"weight_decay": 2.5e-2 if dataset.n_train < 15_000 else 1.5e-2}
    if device.type == "cuda" and not deterministic:
        adam_kw["fused"] = True
    opt = torch.optim.AdamW(param_groups, **adam_kw)
    steps_per_ep = max(dataset.n_train // bs, 1)
    ema_decay = min(0.995, max(0.96, 1.0 - 1.0 / max(steps_per_ep * 3.0, 12.0)))
    ema = FusedModelEMA(model, decay=ema_decay)

    total_epochs = ep128 + ep224
    # Optional Triton kernel fusion via torch.compile (shares underlying weights with `model`,
    # so EMA, state_dict, and eval stay 100% clean with zero `_orig_mod.` prefix issues!).
    train_forward = model.forward_with_loops if isinstance(model, ZenithMultigridV5Net) else model
    if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
        train_forward = torch.compile(train_forward, mode="default")

    # Keep Top-2 EMA state_dicts by `val` AUC for zero-overhead Model Soup!
    top_ckpts: List[Tuple[float, Dict[str, torch.Tensor]]] = []
    val_curve: List[float] = []
    best_val_auc = -1.0
    t0 = time.perf_counter()

    def _run_stage(stage_epochs: int, res: int, stage_bs: int, ep_offset: int, lr_scale: float) -> None:
        nonlocal best_val_auc
        n_tr = dataset.n_train
        eval_every = 1 if n_tr < 20_000 else 2

        for ep_local in range(1, stage_epochs + 1):
            ep_global = ep_offset + ep_local
            warmup = max(int(stage_epochs * 0.12), 2)
            if ep_local <= warmup:
                mult = 0.15 + 0.85 * (ep_local / float(warmup))
            else:
                prog = (ep_local - warmup) / float(max(stage_epochs - warmup, 1))
                mult = 0.03 + 0.97 * 0.5 * (1.0 + np.cos(np.pi * prog))

            for idx_pg, pg in enumerate(opt.param_groups):
                base_lr = lr_backbone if (idx_pg == 0 and len(opt.param_groups) > 1) else lr_head
                pg["lr"] = base_lr * lr_scale * float(mult)

            model.train()
            ep_t0 = time.perf_counter()
            ep_loss_sum = torch.zeros((), device=device)
            ep_batches = 0
            perm = torch.randperm(n_tr, device=dataset.splits["train"][0].device)
            # Small datasets benefit from repeated mini-passes per epoch so EMA stays smooth
            micro_bs = min(stage_bs, batch_size_cap) if batch_size_cap > 0 else stage_bs
            for start in range(0, n_tr, stage_bs):
                idx = perm[start : start + stage_bs]
                if idx.numel() < 4:
                    continue
                if use_compile and n_tr >= stage_bs and idx.numel() < stage_bs:
                    continue
                opt.zero_grad(set_to_none=True)
                batch_n = int(idx.numel())
                batch_loss_accum = torch.zeros((), device=device)
                for mb_start in range(0, batch_n, micro_bs):
                    mb_idx = idx[mb_start : mb_start + micro_bs]
                    if mb_idx.numel() < 2:
                        continue
                    xb, yb = dataset.fetch_batch("train", mb_idx, resolution=res, device=device)
                    aug_s = 1.0 if dataset.n_train < 30_000 else 0.85
                    xb = augment_medical_gpu(
                        xb, isotropic=dataset.isotropic, strength=aug_s, domain_rand=domain_rand
                    )
                    xb, y_soft = apply_mixup_cutmix_gpu(
                        xb, yb,
                        num_classes=dataset.n_classes,
                        is_multilabel=dataset.is_multilabel,
                        mixup_alpha=0.25 if dataset.n_train < 15_000 else 0.15,
                        cutmix_alpha=0.40 if dataset.n_train < 15_000 else 0.25,
                        label_smoothing=0.05,
                    )
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_ok):
                        if isinstance(model, ZenithMultigridV5Net):
                            _, loop_logits = train_forward(xb)
                            mb_loss = deep_supervision_soft_loss(
                                loop_logits,
                                y_soft,
                                is_multilabel=dataset.is_multilabel,
                                pos_weight=dataset.class_weights if dataset.is_multilabel else None,
                            )
                        else:
                            logits = train_forward(xb)
                            if dataset.is_multilabel:
                                mb_loss = F.binary_cross_entropy_with_logits(
                                    logits, y_soft, pos_weight=dataset.class_weights
                                )
                            else:
                                mb_loss = -(y_soft * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                    weight = float(mb_idx.numel()) / float(batch_n)
                    scaled_mb_loss = mb_loss * weight if weight < 1.0 else mb_loss
                    if scaler.is_enabled():
                        scaler.scale(scaled_mb_loss).backward()
                    else:
                        scaled_mb_loss.backward()
                    batch_loss_accum.add_(scaled_mb_loss.detach())
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
                    opt.step()
                ema.update(model)
                ep_loss_sum.add_(batch_loss_accum)
                ep_batches += 1

            ep_dt = max(time.perf_counter() - ep_t0, 1e-3)
            ep_loss = float(ep_loss_sum.item()) / max(ep_batches, 1)
            ep_ips = (ep_batches * stage_bs) / ep_dt

            if ep_local % eval_every == 0 or ep_local == stage_epochs:
                ema.apply(model)
                vm, _, _ = evaluate_multigrid_split(
                    model, dataset, split="val", resolution=res, batch_size=max(micro_bs, eval_bs), tta_mode="raw"
                )
                v_auc = float(vm["auc"])
                val_curve.append(round(v_auc, 4))
                # Only keep checkpoints from the final 224x224 diagnostic stage (or best overall)
                if res == 224 and (len(top_ckpts) < 2 or v_auc > top_ckpts[-1][0]):
                    sd_copy = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    top_ckpts.append((v_auc, sd_copy))
                    top_ckpts.sort(key=lambda item: item[0], reverse=True)
                    del top_ckpts[2:]
                if v_auc > best_val_auc:
                    best_val_auc = v_auc
                ema.restore(model)

                print(
                    f"  [{dataset.name:14s} | {model_label:19s} | s{seed}] "
                    f"Res={res}² Ep {ep_global:2d}/{total_epochs} | Loss={ep_loss:.4f} | "
                    f"Val AUC={v_auc:.4f} (Best {best_val_auc:.4f}) | {ep_ips:6.0f} img/s | {time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )
                if status_cb is not None:
                    status_cb(
                        model_label=model_label,
                        seed=seed,
                        resolution=res,
                        epoch=ep_global,
                        total_epochs=total_epochs,
                        val_auc=v_auc,
                        best_val_auc=best_val_auc,
                        val_curve=val_curve[-50:],
                        params=params,
                    )
            else:
                print(
                    f"  [{dataset.name:14s} | {model_label:19s} | s{seed}] "
                    f"Res={res}² Ep {ep_global:2d}/{total_epochs} | Loss={ep_loss:.4f} | "
                    f"LR={opt.param_groups[0]['lr']:.1e} | {ep_ips:6.0f} img/s | {time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )

    # Stage 1: 128x128 warmup ONLY when training from scratch; pretrained foundation starts directly at 224x224!
    if ep128 > 0:
        _run_stage(ep128, res=128, stage_bs=min(bs * 2, 384), ep_offset=0, lr_scale=1.0)
        _run_stage(ep224, res=224, stage_bs=bs, ep_offset=ep128, lr_scale=0.55)
    else:
        _run_stage(ep224, res=224, stage_bs=bs, ep_offset=0, lr_scale=1.0)

    # Build Top-2 Val Model Soup if 2 checkpoints exist and verify soup vs best-1 strictly on `val`!
    if len(top_ckpts) >= 2:
        sd_best = top_ckpts[0][1]
        sd_soup = {}
        for k in sd_best:
            if sd_best[k].is_floating_point():
                sd_soup[k] = 0.5 * (top_ckpts[0][1][k] + top_ckpts[1][1][k])
            else:
                sd_soup[k] = sd_best[k]
        model.load_state_dict({k: v.to(device) for k, v in sd_soup.items()})
        soup_m, _, _ = evaluate_multigrid_split(model, dataset, split="val", resolution=224, batch_size=eval_bs, tta_mode="raw")
        if float(soup_m["auc"]) >= top_ckpts[0][0]:
            best_val_auc = max(best_val_auc, float(soup_m["auc"]))
        else:
            model.load_state_dict({k: v.to(device) for k, v in sd_best.items()})
    elif top_ckpts:
        model.load_state_dict({k: v.to(device) for k, v in top_ckpts[0][1].items()})

    # Strict `val`-ONLY TTA policy selection (Raw 224² vs D4 224² vs Multi-Scale 160²+224² D4)
    tta_candidates = [
        ("raw_224", "raw", (224,)),
        ("d4_224", "d4", (224,)),
        ("ms_160_224_d4", "d4", (160, 224)),
    ]
    best_tta_name, best_tta_mode, best_tta_scales, best_val_tta_auc = "raw_224", "raw", (224,), -1.0
    for cname, tmode, scales in tta_candidates:
        vm, _, _ = evaluate_multigrid_split(
            model, dataset, split="val", resolution=224, batch_size=eval_tta_bs,
            tta_mode=tmode, multiscale_res=scales,
        )
        if float(vm["auc"]) > best_val_tta_auc:
            best_val_tta_auc = float(vm["auc"])
            best_tta_name, best_tta_mode, best_tta_scales = cname, tmode, scales

    # SINGLE HELD-OUT OFFICIAL `test` AUDIT USING THE `val`-SELECTED POLICY!
    test_raw_m, test_raw_probs, test_raw_targs = evaluate_multigrid_split(
        model, dataset, split="test", resolution=224, batch_size=eval_bs, tta_mode="raw"
    )
    test_tta_m, test_probs, test_targs = evaluate_multigrid_split(
        model, dataset, split="test", resolution=224, batch_size=eval_tta_bs,
        tta_mode=best_tta_mode, multiscale_res=best_tta_scales,
    )
    elapsed = round(time.perf_counter() - t0, 1)
    saved_probs_path: Optional[str] = None
    if save_probs_dir is not None:
        os.makedirs(save_probs_dir, exist_ok=True)
        saved_probs_path = os.path.join(save_probs_dir, f"{dataset.name}_{model_label}_seed{seed}_probs.npz")
        np.savez_compressed(
            saved_probs_path,
            raw_probs=test_raw_probs.astype(np.float32),
            tta_probs=test_probs.astype(np.float32),
            targets=test_targs,
            selected_tta=np.array(best_tta_name),
            is_multilabel=np.array(bool(dataset.is_multilabel)),
        )
    saved_ckpt_path: Optional[str] = None
    if save_ckpt_dir is not None:
        os.makedirs(save_ckpt_dir, exist_ok=True)
        saved_ckpt_path = os.path.join(save_ckpt_dir, f"{dataset.name}_{model_label}_seed{seed}.pt")
        ckpt_payload = {
            "dataset": dataset.name,
            "model_label": model_label,
            "arch": "convnext" if is_baseline_convnext else "zenith",
            "seed": seed,
            "num_classes": int(dataset.n_classes),
            "is_multilabel": bool(dataset.is_multilabel),
            "base_dim": int(model.backbone.base_dim),
            "stage_loops": tuple(getattr(model.backbone, "stage_loops", (2, 2, 2, 2))),
            "test_extra_loops": int(getattr(model.backbone, "test_extra_loops", 0)),
            "domain_rand": bool(domain_rand),
            "params": int(params),
            "best_val_auc": round(best_val_tta_auc, 4),
            "selected_tta": best_tta_name,
            "test_raw_auc": round(float(test_raw_m["auc"]), 4),
            "test_tta_auc": round(float(test_tta_m["auc"]), 4),
            "test_tta_acc": round(float(test_tta_m["acc"]), 2),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
        torch.save(ckpt_payload, saved_ckpt_path)
    print(
        f"  ✅ [{dataset.name:14s} | {model_label:19s} | s{seed}] "
        f"Val={best_val_tta_auc:.4f} ({best_tta_name}) | "
        f"TEST RAW={test_raw_m['auc']:.4f} | TEST TTA={test_tta_m['auc']:.4f} (ACC={test_tta_m['acc']:.2f}%) | "
        f"Params={params:,} | {elapsed}s",
        flush=True,
    )
    return {
        "seed": seed,
        "params": params,
        "best_val_auc": round(best_val_tta_auc, 4),
        "selected_tta": best_tta_name,
        "test_raw_auc": round(float(test_raw_m["auc"]), 4),
        "test_raw_acc": round(float(test_raw_m["acc"]), 2),
        "test_tta_auc": round(float(test_tta_m["auc"]), 4),
        "test_tta_acc": round(float(test_tta_m["acc"]), 2),
        "saved_ckpt": saved_ckpt_path,
        "saved_probs": saved_probs_path,
        "amp_dtype": str(amp_dtype),
        "deterministic": bool(deterministic),
        "seconds": elapsed,
        "_test_probs": test_probs,
        "_test_raw_probs": test_raw_probs,
        "_test_targs": test_targs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: 224x224 Zenith Multigrid Assault on MedViTV2-L")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="/workspace/medmnist_224")
    parser.add_argument(
        "--foundation_ckpt",
        type=str,
        default="/workspace/zenith/benchmarks/medmnist_2d/frontier_results/multigrid/zenith_medfound_v5_backbone.pt",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/workspace/zenith/benchmarks/medmnist_2d/frontier_results/multigrid",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--arch", type=str, choices=("zenith", "convnext"), default="zenith")
    parser.add_argument("--max_params", type=int, default=298_000)
    parser.add_argument("--run_convnext_baseline", action="store_true")
    parser.add_argument("--epochs_scale", type=float, default=1.0)
    parser.add_argument("--domain_rand", action="store_true", help="Enable v5.5 stain/gamma domain randomization")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile Triton kernel fusion on CUDA")
    parser.add_argument("--save_ckpt", action="store_true", help="Save per-seed specialist checkpoints (.pt) into output_dir/specialists/")
    parser.add_argument("--save_probs", action="store_true", help="Save per-seed raw & TTA test probabilities (.npz) into output_dir/probs/")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable strict deterministic mode (cudnn.benchmark=False, deterministic algorithms, TF32 off, compile off).",
    )
    parser.add_argument(
        "--batch_size_cap",
        type=int,
        default=0,
        help="Optional micro-batch cap for <=16GB GPUs (e.g. 64 on Colab T4) using exact gradient accumulation to preserve effective batch size.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        if device.type == "cuda":
            torch.set_num_threads(max(int(os.environ.get("OMP_NUM_THREADS", "2")), 1))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    elif device.type == "cuda":
        torch.set_num_threads(max(int(os.environ.get("OMP_NUM_THREADS", "2")), 1))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    os.makedirs(args.output_dir, exist_ok=True)
    status_path = os.path.join(args.output_dir, f"{args.dataset}_status.json")
    report_path = os.path.join(args.output_dir, f"{args.dataset}_report.json")

    vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    use_vram_resident = (vram_gb >= 80.0) or (
        vram_gb >= 12.0
        and args.dataset in ("breastmnist", "retinamnist", "pneumoniamnist", "dermamnist", "bloodmnist")
    )
    ds = MedMNISTPlusDataset(
        args.dataset,
        root=args.data_root,
        load_splits=("train", "val", "test"),
        vram_resident=use_vram_resident,
        device=device,
    )
    ckpt = torch.load(args.foundation_ckpt, map_location="cpu", weights_only=False) if os.path.exists(args.foundation_ckpt) else None
    ref = MEDMNIST_224_BENCHMARKS[ds.name]

    print(
        f"⚔️  PHASE 2 ASSAULT [{ds.name} | 224x224] | Foundation={'YES' if ckpt else 'SCRATCH'} | "
        f"Target MedViTV2-L (162.9M) = {ref['sota_auc']:.3f} | Official Best = {ref['off_best_auc']:.3f}",
        flush=True,
    )

    def _update_status(**kw) -> None:
        payload = {
            "dataset": ds.name,
            "phase": f"finetune:{kw['model_label']}(s{kw['seed']})",
            "resolution": kw["resolution"],
            "epoch": kw["epoch"],
            "total_epochs": kw["total_epochs"],
            "params": kw["params"],
            "compression_vs_medvitv2l": round(MEDVITV2L_PARAMS / max(kw["params"], 1), 1),
            "val_auc": round(kw["val_auc"], 4),
            "best_val_auc": round(kw["best_val_auc"], 4),
            "val_curve": kw["val_curve"],
            "r50_224_auc": ref["r50_224_auc"],
            "off_best_auc": ref["off_best_auc"],
            "sota_auc": ref["sota_auc"],
            "sota_acc": ref["sota_acc"],
            "updated_at": datetime.now(timezone.utc).strftime("%H:%M:%S"),
        }
        atomic_write_json(status_path, payload)

    # 1. Run target architecture (`zenith` v5/v5.5 OR pretrained `convnext` MedFound ablation) across all seeds
    is_cn_main = args.arch == "convnext"
    save_dir = os.path.join(args.output_dir, "specialists") if args.save_ckpt else None
    probs_dir = os.path.join(args.output_dir, "probs") if args.save_probs else None
    seed_results = []
    for s in args.seeds:
        res = train_single_specialist(
            ds, ckpt=ckpt, seed=s, device=device, status_cb=_update_status,
            is_baseline_convnext=is_cn_main, epochs_scale=args.epochs_scale,
            use_compile=(args.compile and not args.deterministic), domain_rand=args.domain_rand,
            max_params=args.max_params, save_ckpt_dir=save_dir, save_probs_dir=probs_dir,
            batch_size_cap=args.batch_size_cap, deterministic=args.deterministic,
        )
        seed_results.append(res)

    single_aucs = [r["test_tta_auc"] for r in seed_results]
    single_accs = [r["test_tta_acc"] for r in seed_results]
    single_mean_auc = float(np.mean(single_aucs))
    single_std_auc = float(np.std(single_aucs))
    single_mean_acc = float(np.mean(single_accs))
    params_single = int(seed_results[0]["params"])

    # Multi-seed probability ensemble (3 x <298K = <894K params -> still 182x smaller than MedViTV2-L!)
    ens_probs = np.mean([r["_test_probs"] for r in seed_results], axis=0)
    ens_m = compute_medmnist_metrics(ens_probs, seed_results[0]["_test_targs"], ds.is_multilabel)
    ens_auc = float(ens_m["auc"])
    ens_acc = float(ens_m["acc"])

    # 2. Optional Matched-Parameter ConvNeXt-300K (224x224) Control
    convnext_auc: Optional[float] = None
    convnext_acc: Optional[float] = None
    convnext_params: Optional[int] = None
    if args.run_convnext_baseline:
        cn_res = train_single_specialist(
            ds, ckpt=None, seed=42, device=device, status_cb=_update_status,
            is_baseline_convnext=True, epochs_scale=args.epochs_scale,
            use_compile=args.compile,
        )
        convnext_auc = float(cn_res["test_tta_auc"])
        convnext_acc = float(cn_res["test_tta_acc"])
        convnext_params = int(cn_res["params"])

    # Clean non-serializable arrays before saving report
    clean_seeds = [{k: v for k, v in r.items() if not k.startswith("_")} for r in seed_results]
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_commit = "unknown"
    final_report = {
        "dataset": ds.name,
        "arch": args.arch,
        "domain_rand": args.domain_rand,
        "phase": "done",
        "resolution": 224,
        "provenance": {
            "command": " ".join(sys.argv),
            "git_commit": git_commit,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "amp_dtype": clean_seeds[0].get("amp_dtype", "unknown"),
            "deterministic": bool(args.deterministic),
            "compile": bool(args.compile and not args.deterministic),
            "batch_size_cap": int(args.batch_size_cap),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "params_single": params_single,
        "params_ensemble": params_single * len(args.seeds),
        "compression_single_vs_medvitv2l": round(MEDVITV2L_PARAMS / max(params_single, 1), 1),
        "compression_ens_vs_medvitv2l": round(MEDVITV2L_PARAMS / max(params_single * len(args.seeds), 1), 1),
        "best_val_auc": round(max(r["best_val_auc"] for r in clean_seeds), 4),
        "test_single_auc": round(single_mean_auc, 4),
        "test_single_std": round(single_std_auc, 4),
        "test_single_acc": round(single_mean_acc, 2),
        "test_ensemble_auc": round(ens_auc, 4),
        "test_ensemble_acc": round(ens_acc, 2),
        "convnext_300k_auc": round(convnext_auc, 4) if convnext_auc is not None else None,
        "convnext_300k_acc": round(convnext_acc, 2) if convnext_acc is not None else None,
        "convnext_300k_params": convnext_params,
        "r50_224_auc": ref["r50_224_auc"],
        "off_best_auc": ref["off_best_auc"],
        "sota_auc": ref["sota_auc"],
        "sota_acc": ref["sota_acc"],
        "single_beats_r50_224": single_mean_auc > float(ref["r50_224_auc"]),
        "single_beats_off_best": single_mean_auc > float(ref["off_best_auc"]),
        "single_beats_medvitv2l": single_mean_auc >= float(ref["sota_auc"]),
        "ens_beats_medvitv2l": ens_auc >= float(ref["sota_auc"]),
        "delta_single_vs_sota": round(single_mean_auc - float(ref["sota_auc"]), 4),
        "delta_ens_vs_sota": round(ens_auc - float(ref["sota_auc"]), 4),
        "per_seed": clean_seeds,
        "updated_at": datetime.now(timezone.utc).strftime("%H:%M:%S"),
    }
    atomic_write_json(report_path, final_report)
    atomic_write_json(status_path, final_report)

    badge = "🏆 BEATS MEDVITV2-L!" if final_report["single_beats_medvitv2l"] else (
        "🔥 ENS BEATS MEDVITV2-L!" if final_report["ens_beats_medvitv2l"] else (
            "⭐ BEATS OFF. BEST!" if final_report["single_beats_off_best"] else "✅ DONE"
        )
    )
    print(
        f"{badge} [{ds.name:14s} | 224²] "
        f"Zenith Single({params_single//1000}K)={single_mean_auc:.4f}±{single_std_auc:.4f} (ACC {single_mean_acc:.2f}%) | "
        f"3-Seed Ens={ens_auc:.4f} (ACC {ens_acc:.2f}%) | "
        f"OffBest={ref['off_best_auc']:.3f} | MedViTV2-L(162.9M)={ref['sota_auc']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
