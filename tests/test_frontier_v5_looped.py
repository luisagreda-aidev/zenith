"""
Comprehensive Verification Suite for Zenith Frontier v5
(Looped Recurrent-Depth Frontier Cells + Deep Supervision + Adaptive Entropy Halting)
"""

import os
import sys
import tempfile

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmarks.medmnist_2d.frontier_rtx6000.race_v5_vs_v4 import run_v5_head_to_head
from benchmarks.medmnist_2d.frontier_rtx6000.trainer import FrontierTrainer, TrainConfig
from benchmarks.medmnist_2d.frontier_rtx6000.vram_dataset import VRAMMedMNISTDataset
from zenith_core.frontier import (
    FRONTIER_FAMILIES,
    PARAM_TIERS,
    FrontierCellGenome,
    LoopedFrontierStage,
    build_looped_frontier_model,
    compare_looped_vs_unrolled_capacity,
    compute_deep_supervision_loss,
    count_parameters,
)


def _make_synthetic_dataset(
    n_channels: int = 3,
    n_classes: int = 4,
    task: str = "multi-class",
    seed: int = 11,
) -> VRAMMedMNISTDataset:
    g = torch.Generator().manual_seed(seed)
    splits = {}
    for split_name, n in (("train", 40), ("val", 20), ("test", 20)):
        if task == "multi-label, binary-class":
            y = torch.randint(0, 2, (n, n_classes), generator=g).float()
            y[0, :] = 0.0
            y[1, :] = 1.0
            x = torch.randn(n, n_channels, 28, 28, generator=g) * 0.5
            for c in range(min(n_classes, 4)):
                x[:, 0, c * 4 : (c + 1) * 4, :] += y[:, c].view(n, 1, 1) * 1.4
        else:
            y = torch.arange(n) % n_classes
            x = torch.randn(n, n_channels, 28, 28, generator=g) * 0.4
            for cls_id in range(n_classes):
                mask = y == cls_id
                row = (cls_id * 5) % 24
                x[mask, :, row : row + 4, :] += 1.5
        splits[split_name] = (x, y)
    return VRAMMedMNISTDataset.from_tensors(
        name="dermamnist",
        splits=splits,
        n_channels=n_channels,
        n_classes=n_classes,
        task=task,
        device=torch.device("cpu"),
    )


def test_looped_stage_unconditional_boundedness_20_loops():
    """Matches Lean 4 `looped_trajectory_bounded_all_K`: zero blow-up even at K=20 loops."""
    genome = FrontierCellGenome.preset("hybrid")
    stage = LoopedFrontierStage(channels=16, genome=genome, num_loops=4, max_loops=8, bound_scale=4.0)
    x0 = torch.randn(2, 16, 14, 14).clamp(-4.0, 4.0)
    with torch.no_grad():
        h_final, traj = stage(x0, loops=20, return_trajectory=True)
    assert len(traj) == 20
    assert torch.isfinite(h_final).all()
    for hk in traj:
        assert hk.abs().max() <= 4.0001


def test_anchored_banach_contraction_empirical():
    """Matches Lean 4 `looped_banach_geometric_decay`: anchored 1-Lipschitz loop contracts geometrically."""
    torch.manual_seed(0)
    x0 = torch.randn(4, 8, 7, 7)
    h = torch.randn(4, 8, 7, 7) * 3.0
    g = torch.randn(4, 8, 7, 7) * 3.0
    alpha, beta = 0.6, 0.3
    rho = 1.0 - alpha * beta  # 0.82 < 1
    d0 = (h - g).abs().max().item()

    for k in range(1, 10):
        # 1-Lipschitz map f(z) = tanh(z)
        h = (1.0 - alpha) * h + alpha * torch.tanh((1.0 - beta) * h + beta * x0)
        g = (1.0 - alpha) * g + alpha * torch.tanh((1.0 - beta) * g + beta * x0)
        dk = (h - g).abs().max().item()
        assert dk <= (rho ** k) * d0 + 1e-6


def test_deep_supervision_convex_loss_bounds():
    """Matches Lean 4 `deep_supervision_convex_bound`: weighted loop loss lies in [min, max]."""
    torch.manual_seed(1)
    y = F.one_hot(torch.tensor([0, 1, 2, 3]), num_classes=4).float()
    loop_logits = [torch.randn(4, 4, requires_grad=True) for _ in range(5)]

    def ce_soft(logits, target):
        return -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

    indiv = [ce_soft(lt, y).item() for lt in loop_logits]
    deep_loss = compute_deep_supervision_loss(loop_logits, y, ce_soft, decay_power=1.5)
    assert min(indiv) - 1e-5 <= deep_loss.item() <= max(indiv) + 1e-5
    deep_loss.backward()
    for lt in loop_logits:
        assert lt.grad is not None and torch.isfinite(lt.grad).all()


@pytest.mark.parametrize("tier", ["nano", "micro", "tiny"])
@pytest.mark.parametrize("family", list(FRONTIER_FAMILIES))
def test_looped_frontier_net_respects_all_tiers_and_deeper_than_v4(tier, family):
    genome = FrontierCellGenome.preset(family)
    loops = (2, 2, 3) if tier == "nano" else (2, 3, 4) if tier == "micro" else (2, 4, 5)
    model, dim, params = build_looped_frontier_model(
        in_channels=3, num_classes=9, genome=genome, tier=tier, stage_loops=loops
    )
    assert params == count_parameters(model)
    assert params <= PARAM_TIERS[tier], f"{tier}/{family}: {params} > {PARAM_TIERS[tier]}"
    assert dim >= 4

    cap = compare_looped_vs_unrolled_capacity(genome, tier=tier)
    assert cap["depth_multiplier_eval"] >= 2.0
    assert cap["v5_looped"]["base_dim"] >= cap["v4_unrolled"]["base_dim"]

    x = torch.randn(2, 3, 28, 28, requires_grad=True)
    model.train()
    final_logits, loop_logits, halt_steps = model.forward_with_loops(x)
    assert final_logits.shape == (2, 9)
    assert len(loop_logits) == loops[2]
    assert (halt_steps == loops[2]).all()

    loss = sum(lt.pow(2).mean() for lt in loop_logits)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for pname, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {pname}"


def test_test_time_extra_loops_and_entropy_halting():
    genome = FrontierCellGenome.preset("geometric")
    model, _, _ = build_looped_frontier_model(
        in_channels=3,
        num_classes=4,
        genome=genome,
        tier="nano",
        stage_loops=(1, 2, 3),
        test_extra_loops=3,
        halt_entropy_threshold=0.99,  # High threshold forces early halt after loop 2
    )
    x = torch.randn(4, 3, 28, 28)

    # Eval with early halting stops early (<= 2 loops out of 6)
    model.eval()
    with torch.no_grad():
        logits_halt, loop_list, halt_steps = model.forward_with_loops(x)
    assert logits_halt.shape == (4, 4) and torch.isfinite(logits_halt).all()
    assert len(loop_list) < 6
    assert (halt_steps <= 3).all()

    # Eval without halting runs full K_train + test_extra_loops = 6 loops with tail ensemble
    model.halt_entropy_threshold = 0.0
    with torch.no_grad():
        logits_full, loop_list_full, _ = model.forward_with_loops(x)
    assert len(loop_list_full) == 6
    assert torch.isfinite(logits_full).all()


@pytest.mark.parametrize("task,n_channels,n_classes", [
    ("multi-class", 3, 4),
    ("multi-label, binary-class", 1, 5),
])
def test_frontier_trainer_automatic_deep_supervision(task, n_channels, n_classes):
    ds = _make_synthetic_dataset(n_channels=n_channels, n_classes=n_classes, task=task)
    genome = FrontierCellGenome.preset("oscillatory")
    model, _, params = build_looped_frontier_model(
        n_channels,
        n_classes,
        genome,
        tier="nano",
        stage_loops=(1, 2, 3),
        test_extra_loops=1,
        is_multilabel=(task == "multi-label, binary-class"),
    )
    assert params <= PARAM_TIERS["nano"]

    cfg = TrainConfig(
        epochs=3,
        batch_size=16,
        lr=3e-3,
        warmup_epochs=1,
        use_amp=False,
        tta_mode="auto",
        seed=42,
    )
    trainer = FrontierTrainer(model, ds, cfg)
    res = trainer.fit(eval_test=True)
    assert 0.0 <= res["val_auc"] <= 1.0
    assert 0.0 <= res["test_auc"] <= 1.0
    assert 0.0 <= res["test_tta_auc"] <= 1.0
    assert res["selected_tta_mode"] in ("2x", "4x", "8x", "d4_8x")


def test_race_v5_vs_v4_head_to_head_smoke():
    ds = _make_synthetic_dataset(n_channels=3, n_classes=4, task="multi-class")
    genome = FrontierCellGenome.preset("hybrid")
    fake_v4_report = {
        "frontier": {"test_tta_auc_mean": 0.85},
        "baselines": {"convnext_micro": {"test_tta_auc_mean": 0.82}},
    }
    with tempfile.TemporaryDirectory() as tmp:
        out = run_v5_head_to_head(
            dataset=ds,
            genome=genome,
            tier="nano",
            stage_loops=(1, 2, 3),
            test_extra_loops=1,
            seeds=(42,),
            epochs=2,
            train_cfg_overrides={"batch_size": 16, "lr": 3e-3},
            v4_ablation_report=fake_v4_report,
            output_dir=tmp,
        )
        assert out["v5_looped"]["num_params"] <= PARAM_TIERS["nano"]
        assert out["delta_v5_vs_v4"] is not None
        assert out["official_medmnist_best"] is not None
        assert out["literature_sota_2025"] is not None
        assert os.path.isfile(os.path.join(tmp, "v5_vs_v4_race_dermamnist_nano.json"))
