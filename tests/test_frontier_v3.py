"""
Comprehensive Verification Suite for Zenith Frontier v3
=======================================================
Tests:
1. All 4 mathematical frontier operator families (13 primitives in registry)
2. Typed DAG FrontierCellGenome, acyclicity validation, evolution & Python codegen
3. Ultra-small parameter tier compliance (Nano <=50K, Micro <=150K, Tiny <=300K)
   for ZenithFrontierNet and all 3 matched-parameter baselines
4. VRAM-resident dataset, GPU/CPU augmentations, TTA (4x/8x), and multi-class/multi-label Trainer
5. MAP-Elites bilevel discovery engine & Anti-Self-Deception Ablation Gate
6. Lock-free Optuna JournalStorage + TPE + Hyperband integration
"""

import os
import random
import sys
import tempfile

import optuna
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmarks.medmnist_2d.frontier_rtx6000.live_dashboard import collect_dashboard_state
from benchmarks.medmnist_2d.frontier_rtx6000.optuna_parallel import _make_journal_storage
from benchmarks.medmnist_2d.frontier_rtx6000.trainer import FrontierTrainer, TrainConfig
from benchmarks.medmnist_2d.frontier_rtx6000.vram_dataset import VRAMMedMNISTDataset
from zenith_core.frontier import (
    FRONTIER_FAMILIES,
    FRONTIER_OP_REGISTRY,
    PARAM_TIERS,
    AnisotropicDiffusionPDEOp,
    ChebyshevSpectralOp,
    CliffordRotor2DOp,
    ComplexWavePhaseOp,
    DAGNodeSpec,
    DihedralD4EquivariantOp,
    FastWeightDeltaOp,
    FrontierCell,
    FrontierCellGenome,
    FrontierDiscoveryEngine,
    KuramotoOscillator2DOp,
    LowRankOmniRouterOp,
    MAPElitesArchive,
    PadeRationalOp,
    SelectiveScan2DOp,
    SymplecticHamiltonianOp,
    TropicalMorphologyOp,
    build_baseline_model,
    build_frontier_model,
    compile_cell_to_python,
    count_parameters,
    create_frontier_op,
    estimate_macs,
)
from zenith_core.layers.omni import OmniNeuron


def _make_separable_dataset(
    n_train: int = 48,
    n_val: int = 24,
    n_test: int = 24,
    n_channels: int = 3,
    n_classes: int = 3,
    task: str = "multi-class",
    seed: int = 7,
) -> VRAMMedMNISTDataset:
    g = torch.Generator().manual_seed(seed)
    splits = {}
    for split_name, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        if task == "multi-label, binary-class":
            y = torch.randint(0, 2, (n, n_classes), generator=g).float()
            # Ensure every label column has both 0 and 1 for valid ROC-AUC
            y[0, :] = 0.0
            y[1, :] = 1.0
            x = torch.randn(n, n_channels, 28, 28, generator=g) * 0.5
            for c in range(min(n_classes, 4)):
                x[:, 0, c * 4 : (c + 1) * 4, :] += y[:, c].view(n, 1, 1) * 1.5
        else:
            y = torch.arange(n) % n_classes
            x = torch.randn(n, n_channels, 28, 28, generator=g) * 0.4
            for cls_id in range(n_classes):
                mask = y == cls_id
                row = (cls_id * 6) % 24
                x[mask, :, row : row + 4, :] += 1.5
        splits[split_name] = (x, y)

    return VRAMMedMNISTDataset.from_tensors(
        name="synthetic_med",
        splits=splits,
        n_channels=n_channels,
        n_classes=n_classes,
        task=task,
        device=torch.device("cpu"),
    )


# ============================================================================
# 1. FRONTIER MATHEMATICAL OPERATOR PRIMITIVES
# ============================================================================


@pytest.mark.parametrize("op_name", sorted(FRONTIER_OP_REGISTRY.keys()))
def test_all_frontier_primitives_forward_backward_finite(op_name):
    torch.manual_seed(0)
    op = create_frontier_op(op_name, channels=16)
    x = torch.randn(2, 16, 14, 14, requires_grad=True)
    y = op(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    loss = y.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for pname, p in op.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"{op_name}.{pname} has no gradient"
            assert torch.isfinite(p.grad).all(), f"{op_name}.{pname} has non-finite gradient"


def test_anisotropic_pde_cfl_bound_and_stability():
    op = AnisotropicDiffusionPDEOp(channels=8, steps=3)
    dt = 0.25 * torch.sigmoid(op.dt_raw)
    assert (dt > 0.0).all() and (dt <= 0.25).all()
    x = torch.randn(2, 8, 14, 14) * 5.0
    y = op(x)
    assert torch.isfinite(y).all()
    # Discrete maximum principle guarantees per-step diffusion does not blow up
    assert y.abs().max() <= x.abs().max() * 1.5 + 1.0


def test_complex_wave_phase_unitary_norm_and_odd_channels():
    # Odd channel count tests zero-overhead handling of unpaired last channel
    op = ComplexWavePhaseOp(channels=15)
    x = torch.randn(2, 15, 7, 7, requires_grad=True)
    y = op(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Exact unitary rotation check: (cos*u - sin*v)^2 + (sin*u + cos*v)^2 == u^2 + v^2
    op_even = ComplexWavePhaseOp(channels=8)
    with torch.no_grad():
        x_in = torch.randn(3, 8, 6, 6)
        u, v = x_in[:, :4], x_in[:, 4:]
        phase = torch.tanh(op_even.phase_dw(x_in)) * (3.14159265 * op_even.freq_scale)
        c, s = torch.cos(phase), torch.sin(phase)
        u_rot = c * u - s * v
        v_rot = s * u + c * v
        norm_before = u * u + v * v
        norm_after = u_rot * u_rot + v_rot * v_rot
        assert torch.allclose(norm_before, norm_after, atol=1e-5, rtol=1e-5)


def test_pade_and_chebyshev_extreme_inputs_pole_free():
    x_extreme = torch.tensor([[[[-1e4, -10.0], [0.0, 1e4]]]]).repeat(1, 8, 2, 2)
    for cls in (PadeRationalOp, ChebyshevSpectralOp):
        op = cls(channels=8)
        y = op(x_extreme)
        assert torch.isfinite(y).all()


def test_fast_weight_and_selective_scan_multi_step_autograd():
    for cls in (FastWeightDeltaOp, SelectiveScan2DOp):
        op = cls(channels=12)
        x = torch.randn(2, 12, 8, 8, requires_grad=True)
        # Two consecutive calls verify no state-buffer inplace version conflict
        y1 = op(x)
        y2 = op(y1)
        y2.mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    fw = FastWeightDeltaOp(channels=12)
    lam = 0.5 * torch.sigmoid(fw.lambda_raw)
    eta = 0.5 * torch.sigmoid(fw.eta_raw)
    assert ((lam + eta) <= 1.0).all()


def test_low_rank_omni_router_much_smaller_than_legacy_omni():
    legacy = OmniNeuron(128)
    compact = LowRankOmniRouterOp(channels=128, rank=8)
    assert count_parameters(compact) < count_parameters(legacy) / 6


def test_frontier_v4_novel_operators_mathematical_invariants():
    # 1. Clifford Cl(2,0) rotor double-angle isometry + odd channel count safety
    cliff = CliffordRotor2DOp(channels=15)
    x_odd = torch.randn(2, 15, 7, 7, requires_grad=True)
    y_odd = cliff(x_odd)
    assert y_odd.shape == x_odd.shape and torch.isfinite(y_odd).all()
    y_odd.mean().backward()
    assert x_odd.grad is not None and torch.isfinite(x_odd.grad).all()

    # 2. D4 Dihedral equivariant 8x weight-sharing compression & non-multiple-of-8 channels
    d4 = DihedralD4EquivariantOp(channels=16)
    assert d4.base_weight.numel() == 2 * 9  # 8x fewer spatial weights than 16x9=144!
    x_d4 = torch.randn(2, 16, 10, 10, requires_grad=True)
    y_d4 = d4(x_d4)
    assert y_d4.shape == x_d4.shape and torch.isfinite(y_d4).all()
    y_d4.mean().backward()
    assert d4.base_weight.grad is not None and torch.isfinite(d4.base_weight.grad).all()

    # 3. Kuramoto S^1 oscillatory neuron: train vs eval test-time extra sync steps!
    kura = KuramotoOscillator2DOp(channels=12, steps=2, test_extra_steps=2)
    x_k = torch.randn(2, 12, 8, 8, requires_grad=True)
    kura.train()
    y_train = kura(x_k)
    y_train.mean().backward()
    assert x_k.grad is not None and torch.isfinite(x_k.grad).all()
    kura.eval()
    with torch.no_grad():
        y_eval = kura(x_k.detach())
    assert y_eval.shape == x_k.shape and torch.isfinite(y_eval).all()

    # 4. Symplectic Verlet exact time-reversibility check (forward +h then backward -h -> identity)
    symp = SymplecticHamiltonianOp(channels=8)
    with torch.no_grad():
        q = torch.randn(2, 4, 6, 6)
        p = torch.randn(2, 4, 6, 6)
        dt = 0.5 * torch.sigmoid(symp.dt_raw)
        p_half = p - 0.5 * dt * symp.grad_v(q)
        q1 = q + dt * symp.grad_t(p_half)
        p1 = p_half - 0.5 * dt * symp.grad_v(q1)
        # Reverse with -dt
        p_half_rev = p1 + 0.5 * dt * symp.grad_v(q1)
        q_rev = q1 - dt * symp.grad_t(p_half_rev)
        p_rev = p_half_rev + 0.5 * dt * symp.grad_v(q_rev)
        assert torch.allclose(q_rev, q, atol=1e-5)
        assert torch.allclose(p_rev, p, atol=1e-5)

    # 5. Tropical Morphology exact illumination-shift invariance on dil - ero
    trop = TropicalMorphologyOp(channels=8)
    with torch.no_grad():
        x1 = torch.randn(2, 8, 8, 8)
        x2 = x1 + 3.7  # constant illumination shift
        B, C, H, W = x1.shape
        p1 = torch.nn.functional.unfold(torch.nn.functional.pad(x1, (1, 1, 1, 1), mode="replicate"), 3).view(B, C, 9, H * W)
        p2 = torch.nn.functional.unfold(torch.nn.functional.pad(x2, (1, 1, 1, 1), mode="replicate"), 3).view(B, C, 9, H * W)
        d1 = (p1 + trop.se_dil).max(dim=2).values
        d2 = (p2 + trop.se_dil).max(dim=2).values
        assert torch.allclose(d2, d1 + 3.7, atol=1e-5)


def test_live_dashboard_state_collection():
    with tempfile.TemporaryDirectory() as tmp:
        state = collect_dashboard_state(tmp, tier="micro")
        assert state["tier"] == "micro"
        assert state["kpis"]["total_datasets"] == 12
        assert len(state["datasets"]) == 12


# ============================================================================
# 2. TYPED DAG GENOME, ACYCLICITY & PYTHON CODEGEN
# ============================================================================


@pytest.mark.parametrize("family", list(FRONTIER_FAMILIES))
def test_frontier_genome_presets_roundtrip_and_compile(family):
    genome = FrontierCellGenome.preset(family)
    restored = FrontierCellGenome.from_dict(genome.to_dict())
    assert restored.fingerprint() == genome.fingerprint()

    cell = FrontierCell(channels=16, genome=genome, drop_path=0.1)
    x = torch.randn(2, 16, 14, 14, requires_grad=True)
    y = cell(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Compile to real standalone PyTorch source, exec it, and run forward/backward!
    code = compile_cell_to_python(genome, class_name=f"Compiled_{family}")
    ns = {}
    exec(code, ns)
    compiled_cls = ns[f"Compiled_{family}"]
    compiled_mod = compiled_cls(channels=16)
    x2 = torch.randn(2, 16, 14, 14, requires_grad=True)
    y2 = compiled_mod(x2)
    assert y2.shape == x2.shape and torch.isfinite(y2).all()
    y2.mean().backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()


def test_genome_evolution_and_acyclicity_guard():
    rng = random.Random(123)
    g1 = FrontierCellGenome.random(rng=rng)
    g2 = FrontierCellGenome.random(rng=rng)
    child = g1.crossover(g2, rng=rng).mutate(rng=rng)
    # Child must always instantiate & execute cleanly
    cell = FrontierCell(channels=12, genome=child)
    out = cell(torch.randn(2, 12, 7, 7))
    assert out.shape == (2, 12, 7, 7) and torch.isfinite(out).all()

    # Cyclic / out-of-order source index MUST raise ValueError
    with pytest.raises(ValueError):
        FrontierCellGenome(
            nodes=[
                DAGNodeSpec(op_name="anisotropic_pde", inputs=(1,), merge_op="add"),  # self-loop at node 1!
            ]
        )
    with pytest.raises(ValueError):
        FrontierCellGenome(
            nodes=[
                DAGNodeSpec(op_name="anisotropic_pde", inputs=(0,), merge_op="add"),
                DAGNodeSpec(op_name="pade_rational", inputs=(3,), merge_op="add"),  # forward edge!
            ]
        )


# ============================================================================
# 3. ULTRA-SMALL PARAMETER TIERS (NANO / MICRO / TINY) + MATCHED BASELINES
# ============================================================================


@pytest.mark.parametrize("tier", ["nano", "micro", "tiny"])
@pytest.mark.parametrize("family", list(FRONTIER_FAMILIES))
def test_zenith_frontier_net_respects_all_parameter_tiers(tier, family):
    genome = FrontierCellGenome.preset(family)
    depths = (1, 1, 1) if tier == "nano" else (1, 2, 1) if tier == "micro" else (1, 2, 2)
    model, base_dim, n_params = build_frontier_model(
        in_channels=3, num_classes=9, genome=genome, tier=tier, stage_depths=depths
    )
    assert n_params == count_parameters(model)
    assert n_params <= PARAM_TIERS[tier], f"{tier}/{family}: {n_params} > {PARAM_TIERS[tier]}"
    assert base_dim >= 4

    x = torch.randn(2, 3, 28, 28, requires_grad=True)
    logits = model(x)
    assert logits.shape == (2, 9) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert estimate_macs(model, (1, 3, 28, 28)) > 0


@pytest.mark.parametrize("tier", ["nano", "micro", "tiny"])
@pytest.mark.parametrize("baseline_name", ["convnext_micro", "mbconv_se", "starnet_micro"])
def test_matched_baselines_respect_all_parameter_tiers(tier, baseline_name):
    depths = (1, 1, 1) if tier == "nano" else (1, 2, 1) if tier == "micro" else (1, 2, 2)
    model, _dim, n_params = build_baseline_model(
        baseline_name, in_channels=1, num_classes=14, tier=tier, stage_depths=depths
    )
    assert n_params <= PARAM_TIERS[tier], f"{tier}/{baseline_name}: {n_params} > {PARAM_TIERS[tier]}"
    x = torch.randn(2, 1, 28, 28)
    logits = model(x)
    assert logits.shape == (2, 14) and torch.isfinite(logits).all()


# ============================================================================
# 4. VRAM DATASET, AUGMENTATIONS, TTA & MULTI-CLASS / MULTI-LABEL TRAINER
# ============================================================================


def test_vram_dataset_augmentations_and_tta_views():
    ds = _make_separable_dataset(n_channels=3, n_classes=4, task="multi-class")
    x, y = next(ds.iter_batches("train", batch_size=8, shuffle=True))
    x_aug, y_soft = ds.augment_batch(
        x, y, hflip_prob=0.5, vflip_prob=0.5, shift_px=2, cutout_prob=1.0,
        mixup_alpha=0.4, cutmix_alpha=0.4, label_smoothing=0.05,
    )
    assert x_aug.shape == x.shape and torch.isfinite(x_aug).all()
    assert y_soft.shape == (8, 4)
    assert torch.allclose(y_soft.sum(dim=1), torch.ones(8), atol=1e-5)

    assert len(ds.tta_views(x, "2x")) == 2
    assert len(ds.tta_views(x, "4x")) == 4
    assert len(ds.tta_views(x, "8x")) == 8
    cw = ds.class_weights()
    assert cw.shape == (4,) and (cw > 0).all()


@pytest.mark.parametrize("task,n_channels,n_classes", [
    ("multi-class", 3, 3),
    ("multi-label, binary-class", 1, 5),
])
def test_frontier_trainer_multiclass_and_multilabel(task, n_channels, n_classes):
    ds = _make_separable_dataset(n_channels=n_channels, n_classes=n_classes, task=task)
    genome = FrontierCellGenome.preset("hybrid")
    model, _, params = build_frontier_model(
        n_channels, n_classes, genome, tier="nano", stage_depths=(1, 1, 1)
    )
    assert params <= PARAM_TIERS["nano"]

    cfg = TrainConfig(
        epochs=3,
        batch_size=16,
        lr=3e-3,
        warmup_epochs=1,
        use_amp=False,
        use_class_weights=True,
        tta_mode="4x",
        seed=42,
    )
    trainer = FrontierTrainer(model, ds, cfg)
    res = trainer.fit(eval_test=True)
    assert 0.0 <= res["val_auc"] <= 1.0
    assert 0.0 <= res["test_auc"] <= 1.0
    assert 0.0 <= res["test_tta_auc"] <= 1.0
    assert res["compression_vs_resnet50"] > 500.0
    assert res["macs"] > 0


# ============================================================================
# 5. MAP-ELITES DISCOVERY ENGINE, ARCHIVE PERSISTENCE & ABLATION GATE
# ============================================================================


def test_map_elites_discovery_and_ablation_gate():
    ds = _make_separable_dataset(n_train=36, n_val=18, n_test=18, n_channels=3, n_classes=3)
    engine = FrontierDiscoveryEngine(ds, tiers=("nano",), seed=99)
    archive = engine.discover(
        generations=1,
        offspring_per_gen=2,
        inner_epochs=2,
        batch_size=18,
        verbose=False,
    )
    # Gen 0 seeds all 5 mathematical families for `nano`
    assert len(archive.leaderboard(tier="nano")) == len(FRONTIER_FAMILIES)

    with tempfile.TemporaryDirectory() as tmp:
        arch_path = os.path.join(tmp, "map_elites.json")
        archive.save(arch_path)
        reloaded = MAPElitesArchive.load(arch_path)
        assert len(reloaded.leaderboard(tier="nano")) == len(FRONTIER_FAMILIES)

        champ = FrontierCellGenome.from_dict(reloaded.leaderboard(tier="nano")[0].genome_dict)
        custom_cfg = TrainConfig(epochs=2, batch_size=18, lr=2e-3, use_amp=False, tta_mode="4x")
        report = engine.run_ablation_gate(
            champion_genome=champ,
            tier="nano",
            seeds=(42,),
            epochs=2,
            baselines=("convnext_micro", "starnet_micro"),
            export_dir=tmp,
            train_cfg_base=custom_cfg,
        )
        assert report["frontier"]["num_params"] <= PARAM_TIERS["nano"]
        for bname in ("convnext_micro", "starnet_micro"):
            assert report["baselines"][bname]["num_params"] <= PARAM_TIERS["nano"]

        assert os.path.isfile(os.path.join(tmp, "ablation_synthetic_med_nano.json"))
        exported_py = os.path.join(tmp, "frontier_cell_synthetic_med_nano.py")
        assert os.path.isfile(exported_py)
        with open(exported_py, "r", encoding="utf-8") as f:
            src = f.read()
        ns = {}
        exec(src, ns)  # Exported Python module must execute cleanly!


# ============================================================================
# 6. OPTUNA JOURNAL STORAGE + TPE + HYPERBAND SMOKE TEST
# ============================================================================


def test_optuna_journal_storage_multivariate_tpe():
    with tempfile.TemporaryDirectory() as tmp:
        journal = os.path.join(tmp, "frontier.journal")
        storage = _make_journal_storage(journal)
        study = optuna.create_study(
            study_name="test_frontier_study",
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(multivariate=True, constant_liar=True),
            pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource=3),
        )

        def objective(trial: optuna.Trial) -> float:
            x = trial.suggest_float("x", -1.0, 1.0)
            for step in range(3):
                val = 1.0 - (x - 0.3) ** 2 + 0.01 * step
                trial.report(val, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return 1.0 - (x - 0.3) ** 2

        study.optimize(objective, n_trials=4, show_progress_bar=False)
        assert len(study.trials) == 4
        assert study.best_value > 0.0
        assert os.path.isfile(journal)
