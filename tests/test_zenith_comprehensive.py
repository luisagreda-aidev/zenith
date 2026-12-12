"""
Comprehensive pytest verification suite for Project ZENITH.
Directly verifies every bug fix from the full audit plus mathematical invariants.
"""

import importlib.util
import json
import os
import sys

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from zenith_core import (
    Charbonnier,
    OmniNeuron,
    SafeExp,
    Sinc,
    Swish,
    ZenithKANLayer,
    ZenithTelemetry,
    safe_div,
)
from zenith_core.experimental import (
    BenchmarkSuite,
    NASGenerator,
    NeuronLaboratory,
    NeuronRegistry,
)
from zenith_core.experimental.generators.genetic_generator import CompiledNeuron, NeuronGenome
from zenith_core.experimental.meta_architecture import (
    AdaptiveDepthBlock,
    AdaptiveResidualBlock,
    AttentionNeuron,
    CapsuleNeuron,
    DynamicDenseBlock,
    EvolutionaryArchitectureSearch,
    FractalBlock,
    HyperNeuron,
    LiquidNeuron,
    MemoryNeuron,
    MetaArchitectureGenerator,
    NeuralODEBlock,
    QuantumSuperpositionBlock,
    RecursiveNeuron,
)
from zenith_core.experimental.meta_architecture.meta_neurons import safe_group_norm
from benchmarks.medmnist_2d.main import ZenithTrainer
from benchmarks.medmnist_2d.models import ZenithNet2D
from benchmarks.medmnist_2d.sota_benchmark import SOTATrainer
from orchestrator import ZenithOrchestrator
from orchestrator.auto_commit import default_repo_path


# ============================================================================
# 1. CORE ACTIVATIONS & MATH INVARIANTS
# ============================================================================


def test_sinc_exact_gradient_at_zero():
    x = torch.tensor([-1.0, -1e-7, 0.0, 1e-7, 1.0], requires_grad=True)
    y = Sinc()(x)
    assert torch.isfinite(y).all()
    assert torch.isclose(y[2], torch.tensor(1.0))
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert torch.isclose(x.grad[2], torch.tensor(0.0), atol=1e-6)


def test_safe_div_never_divides_by_zero():
    eps = 1e-6
    x = torch.tensor([1.0, -2.0, 3.0, 4.0], requires_grad=True)
    # Includes the exact old singularity y = -eps!
    y = torch.tensor([-eps, 0.0, eps, -1.0], requires_grad=True)
    out = safe_div(x, y, eps=eps)
    assert torch.isfinite(out).all()
    assert (out.abs() <= x.abs() / eps + 1e-3).all()
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(y.grad).all()


def test_charbonnier_bounds_and_lipschitz_grad():
    eps = 1e-2
    x = torch.linspace(-5.0, 5.0, 101, requires_grad=True)
    act = Charbonnier(epsilon=eps)
    y = act(x)
    assert (y >= eps).all()
    assert (y >= x.abs()).all()
    assert (y <= x.abs() + eps + 1e-6).all()
    assert torch.allclose(act(-x), y, atol=1e-6)
    y.sum().backward()
    assert (x.grad.abs() < 1.0).all()


def test_safe_exp_and_swish():
    x = torch.tensor([-1e6, 0.0, 1e6], requires_grad=True)
    y = SafeExp(-10.0, 10.0)(x)
    assert torch.isfinite(y).all()
    assert (y > 0).all()
    assert torch.isfinite(Swish()(torch.tensor([-5.0, 0.0, 5.0]))).all()


# ============================================================================
# 2. OMNINEURON & KAN
# ============================================================================


def test_omni_neuron_genuinely_input_dependent_and_multidim():
    omni = OmniNeuron(8, temperature=0.3)

    # Different inputs MUST produce different routing weights (fixes GroupNorm collapse!)
    x1 = torch.randn(4, 8, 14, 14)
    x2 = x1 + 3.5
    w1 = omni._compute_weights(x1)
    w2 = omni._compute_weights(x2)
    assert torch.allclose(w1.sum(dim=-1), torch.ones(4, 8), atol=1e-5)
    assert not torch.allclose(w1, w2, atol=1e-4), "Router weights collapsed to constant!"

    # Supports 2D, 3D, 4D, 5D without collapsing 2D or crashing get_personality
    for shape in [(4, 8), (4, 8, 12), (4, 8, 1, 1), (4, 8, 8, 8), (2, 8, 4, 4, 4)]:
        t = torch.randn(*shape, requires_grad=True)
        out = omni(t)
        assert out.shape == shape
        assert torch.isfinite(out).all()
        p = omni.get_personality(t)
        assert p.shape == (3,)
        assert abs(float(p.sum()) - 1.0) < 1e-4

    # 2D inputs must NOT be annihilated to identical bias across samples
    t2d = torch.tensor([[1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 0.1, 4.0],
                        [-4.0, 0.1, 2.0, -3.0, -0.5, 1.0, -2.0, -1.0]])
    out2d = omni(t2d)
    assert not torch.allclose(out2d[0], out2d[1], atol=1e-4)


def test_kan_partition_of_unity_multidim_and_update_grid():
    kan = ZenithKANLayer(in_features=6, out_features=4, grid_size=5, spline_order=3)

    # Partition of unity inside [-1, 1]
    x_in = torch.linspace(-0.99, 0.99, 25).unsqueeze(1).expand(25, 6)
    bases = kan.b_splines(x_in)
    assert bases.shape == (25, 6, 8)  # G + K = 5 + 3 = 8
    assert (bases >= -1e-6).all()
    assert torch.allclose(bases.sum(dim=-1), torch.ones(25, 6), atol=1e-4)

    # Arbitrary leading batch dims (3D)
    x_3d = torch.randn(2, 5, 6, requires_grad=True)
    y_3d = kan(x_3d)
    assert y_3d.shape == (2, 5, 4)
    y_3d.sum().backward()
    assert kan.base_weight.grad is not None
    assert kan.spline_weight.grad is not None
    assert kan.spline_scaler.grad is not None

    # update_grid adapts knots without NaNs
    x_shifted = torch.randn(32, 6) * 3.0 + 5.0
    kan.update_grid(x_shifted)
    y_after = kan(x_shifted)
    assert torch.isfinite(y_after).all()


def test_telemetry_jsonl_and_nan_guard(tmp_path):
    tel = ZenithTelemetry("unit_test", log_dir=str(tmp_path))
    assert tel.log_file.endswith(".jsonl")
    assert tel.log(1, 0.8, 60.0, lr=1e-3) is True
    assert tel.log(2, float("nan"), 100.0, lr=1e-3) is False
    assert tel.log(3, 0.4, 75.0, lr=5e-4) is True

    rows = tel.read_logs()
    assert len(rows) == 3
    assert rows[1]["loss"] is None
    assert rows[1]["valid_metrics"] is False
    assert "sota_candidate" not in rows[1]
    assert rows[2]["sota_candidate"] is True


# ============================================================================
# 3. BENCHMARKS: ONECYCLELR, BATCH_SIZE=1, TEST EVAL & CHESTMNIST MULTI-LABEL
# ============================================================================


def test_zenith_trainer_runs_past_epoch_10_without_onecycle_crash():
    x = torch.randn(9, 3, 28, 28)  # 9 samples with batch_size=4 -> last batch size 1!
    y = torch.randint(0, 5, (9, 1))
    loaders = {
        "train": DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False),
        "val": DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False),
        "test": DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False),
    }
    trainer = ZenithTrainer(
        dataset="synthetic",
        batch_size=4,
        lr=1e-3,
        device=torch.device("cpu"),
        epochs=12,
        loaders=loaders,
        n_channels=3,
        n_classes=5,
        task="multi-class",
    )
    for _ in range(12):
        loss = trainer.run_epoch()
        assert torch.isfinite(torch.tensor(loss))
    test_acc = trainer.evaluate("test")
    assert 0.0 <= test_acc <= 100.0


def test_sota_trainer_multilabel_chestmnist_and_batch_size_one():
    # 7 samples, batch_size=3 -> last batch has size 1; 14 binary labels (ChestMNIST format)
    x = torch.randn(7, 1, 28, 28)
    y = torch.randint(0, 2, (7, 14)).float()
    # Ensure at least one class has both 0 and 1
    y[0, 0] = 0.0
    y[1, 0] = 1.0
    loaders = {
        "train": DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False),
        "val": DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False),
        "test": DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False),
    }
    model = ZenithNet2D(in_channels=1, num_classes=14, base_dim=8)
    trainer = SOTATrainer(
        dataset="chestmnist",
        batch_size=3,
        lr=1e-3,
        device=torch.device("cpu"),
        model=model,
        epochs=2,
        loaders=loaders,
        n_channels=1,
        n_classes=14,
        task="multi-label, binary-class",
    )
    loss = trainer.run_epoch()
    assert torch.isfinite(torch.tensor(loss))
    val_acc, val_auc = trainer.evaluate("val")
    test_acc, test_auc = trainer.evaluate("test")
    assert 0.0 <= val_acc <= 100.0 and 0.0 <= val_auc <= 1.0
    assert 0.0 <= test_acc <= 100.0 and 0.0 <= test_auc <= 1.0


# ============================================================================
# 4. EXPERIMENTAL LAB: GENETIC, NAS (ALL 4), BENCHMARK SUITE, REGISTRY, CODEGEN
# ============================================================================


def test_genetic_compiled_neuron_all_dims_and_prune():
    genome = NeuronGenome(max_depth=3)
    genome.root.prune_to_depth(2)
    assert genome.root.get_depth() <= 2

    neuron = CompiledNeuron(genome, num_channels=8)
    for shape in [(4, 8), (4, 8, 10), (4, 8, 8, 8), (2, 8, 3, 4, 4)]:
        x = torch.randn(*shape)
        y = neuron(x)
        assert y.shape == shape
        assert torch.isfinite(y).all()


@pytest.mark.parametrize("strategy", ["darts", "enas", "random", "bayesian"])
def test_nas_all_strategies_rgb_custom_classes(strategy):
    # RGB 3-channel images with 4 classes (previously crashed hardcoded 1-ch / 10-class NAS!)
    x_tr = torch.randn(17, 3, 12, 12)  # 17 % 8 == 1 tests batch_size=1!
    y_tr = torch.randint(0, 4, (17, 1))
    x_va = torch.randn(9, 3, 12, 12)
    y_va = torch.randint(0, 4, (9, 1))
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=8, shuffle=False)
    va_loader = DataLoader(TensorDataset(x_va, y_va), batch_size=8, shuffle=False)

    nas = NASGenerator(num_channels=8, strategy=strategy, device="cpu")
    arch = nas.search(tr_loader, va_loader, epochs=2, verbose=False)
    assert arch["type"] == strategy

    best_op = nas.get_best_operation(num_channels=8)
    y4d = best_op(torch.randn(2, 8, 8, 8))
    y2d = best_op(torch.randn(2, 8))
    assert y4d.shape == (2, 8, 8, 8) and torch.isfinite(y4d).all()
    assert y2d.shape == (2, 8) and torch.isfinite(y2d).all()


def test_benchmark_suite_bounds_and_export(tmp_path):
    suite = BenchmarkSuite(device="cpu")
    results = suite.run_all(OmniNeuron(8), verbose=False)
    for k, v in results.items():
        if k == "aggregate_score":
            assert 0.0 <= v <= 100.0
        else:
            assert v["status"] != "ERROR", f"{k}: {v}"
            assert 0.0 <= v["score"] <= 100.0

    out_json = tmp_path / "results.json"
    suite.export_results(str(out_json))
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert "aggregate_score" in loaded


def test_registry_sync_submetric_search_and_safe_export(tmp_path):
    reg = NeuronRegistry(registry_dir=str(tmp_path / "reg"))
    nid1 = reg.register(
        name="../unsafe:name/v1",
        formula="swish(x)",
        source="genetic",
        metrics={"aggregate_score": 60.0, "gradient_health": {"score": 70.0}},
        neuron_module=nn.SiLU(),
    )
    # Re-register same formula with improved score -> must sync disk & leaderboard
    nid2 = reg.register(
        name="../unsafe:name/v1",
        formula="swish(x)",
        source="genetic",
        metrics={"aggregate_score": 88.0, "gradient_health": {"score": 92.0}},
        neuron_module=nn.SiLU(),
    )
    assert nid1 == nid2
    assert reg.get_leaderboard()["top_neurons"][0]["score"] == 88.0

    sub_matches = reg.search(metric_name="gradient_health", min_score=90.0)
    assert len(sub_matches) == 1

    export_dir = tmp_path / "exported"
    reg.export_neuron(nid1, str(export_dir))
    exported_files = list(export_dir.iterdir())
    assert any(p.suffix == ".json" for p in exported_files)
    assert all(p.parent == export_dir for p in exported_files)


def test_neuron_lab_real_code_integration_and_hybrid(tmp_path):
    lab = NeuronLaboratory(registry_dir=str(tmp_path / "lab"), device="cpu", verbose=False)
    x_tr = torch.randn(16, 3, 12, 12)
    y_tr = torch.randint(0, 3, (16,))
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=8)

    hybrid = lab.discover_hybrid(
        train_loader=loader,
        val_loader=loader,
        genetic_generations=1,
        nas_epochs=1,
        population_size=3,
        max_depth=2,
        nas_strategy="darts",
        num_channels=8,
        auto_register=True,
    )
    assert len(lab.experiment_history) == 1
    nid = hybrid["best_result"]["neuron_id"]

    # Export and dynamically execute the compiled PyTorch module (NOT a placeholder!)
    out_py = tmp_path / "compiled_neuron.py"
    lab.integrate_to_core(nid, str(out_py))
    src = out_py.read_text(encoding="utf-8")
    assert "TODO" not in src and "placeholder" not in src

    spec = importlib.util.spec_from_file_location("compiled_neuron_mod", str(out_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = [v for v in vars(mod).values() if isinstance(v, type) and issubclass(v, nn.Module) and v is not nn.Module][0]
    inst = cls(num_channels=8)
    y = inst(torch.randn(2, 8, 8, 8))
    assert y.shape == (2, 8, 8, 8) and torch.isfinite(y).all()

    plot_path = tmp_path / "progress.png"
    lab.plot_experiment_history(save_path=str(plot_path))
    assert plot_path.exists()


# ============================================================================
# 5. META-ARCHITECTURE
# ============================================================================


def test_safe_group_norm_all_channel_counts():
    for c in [1, 2, 3, 4, 6, 7, 14, 16, 32, 64]:
        gn = safe_group_norm(c)
        x = torch.randn(2, c, 4, 4)
        assert gn(x).shape == x.shape


def test_liquid_neuron_varying_batch_sizes_and_checkpoint_reload(tmp_path):
    liquid = LiquidNeuron(num_channels=8)
    opt = torch.optim.Adam(liquid.parameters(), lr=1e-2)
    for bs in [8, 3, 1, 5]:
        opt.zero_grad()
        x = torch.randn(bs, 8, 6, 6)
        y = liquid(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        y.pow(2).mean().backward()
        opt.step()
        assert liquid.state.shape == (1, 8)
        assert (liquid.state.abs() <= 1.0 + 1e-5).all()

    # Save and load into fresh instance (used to crash on shape mismatch!)
    ckpt = tmp_path / "liquid.pt"
    torch.save(liquid.state_dict(), ckpt)
    fresh = LiquidNeuron(num_channels=8)
    fresh.load_state_dict(torch.load(ckpt, weights_only=True))


def test_memory_neuron_multi_step_backward_and_head_gradients():
    mem = MemoryNeuron(num_channels=8, memory_size=16, memory_dim=8)
    opt = torch.optim.Adam(mem.parameters(), lr=1e-2)

    # Previously crashed on step 2 with "Trying to backward through the graph a second time"!
    for _ in range(3):
        opt.zero_grad()
        x = torch.randn(4, 8, 6, 6)
        y = mem(x)
        assert y.shape == x.shape
        loss = y.pow(2).mean()
        loss.backward()
        assert mem.write_head.weight.grad is not None and mem.write_head.weight.grad.abs().sum() > 0
        assert mem.erase_head.weight.grad is not None
        opt.step()

    # In eval() mode, memory must NOT mutate
    mem.eval()
    before = mem.memory.clone()
    with torch.no_grad():
        _ = mem(torch.randn(2, 8, 6, 6))
    assert torch.equal(mem.memory, before)


def test_capsule_hyper_attention_recursive_neurons():
    x = torch.randn(2, 16, 6, 6)
    for mod in [
        HyperNeuron(16),
        AttentionNeuron(16, num_heads=4),
        RecursiveNeuron(16, max_depth=2),
        CapsuleNeuron(16, capsule_dim=4, num_iterations=3),
    ]:
        y = mod(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()

    # Capsule squash norm strictly < 1
    s = torch.randn(10, 4) * 5.0
    v = CapsuleNeuron.squash(s)
    assert (v.norm(dim=-1) < 1.0).all()


def test_meta_blocks_gradients_and_eval_collapse():
    x = torch.randn(3, 16, 6, 6)

    # AdaptiveDepthBlock: STE must provide NON-ZERO gradients to depth_controller and threshold!
    adb = AdaptiveDepthBlock(16, max_depth=3)
    y_adb = adb(x)
    y_adb.pow(2).mean().backward()
    assert adb.threshold.grad is not None and adb.threshold.grad.abs().item() > 0
    dc_grads = sum(p.grad.abs().sum().item() for p in adb.depth_controller.parameters() if p.grad is not None)
    assert dc_grads > 0

    # QuantumSuperpositionBlock inside nn.Sequential must honor model.eval()
    q_block = QuantumSuperpositionBlock(16, num_architectures=4)
    seq = nn.Sequential(q_block)
    seq.train()
    y_train = seq(x)
    seq.eval()
    y_eval = seq(x)
    assert y_train.shape == x.shape and y_eval.shape == x.shape
    assert not torch.allclose(y_train, y_eval, atol=1e-5)

    # DynamicDenseBlock: zero dead parameters (all pruning_controller weights receive grads)
    ddb = DynamicDenseBlock(16, growth_rate=8, num_layers=3)
    ddb(x).pow(2).mean().backward()
    for p in ddb.pruning_controller.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0

    for blk in [AdaptiveResidualBlock(16), NeuralODEBlock(16), FractalBlock(16)]:
        y = blk(x)
        assert y.shape == x.shape and torch.isfinite(y).all()


@pytest.mark.parametrize("arch_type", ["hybrid", "deep", "wide", "fractal", "quantum"])
def test_meta_architecture_generator_all_types_and_export(arch_type, tmp_path):
    gen = MetaArchitectureGenerator(
        input_channels=3, num_classes=4, base_channels=16, max_depth=8, device="cpu"
    )
    gen.generate_architecture(architecture_type=arch_type, complexity="low")
    summary = gen.get_architecture_summary()
    assert summary["architecture_type"] == arch_type

    x = torch.randn(3, 3, 16, 16)
    y = gen(x)
    assert y.shape == (3, 4) and torch.isfinite(y).all()
    y.sum().backward()

    # Export and reload FULL state_dict (including stem!)
    ckpt = tmp_path / f"{arch_type}.pt"
    gen.export_architecture(str(ckpt))
    reloaded = MetaArchitectureGenerator(
        input_channels=3, num_classes=4, base_channels=16, max_depth=8, device="cpu"
    )
    reloaded.generate_architecture(architecture_type=arch_type, complexity="low")
    data = torch.load(ckpt, weights_only=True)
    reloaded.load_state_dict(data["state_dict"])
    gen.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(gen(x), reloaded(x), atol=1e-5)


def test_evolutionary_architecture_search_returns_valid_best():
    x_tr = torch.randn(8, 3, 12, 12)
    y_tr = torch.randint(0, 3, (8,))
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=4)

    search = EvolutionaryArchitectureSearch(
        population_size=2, generations=2, base_channels=8, device="cpu"
    )
    search.initialize_population(input_channels=3, num_classes=3)
    best = search.evolve(loader, loader, verbose=False, eval_epochs=1)
    assert isinstance(best, MetaArchitectureGenerator)
    assert best(torch.randn(2, 3, 12, 12)).shape == (2, 3)


# ============================================================================
# 6. ORCHESTRATOR
# ============================================================================


def test_orchestrator_public_api_and_dynamic_path():
    repo = default_repo_path()
    assert os.path.isdir(repo)
    assert os.path.isdir(os.path.join(repo, "zenith_core"))
    orch = ZenithOrchestrator(auto_commit=False, auto_push=False)
    res = orch.run_command([sys.executable, "-c", "print('zenith_ok')"])
    assert res["success"] is True
    assert "zenith_ok" in res["stdout"]
