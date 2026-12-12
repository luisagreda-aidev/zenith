#!/usr/bin/env python3
"""
🧪 ZENITH EXPERIMENTAL LABORATORY - TEST SUITE (SIN FALSOS POSITIVOS)
"""

import os
import sys
import tempfile
import time
import traceback

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def print_header(title):
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_test(test_name, status, details=""):
    color = "\033[92m" if status in ("PASS", "SKIP") else "\033[91m"
    reset = "\033[0m"
    symbol = "✓" if status in ("PASS", "SKIP") else "✗"
    print(f"{color}[{symbol}]{reset} {test_name:<50} {status}")
    if details:
        print(f"    {details}")


def test_1_imports():
    print_header("TEST 1: IMPORTS Y DEPENDENCIAS")
    tests = []

    try:
        tests.append(("PyTorch", "PASS", f"v{torch.__version__}"))
    except Exception as e:
        tests.append(("PyTorch", "FAIL", str(e)))

    if torch.cuda.is_available():
        tests.append(("CUDA", "PASS", torch.cuda.get_device_name(0)))
    else:
        tests.append(("CUDA", "SKIP", "Running on CPU"))

    for label, stmt in [
        ("NeuronLaboratory", "from zenith_core.experimental import NeuronLaboratory"),
        ("GeneticNeuronGenerator", "from zenith_core.experimental.generators import GeneticNeuronGenerator"),
        ("NASGenerator", "from zenith_core.experimental.generators import NASGenerator"),
        ("BenchmarkSuite", "from zenith_core.experimental.evaluators import BenchmarkSuite"),
        ("NeuronRegistry", "from zenith_core.experimental.registry import NeuronRegistry"),
        ("MetaArchitectureGenerator", "from zenith_core.experimental.meta_architecture import MetaArchitectureGenerator"),
    ]:
        try:
            exec(stmt, {})
            tests.append((label, "PASS", ""))
        except Exception as e:
            tests.append((label, "FAIL", str(e)))

    for test_name, status, details in tests:
        print_test(test_name, status, details)

    assert all(status != "FAIL" for _, status, _ in tests)


def test_2_genetic_generator():
    print_header("TEST 2: GENERADOR GENÉTICO")
    from zenith_core.experimental.generators import GeneticNeuronGenerator
    from zenith_core.experimental.generators.genetic_generator import CompiledNeuron

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = GeneticNeuronGenerator(population_size=6, max_depth=3, device=device)
    generator.initialize_population()
    assert len(generator.population) == 6

    fitness = generator.evaluate_fitness(generator.population[0], quick=True)
    assert 0.0 <= fitness <= 100.0

    generator.evolve(generations=2, verbose=False)
    best_neuron = generator.get_best_neuron(num_channels=16)
    assert isinstance(best_neuron, CompiledNeuron)

    x = torch.randn(4, 16, 16, 16, device=device)
    y = best_neuron(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_3_nas_generator():
    print_header("TEST 3: NAS GENERATOR")
    from zenith_core.experimental.generators import NASGenerator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = NASGenerator(num_channels=16, strategy="random", device=device)

    x_train = torch.randn(32, 3, 16, 16)
    y_train = torch.randint(0, 4, (32,))
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=16, shuffle=True)

    x_val = torch.randn(16, 3, 16, 16)
    y_val = torch.randint(0, 4, (16,))
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=16, shuffle=False)

    best_arch = generator.search(train_loader, val_loader, epochs=2, verbose=False)
    assert best_arch is not None

    best_op = generator.get_best_operation(num_channels=16)
    x = torch.randn(4, 16, 16, 16, device=device)
    y = best_op(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_4_benchmark_suite():
    print_header("TEST 4: BENCHMARK SUITE")
    from zenith_core.experimental.evaluators import BenchmarkSuite
    from zenith_core.layers.omni import OmniNeuron

    device = "cuda" if torch.cuda.is_available() else "cpu"
    suite = BenchmarkSuite(device=device)
    neuron = OmniNeuron(16).to(device)

    results = suite.run_all(neuron, verbose=False)
    for key, val in results.items():
        if key == "aggregate_score":
            assert 0.0 <= val <= 100.0
        else:
            assert val["status"] != "ERROR", f"{key} failed: {val}"
            assert 0.0 <= val["score"] <= 100.0

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "bench.json")
        suite.export_results(out_path)
        assert os.path.exists(out_path)


def test_5_registry():
    print_header("TEST 5: NEURON REGISTRY")
    from zenith_core.experimental.registry import NeuronRegistry

    with tempfile.TemporaryDirectory() as tmpdir:
        registry = NeuronRegistry(registry_dir=tmpdir)
        neuron_id = registry.register(
            name="TestNeuron",
            formula="swish(x)",
            source="test",
            metrics={"aggregate_score": 85.5, "gradient_health": {"score": 90.0}},
            metadata={"test": True},
        )
        entry = registry.get(neuron_id)
        assert entry is not None and entry.name == "TestNeuron"

        found = registry.search(source="test", min_score=80)
        assert len(found) == 1

        by_sub = registry.search(metric_name="gradient_health", min_score=85)
        assert len(by_sub) == 1

        assert len(registry.get_leaderboard()["top_neurons"]) == 1
        assert registry.stats()["total_neurons"] == 1


def test_6_integration():
    print_header("TEST 6: INTEGRACIÓN COMPLETA")
    from zenith_core.experimental import NeuronLaboratory

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as tmpdir:
        lab = NeuronLaboratory(registry_dir=os.path.join(tmpdir, "reg"), device=device, verbose=False)
        result = lab.discover_genetic(population_size=4, generations=1, max_depth=2, auto_register=True)
        assert result["neuron_id"] is not None
        assert 0.0 <= result["benchmark_results"]["aggregate_score"] <= 100.0

        analysis = lab.analyze_neuron(result["neuron_id"])
        assert "strengths" in analysis and "weaknesses" in analysis

        report_path = os.path.join(tmpdir, "report.json")
        lab.export_experiment_report(report_path)
        assert os.path.exists(report_path)


def test_7_gpu_utilization():
    print_header("TEST 7: UTILIZACIÓN DE GPU")
    if not torch.cuda.is_available():
        print_test("GPU Test", "SKIP", "No GPU available")
        return

    device = torch.device("cuda")
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10),
    ).to(device)
    x = torch.randn(16, 3, 32, 32, device=device)

    with torch.amp.autocast("cuda"):
        y = model(x)
    assert y.shape == (16, 10)


def main():
    tests = [
        ("imports", test_1_imports),
        ("genetic", test_2_genetic_generator),
        ("nas", test_3_nas_generator),
        ("benchmark", test_4_benchmark_suite),
        ("registry", test_5_registry),
        ("integration", test_6_integration),
        ("gpu", test_7_gpu_utilization),
    ]
    failed = 0
    for name, fn in tests:
        start = time.perf_counter()
        try:
            fn()
            print_test(name.upper(), "PASS", f"{time.perf_counter() - start:.2f}s")
        except Exception as exc:
            failed += 1
            print_test(name.upper(), "FAIL", str(exc))
            traceback.print_exc()

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
