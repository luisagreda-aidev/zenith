#!/usr/bin/env python3
"""
🔗 ZENITH INTEGRATION TEST SUITE (SIN FALSOS POSITIVOS)
"""

import os
import sys
import tempfile
import traceback

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn


def print_test(test_name, status, details=""):
    color = "\033[92m" if status in ("PASS", "SKIP") else "\033[91m"
    reset = "\033[0m"
    symbol = "✓" if status in ("PASS", "SKIP") else "✗"
    print(f"{color}[{symbol}]{reset} {test_name:<50} {status}")
    if details:
        print(f"    {details}")


def test_1_core_imports():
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

    assert all(
        x is not None
        for x in [Charbonnier, OmniNeuron, SafeExp, Sinc, Swish, ZenithKANLayer, ZenithTelemetry, safe_div]
    )


def test_2_discovered_neuron_as_drop_in():
    from zenith_core.experimental import NeuronLaboratory
    from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
    from zenith_core.layers.omni import OmniNeuron

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as tmpdir:
        lab = NeuronLaboratory(registry_dir=tmpdir, device=device, verbose=False)
        lab.discover_genetic(population_size=4, generations=1, max_depth=2, auto_register=True)
        best_genome = lab.genetic_generator.best_genome

        model_base = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            OmniNeuron(16),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10),
        ).to(device)
        model_disc = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            CompiledNeuron(best_genome, num_channels=16),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10),
        ).to(device)

        x = torch.randn(4, 3, 16, 16, device=device)
        assert model_base(x).shape == (4, 10)
        assert model_disc(x).shape == (4, 10)


def test_3_training_compatibility():
    from zenith_core.experimental.generators.genetic_generator import CompiledNeuron, GeneNode, NeuronGenome

    device = "cuda" if torch.cuda.is_available() else "cpu"
    genome = NeuronGenome(max_depth=1)
    genome.root = GeneNode(("swish", 1, nn.functional.silu, "swish"), [GeneNode("x")])

    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        CompiledNeuron(genome, num_channels=16),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 2),
    ).to(device)

    x_train = torch.cat([torch.ones(16, 1, 12, 12), -torch.ones(16, 1, 12, 12)], dim=0).to(device)
    y_train = torch.cat([torch.zeros(16), torch.ones(16)]).long().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()
    losses = []
    for _ in range(15):
        optimizer.zero_grad()
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_4_zenithnet_integration():
    """Tests the REAL ZenithNet2D model forward + backward + gradients."""
    from benchmarks.medmnist_2d.models import ZenithNet2D

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ZenithNet2D(in_channels=3, num_classes=9, base_dim=16).to(device)
    x = torch.randn(4, 3, 28, 28, device=device)
    y = model(x)
    assert y.shape == (4, 9)
    assert torch.isfinite(y).all()

    y.sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Parameters without gradients: {missing}"


def test_5_telemetry_integration():
    from zenith_core.telemetry import ZenithTelemetry

    with tempfile.TemporaryDirectory() as tmpdir:
        telemetry = ZenithTelemetry("integration_check", log_dir=tmpdir)
        assert telemetry.log(1, 0.5, 80.0, lr=1e-3) is True
        assert telemetry.log(2, float("nan"), 99.0, lr=1e-3) is False

        assert os.path.exists(telemetry.log_file)
        entries = telemetry.read_logs()
        assert len(entries) == 2
        assert entries[0]["sota_candidate"] is True
        assert entries[1]["loss"] is None
        assert "sota_candidate" not in entries[1]


def test_6_mixed_precision():
    if not torch.cuda.is_available():
        return
    from benchmarks.medmnist_2d.models import ZenithNet2D

    device = "cuda"
    model = ZenithNet2D(in_channels=3, num_classes=9, base_dim=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(8, 3, 28, 28, device=device)
    y = torch.randint(0, 9, (8,), device=device)

    optimizer.zero_grad()
    with torch.amp.autocast("cuda"):
        loss = nn.CrossEntropyLoss()(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def test_7_model_export():
    from benchmarks.medmnist_2d.models import ZenithNet2D

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as tmpdir:
        model = ZenithNet2D(in_channels=1, num_classes=5, base_dim=16).to(device)
        ckpt_path = os.path.join(tmpdir, "zenith_export.pt")
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        reloaded = ZenithNet2D(in_channels=1, num_classes=5, base_dim=16).to(device)
        reloaded.load_state_dict(checkpoint["model_state_dict"])

        model.eval()
        reloaded.eval()
        with torch.no_grad():
            x = torch.randn(4, 1, 28, 28, device=device)
            assert torch.allclose(model(x), reloaded(x), rtol=1e-5, atol=1e-6)


def test_8_batch_size_compatibility():
    from benchmarks.medmnist_2d.models import ZenithNet2D

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ZenithNet2D(in_channels=3, num_classes=9, base_dim=16).to(device)
    model.eval()
    with torch.no_grad():
        for bs in [1, 4, 16, 32]:
            x = torch.randn(bs, 3, 28, 28, device=device)
            y = model(x)
            assert y.shape == (bs, 9)
            assert torch.isfinite(y).all()


def main():
    tests = [
        ("core_imports", test_1_core_imports),
        ("drop_in_replacement", test_2_discovered_neuron_as_drop_in),
        ("training_compatibility", test_3_training_compatibility),
        ("zenithnet_integration", test_4_zenithnet_integration),
        ("telemetry_integration", test_5_telemetry_integration),
        ("mixed_precision", test_6_mixed_precision),
        ("model_export", test_7_model_export),
        ("batch_size_compatibility", test_8_batch_size_compatibility),
    ]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print_test(name.upper(), "PASS")
        except Exception as exc:
            failed += 1
            print_test(name.upper(), "FAIL", str(exc))
            traceback.print_exc()
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
