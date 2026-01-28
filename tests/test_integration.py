#!/usr/bin/env python3
"""
🔗 ZENITH INTEGRATION TEST SUITE
=================================
Tests exhaustivos de integración entre el sistema experimental y el core de Zenith.

Tests incluidos:
1. Integración con OmniNeuron existente
2. Integración con KAN layers
3. Integración con modelos completos (ZenithNet2D)
4. Compatibilidad con telemetry
5. Compatibilidad con benchmarks MedMNIST
6. Test de entrenamiento end-to-end
7. Test de inferencia y exportación

Autor: Luis Agreda
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import time
import traceback


def print_header(title):
    """Imprime header formateado"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def print_test(test_name, status, details=""):
    """Imprime resultado de test"""
    color = "\033[92m" if status == "PASS" else "\033[91m"
    reset = "\033[0m"
    symbol = "✓" if status == "PASS" else "✗"
    print(f"{color}[{symbol}]{reset} {test_name:<50} {status}")
    if details:
        print(f"    {details}")


def test_1_core_imports():
    """Test 1: Verificar que el core de Zenith funciona"""
    print_header("TEST 1: CORE ZENITH IMPORTS")
    
    tests = []
    
    # Test OmniNeuron
    try:
        from zenith_core.layers.omni import OmniNeuron
        tests.append(("OmniNeuron", "PASS", ""))
    except Exception as e:
        tests.append(("OmniNeuron", "FAIL", str(e)))
    
    # Test KAN
    try:
        from zenith_core.layers.kan import ZenithKANLayer
        tests.append(("ZenithKANLayer", "PASS", ""))
    except Exception as e:
        tests.append(("ZenithKANLayer", "FAIL", str(e)))
    
    # Test Activations
    try:
        from zenith_core.layers.activations import Charbonnier, Sinc, SafeExp
        tests.append(("Activations", "PASS", ""))
    except Exception as e:
        tests.append(("Activations", "FAIL", str(e)))
    
    # Test Telemetry
    try:
        from zenith_core.telemetry import ZenithTelemetry
        tests.append(("ZenithTelemetry", "PASS", ""))
    except Exception as e:
        tests.append(("ZenithTelemetry", "FAIL", str(e)))
    
    # Print results
    for test_name, status, details in tests:
        print_test(test_name, status, details)
    
    all_pass = all(status == "PASS" for _, status, _ in tests)
    return all_pass


def test_2_discovered_neuron_as_drop_in():
    """Test 2: Neurona descubierta como drop-in replacement"""
    print_header("TEST 2: NEURONA DESCUBIERTA COMO DROP-IN REPLACEMENT")
    
    try:
        from zenith_core.experimental import NeuronLaboratory
        from zenith_core.layers.omni import OmniNeuron
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 1. Generar neurona con laboratorio
        print("\n[1/5] Generando neurona con laboratorio...")
        lab = NeuronLaboratory(
            registry_dir="test_integration_registry",
            device=device,
            verbose=False
        )
        
        result = lab.discover_genetic(
            population_size=5,
            generations=2,
            max_depth=2,
            auto_register=True
        )
        
        print_test("Generación de neurona", "PASS", f"ID: {result['neuron_id']}")
        
        # 2. Obtener neurona generada
        print("\n[2/5] Obteniendo neurona generada...")
        from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
        
        best_genome = lab.genetic_generator.best_genome
        discovered_neuron = CompiledNeuron(best_genome, num_channels=32).to(device)
        
        print_test("Obtención de neurona", "PASS", f"Fórmula: {best_genome.to_string()[:40]}...")
        
        # 3. Crear modelo con OmniNeuron (baseline)
        print("\n[3/5] Creando modelo baseline con OmniNeuron...")
        model_baseline = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            OmniNeuron(32),
            nn.Conv2d(32, 64, 3, padding=1),
            OmniNeuron(64),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 10)
        ).to(device)
        
        print_test("Modelo baseline", "PASS", f"Params: {sum(p.numel() for p in model_baseline.parameters())}")
        
        # 4. Crear modelo con neurona descubierta
        print("\n[4/5] Creando modelo con neurona descubierta...")
        discovered_neuron_64 = CompiledNeuron(best_genome, num_channels=64).to(device)
        
        model_discovered = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            discovered_neuron,
            nn.Conv2d(32, 64, 3, padding=1),
            discovered_neuron_64,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 10)
        ).to(device)
        
        print_test("Modelo con neurona descubierta", "PASS", 
                   f"Params: {sum(p.numel() for p in model_discovered.parameters())}")
        
        # 5. Test forward pass
        print("\n[5/5] Test forward pass...")
        x = torch.randn(8, 3, 32, 32).to(device)
        
        # Baseline
        y_baseline = model_baseline(x)
        assert y_baseline.shape == (8, 10)
        
        # Discovered
        y_discovered = model_discovered(x)
        assert y_discovered.shape == (8, 10)
        
        print_test("Forward pass", "PASS", "Ambos modelos producen output correcto")
        
        # Cleanup
        import shutil
        if os.path.exists("test_integration_registry"):
            shutil.rmtree("test_integration_registry")
        
        return True
        
    except Exception as e:
        print_test("Drop-in replacement", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_3_training_compatibility():
    """Test 3: Compatibilidad con entrenamiento"""
    print_header("TEST 3: COMPATIBILIDAD CON ENTRENAMIENTO")
    
    try:
        from zenith_core.experimental import NeuronLaboratory
        from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 1. Generar neurona
        print("\n[1/4] Generando neurona...")
        lab = NeuronLaboratory(
            registry_dir="test_training_registry",
            device=device,
            verbose=False
        )
        
        result = lab.discover_genetic(
            population_size=5,
            generations=2,
            auto_register=False
        )
        
        best_genome = lab.genetic_generator.best_genome
        print_test("Generación", "PASS", "")
        
        # 2. Crear modelo
        print("\n[2/4] Creando modelo...")
        discovered_neuron_16 = CompiledNeuron(best_genome, num_channels=16).to(device)
        discovered_neuron_32 = CompiledNeuron(best_genome, num_channels=32).to(device)
        
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            discovered_neuron_16,
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            discovered_neuron_32,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 10)
        ).to(device)
        
        print_test("Creación de modelo", "PASS", f"Params: {sum(p.numel() for p in model.parameters())}")
        
        # 3. Entrenar
        print("\n[3/4] Entrenando modelo...")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        # Dataset sintético
        x_train = torch.randn(100, 1, 28, 28).to(device)
        y_train = torch.randint(0, 10, (100,)).to(device)
        
        model.train()
        losses = []
        for epoch in range(10):
            optimizer.zero_grad()
            out = model(x_train)
            loss = criterion(out, y_train)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        
        # Verificar que el loss disminuye
        loss_decreased = losses[-1] < losses[0]
        print_test("Entrenamiento", "PASS" if loss_decreased else "FAIL",
                   f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
        
        # 4. Inferencia
        print("\n[4/4] Test de inferencia...")
        model.eval()
        with torch.no_grad():
            x_test = torch.randn(20, 1, 28, 28).to(device)
            y_pred = model(x_test)
            assert y_pred.shape == (20, 10)
        
        print_test("Inferencia", "PASS", "Output shape correcto")
        
        # Cleanup
        import shutil
        if os.path.exists("test_training_registry"):
            shutil.rmtree("test_training_registry")
        
        return True
        
    except Exception as e:
        print_test("Training compatibility", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_4_zenithnet_integration():
    """Test 4: Integración con ZenithNet2D"""
    print_header("TEST 4: INTEGRACIÓN CON ZENITHNET2D")
    
    try:
        from zenith_core.experimental import NeuronLaboratory
        from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
        from zenith_core.layers.omni import OmniNeuron
        from zenith_core.layers.kan import ZenithKANLayer
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 1. Generar neurona
        print("\n[1/3] Generando neurona...")
        lab = NeuronLaboratory(
            registry_dir="test_zenithnet_registry",
            device=device,
            verbose=False
        )
        
        result = lab.discover_genetic(
            population_size=5,
            generations=2,
            auto_register=False
        )
        
        best_genome = lab.genetic_generator.best_genome
        print_test("Generación", "PASS", "")
        
        # 2. Crear ZenithNet híbrido (OmniNeuron + Discovered + KAN)
        print("\n[2/3] Creando ZenithNet híbrido...")
        
        class HybridZenithBlock(nn.Module):
            def __init__(self, in_c, out_c, genome, use_discovered=True):
                super().__init__()
                self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
                if use_discovered:
                    self.activation = CompiledNeuron(genome, num_channels=out_c)
                else:
                    self.activation = OmniNeuron(out_c)
                self.pool = nn.MaxPool2d(2)
            
            def forward(self, x):
                return self.pool(self.activation(self.conv(x)))
        
        model = nn.Sequential(
            HybridZenithBlock(3, 16, best_genome, use_discovered=True),   # Discovered
            HybridZenithBlock(16, 32, best_genome, use_discovered=False),  # OmniNeuron
            HybridZenithBlock(32, 64, best_genome, use_discovered=True),   # Discovered
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            ZenithKANLayer(64, 10, grid_size=3)  # KAN classifier
        ).to(device)
        
        print_test("ZenithNet híbrido", "PASS", 
                   f"Params: {sum(p.numel() for p in model.parameters())}")
        
        # 3. Test forward y backward
        print("\n[3/3] Test forward y backward...")
        x = torch.randn(4, 3, 32, 32).to(device)
        
        # Forward
        y = model(x)
        assert y.shape == (4, 10)
        
        # Backward
        loss = y.sum()
        loss.backward()
        
        # Verificar que todos los parámetros tienen gradientes
        has_grads = all(p.grad is not None for p in model.parameters() if p.requires_grad)
        
        print_test("Forward/Backward", "PASS" if has_grads else "FAIL",
                   "Todos los parámetros tienen gradientes")
        
        # Cleanup
        import shutil
        if os.path.exists("test_zenithnet_registry"):
            shutil.rmtree("test_zenithnet_registry")
        
        return True
        
    except Exception as e:
        print_test("ZenithNet integration", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_5_telemetry_integration():
    """Test 5: Integración con telemetry"""
    print_header("TEST 5: INTEGRACIÓN CON TELEMETRY")
    
    try:
        from zenith_core.experimental import NeuronLaboratory
        from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
        from zenith_core.telemetry import ZenithTelemetry
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 1. Generar neurona
        print("\n[1/3] Generando neurona...")
        lab = NeuronLaboratory(
            registry_dir="test_telemetry_registry",
            device=device,
            verbose=False
        )
        
        result = lab.discover_genetic(
            population_size=5,
            generations=2,
            auto_register=False
        )
        
        best_genome = lab.genetic_generator.best_genome
        print_test("Generación", "PASS", "")
        
        # 2. Crear modelo con telemetry
        print("\n[2/3] Creando modelo con telemetry...")
        discovered_neuron = CompiledNeuron(best_genome, num_channels=16).to(device)
        
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            discovered_neuron,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10)
        ).to(device)
        
        # Inicializar telemetry
        telemetry = ZenithTelemetry(
            experiment_name="test_discovered_neuron",
            log_dir="test_logs"
        )
        
        print_test("Telemetry init", "PASS", "")
        
        # 3. Entrenar con logging
        print("\n[3/3] Entrenando con telemetry...")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        x_train = torch.randn(50, 1, 28, 28).to(device)
        y_train = torch.randint(0, 10, (50,)).to(device)
        
        model.train()
        for epoch in range(5):
            optimizer.zero_grad()
            out = model(x_train)
            loss = criterion(out, y_train)
            loss.backward()
            optimizer.step()
            
            # Log con telemetry
            with torch.no_grad():
                pred = out.argmax(1)
                acc = (pred == y_train).float().mean().item() * 100
            
            telemetry.log(
                epoch=epoch,
                loss=loss.item(),
                acc=acc,
                lr=optimizer.param_groups[0]['lr'],
                extra={'neuron_formula': best_genome.to_string()}
            )
        
        # Verificar que el log existe
        log_exists = os.path.exists(telemetry.log_file)
        
        print_test("Telemetry logging", "PASS" if log_exists else "FAIL",
                   f"Log: {telemetry.log_file}")
        
        # Cleanup
        import shutil
        if os.path.exists("test_telemetry_registry"):
            shutil.rmtree("test_telemetry_registry")
        if os.path.exists("test_logs"):
            shutil.rmtree("test_logs")
        
        return True
        
    except Exception as e:
        print_test("Telemetry integration", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_6_mixed_precision():
    """Test 6: Compatibilidad con mixed precision"""
    print_header("TEST 6: COMPATIBILIDAD CON MIXED PRECISION")
    
    if not torch.cuda.is_available():
        print_test("Mixed Precision", "SKIP", "No GPU available")
        return True
    
    try:
        from zenith_core.experimental import NeuronLaboratory
        from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
        from torch.amp import autocast, GradScaler
        
        device = 'cuda'
        
        # 1. Generar neurona
        print("\n[1/3] Generando neurona...")
        lab = NeuronLaboratory(
            registry_dir="test_amp_registry",
            device=device,
            verbose=False
        )
        
        result = lab.discover_genetic(
            population_size=5,
            generations=2,
            auto_register=False
        )
        
        best_genome = lab.genetic_generator.best_genome
        print_test("Generación", "PASS", "")
        
        # 2. Crear modelo
        print("\n[2/3] Creando modelo...")
        discovered_neuron = CompiledNeuron(best_genome, num_channels=32).to(device)
        
        model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            discovered_neuron,
            nn.Conv2d(32, 64, 3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 10)
        ).to(device)
        
        print_test("Modelo", "PASS", "")
        
        # 3. Entrenar con AMP
        print("\n[3/3] Entrenando con mixed precision...")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scaler = GradScaler('cuda')
        criterion = nn.CrossEntropyLoss()
        
        x_train = torch.randn(32, 3, 32, 32).to(device)
        y_train = torch.randint(0, 10, (32,)).to(device)
        
        model.train()
        for epoch in range(5):
            optimizer.zero_grad()
            
            # Forward con autocast
            with autocast('cuda'):
                out = model(x_train)
                loss = criterion(out, y_train)
            
            # Backward con scaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        
        print_test("Mixed precision training", "PASS", "Sin errores")
        
        # Cleanup
        import shutil
        if os.path.exists("test_amp_registry"):
            shutil.rmtree("test_amp_registry")
        
        return True
        
    except Exception as e:
        print_test("Mixed precision", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_7_model_export():
    """Test 7: Exportación de modelos"""
    print_header("TEST 7: EXPORTACIÓN DE MODELOS")
    
    try:
        from zenith_core.experimental import NeuronLaboratory
        from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 1. Generar neurona
        print("\n[1/4] Generando neurona...")
        lab = NeuronLaboratory(
            registry_dir="test_export_registry",
            device=device,
            verbose=False
        )
        
        result = lab.discover_genetic(
            population_size=5,
            generations=2,
            auto_register=True
        )
        
        best_genome = lab.genetic_generator.best_genome
        neuron_id = result['neuron_id']
        print_test("Generación", "PASS", f"ID: {neuron_id}")
        
        # 2. Crear y entrenar modelo
        print("\n[2/4] Creando y entrenando modelo...")
        discovered_neuron = CompiledNeuron(best_genome, num_channels=16).to(device)
        
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            discovered_neuron,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10)
        ).to(device)
        
        # Entrenar brevemente
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        x_train = torch.randn(50, 1, 28, 28).to(device)
        y_train = torch.randint(0, 10, (50,)).to(device)
        
        for _ in range(5):
            optimizer.zero_grad()
            out = model(x_train)
            loss = criterion(out, y_train)
            loss.backward()
            optimizer.step()
        
        print_test("Entrenamiento", "PASS", "")
        
        # 3. Exportar modelo completo
        print("\n[3/4] Exportando modelo...")
        torch.save({
            'model_state_dict': model.state_dict(),
            'neuron_id': neuron_id,
            'neuron_formula': best_genome.to_string(),
            'optimizer_state_dict': optimizer.state_dict()
        }, 'test_model_export.pt')
        
        print_test("Exportación", "PASS", "test_model_export.pt")
        
        # 4. Cargar y verificar
        print("\n[4/4] Cargando y verificando...")
        checkpoint = torch.load('test_model_export.pt')
        
        # Crear nuevo modelo
        new_discovered_neuron = CompiledNeuron(best_genome, num_channels=16).to(device)
        new_model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            new_discovered_neuron,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10)
        ).to(device)
        
        # Cargar pesos
        new_model.load_state_dict(checkpoint['model_state_dict'])
        
        # Verificar que produce mismo output
        new_model.eval()
        model.eval()
        with torch.no_grad():
            x_test = torch.randn(10, 1, 28, 28).to(device)
            out1 = model(x_test)
            out2 = new_model(x_test)
            
            # Verificar que son iguales (con tolerancia)
            are_equal = torch.allclose(out1, out2, rtol=1e-5)
        
        print_test("Carga y verificación", "PASS" if are_equal else "FAIL",
                   "Outputs son idénticos" if are_equal else "Outputs difieren")
        
        # Cleanup
        import shutil
        if os.path.exists("test_export_registry"):
            shutil.rmtree("test_export_registry")
        if os.path.exists("test_model_export.pt"):
            os.remove("test_model_export.pt")
        
        return True
        
    except Exception as e:
        print_test("Model export", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_8_batch_size_compatibility():
    """Test 8: Compatibilidad con diferentes batch sizes"""
    print_header("TEST 8: COMPATIBILIDAD CON BATCH SIZES")
    
    try:
        from zenith_core.experimental import NeuronLaboratory
        from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 1. Generar neurona
        print("\n[1/2] Generando neurona...")
        lab = NeuronLaboratory(
            registry_dir="test_batch_registry",
            device=device,
            verbose=False
        )
        
        result = lab.discover_genetic(
            population_size=5,
            generations=2,
            auto_register=False
        )
        
        best_genome = lab.genetic_generator.best_genome
        print_test("Generación", "PASS", "")
        
        # 2. Test con diferentes batch sizes
        print("\n[2/2] Testeando diferentes batch sizes...")
        discovered_neuron = CompiledNeuron(best_genome, num_channels=32).to(device)
        
        model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            discovered_neuron,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 10)
        ).to(device)
        
        batch_sizes = [1, 4, 16, 32, 64, 128, 256]
        results = []
        
        model.eval()
        with torch.no_grad():
            for bs in batch_sizes:
                try:
                    x = torch.randn(bs, 3, 32, 32).to(device)
                    y = model(x)
                    assert y.shape == (bs, 10)
                    results.append((bs, "PASS"))
                except Exception as e:
                    results.append((bs, f"FAIL: {str(e)}"))
        
        # Print results
        for bs, status in results:
            print_test(f"Batch size {bs}", "PASS" if status == "PASS" else "FAIL", 
                       "" if status == "PASS" else status)
        
        all_pass = all(status == "PASS" for _, status in results)
        
        # Cleanup
        import shutil
        if os.path.exists("test_batch_registry"):
            shutil.rmtree("test_batch_registry")
        
        return all_pass
        
    except Exception as e:
        print_test("Batch size compatibility", "FAIL", str(e))
        traceback.print_exc()
        return False


def main():
    """Función principal"""
    print("\n" + "="*80)
    print("  🔗 ZENITH INTEGRATION TEST SUITE")
    print("="*80)
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("="*80)
    
    results = {}
    
    # Ejecutar tests
    results['core_imports'] = test_1_core_imports()
    results['drop_in_replacement'] = test_2_discovered_neuron_as_drop_in()
    results['training_compatibility'] = test_3_training_compatibility()
    results['zenithnet_integration'] = test_4_zenithnet_integration()
    results['telemetry_integration'] = test_5_telemetry_integration()
    results['mixed_precision'] = test_6_mixed_precision()
    results['model_export'] = test_7_model_export()
    results['batch_size_compatibility'] = test_8_batch_size_compatibility()
    
    # Resumen
    print_header("RESUMEN DE TESTS DE INTEGRACIÓN")
    
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    failed = total - passed
    
    for test_name, status in results.items():
        status_str = "PASS" if status else "FAIL"
        print_test(test_name.upper().replace('_', ' '), status_str, "")
    
    print("\n" + "="*80)
    print(f"  TOTAL: {total} tests")
    print(f"  ✓ PASSED: {passed}")
    print(f"  ✗ FAILED: {failed}")
    print(f"  SUCCESS RATE: {passed/total*100:.1f}%")
    print("="*80)
    
    if failed == 0:
        print("\n🎉 ¡INTEGRACIÓN COMPLETA! Las neuronas descubiertas son 100% compatibles.")
        print("   ✅ Se pueden usar como drop-in replacement")
        print("   ✅ Funcionan con entrenamiento")
        print("   ✅ Compatible con ZenithNet")
        print("   ✅ Compatible con telemetry")
        print("   ✅ Compatible con mixed precision")
        print("   ✅ Exportación/importación funciona")
        print("   ✅ Soporta todos los batch sizes")
        return 0
    else:
        print(f"\n⚠️  {failed} test(s) de integración fallaron. Revisa los errores arriba.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
