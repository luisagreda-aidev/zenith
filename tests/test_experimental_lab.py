#!/usr/bin/env python3
"""
🧪 ZENITH EXPERIMENTAL LABORATORY - TEST SUITE
==============================================
Suite completa de tests para verificar el funcionamiento del sistema experimental.

Tests incluidos:
1. Test de imports y dependencias
2. Test de generador genético
3. Test de NAS generator
4. Test de benchmark suite
5. Test de registry
6. Test de integración completa
7. Test de GPU utilization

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


def test_1_imports():
    """Test 1: Verificar imports"""
    print_header("TEST 1: IMPORTS Y DEPENDENCIAS")
    
    tests = []
    
    # Test PyTorch
    try:
        import torch
        tests.append(("PyTorch", "PASS", f"v{torch.__version__}"))
    except Exception as e:
        tests.append(("PyTorch", "FAIL", str(e)))
    
    # Test CUDA
    try:
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            tests.append(("CUDA", "PASS", f"{device_name}"))
        else:
            tests.append(("CUDA", "FAIL", "No GPU detected"))
    except Exception as e:
        tests.append(("CUDA", "FAIL", str(e)))
    
    # Test experimental module
    try:
        from zenith_core.experimental import NeuronLaboratory
        tests.append(("NeuronLaboratory", "PASS", ""))
    except Exception as e:
        tests.append(("NeuronLaboratory", "FAIL", str(e)))
    
    # Test genetic generator
    try:
        from zenith_core.experimental.generators import GeneticNeuronGenerator
        tests.append(("GeneticNeuronGenerator", "PASS", ""))
    except Exception as e:
        tests.append(("GeneticNeuronGenerator", "FAIL", str(e)))
    
    # Test NAS generator
    try:
        from zenith_core.experimental.generators import NASGenerator
        tests.append(("NASGenerator", "PASS", ""))
    except Exception as e:
        tests.append(("NASGenerator", "FAIL", str(e)))
    
    # Test benchmark suite
    try:
        from zenith_core.experimental.evaluators import BenchmarkSuite
        tests.append(("BenchmarkSuite", "PASS", ""))
    except Exception as e:
        tests.append(("BenchmarkSuite", "FAIL", str(e)))
    
    # Test registry
    try:
        from zenith_core.experimental.registry import NeuronRegistry
        tests.append(("NeuronRegistry", "PASS", ""))
    except Exception as e:
        tests.append(("NeuronRegistry", "FAIL", str(e)))
    
    # Print results
    for test_name, status, details in tests:
        print_test(test_name, status, details)
    
    # Return overall status
    all_pass = all(status == "PASS" for _, status, _ in tests)
    return all_pass


def test_2_genetic_generator():
    """Test 2: Generador genético"""
    print_header("TEST 2: GENERADOR GENÉTICO")
    
    try:
        from zenith_core.experimental.generators import GeneticNeuronGenerator
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Test inicialización
        print("\n[1/5] Inicializando generador...")
        generator = GeneticNeuronGenerator(
            population_size=10,
            max_depth=3,
            device=device
        )
        print_test("Inicialización", "PASS", f"Device: {device}")
        
        # Test población inicial
        print("\n[2/5] Generando población inicial...")
        generator.initialize_population()
        assert len(generator.population) == 10
        print_test("Población inicial", "PASS", f"{len(generator.population)} genomas")
        
        # Test evaluación de fitness
        print("\n[3/5] Evaluando fitness...")
        genome = generator.population[0]
        fitness = generator.evaluate_fitness(genome, quick=True)
        print_test("Evaluación fitness", "PASS", f"Score: {fitness:.4f}")
        
        # Test evolución (rápida)
        print("\n[4/5] Ejecutando evolución (3 generaciones)...")
        start_time = time.time()
        generator.evolve(generations=3, verbose=False)
        elapsed = time.time() - start_time
        print_test("Evolución", "PASS", f"Tiempo: {elapsed:.2f}s")
        
        # Test mejor neurona
        print("\n[5/5] Obteniendo mejor neurona...")
        best_neuron = generator.get_best_neuron()
        assert isinstance(best_neuron, nn.Module)
        
        # Crear neurona con el número correcto de canales
        from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
        best_neuron_16ch = CompiledNeuron(generator.best_genome, num_channels=16).to(device)
        
        # Test forward pass
        x = torch.randn(4, 16, 28, 28).to(device)
        y = best_neuron_16ch(x)
        assert y.shape == x.shape
        
        print_test("Mejor neurona", "PASS", f"Fórmula: {generator.best_genome.to_string()[:50]}...")
        
        return True
        
    except Exception as e:
        print_test("Generador Genético", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_3_nas_generator():
    """Test 3: NAS Generator"""
    print_header("TEST 3: NAS GENERATOR")
    
    try:
        from zenith_core.experimental.generators import NASGenerator
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Test inicialización
        print("\n[1/4] Inicializando NAS generator...")
        generator = NASGenerator(
            num_channels=16,
            strategy='random',  # Más rápido para testing
            device=device
        )
        print_test("Inicialización", "PASS", f"Strategy: random")
        
        # Crear dataloaders dummy
        print("\n[2/4] Creando dataloaders...")
        x_train = torch.randn(100, 1, 28, 28)
        y_train = torch.randint(0, 10, (100,))
        train_dataset = TensorDataset(x_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        x_val = torch.randn(50, 1, 28, 28)
        y_val = torch.randint(0, 10, (50,))
        val_dataset = TensorDataset(x_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        print_test("Dataloaders", "PASS", f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        
        # Test búsqueda (rápida)
        print("\n[3/4] Ejecutando búsqueda (5 trials)...")
        start_time = time.time()
        best_arch = generator.search(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=5,
            verbose=False
        )
        elapsed = time.time() - start_time
        print_test("Búsqueda NAS", "PASS", f"Tiempo: {elapsed:.2f}s")
        
        # Test mejor operación
        print("\n[4/4] Obteniendo mejor operación...")
        best_op = generator.get_best_operation()
        assert isinstance(best_op, nn.Module)
        
        # Test forward pass
        x = torch.randn(4, 16, 28, 28).to(device)
        y = best_op(x)
        assert y.shape == x.shape
        
        print_test("Mejor operación", "PASS", f"Arquitectura: {best_arch}")
        
        return True
        
    except Exception as e:
        print_test("NAS Generator", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_4_benchmark_suite():
    """Test 4: Benchmark Suite"""
    print_header("TEST 4: BENCHMARK SUITE")
    
    try:
        from zenith_core.experimental.evaluators import BenchmarkSuite
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Test inicialización
        print("\n[1/7] Inicializando benchmark suite...")
        suite = BenchmarkSuite(device=device)
        print_test("Inicialización", "PASS", "")
        
        # Crear neurona simple para testear
        class SimpleNeuron(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.GroupNorm(16, 16)
            def forward(self, x):
                return torch.relu(self.norm(x))
        
        neuron = SimpleNeuron().to(device)
        
        # Test individual tests
        print("\n[2/7] Test: Gradient Health...")
        result = suite.test_gradient_health(neuron)
        print_test("Gradient Health", "PASS" if result['score'] > 0 else "FAIL", 
                   f"Score: {result['score']:.2f}")
        
        print("\n[3/7] Test: Expressiveness...")
        result = suite.test_expressiveness(neuron)
        print_test("Expressiveness", "PASS" if result['score'] > 0 else "FAIL",
                   f"Score: {result['score']:.2f}")
        
        print("\n[4/7] Test: Training Speed...")
        result = suite.test_training_speed(neuron)
        print_test("Training Speed", "PASS" if result['score'] > 0 else "FAIL",
                   f"Score: {result['score']:.2f}")
        
        print("\n[5/7] Test: Generalization...")
        result = suite.test_generalization(neuron)
        print_test("Generalization", "PASS" if result['score'] > 0 else "FAIL",
                   f"Score: {result['score']:.2f}")
        
        print("\n[6/7] Test: Robustness...")
        result = suite.test_robustness(neuron)
        print_test("Robustness", "PASS" if result['score'] > 0 else "FAIL",
                   f"Score: {result['score']:.2f}")
        
        print("\n[7/7] Test: Computational Cost...")
        result = suite.test_computational_cost(neuron)
        print_test("Computational Cost", "PASS" if result['score'] > 0 else "FAIL",
                   f"Score: {result['score']:.2f}")
        
        # Test run_all
        print("\n[FULL] Ejecutando suite completa...")
        start_time = time.time()
        results = suite.run_all(neuron, verbose=False)
        elapsed = time.time() - start_time
        
        aggregate_score = results['aggregate_score']
        print_test("Suite completa", "PASS", 
                   f"Score: {aggregate_score:.2f}/100, Tiempo: {elapsed:.2f}s")
        
        return True
        
    except Exception as e:
        print_test("Benchmark Suite", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_5_registry():
    """Test 5: Neuron Registry"""
    print_header("TEST 5: NEURON REGISTRY")
    
    try:
        from zenith_core.experimental.registry import NeuronRegistry
        
        # Test inicialización
        print("\n[1/6] Inicializando registry...")
        registry = NeuronRegistry(registry_dir="test_registry")
        print_test("Inicialización", "PASS", f"Dir: test_registry")
        
        # Test registro
        print("\n[2/6] Registrando neurona...")
        neuron_id = registry.register(
            name="TestNeuron",
            formula="relu(x)",
            source="test",
            metrics={'aggregate_score': 85.5, 'test_metric': 90.0},
            metadata={'test': True}
        )
        print_test("Registro", "PASS", f"ID: {neuron_id}")
        
        # Test obtener neurona
        print("\n[3/6] Obteniendo neurona...")
        entry = registry.get(neuron_id)
        assert entry is not None
        assert entry.name == "TestNeuron"
        print_test("Get neurona", "PASS", f"Nombre: {entry.name}")
        
        # Test búsqueda
        print("\n[4/6] Buscando neuronas...")
        results = registry.search(source="test", min_score=80)
        assert len(results) > 0
        print_test("Búsqueda", "PASS", f"Encontradas: {len(results)}")
        
        # Test leaderboard
        print("\n[5/6] Generando leaderboard...")
        leaderboard = registry.get_leaderboard()
        assert 'top_neurons' in leaderboard
        print_test("Leaderboard", "PASS", f"Top: {len(leaderboard['top_neurons'])}")
        
        # Test stats
        print("\n[6/6] Obteniendo estadísticas...")
        stats = registry.stats()
        assert 'total_neurons' in stats
        print_test("Estadísticas", "PASS", f"Total: {stats['total_neurons']}")
        
        # Cleanup
        import shutil
        if os.path.exists("test_registry"):
            shutil.rmtree("test_registry")
        
        return True
        
    except Exception as e:
        print_test("Registry", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_6_integration():
    """Test 6: Integración completa"""
    print_header("TEST 6: INTEGRACIÓN COMPLETA")
    
    try:
        from zenith_core.experimental import NeuronLaboratory
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Test inicialización laboratorio
        print("\n[1/4] Inicializando laboratorio...")
        lab = NeuronLaboratory(
            registry_dir="test_lab_registry",
            device=device,
            verbose=False
        )
        print_test("Inicialización Lab", "PASS", "")
        
        # Test descubrimiento genético (muy rápido)
        print("\n[2/4] Test descubrimiento genético...")
        start_time = time.time()
        result = lab.discover_genetic(
            population_size=5,
            generations=2,
            max_depth=2,
            auto_register=True
        )
        elapsed = time.time() - start_time
        
        assert 'neuron_id' in result
        assert 'formula' in result
        assert 'benchmark_results' in result
        
        print_test("Descubrimiento genético", "PASS", 
                   f"Tiempo: {elapsed:.2f}s, Score: {result['benchmark_results']['aggregate_score']:.2f}")
        
        # Test análisis
        print("\n[3/4] Test análisis...")
        analysis = lab.analyze_neuron(result['neuron_id'])
        assert 'strengths' in analysis
        assert 'weaknesses' in analysis
        print_test("Análisis", "PASS", 
                   f"Fortalezas: {len(analysis['strengths'])}, Debilidades: {len(analysis['weaknesses'])}")
        
        # Test exportación
        print("\n[4/4] Test exportación...")
        lab.export_experiment_report("test_report.json")
        assert os.path.exists("test_report.json")
        print_test("Exportación", "PASS", "test_report.json")
        
        # Cleanup
        import shutil
        if os.path.exists("test_lab_registry"):
            shutil.rmtree("test_lab_registry")
        if os.path.exists("test_report.json"):
            os.remove("test_report.json")
        
        return True
        
    except Exception as e:
        print_test("Integración", "FAIL", str(e))
        traceback.print_exc()
        return False


def test_7_gpu_utilization():
    """Test 7: Utilización de GPU"""
    print_header("TEST 7: UTILIZACIÓN DE GPU")
    
    if not torch.cuda.is_available():
        print_test("GPU Test", "SKIP", "No GPU available")
        return True
    
    try:
        device = torch.device('cuda')
        
        # Test 1: Memory allocation
        print("\n[1/5] Test memory allocation...")
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn(128, 64, 256, 256).to(device)
        mem_allocated = torch.cuda.max_memory_allocated() / 1024**3
        print_test("Memory allocation", "PASS", f"{mem_allocated:.2f} GB")
        del x
        torch.cuda.empty_cache()
        
        # Test 2: Tensor operations
        print("\n[2/5] Test tensor operations...")
        a = torch.randn(4096, 4096).to(device)
        b = torch.randn(4096, 4096).to(device)
        
        torch.cuda.synchronize()
        start = time.time()
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        tflops = (2 * 4096**3) / elapsed / 1e12
        print_test("Tensor operations", "PASS", f"{elapsed*1000:.2f}ms, {tflops:.2f} TFLOPS")
        del a, b, c
        torch.cuda.empty_cache()
        
        # Test 3: Neural network forward
        print("\n[3/5] Test neural network forward...")
        model = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 1000)
        ).to(device)
        
        x = torch.randn(64, 3, 224, 224).to(device)
        
        torch.cuda.synchronize()
        start = time.time()
        y = model(x)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        throughput = 64 / elapsed
        print_test("NN forward", "PASS", f"{elapsed*1000:.2f}ms, {throughput:.1f} samples/sec")
        del model, x, y
        torch.cuda.empty_cache()
        
        # Test 4: Mixed precision
        print("\n[4/5] Test mixed precision...")
        model = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 10)
        ).to(device)
        
        x = torch.randn(128, 3, 32, 32).to(device)
        
        from torch.cuda.amp import autocast
        
        torch.cuda.synchronize()
        start = time.time()
        with autocast():
            y = model(x)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        throughput = 128 / elapsed
        print_test("Mixed precision", "PASS", f"{elapsed*1000:.2f}ms, {throughput:.1f} samples/sec")
        del model, x, y
        torch.cuda.empty_cache()
        
        # Test 5: GPU info
        print("\n[5/5] GPU information...")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        compute_capability = torch.cuda.get_device_capability(0)
        
        print_test("GPU Info", "PASS", 
                   f"{gpu_name}, {gpu_memory:.1f}GB, Compute {compute_capability[0]}.{compute_capability[1]}")
        
        return True
        
    except Exception as e:
        print_test("GPU Utilization", "FAIL", str(e))
        traceback.print_exc()
        return False


def main():
    """Función principal"""
    print("\n" + "="*80)
    print("  🧪 ZENITH EXPERIMENTAL LABORATORY - TEST SUITE")
    print("="*80)
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("="*80)
    
    results = {}
    
    # Ejecutar tests
    results['imports'] = test_1_imports()
    results['genetic'] = test_2_genetic_generator()
    results['nas'] = test_3_nas_generator()
    results['benchmark'] = test_4_benchmark_suite()
    results['registry'] = test_5_registry()
    results['integration'] = test_6_integration()
    results['gpu'] = test_7_gpu_utilization()
    
    # Resumen
    print_header("RESUMEN DE TESTS")
    
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    failed = total - passed
    
    for test_name, status in results.items():
        status_str = "PASS" if status else "FAIL"
        print_test(test_name.upper(), status_str, "")
    
    print("\n" + "="*80)
    print(f"  TOTAL: {total} tests")
    print(f"  ✓ PASSED: {passed}")
    print(f"  ✗ FAILED: {failed}")
    print(f"  SUCCESS RATE: {passed/total*100:.1f}%")
    print("="*80)
    
    if failed == 0:
        print("\n🎉 ¡TODOS LOS TESTS PASARON! El sistema está listo para usar.")
        return 0
    else:
        print(f"\n⚠️  {failed} test(s) fallaron. Revisa los errores arriba.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
