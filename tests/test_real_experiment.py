#!/usr/bin/env python3
"""
🔬 ZENITH EXPERIMENTAL LABORATORY - PRUEBA REAL COMPLETA
========================================================
Ejecuta un experimento real completo y verifica que se generen todos los artefactos:
- JSONs con métricas
- Logs de entrenamiento
- Gráficos de rendimiento
- Pesos del modelo
- Estructura de neuronas
- Comparaciones

Autor: Luis Agreda
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import json
import time
from datetime import datetime


def print_section(title):
    """Imprime sección"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def create_real_dataloaders():
    """Crea dataloaders más realistas"""
    print("\n📊 Creando datasets de entrenamiento...")
    
    # Train set (más grande)
    x_train = torch.randn(1000, 1, 28, 28)
    y_train = torch.randint(0, 10, (1000,))
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # Val set
    x_val = torch.randn(300, 1, 28, 28)
    y_val = torch.randint(0, 10, (300,))
    val_dataset = TensorDataset(x_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    print(f"   ✓ Train: {len(train_dataset)} samples")
    print(f"   ✓ Val: {len(val_dataset)} samples")
    
    return train_loader, val_loader


def run_full_experiment():
    """Ejecuta experimento completo"""
    
    print_section("🧬 EXPERIMENTO REAL COMPLETO - ZENITH LABORATORY")
    print(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    
    from zenith_core.experimental import NeuronLaboratory
    
    # Crear directorio de experimento
    exp_dir = f"experiments/real_experiment_{int(time.time())}"
    os.makedirs(exp_dir, exist_ok=True)
    print(f"\n📁 Directorio de experimento: {exp_dir}")
    
    # Inicializar laboratorio
    print_section("1. INICIALIZACIÓN DEL LABORATORIO")
    lab = NeuronLaboratory(
        registry_dir=f"{exp_dir}/registry",
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=True
    )
    
    # Crear dataloaders
    train_loader, val_loader = create_real_dataloaders()
    
    # ========================================================================
    # EXPERIMENTO 1: DESCUBRIMIENTO GENÉTICO
    # ========================================================================
    print_section("2. EXPERIMENTO 1: DESCUBRIMIENTO GENÉTICO")
    print("Configuración:")
    print("  - Population: 20 genomas")
    print("  - Generations: 10")
    print("  - Max depth: 4")
    
    start_time = time.time()
    
    genetic_result = lab.discover_genetic(
        population_size=20,
        generations=10,
        max_depth=4,
        auto_register=True
    )
    
    genetic_time = time.time() - start_time
    
    print(f"\n✅ Experimento genético completado en {genetic_time:.2f}s")
    print(f"   Neurona ID: {genetic_result['neuron_id']}")
    print(f"   Fórmula: {genetic_result['formula']}")
    print(f"   Score agregado: {genetic_result['benchmark_results']['aggregate_score']:.2f}/100")
    
    # Guardar resultados detallados
    genetic_json = f"{exp_dir}/genetic_experiment.json"
    with open(genetic_json, 'w') as f:
        json.dump({
            'experiment_type': 'genetic',
            'timestamp': datetime.now().isoformat(),
            'duration_seconds': genetic_time,
            'configuration': {
                'population_size': 20,
                'generations': 10,
                'max_depth': 4
            },
            'results': genetic_result,
            'evolution_history': lab.genetic_generator.history
        }, f, indent=2)
    
    print(f"   📄 Resultados guardados: {genetic_json}")
    
    # ========================================================================
    # EXPERIMENTO 2: NEURAL ARCHITECTURE SEARCH
    # ========================================================================
    print_section("3. EXPERIMENTO 2: NEURAL ARCHITECTURE SEARCH")
    print("Configuración:")
    print("  - Strategy: Random Search")
    print("  - Epochs: 10")
    print("  - Num channels: 16")
    
    start_time = time.time()
    
    nas_result = lab.discover_nas(
        train_loader=train_loader,
        val_loader=val_loader,
        strategy='random',
        epochs=10,
        num_channels=16,
        auto_register=True
    )
    
    nas_time = time.time() - start_time
    
    print(f"\n✅ Experimento NAS completado en {nas_time:.2f}s")
    print(f"   Neurona ID: {nas_result['neuron_id']}")
    print(f"   Arquitectura: {nas_result['architecture']}")
    print(f"   Score agregado: {nas_result['benchmark_results']['aggregate_score']:.2f}/100")
    
    # Guardar resultados detallados
    nas_json = f"{exp_dir}/nas_experiment.json"
    with open(nas_json, 'w') as f:
        json.dump({
            'experiment_type': 'nas',
            'timestamp': datetime.now().isoformat(),
            'duration_seconds': nas_time,
            'configuration': {
                'strategy': 'random',
                'epochs': 10,
                'num_channels': 16
            },
            'results': nas_result,
            'search_history': lab.nas_generator.search_history
        }, f, indent=2)
    
    print(f"   📄 Resultados guardados: {nas_json}")
    
    # ========================================================================
    # EXPERIMENTO 3: DESCUBRIMIENTO HÍBRIDO
    # ========================================================================
    print_section("4. EXPERIMENTO 3: DESCUBRIMIENTO HÍBRIDO")
    print("Configuración:")
    print("  - Genetic generations: 5")
    print("  - NAS epochs: 5")
    
    start_time = time.time()
    
    hybrid_result = lab.discover_hybrid(
        train_loader=train_loader,
        val_loader=val_loader,
        genetic_generations=5,
        nas_epochs=5,
        auto_register=True
    )
    
    hybrid_time = time.time() - start_time
    
    print(f"\n✅ Experimento híbrido completado en {hybrid_time:.2f}s")
    print(f"   Ganador: {hybrid_result['winner']}")
    print(f"   Neurona ID: {hybrid_result['best_result']['neuron_id']}")
    
    # Guardar resultados detallados
    hybrid_json = f"{exp_dir}/hybrid_experiment.json"
    with open(hybrid_json, 'w') as f:
        json.dump({
            'experiment_type': 'hybrid',
            'timestamp': datetime.now().isoformat(),
            'duration_seconds': hybrid_time,
            'configuration': {
                'genetic_generations': 5,
                'nas_epochs': 5
            },
            'results': hybrid_result
        }, f, indent=2)
    
    print(f"   📄 Resultados guardados: {hybrid_json}")
    
    # ========================================================================
    # ANÁLISIS Y COMPARACIÓN
    # ========================================================================
    print_section("5. ANÁLISIS Y COMPARACIÓN")
    
    # Obtener top neuronas
    top_neurons = lab.registry.get_top(n=5)
    
    print(f"\n🏆 Top 5 Neuronas Descubiertas:")
    for i, neuron in enumerate(top_neurons, 1):
        print(f"\n{i}. {neuron.name}")
        print(f"   ID: {neuron.neuron_id}")
        print(f"   Fórmula: {neuron.formula}")
        print(f"   Fuente: {neuron.source}")
        print(f"   Score: {neuron.metrics.get('aggregate_score', 0):.2f}/100")
    
    # Análisis detallado de cada neurona
    analyses = []
    for neuron in top_neurons:
        analysis = lab.analyze_neuron(neuron.neuron_id)
        analyses.append(analysis)
        
        print(f"\n📊 Análisis: {neuron.name}")
        print(f"   Fortalezas: {', '.join(analysis['strengths']) if analysis['strengths'] else 'Ninguna destacada'}")
        print(f"   Debilidades: {', '.join(analysis['weaknesses']) if analysis['weaknesses'] else 'Ninguna destacada'}")
    
    # Guardar análisis
    analysis_json = f"{exp_dir}/neuron_analysis.json"
    with open(analysis_json, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'top_neurons': [n.to_dict() for n in top_neurons],
            'detailed_analysis': analyses
        }, f, indent=2)
    
    print(f"\n   📄 Análisis guardado: {analysis_json}")
    
    # Comparación
    if len(top_neurons) >= 2:
        comparison = lab.compare_neurons([n.neuron_id for n in top_neurons[:3]])
        
        comparison_json = f"{exp_dir}/neuron_comparison.json"
        with open(comparison_json, 'w') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'comparison': comparison
            }, f, indent=2)
        
        print(f"   📄 Comparación guardada: {comparison_json}")
    
    # ========================================================================
    # LEADERBOARD
    # ========================================================================
    print_section("6. LEADERBOARD")
    
    lab.get_leaderboard(n=10)
    
    leaderboard = lab.registry.get_leaderboard()
    leaderboard_json = f"{exp_dir}/leaderboard.json"
    with open(leaderboard_json, 'w') as f:
        json.dump(leaderboard, f, indent=2)
    
    print(f"\n   📄 Leaderboard guardado: {leaderboard_json}")
    
    # ========================================================================
    # GRÁFICOS DE PROGRESO
    # ========================================================================
    print_section("7. VISUALIZACIÓN")
    
    print("\n📈 Generando gráficos de progreso...")
    
    try:
        progress_plot = f"{exp_dir}/experiment_progress.png"
        lab.plot_experiment_history(save_path=progress_plot)
        print(f"   ✓ Gráfico guardado: {progress_plot}")
    except Exception as e:
        print(f"   ⚠️ No se pudo generar gráfico: {e}")
    
    # ========================================================================
    # EXPORTAR MEJOR NEURONA
    # ========================================================================
    print_section("8. EXPORTACIÓN DE MEJOR NEURONA")
    
    if top_neurons:
        best_neuron = top_neurons[0]
        
        print(f"\n🏆 Exportando mejor neurona: {best_neuron.name}")
        print(f"   Score: {best_neuron.metrics.get('aggregate_score', 0):.2f}/100")
        
        # Exportar código
        code_path = f"{exp_dir}/best_neuron.py"
        lab.integrate_to_core(
            neuron_id=best_neuron.neuron_id,
            output_path=code_path
        )
        
        # Exportar neurona completa
        export_dir = f"{exp_dir}/best_neuron_export"
        lab.registry.export_neuron(best_neuron.neuron_id, export_dir)
        
        print(f"   ✓ Código: {code_path}")
        print(f"   ✓ Export completo: {export_dir}")
    
    # ========================================================================
    # REPORTE FINAL
    # ========================================================================
    print_section("9. REPORTE FINAL")
    
    # Exportar reporte completo
    report_path = f"{exp_dir}/experiment_report.json"
    lab.export_experiment_report(report_path)
    
    # Estadísticas del registry
    stats = lab.registry.stats()
    
    stats_json = f"{exp_dir}/registry_stats.json"
    with open(stats_json, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n📊 Estadísticas del Registry:")
    print(f"   Total neuronas: {stats['total_neurons']}")
    print(f"   Por fuente: {stats['by_source']}")
    print(f"   Score promedio: {stats['average_score']:.2f}/100")
    
    print(f"\n   📄 Reporte completo: {report_path}")
    print(f"   📄 Estadísticas: {stats_json}")
    
    # Guardar estado del laboratorio
    state_path = f"{exp_dir}/lab_state.json"
    lab.save_state(state_path)
    print(f"   📄 Estado del lab: {state_path}")
    
    # ========================================================================
    # RESUMEN DE ARTEFACTOS GENERADOS
    # ========================================================================
    print_section("10. ARTEFACTOS GENERADOS")
    
    print("\n📦 Archivos generados:")
    
    artifacts = []
    for root, dirs, files in os.walk(exp_dir):
        for file in files:
            filepath = os.path.join(root, file)
            size = os.path.getsize(filepath)
            artifacts.append((filepath, size))
    
    artifacts.sort(key=lambda x: x[1], reverse=True)
    
    total_size = 0
    for filepath, size in artifacts:
        rel_path = os.path.relpath(filepath, exp_dir)
        size_kb = size / 1024
        total_size += size
        print(f"   📄 {rel_path:<50} {size_kb:>8.2f} KB")
    
    print(f"\n   📊 Total: {len(artifacts)} archivos, {total_size/1024:.2f} KB")
    
    # ========================================================================
    # VERIFICACIÓN DE INTEGRIDAD
    # ========================================================================
    print_section("11. VERIFICACIÓN DE INTEGRIDAD")
    
    required_files = [
        'genetic_experiment.json',
        'nas_experiment.json',
        'hybrid_experiment.json',
        'neuron_analysis.json',
        'leaderboard.json',
        'experiment_report.json',
        'registry_stats.json',
        'lab_state.json',
        'best_neuron.py'
    ]
    
    print("\n✓ Verificando archivos requeridos:")
    all_present = True
    for filename in required_files:
        filepath = os.path.join(exp_dir, filename)
        exists = os.path.exists(filepath)
        status = "✓" if exists else "✗"
        print(f"   {status} {filename}")
        if not exists:
            all_present = False
    
    # Verificar registry
    registry_index = os.path.join(exp_dir, 'registry', 'index.json')
    if os.path.exists(registry_index):
        with open(registry_index, 'r') as f:
            registry_data = json.load(f)
        print(f"\n   ✓ Registry index: {len(registry_data)} neuronas registradas")
    
    # Verificar leaderboard
    leaderboard_file = os.path.join(exp_dir, 'registry', 'leaderboard.json')
    if os.path.exists(leaderboard_file):
        with open(leaderboard_file, 'r') as f:
            leaderboard_data = json.load(f)
        print(f"   ✓ Leaderboard: {len(leaderboard_data['top_neurons'])} neuronas")
    
    # ========================================================================
    # CONCLUSIÓN
    # ========================================================================
    print_section("✅ EXPERIMENTO COMPLETADO")
    
    total_time = genetic_time + nas_time + hybrid_time
    
    print(f"\n⏱️  Tiempo total: {total_time:.2f}s")
    print(f"   - Genético: {genetic_time:.2f}s")
    print(f"   - NAS: {nas_time:.2f}s")
    print(f"   - Híbrido: {hybrid_time:.2f}s")
    
    print(f"\n🧬 Neuronas descubiertas: {stats['total_neurons']}")
    print(f"📁 Directorio: {exp_dir}")
    print(f"📦 Artefactos: {len(artifacts)} archivos")
    
    if all_present:
        print("\n🎉 ¡TODOS LOS ARTEFACTOS GENERADOS CORRECTAMENTE!")
    else:
        print("\n⚠️  Algunos archivos no se generaron")
    
    print("\n" + "="*80)
    
    return exp_dir, stats


if __name__ == "__main__":
    try:
        exp_dir, stats = run_full_experiment()
        print(f"\n✅ Experimento exitoso. Revisa: {exp_dir}")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error en experimento: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
