#!/usr/bin/env python3
"""
🧬 ZENITH NEURON LABORATORY - EJEMPLO DE USO
============================================
Script de demostración del sistema experimental de descubrimiento de neuronas.

Autor: Luis Agreda
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import DataLoader, TensorDataset
from zenith_core.experimental import NeuronLaboratory


def create_dummy_dataloaders():
    """Crea dataloaders sintéticos para demostración"""
    # Train set
    x_train = torch.randn(500, 1, 28, 28)
    y_train = torch.randint(0, 10, (500,))
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    # Val set
    x_val = torch.randn(200, 1, 28, 28)
    y_val = torch.randint(0, 10, (200,))
    val_dataset = TensorDataset(x_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    return train_loader, val_loader


def example_1_genetic_discovery():
    """Ejemplo 1: Descubrimiento usando algoritmos genéticos"""
    print("\n" + "="*80)
    print("EJEMPLO 1: DESCUBRIMIENTO GENÉTICO")
    print("="*80)

    # Inicializar laboratorio
    lab = NeuronLaboratory(
        registry_dir="experiments/demo_registry",
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=True
    )

    # Descubrir neurona con algoritmos genéticos
    result = lab.discover_genetic(
        population_size=30,
        generations=10,
        max_depth=4,
        auto_register=True
    )

    print("\n✅ Neurona descubierta y registrada!")
    print(f"   ID: {result['neuron_id']}")
    print(f"   Fórmula: {result['formula']}")
    print(f"   Score: {result['benchmark_results']['aggregate_score']:.2f}/100")

    return lab


def example_2_nas_discovery():
    """Ejemplo 2: Descubrimiento usando NAS"""
    print("\n" + "="*80)
    print("EJEMPLO 2: NEURAL ARCHITECTURE SEARCH")
    print("="*80)

    # Inicializar laboratorio
    lab = NeuronLaboratory(
        registry_dir="experiments/demo_registry",
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=True
    )

    # Crear dataloaders
    train_loader, val_loader = create_dummy_dataloaders()

    # Descubrir neurona con NAS
    result = lab.discover_nas(
        train_loader=train_loader,
        val_loader=val_loader,
        strategy='random',  # 'darts', 'enas', 'random'
        epochs=10,
        num_channels=16,
        auto_register=True
    )

    print("\n✅ Neurona descubierta y registrada!")
    print(f"   ID: {result['neuron_id']}")
    print(f"   Arquitectura: {result['architecture']}")
    print(f"   Score: {result['benchmark_results']['aggregate_score']:.2f}/100")

    return lab


def example_3_hybrid_discovery():
    """Ejemplo 3: Descubrimiento híbrido (Genetic + NAS)"""
    print("\n" + "="*80)
    print("EJEMPLO 3: DESCUBRIMIENTO HÍBRIDO")
    print("="*80)

    # Inicializar laboratorio
    lab = NeuronLaboratory(
        registry_dir="experiments/demo_registry",
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=True
    )

    # Crear dataloaders
    train_loader, val_loader = create_dummy_dataloaders()

    # Descubrimiento híbrido
    result = lab.discover_hybrid(
        train_loader=train_loader,
        val_loader=val_loader,
        genetic_generations=5,
        nas_epochs=5,
        auto_register=True
    )

    print("\n✅ Mejor neurona seleccionada!")
    print(f"   Ganador: {result['winner']}")
    print(f"   ID: {result['best_result']['neuron_id']}")

    return lab


def example_4_analysis():
    """Ejemplo 4: Análisis y comparación de neuronas"""
    print("\n" + "="*80)
    print("EJEMPLO 4: ANÁLISIS Y COMPARACIÓN")
    print("="*80)

    # Inicializar laboratorio
    lab = NeuronLaboratory(
        registry_dir="experiments/demo_registry",
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=True
    )

    # Mostrar leaderboard
    lab.get_leaderboard(n=10)

    # Obtener top neuronas
    top_neurons = lab.registry.get_top(n=3)

    if len(top_neurons) >= 2:
        # Analizar primera neurona
        print("\n📊 ANÁLISIS DETALLADO")
        print("="*60)
        analysis = lab.analyze_neuron(top_neurons[0].neuron_id)
        print(f"Neurona: {analysis['name']}")
        print(f"Fórmula: {analysis['formula']}")
        print(f"Fortalezas: {', '.join(analysis['strengths'])}")
        print(f"Debilidades: {', '.join(analysis['weaknesses'])}")

        # Comparar top 2
        print("\n🔬 COMPARACIÓN")
        print("="*60)
        comparison = lab.compare_neurons([
            top_neurons[0].neuron_id,
            top_neurons[1].neuron_id
        ])

        for i, neuron in enumerate(comparison['neurons']):
            print(f"\nNeurona {i+1}: {neuron['name']}")
            print(f"  Fórmula: {neuron['formula']}")
            print(f"  Fuente: {neuron['source']}")

    return lab


def example_5_integration():
    """Ejemplo 5: Integración al sistema principal"""
    print("\n" + "="*80)
    print("EJEMPLO 5: INTEGRACIÓN AL CORE")
    print("="*80)

    # Inicializar laboratorio
    lab = NeuronLaboratory(
        registry_dir="experiments/demo_registry",
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=True
    )

    # Obtener mejor neurona
    top_neurons = lab.registry.get_top(n=1)

    if top_neurons:
        best_neuron = top_neurons[0]

        print("\n🔧 Integrando mejor neurona al sistema...")
        print(f"   Neurona: {best_neuron.name}")
        print(f"   Score: {best_neuron.metrics.get('aggregate_score', 0):.2f}/100")

        # Generar código de integración
        output_path = f"experiments/integrated_{best_neuron.name.replace(' ', '_')}.py"
        lab.integrate_to_core(
            neuron_id=best_neuron.neuron_id,
            output_path=output_path
        )

        print("\n✅ Código generado!")
        print("   Puedes copiar el archivo a: zenith_core/layers/")
    else:
        print("⚠️ No hay neuronas en el registro. Ejecuta primero los ejemplos 1-3.")

    return lab


def example_6_full_workflow():
    """Ejemplo 6: Workflow completo"""
    print("\n" + "="*80)
    print("EJEMPLO 6: WORKFLOW COMPLETO")
    print("="*80)

    # Inicializar laboratorio
    lab = NeuronLaboratory(
        registry_dir="experiments/full_workflow",
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=True
    )

    # Crear dataloaders
    train_loader, val_loader = create_dummy_dataloaders()

    # 1. Descubrimiento genético
    print("\n📍 FASE 1: Descubrimiento Genético")
    lab.discover_genetic(
        population_size=20,
        generations=5,
        auto_register=True
    )

    # 2. Descubrimiento NAS
    print("\n📍 FASE 2: Neural Architecture Search")
    lab.discover_nas(
        train_loader=train_loader,
        val_loader=val_loader,
        strategy='random',
        epochs=5,
        auto_register=True
    )

    # 3. Análisis
    print("\n📍 FASE 3: Análisis de Resultados")
    lab.get_leaderboard(n=5)

    # 4. Exportar reporte
    print("\n📍 FASE 4: Exportar Reporte")
    lab.export_experiment_report("experiments/full_workflow_report.json")

    # 5. Visualizar progreso
    print("\n📍 FASE 5: Visualización")
    lab.plot_experiment_history(save_path="experiments/progress.png")

    # 6. Integrar mejor neurona
    print("\n📍 FASE 6: Integración")
    top_neurons = lab.registry.get_top(n=1)
    if top_neurons:
        lab.integrate_to_core(
            neuron_id=top_neurons[0].neuron_id,
            output_path="experiments/best_neuron.py"
        )

    print("\n" + "="*80)
    print("✅ WORKFLOW COMPLETO FINALIZADO")
    print("="*80)

    return lab


def main():
    """Función principal"""
    print("\n" + "="*80)
    print("🧬 ZENITH NEURON LABORATORY - EJEMPLOS")
    print("="*80)
    print("\nSelecciona un ejemplo:")
    print("  1. Descubrimiento Genético")
    print("  2. Neural Architecture Search (NAS)")
    print("  3. Descubrimiento Híbrido")
    print("  4. Análisis y Comparación")
    print("  5. Integración al Core")
    print("  6. Workflow Completo")
    print("  0. Salir")

    choice = input("\nOpción: ").strip()

    if choice == '1':
        example_1_genetic_discovery()
    elif choice == '2':
        example_2_nas_discovery()
    elif choice == '3':
        example_3_hybrid_discovery()
    elif choice == '4':
        example_4_analysis()
    elif choice == '5':
        example_5_integration()
    elif choice == '6':
        example_6_full_workflow()
    elif choice == '0':
        print("\n👋 Hasta luego!")
        return
    else:
        print("\n⚠️ Opción inválida")
        return

    print("\n" + "="*80)
    print("✅ EJEMPLO COMPLETADO")
    print("="*80)


if __name__ == "__main__":
    main()
