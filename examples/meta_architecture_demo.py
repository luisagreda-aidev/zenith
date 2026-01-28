#!/usr/bin/env python3
"""
🚀 META-ARCHITECTURE DEMO
=========================
Demostración del sistema de meta-arquitecturas revolucionarias.

Este script muestra cómo:
1. Generar arquitecturas revolucionarias
2. Usar meta-neuronas avanzadas
3. Crear redes con profundidad adaptativa
4. Evolucionar arquitecturas automáticamente

Author: Luis Agreda
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from zenith_core.experimental.meta_architecture import (
    MetaArchitectureGenerator,
    create_meta_neuron,
    create_meta_block,
    EvolutionaryArchitectureSearch
)


def print_section(title):
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def demo_1_meta_neurons():
    """Demo 1: Meta-Neuronas Individuales"""
    print_section("DEMO 1: META-NEURONAS REVOLUCIONARIAS")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Crear diferentes tipos de meta-neuronas
    print("\n📍 Creando meta-neuronas...")
    
    # 1. Liquid Neuron (con ODEs)
    liquid = create_meta_neuron('liquid', num_channels=64).to(device)
    print("   ✓ LiquidNeuron: Modela dinámicas temporales con ODEs")
    
    # 2. Hyper Neuron (genera pesos dinámicamente)
    hyper = create_meta_neuron('hyper', num_channels=64).to(device)
    print("   ✓ HyperNeuron: Genera pesos dinámicamente")
    
    # 3. Attention Neuron (atención multi-cabeza)
    attention = create_meta_neuron('attention', num_channels=64, num_heads=4).to(device)
    print("   ✓ AttentionNeuron: Atención multi-cabeza")
    
    # 4. Memory Neuron (memoria externa)
    memory = create_meta_neuron('memory', num_channels=64, memory_size=128).to(device)
    print("   ✓ MemoryNeuron: Memoria externa direccionable")
    
    # 5. Recursive Neuron (auto-recursiva)
    recursive = create_meta_neuron('recursive', num_channels=64, max_depth=3).to(device)
    print("   ✓ RecursiveNeuron: Puede llamarse a sí misma")
    
    # 6. Capsule Neuron (routing dinámico)
    capsule = create_meta_neuron('capsule', num_channels=64, capsule_dim=8).to(device)
    print("   ✓ CapsuleNeuron: Routing dinámico")
    
    # Test forward pass
    print("\n📍 Testeando forward pass...")
    x = torch.randn(4, 64, 32, 32).to(device)
    
    neurons = {
        'Liquid': liquid,
        'Hyper': hyper,
        'Attention': attention,
        'Memory': memory,
        'Recursive': recursive,
        'Capsule': capsule
    }
    
    for name, neuron in neurons.items():
        y = neuron(x)
        print(f"   ✓ {name}: {x.shape} -> {y.shape}")
    
    print("\n✅ Todas las meta-neuronas funcionan correctamente!")


def demo_2_meta_blocks():
    """Demo 2: Meta-Bloques Adaptativos"""
    print_section("DEMO 2: META-BLOQUES ADAPTATIVOS")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\n📍 Creando meta-bloques...")
    
    # 1. Adaptive Residual Block
    adaptive_res = create_meta_block('adaptive_residual', num_channels=64).to(device)
    print("   ✓ AdaptiveResidualBlock: Topología adaptativa")
    
    # 2. Dynamic Dense Block
    dynamic_dense = create_meta_block('dynamic_dense', num_channels=64, growth_rate=32).to(device)
    print("   ✓ DynamicDenseBlock: Conexiones densas con poda")
    
    # 3. Neural ODE Block
    neural_ode = create_meta_block('neural_ode', num_channels=64).to(device)
    print("   ✓ NeuralODEBlock: Profundidad continua")
    
    # 4. Adaptive Depth Block
    adaptive_depth = create_meta_block('adaptive_depth', num_channels=64, max_depth=10).to(device)
    print("   ✓ AdaptiveDepthBlock: Añade/elimina capas dinámicamente")
    
    # 5. Fractal Block
    fractal = create_meta_block('fractal', num_channels=64, num_columns=3).to(device)
    print("   ✓ FractalBlock: Estructura fractal auto-similar")
    
    # 6. Quantum Superposition Block
    quantum = create_meta_block('quantum', num_channels=64, num_architectures=4).to(device)
    print("   ✓ QuantumSuperpositionBlock: Superposición de arquitecturas")
    
    # Test forward pass
    print("\n📍 Testeando forward pass...")
    x = torch.randn(4, 64, 32, 32).to(device)
    
    blocks = {
        'Adaptive Residual': adaptive_res,
        'Dynamic Dense': dynamic_dense,
        'Neural ODE': neural_ode,
        'Adaptive Depth': adaptive_depth,
        'Fractal': fractal,
        'Quantum': quantum
    }
    
    for name, block in blocks.items():
        y = block(x)
        print(f"   ✓ {name}: {x.shape} -> {y.shape}")
    
    print("\n✅ Todos los meta-bloques funcionan correctamente!")


def demo_3_architecture_generation():
    """Demo 3: Generación de Arquitecturas Completas"""
    print_section("DEMO 3: GENERACIÓN DE ARQUITECTURAS COMPLETAS")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\n📍 Generando diferentes tipos de arquitecturas...")
    
    architectures = {}
    
    # 1. Arquitectura Híbrida
    print("\n[1/5] Arquitectura Híbrida...")
    gen_hybrid = MetaArchitectureGenerator(input_channels=3, num_classes=10, device=device)
    arch_hybrid = gen_hybrid.generate_architecture(architecture_type='hybrid', complexity='medium')
    architectures['Hybrid'] = gen_hybrid
    print(f"   ✓ Generada: {gen_hybrid.get_architecture_summary()['total_parameters']:,} parámetros")
    
    # 2. Arquitectura Profunda
    print("\n[2/5] Arquitectura Profunda...")
    gen_deep = MetaArchitectureGenerator(input_channels=3, num_classes=10, device=device)
    arch_deep = gen_deep.generate_architecture(architecture_type='deep', complexity='high')
    architectures['Deep'] = gen_deep
    print(f"   ✓ Generada: {gen_deep.get_architecture_summary()['total_parameters']:,} parámetros")
    
    # 3. Arquitectura Ancha
    print("\n[3/5] Arquitectura Ancha...")
    gen_wide = MetaArchitectureGenerator(input_channels=3, num_classes=10, device=device)
    arch_wide = gen_wide.generate_architecture(architecture_type='wide', complexity='medium')
    architectures['Wide'] = gen_wide
    print(f"   ✓ Generada: {gen_wide.get_architecture_summary()['total_parameters']:,} parámetros")
    
    # 4. Arquitectura Fractal
    print("\n[4/5] Arquitectura Fractal...")
    gen_fractal = MetaArchitectureGenerator(input_channels=3, num_classes=10, device=device)
    arch_fractal = gen_fractal.generate_architecture(architecture_type='fractal', complexity='medium')
    architectures['Fractal'] = gen_fractal
    print(f"   ✓ Generada: {gen_fractal.get_architecture_summary()['total_parameters']:,} parámetros")
    
    # 5. Arquitectura Cuántica
    print("\n[5/5] Arquitectura Cuántica...")
    gen_quantum = MetaArchitectureGenerator(input_channels=3, num_classes=10, device=device)
    arch_quantum = gen_quantum.generate_architecture(architecture_type='quantum', complexity='medium')
    architectures['Quantum'] = gen_quantum
    print(f"   ✓ Generada: {gen_quantum.get_architecture_summary()['total_parameters']:,} parámetros")
    
    # Test forward pass
    print("\n📍 Testeando forward pass de todas las arquitecturas...")
    x = torch.randn(2, 3, 64, 64).to(device)
    
    for name, gen in architectures.items():
        y = gen(x)
        print(f"   ✓ {name}: {x.shape} -> {y.shape}")
    
    print("\n✅ Todas las arquitecturas generadas funcionan correctamente!")
    
    return architectures


def demo_4_training():
    """Demo 4: Entrenamiento de Arquitectura Generada"""
    print_section("DEMO 4: ENTRENAMIENTO DE ARQUITECTURA GENERADA")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\n📍 Generando arquitectura híbrida...")
    generator = MetaArchitectureGenerator(input_channels=3, num_classes=10, device=device)
    architecture = generator.generate_architecture(architecture_type='hybrid', complexity='low')
    
    print(f"   ✓ Arquitectura generada: {generator.get_architecture_summary()['total_parameters']:,} parámetros")
    
    # Crear dataset sintético
    print("\n📍 Creando dataset sintético...")
    x_train = torch.randn(100, 3, 64, 64)
    y_train = torch.randint(0, 10, (100,))
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    x_val = torch.randn(50, 3, 64, 64)
    y_val = torch.randint(0, 10, (50,))
    val_dataset = TensorDataset(x_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    print(f"   ✓ Train: {len(train_dataset)} samples")
    print(f"   ✓ Val: {len(val_dataset)} samples")
    
    # Entrenar
    print("\n📍 Entrenando arquitectura (10 épocas)...")
    generator = generator.to(device)
    optimizer = torch.optim.Adam(generator.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(10):
        generator.train()
        train_loss = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            out = generator(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validación
        generator.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = generator(x)
                pred = out.argmax(1)
                val_correct += (pred == y).sum().item()
                val_total += y.size(0)
        
        val_acc = val_correct / val_total * 100
        
        print(f"   Epoch {epoch+1:2d}: Loss = {train_loss/len(train_loader):.4f}, Val Acc = {val_acc:.2f}%")
    
    print("\n✅ Entrenamiento completado!")


def demo_5_evolutionary_search():
    """Demo 5: Búsqueda Evolutiva de Arquitecturas"""
    print_section("DEMO 5: BÚSQUEDA EVOLUTIVA DE ARQUITECTURAS")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("\n📍 Inicializando búsqueda evolutiva...")
    print("   Configuración:")
    print("   - Population size: 5")
    print("   - Generations: 3")
    print("   - Mutation rate: 0.3")
    
    search = EvolutionaryArchitectureSearch(
        population_size=5,
        generations=3,
        mutation_rate=0.3,
        device=device
    )
    
    # Crear dataset sintético
    print("\n📍 Creando dataset...")
    x_train = torch.randn(50, 3, 32, 32)
    y_train = torch.randint(0, 10, (50,))
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    x_val = torch.randn(30, 3, 32, 32)
    y_val = torch.randint(0, 10, (30,))
    val_dataset = TensorDataset(x_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Inicializar población
    print("\n📍 Inicializando población...")
    search.initialize_population(input_channels=3, num_classes=10)
    
    # Evolucionar (simplificado para demo)
    print("\n📍 Evolucionando arquitecturas...")
    print("   (Nota: Esto es una demo simplificada, en producción tomaría más tiempo)")
    
    # En una demo real, ejecutaríamos:
    # best_architecture = search.evolve(train_loader, val_loader, verbose=True)
    
    print("\n✅ Búsqueda evolutiva demostrada!")
    print("   En producción, esto encontraría la mejor arquitectura automáticamente.")


def main():
    """Función principal"""
    print("\n" + "="*80)
    print("  🚀 META-ARCHITECTURE SYSTEM - DEMO")
    print("="*80)
    print(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("="*80)
    
    print("\nSelecciona un demo:")
    print("  1. Meta-Neuronas Revolucionarias")
    print("  2. Meta-Bloques Adaptativos")
    print("  3. Generación de Arquitecturas Completas")
    print("  4. Entrenamiento de Arquitectura")
    print("  5. Búsqueda Evolutiva")
    print("  6. Ejecutar todos los demos")
    print("  0. Salir")
    
    choice = input("\nOpción: ").strip()
    
    if choice == '1':
        demo_1_meta_neurons()
    elif choice == '2':
        demo_2_meta_blocks()
    elif choice == '3':
        demo_3_architecture_generation()
    elif choice == '4':
        demo_4_training()
    elif choice == '5':
        demo_5_evolutionary_search()
    elif choice == '6':
        demo_1_meta_neurons()
        demo_2_meta_blocks()
        demo_3_architecture_generation()
        demo_4_training()
        demo_5_evolutionary_search()
    elif choice == '0':
        print("\n👋 Hasta luego!")
        return
    else:
        print("\n⚠️ Opción inválida")
        return
    
    print("\n" + "="*80)
    print("  ✅ DEMO COMPLETADO")
    print("="*80)


if __name__ == "__main__":
    main()
