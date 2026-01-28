#!/usr/bin/env python3
"""
🧪 EXPERIMENTO REAL CON AUTO-COMMIT
====================================
Versión mejorada del experimento real que hace commit y push automático.

Autor: Luis Agreda
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Importar auto-commit
from orchestrator.auto_commit import AutoCommitContext

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import json
import time
from datetime import datetime


def create_real_dataloaders():
    """Crea dataloaders más realistas"""
    x_train = torch.randn(1000, 1, 28, 28)
    y_train = torch.randint(0, 10, (1000,))
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    x_val = torch.randn(300, 1, 28, 28)
    y_val = torch.randint(0, 10, (300,))
    val_dataset = TensorDataset(x_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    return train_loader, val_loader


def run_full_experiment():
    """Ejecuta experimento completo"""
    
    from zenith_core.experimental import NeuronLaboratory
    
    # Crear directorio de experimento
    exp_dir = f"experiments/auto_experiment_{int(time.time())}"
    os.makedirs(exp_dir, exist_ok=True)
    
    print(f"\n📁 Directorio de experimento: {exp_dir}")
    
    # Inicializar laboratorio
    lab = NeuronLaboratory(
        registry_dir=f"{exp_dir}/registry",
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=True
    )
    
    # Crear dataloaders
    train_loader, val_loader = create_real_dataloaders()
    
    # Experimento 1: Genético
    print("\n🧬 EXPERIMENTO 1: GENÉTICO")
    genetic_result = lab.discover_genetic(
        population_size=20,
        generations=10,
        max_depth=4,
        auto_register=True
    )
    
    genetic_json = f"{exp_dir}/genetic_experiment.json"
    with open(genetic_json, 'w') as f:
        json.dump({
            'experiment_type': 'genetic',
            'timestamp': datetime.now().isoformat(),
            'results': genetic_result,
            'evolution_history': lab.genetic_generator.history
        }, f, indent=2)
    
    # Experimento 2: NAS
    print("\n🔬 EXPERIMENTO 2: NAS")
    nas_result = lab.discover_nas(
        train_loader=train_loader,
        val_loader=val_loader,
        strategy='random',
        epochs=10,
        num_channels=16,
        auto_register=True
    )
    
    nas_json = f"{exp_dir}/nas_experiment.json"
    with open(nas_json, 'w') as f:
        json.dump({
            'experiment_type': 'nas',
            'timestamp': datetime.now().isoformat(),
            'results': nas_result,
            'search_history': lab.nas_generator.search_history
        }, f, indent=2)
    
    # Experimento 3: Híbrido
    print("\n🔄 EXPERIMENTO 3: HÍBRIDO")
    hybrid_result = lab.discover_hybrid(
        train_loader=train_loader,
        val_loader=val_loader,
        genetic_generations=5,
        nas_epochs=5,
        auto_register=True
    )
    
    hybrid_json = f"{exp_dir}/hybrid_experiment.json"
    with open(hybrid_json, 'w') as f:
        json.dump({
            'experiment_type': 'hybrid',
            'timestamp': datetime.now().isoformat(),
            'results': hybrid_result
        }, f, indent=2)
    
    # Análisis
    print("\n📊 ANÁLISIS")
    top_neurons = lab.registry.get_top(n=5)
    
    analyses = []
    for neuron in top_neurons:
        analysis = lab.analyze_neuron(neuron.neuron_id)
        analyses.append(analysis)
    
    analysis_json = f"{exp_dir}/neuron_analysis.json"
    with open(analysis_json, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'top_neurons': [n.to_dict() for n in top_neurons],
            'detailed_analysis': analyses
        }, f, indent=2)
    
    # Leaderboard
    lab.get_leaderboard(n=10)
    leaderboard = lab.registry.get_leaderboard()
    leaderboard_json = f"{exp_dir}/leaderboard.json"
    with open(leaderboard_json, 'w') as f:
        json.dump(leaderboard, f, indent=2)
    
    # Gráficos
    try:
        progress_plot = f"{exp_dir}/experiment_progress.png"
        lab.plot_experiment_history(save_path=progress_plot)
    except:
        pass
    
    # Exportar mejor neurona
    if top_neurons:
        best_neuron = top_neurons[0]
        code_path = f"{exp_dir}/best_neuron.py"
        lab.integrate_to_core(neuron_id=best_neuron.neuron_id, output_path=code_path)
        
        export_dir = f"{exp_dir}/best_neuron_export"
        lab.registry.export_neuron(best_neuron.neuron_id, export_dir)
    
    # Reporte final
    report_path = f"{exp_dir}/experiment_report.json"
    lab.export_experiment_report(report_path)
    
    stats = lab.registry.stats()
    stats_json = f"{exp_dir}/registry_stats.json"
    with open(stats_json, 'w') as f:
        json.dump(stats, f, indent=2)
    
    state_path = f"{exp_dir}/lab_state.json"
    lab.save_state(state_path)
    
    print(f"\n✅ Experimento completado: {exp_dir}")
    
    return {
        'exp_dir': exp_dir,
        'stats': stats,
        'files': [
            genetic_json,
            nas_json,
            hybrid_json,
            analysis_json,
            leaderboard_json,
            report_path,
            stats_json,
            state_path
        ]
    }


if __name__ == "__main__":
    try:
        # Usar context manager para auto-commit
        with AutoCommitContext(
            commit_message="auto: Real experiment with neuron discovery",
            auto_push=True
        ) as ctx:
            
            result = run_full_experiment()
            
            # Añadir metadata
            ctx.add_metadata("experiment_dir", result['exp_dir'])
            ctx.add_metadata("total_neurons", result['stats']['total_neurons'])
            ctx.add_metadata("average_score", result['stats']['average_score'])
            
            # Añadir archivos generados
            for file in result['files']:
                ctx.add_file(file)
            
            print("\n🎉 Experimento completado y commiteado automáticamente!")
        
        sys.exit(0)
        
    except Exception as e:
        print(f"\n❌ Error en experimento: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
