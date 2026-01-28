#!/usr/bin/env python3
"""
🚀 EJECUCIÓN AUTOMATIZADA DEL BENCHMARK SOTA
=============================================
Ejecuta el benchmark completo en todos los datasets y hace commit automático.

Autor: Luis Agreda
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import subprocess
import json
from datetime import datetime
from orchestrator.auto_commit import AutoCommitContext


def run_sota_benchmark_auto(
    architectures='all',
    datasets='pathmnist,chestmnist',  # Empezar con 2 para probar
    n_trials=20,
    epochs_per_trial=20,
    final_epochs=50
):
    """Ejecuta benchmark SOTA con auto-commit"""
    
    print("\n" + "="*80)
    print("  🚀 BENCHMARK SOTA AUTOMATIZADO")
    print("="*80)
    
    with AutoCommitContext(
        commit_message=f"auto: SOTA benchmark completed - {datasets}",
        auto_push=True
    ) as ctx:
        
        # Ejecutar benchmark
        result = subprocess.run(
            [
                "python3",
                "benchmarks/medmnist_2d/sota_benchmark.py",
                "--architectures", architectures,
                "--datasets", datasets,
                "--n_trials", str(n_trials),
                "--epochs_per_trial", str(epochs_per_trial),
                "--final_epochs", str(final_epochs)
            ],
            cwd="/home/zenith",
            capture_output=True,
            text=True
        )
        
        print(result.stdout)
        
        if result.returncode != 0:
            print(f"❌ Error: {result.stderr}")
            return False
        
        # Añadir archivos generados
        ctx.add_file("benchmarks/medmnist_2d/sota_results/")
        ctx.add_metadata("architectures", architectures)
        ctx.add_metadata("datasets", datasets)
        ctx.add_metadata("n_trials", n_trials)
        
        print("\n✅ Benchmark completado y commiteado automáticamente!")
        
        return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--architectures", type=str, default="all")
    parser.add_argument("--datasets", type=str, default="pathmnist,chestmnist")
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument("--epochs_per_trial", type=int, default=20)
    parser.add_argument("--final_epochs", type=int, default=50)
    args = parser.parse_args()
    
    success = run_sota_benchmark_auto(
        args.architectures,
        args.datasets,
        args.n_trials,
        args.epochs_per_trial,
        args.final_epochs
    )
    
    sys.exit(0 if success else 1)
