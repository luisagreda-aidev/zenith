#!/usr/bin/env python3
"""
📊 BENCHMARK RUNNER CON AUTO-COMMIT
====================================
Ejecuta benchmarks y hace commit/push automático de resultados.

Autor: Luis Agreda
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from orchestrator.auto_commit import AutoCommitContext
import subprocess
import json
from datetime import datetime


def run_medmnist_benchmark(dataset: str = "pathmnist", epochs: int = 10, batch_size: int = 128):
    """Ejecuta benchmark de MedMNIST"""
    
    print(f"\n📊 Ejecutando benchmark MedMNIST")
    print(f"   Dataset: {dataset}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch_size}")
    
    # Ejecutar benchmark
    result = subprocess.run(
        [
            "python3",
            "benchmarks/medmnist_2d/main.py",
            "--dataset", dataset,
            "--epochs", str(epochs),
            "--batch_size", str(batch_size)
        ],
        cwd="/home/zenith",
        capture_output=True,
        text=True
    )
    
    success = result.returncode == 0
    
    if success:
        print(f"✅ Benchmark completado exitosamente")
    else:
        print(f"❌ Benchmark falló")
        print(f"Error: {result.stderr}")
    
    return {
        'success': success,
        'dataset': dataset,
        'epochs': epochs,
        'batch_size': batch_size,
        'stdout': result.stdout,
        'stderr': result.stderr
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Benchmark runner con auto-commit")
    parser.add_argument("--dataset", type=str, default="pathmnist", help="Dataset de MedMNIST")
    parser.add_argument("--epochs", type=int, default=10, help="Número de épocas")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--no-push", action="store_true", help="No hacer push automático")
    
    args = parser.parse_args()
    
    try:
        # Usar context manager para auto-commit
        with AutoCommitContext(
            commit_message=f"auto: MedMNIST benchmark - {args.dataset}",
            auto_push=not args.no_push
        ) as ctx:
            
            result = run_medmnist_benchmark(
                dataset=args.dataset,
                epochs=args.epochs,
                batch_size=args.batch_size
            )
            
            # Añadir metadata
            ctx.add_metadata("dataset", args.dataset)
            ctx.add_metadata("epochs", args.epochs)
            ctx.add_metadata("batch_size", args.batch_size)
            ctx.add_metadata("success", result['success'])
            
            # Guardar resultado
            result_path = f"execution_reports/benchmark_{args.dataset}_{int(datetime.now().timestamp())}.json"
            os.makedirs(os.path.dirname(result_path), exist_ok=True)
            
            with open(result_path, 'w') as f:
                json.dump({
                    'timestamp': datetime.now().isoformat(),
                    'benchmark': 'medmnist',
                    'result': result
                }, f, indent=2)
            
            ctx.add_file(result_path)
            
            # Añadir logs si existen
            log_dir = "logs"
            if os.path.exists(log_dir):
                for file in os.listdir(log_dir):
                    if file.endswith('.json'):
                        ctx.add_file(os.path.join(log_dir, file))
            
            print("\n🎉 Benchmark completado y commiteado automáticamente!")
        
        sys.exit(0 if result['success'] else 1)
        
    except Exception as e:
        print(f"\n❌ Error en benchmark: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
