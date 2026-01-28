"""
🏆 ZENITH SOTA BENCHMARK SYSTEM
================================
Sistema completo para superar los benchmarks de MedMNIST2D.

Objetivos:
- Probar TODAS las arquitecturas Zenith
- En TODOS los datasets de MedMNIST2D
- Optimizar hiperparámetros con Optuna
- Medir Accuracy Y AUC
- Guardar top 3 modelos por arquitectura
- Superar ResNet-18/50, AutoML, AutoKeras

Datasets MedMNIST2D (12 total):
1. PathMNIST
2. ChestMNIST
3. DermaMNIST
4. OCTMNIST
5. PneumoniaMNIST
6. RetinaMNIST
7. BreastMNIST
8. BloodMNIST
9. TissueMNIST
10. OrganAMNIST
11. OrganCMNIST
12. OrganSMNIST

Autor: Luis Agreda
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import time
import json
import optuna
from sklearn.metrics import roc_auc_score
import numpy as np
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from zenith_core.telemetry import ZenithTelemetry
from benchmarks.medmnist_2d.dataset import get_loader
from zenith_core.layers.omni import OmniNeuron
from zenith_core.layers.kan import ZenithKANLayer
from zenith_core.experimental import NeuronLaboratory
from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
from zenith_core.experimental.meta_architecture import MetaArchitectureGenerator


# ============================================================================
# ARQUITECTURAS
# ============================================================================

class ZenithNet2D(nn.Module):
    """ZenithNet2D con hiperparámetros optimizables"""
    def __init__(self, in_channels, num_classes, base_dim=32, dropout=0.5):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, 3, padding=1),
            OmniNeuron(base_dim),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim, base_dim*2, 3, padding=1),
            OmniNeuron(base_dim*2),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim*2, base_dim*4, 3, padding=1),
            OmniNeuron(base_dim*4),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim*4, base_dim*8, 3, padding=1),
            OmniNeuron(base_dim*8),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            ZenithKANLayer(base_dim*8, num_classes, grid_size=5, spline_order=3)
        )
        
    def forward(self, x):
        feats = self.features(x)
        return self.classifier(feats)


class PureOmniNet(nn.Module):
    """Pure OmniNeuron con hiperparámetros optimizables"""
    def __init__(self, in_channels, num_classes, base_dim=32, dropout=0.5):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, 3, padding=1),
            OmniNeuron(base_dim),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim, base_dim*2, 3, padding=1),
            OmniNeuron(base_dim*2),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim*2, base_dim*4, 3, padding=1),
            OmniNeuron(base_dim*4),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_dim*4, 128),
            OmniNeuron(128),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        feats = self.features(x)
        return self.classifier(feats)


# ============================================================================
# TRAINER CON AUC
# ============================================================================

class SOTATrainer:
    def __init__(self, dataset, batch_size, lr, device, model, weight_decay=1e-2):
        self.device = device
        self.dataset = dataset
        
        # Data
        self.loaders, self.n_channels, self.n_classes = get_loader(dataset, batch_size)
        
        # Model
        self.model = model.to(device)
        
        # Optimizer
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=50)
    
    def run_epoch(self):
        self.model.train()
        train_loss = 0
        for x, y in self.loaders['train']:
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True).squeeze()
            
            self.optimizer.zero_grad(set_to_none=True)
            out = self.model(x)
            loss = self.criterion(out, y)
            loss.backward()
            self.optimizer.step()
            train_loss += loss.item()
        
        self.scheduler.step()
        return train_loss / len(self.loaders['train'])
    
    def validate(self):
        """Valida y retorna accuracy Y AUC"""
        self.model.eval()
        all_preds = []
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for x, y in self.loaders['val']:
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True).squeeze()
                out = self.model(x)
                
                # Predictions
                pred = out.argmax(dim=1)
                all_preds.extend(pred.cpu().numpy())
                
                # Probabilities para AUC
                probs = torch.softmax(out, dim=1)
                all_probs.extend(probs.cpu().numpy())
                
                # Labels
                all_labels.extend(y.cpu().numpy())
        
        # Accuracy
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        accuracy = 100 * (all_preds == all_labels).mean()
        
        # AUC (multi-class)
        all_probs = np.array(all_probs)
        try:
            if self.n_classes == 2:
                auc = roc_auc_score(all_labels, all_probs[:, 1])
            else:
                auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
        except:
            auc = 0.0
        
        return accuracy, auc


# ============================================================================
# OPTUNA OPTIMIZATION
# ============================================================================

def objective(trial, architecture_name, dataset, device, n_channels, n_classes, epochs=30):
    """Función objetivo para Optuna"""
    
    # Hiperparámetros a optimizar
    base_dim = trial.suggest_categorical('base_dim', [32, 48, 64])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [64, 128, 256])
    dropout = trial.suggest_float('dropout', 0.3, 0.7)
    weight_decay = trial.suggest_float('weight_decay', 1e-4, 1e-1, log=True)
    
    # Crear modelo según arquitectura
    if architecture_name == 'ZenithNet2D':
        model = ZenithNet2D(n_channels, n_classes, base_dim, dropout)
    elif architecture_name == 'PureOmniNet':
        model = PureOmniNet(n_channels, n_classes, base_dim, dropout)
    else:
        raise ValueError(f"Unknown architecture: {architecture_name}")
    
    # Entrenar
    trainer = SOTATrainer(dataset, batch_size, lr, device, model, weight_decay)
    
    best_auc = 0
    for epoch in range(epochs):
        loss = trainer.run_epoch()
        acc, auc = trainer.validate()
        
        if auc > best_auc:
            best_auc = auc
        
        # Pruning
        trial.report(auc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
    
    return best_auc


# ============================================================================
# BENCHMARK COMPLETO
# ============================================================================

def run_sota_benchmark(
    architecture_name,
    dataset,
    device,
    n_trials=50,
    epochs_per_trial=30,
    final_epochs=100,
    output_dir="benchmarks/medmnist_2d/sota_results"
):
    """
    Ejecuta benchmark completo para una arquitectura en un dataset.
    
    Returns:
        Dict con mejores resultados y modelos guardados
    """
    
    print(f"\n{'='*80}")
    print(f"  🏆 SOTA BENCHMARK: {architecture_name} on {dataset}")
    print(f"{'='*80}")
    
    # Crear directorio de salida
    arch_dir = f"{output_dir}/{architecture_name}/{dataset}"
    os.makedirs(arch_dir, exist_ok=True)
    
    # Obtener info del dataset
    loaders, n_channels, n_classes = get_loader(dataset, 128)
    
    print(f"\n📊 Dataset Info:")
    print(f"   Channels: {n_channels}")
    print(f"   Classes: {n_classes}")
    print(f"   Train samples: {len(loaders['train'].dataset)}")
    print(f"   Val samples: {len(loaders['val'].dataset)}")
    
    # Optimización con Optuna
    print(f"\n🔬 Optimizando hiperparámetros ({n_trials} trials)...")
    
    study = optuna.create_study(
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    
    study.optimize(
        lambda trial: objective(trial, architecture_name, dataset, device, n_channels, n_classes, epochs_per_trial),
        n_trials=n_trials,
        show_progress_bar=True
    )
    
    print(f"\n✅ Optimización completada!")
    print(f"   Best AUC: {study.best_value:.4f}")
    print(f"   Best params: {study.best_params}")
    
    # Entrenar top 3 modelos con mejores hiperparámetros
    print(f"\n🏆 Entrenando top 3 modelos ({final_epochs} epochs cada uno)...")
    
    top_3_trials = sorted(study.trials, key=lambda t: t.value if t.value else 0, reverse=True)[:3]
    top_3_results = []
    
    for rank, trial in enumerate(top_3_trials, 1):
        print(f"\n   [{rank}/3] Training con params: {trial.params}")
        
        # Crear modelo con mejores params
        if architecture_name == 'ZenithNet2D':
            model = ZenithNet2D(
                n_channels, n_classes,
                trial.params['base_dim'],
                trial.params['dropout']
            )
        elif architecture_name == 'PureOmniNet':
            model = PureOmniNet(
                n_channels, n_classes,
                trial.params['base_dim'],
                trial.params['dropout']
            )
        
        # Entrenar
        trainer = SOTATrainer(
            dataset,
            trial.params['batch_size'],
            trial.params['lr'],
            device,
            model,
            trial.params['weight_decay']
        )
        
        best_acc = 0
        best_auc = 0
        history = []
        
        for epoch in range(final_epochs):
            loss = trainer.run_epoch()
            acc, auc = trainer.validate()
            
            history.append({
                'epoch': epoch + 1,
                'loss': loss,
                'accuracy': acc,
                'auc': auc
            })
            
            if auc > best_auc:
                best_auc = auc
                best_acc = acc
                
                # Guardar mejor modelo
                model_path = f"{arch_dir}/rank{rank}_model.pt"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'params': trial.params,
                    'accuracy': acc,
                    'auc': auc,
                    'epoch': epoch + 1
                }, model_path)
            
            if (epoch + 1) % 20 == 0:
                print(f"      Epoch {epoch+1}: Loss={loss:.4f}, Acc={acc:.2f}%, AUC={auc:.4f}")
        
        print(f"   ✅ Rank {rank}: Best Acc={best_acc:.2f}%, Best AUC={best_auc:.4f}")
        
        # Guardar resultados
        result = {
            'rank': rank,
            'params': trial.params,
            'best_accuracy': best_acc,
            'best_auc': best_auc,
            'history': history,
            'model_path': model_path
        }
        top_3_results.append(result)
        
        # Guardar JSON individual
        result_json = f"{arch_dir}/rank{rank}_results.json"
        with open(result_json, 'w') as f:
            json.dump(result, f, indent=2)
    
    # Guardar resumen completo
    summary = {
        'architecture': architecture_name,
        'dataset': dataset,
        'timestamp': datetime.now().isoformat(),
        'n_trials': n_trials,
        'epochs_per_trial': epochs_per_trial,
        'final_epochs': final_epochs,
        'best_trial': {
            'params': study.best_params,
            'auc': study.best_value
        },
        'top_3_results': top_3_results
    }
    
    summary_path = f"{arch_dir}/summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✅ Resultados guardados en: {arch_dir}")
    
    return summary


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architectures", type=str, default="all",
                       help="Comma-separated: zenithnet,omni or 'all'")
    parser.add_argument("--datasets", type=str, default="all",
                       help="Comma-separated dataset names or 'all'")
    parser.add_argument("--n_trials", type=int, default=50,
                       help="Number of Optuna trials")
    parser.add_argument("--epochs_per_trial", type=int, default=30,
                       help="Epochs per Optuna trial")
    parser.add_argument("--final_epochs", type=int, default=100,
                       help="Epochs for final top-3 training")
    parser.add_argument("--output_dir", type=str, default="benchmarks/medmnist_2d/sota_results")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Todos los datasets de MedMNIST2D
    all_datasets = [
        'pathmnist', 'chestmnist', 'dermamnist', 'octmnist',
        'pneumoniamnist', 'retinamnist', 'breastmnist', 'bloodmnist',
        'tissuemnist', 'organamnist', 'organcmnist', 'organsmnist'
    ]
    
    # Todas las arquitecturas
    all_architectures = ['ZenithNet2D', 'PureOmniNet']
    
    # Parsear argumentos
    if args.architectures == 'all':
        architectures = all_architectures
    else:
        arch_map = {'zenithnet': 'ZenithNet2D', 'omni': 'PureOmniNet'}
        architectures = [arch_map.get(a.strip(), a.strip()) for a in args.architectures.split(',')]
    
    if args.datasets == 'all':
        datasets = all_datasets
    else:
        datasets = [d.strip() for d in args.datasets.split(',')]
    
    print("\n" + "="*80)
    print("  🏆 ZENITH SOTA BENCHMARK SYSTEM")
    print("="*80)
    print(f"  Architectures: {architectures}")
    print(f"  Datasets: {datasets}")
    print(f"  Optuna trials: {args.n_trials}")
    print(f"  Epochs per trial: {args.epochs_per_trial}")
    print(f"  Final epochs: {args.final_epochs}")
    print(f"  Device: {device}")
    print("="*80)
    
    # Ejecutar benchmarks
    all_results = {}
    
    for arch in architectures:
        all_results[arch] = {}
        
        for dataset in datasets:
            try:
                result = run_sota_benchmark(
                    arch,
                    dataset,
                    device,
                    args.n_trials,
                    args.epochs_per_trial,
                    args.final_epochs,
                    args.output_dir
                )
                all_results[arch][dataset] = result
                
            except Exception as e:
                print(f"\n❌ Error en {arch} - {dataset}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    # Guardar resultados globales
    global_summary_path = f"{args.output_dir}/global_summary.json"
    with open(global_summary_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': all_results
        }, f, indent=2)
    
    print("\n" + "="*80)
    print("  ✅ BENCHMARK COMPLETO FINALIZADO")
    print("="*80)
    print(f"  Resultados guardados en: {args.output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
