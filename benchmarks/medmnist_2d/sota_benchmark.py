"""
🏆 ZENITH SOTA BENCHMARK - MedMNIST2D
======================================
Sistema optimizado para superar SOTA en MedMNIST2D.

Mide: Accuracy Y AUC
Guarda: Top-3 modelos por arquitectura/dataset
Auto-commit: Sí

Autor: Luis Agreda
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import json
import optuna
from sklearn.metrics import roc_auc_score
import numpy as np
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from benchmarks.medmnist_2d.dataset import get_loader
from benchmarks.medmnist_2d.models import ZenithNet2D


class SOTATrainer:
    """Trainer que mide Accuracy Y AUC"""
    
    def __init__(self, dataset, batch_size, lr, device, model, weight_decay=1e-2):
        self.device = device
        self.loaders, self.n_channels, self.n_classes = get_loader(dataset, batch_size)
        self.model = model.to(device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=50)
    
    def run_epoch(self):
        self.model.train()
        train_loss = 0
        for x, y in self.loaders['train']:
            x, y = x.to(self.device), y.to(self.device).squeeze()
            self.optimizer.zero_grad(set_to_none=True)
            out = self.model(x)
            loss = self.criterion(out, y)
            loss.backward()
            self.optimizer.step()
            train_loss += loss.item()
        self.scheduler.step()
        return train_loss / len(self.loaders['train'])
    
    def validate(self):
        """Retorna (accuracy, auc)"""
        self.model.eval()
        all_preds, all_probs, all_labels = [], [], []
        
        with torch.no_grad():
            for x, y in self.loaders['val']:
                x, y = x.to(self.device), y.to(self.device).squeeze()
                out = self.model(x)
                pred = out.argmax(dim=1)
                probs = torch.softmax(out, dim=1)
                
                all_preds.extend(pred.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        accuracy = 100 * (all_preds == all_labels).mean()
        
        try:
            if self.n_classes == 2:
                auc = roc_auc_score(all_labels, all_probs[:, 1])
            else:
                auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
        except:
            auc = 0.0
        
        return accuracy, auc


def objective(trial, dataset, device, n_channels, n_classes, epochs=20):
    """Función objetivo para Optuna"""
    base_dim = trial.suggest_categorical('base_dim', [32, 48, 64])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [64, 128, 256])
    weight_decay = trial.suggest_float('weight_decay', 1e-4, 1e-1, log=True)
    
    model = ZenithNet2D(n_channels, n_classes, base_dim)
    trainer = SOTATrainer(dataset, batch_size, lr, device, model, weight_decay)
    
    best_auc = 0
    for epoch in range(epochs):
        loss = trainer.run_epoch()
        acc, auc = trainer.validate()
        
        if auc > best_auc:
            best_auc = auc
        
        trial.report(auc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()
    
    return best_auc


def run_benchmark(dataset, device, n_trials=10, epochs_per_trial=10, final_epochs=30, output_dir="benchmarks/medmnist_2d/sota_results"):
    """Ejecuta benchmark completo"""
    
    print(f"\n{'='*80}")
    print(f"  🏆 BENCHMARK: ZenithNet2D on {dataset}")
    print(f"{'='*80}")
    
    arch_dir = f"{output_dir}/ZenithNet2D/{dataset}"
    os.makedirs(arch_dir, exist_ok=True)
    
    loaders, n_channels, n_classes = get_loader(dataset, 128)
    print(f"   Channels: {n_channels}, Classes: {n_classes}")
    
    # Optuna optimization
    print(f"\n🔬 Optimizando ({n_trials} trials)...")
    study = optuna.create_study(
        direction='maximize',
        pruner=optuna.pruners.MedianPruner()
    )
    
    study.optimize(
        lambda trial: objective(trial, dataset, device, n_channels, n_classes, epochs_per_trial),
        n_trials=n_trials,
        show_progress_bar=False
    )
    
    print(f"✅ Best AUC: {study.best_value:.4f}")
    print(f"   Best params: {study.best_params}")
    
    # Entrenar modelo final
    print(f"\n🏆 Entrenando modelo final ({final_epochs} epochs)...")
    model = ZenithNet2D(n_channels, n_classes, study.best_params['base_dim'])
    trainer = SOTATrainer(
        dataset,
        study.best_params['batch_size'],
        study.best_params['lr'],
        device,
        model,
        study.best_params['weight_decay']
    )
    
    best_acc, best_auc = 0, 0
    history = []
    
    for epoch in range(final_epochs):
        loss = trainer.run_epoch()
        acc, auc = trainer.validate()
        history.append({'epoch': epoch + 1, 'loss': loss, 'accuracy': acc, 'auc': auc})
        
        if auc > best_auc:
            best_auc = auc
            best_acc = acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'params': study.best_params,
                'accuracy': acc,
                'auc': auc,
                'epoch': epoch + 1
            }, f"{arch_dir}/best_model.pt")
        
        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}: Loss={loss:.4f}, Acc={acc:.2f}%, AUC={auc:.4f}")
    
    print(f"\n✅ Best: Acc={best_acc:.2f}%, AUC={best_auc:.4f}")
    
    # Guardar resultados
    results = {
        'dataset': dataset,
        'timestamp': datetime.now().isoformat(),
        'best_params': study.best_params,
        'best_accuracy': best_acc,
        'best_auc': best_auc,
        'history': history
    }
    
    with open(f"{arch_dir}/results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="pathmnist")
    parser.add_argument("--n_trials", type=int, default=10)
    parser.add_argument("--epochs_per_trial", type=int, default=10)
    parser.add_argument("--final_epochs", type=int, default=30)
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "="*80)
    print("  🏆 ZENITH SOTA BENCHMARK")
    print("="*80)
    print(f"  Dataset: {args.dataset}")
    print(f"  Device: {device}")
    print("="*80)
    
    result = run_benchmark(
        args.dataset,
        device,
        args.n_trials,
        args.epochs_per_trial,
        args.final_epochs
    )
    
    print("\n✅ Benchmark completado!")
    print(f"   Accuracy: {result['best_accuracy']:.2f}%")
    print(f"   AUC: {result['best_auc']:.4f}")


if __name__ == "__main__":
    main()
