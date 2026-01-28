"""
🧪 MEDMNIST BENCHMARK CON NEURONAS DESCUBIERTAS
================================================
Benchmark que prueba neuronas descubiertas y meta-arquitecturas en MedMNIST.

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

# Import Zenith Core
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from zenith_core.telemetry import ZenithTelemetry
from benchmarks.medmnist_2d.dataset import get_loader
from benchmarks.medmnist_2d.models import ZenithNet2D

# Import experimental
from zenith_core.experimental import NeuronLaboratory
from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
from zenith_core.experimental.meta_architecture import MetaArchitectureGenerator


class DiscoveredNeuronModel(nn.Module):
    """Modelo que usa neurona descubierta"""
    
    def __init__(self, n_channels, n_classes, neuron_genome, device='cuda'):
        super().__init__()
        self.device = device
        
        # Usar neurona descubierta en lugar de OmniNeuron
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(n_channels, 32, 3, padding=1),
            CompiledNeuron(neuron_genome, num_channels=32).to(device),
            nn.MaxPool2d(2),
            
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            CompiledNeuron(neuron_genome, num_channels=64).to(device),
            nn.MaxPool2d(2),
            
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            CompiledNeuron(neuron_genome, num_channels=128).to(device),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            CompiledNeuron(neuron_genome, num_channels=64).to(device),
            nn.Dropout(0.5),
            nn.Linear(64, n_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class ZenithTrainer:
    def __init__(self, dataset, batch_size, lr, device, model, trial_id=None):
        self.device = device
        self.dataset = dataset
        self.trial_id = trial_id
        
        # Data
        self.loaders, self.n_channels, self.n_classes = get_loader(dataset, batch_size)
        
        # Model
        self.model = model.to(device)
            
        # Optimizer
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=lr, 
            steps_per_epoch=len(self.loaders['train']), epochs=10
        )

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
            self.scheduler.step()
            train_loss += loss.item()
        return train_loss / len(self.loaders['train'])

    def validate(self):
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in self.loaders['val']:
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True).squeeze()
                out = self.model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        return 100 * correct / total


def benchmark_baseline(args, device):
    """Benchmark con arquitectura baseline (ZenithNet2D)"""
    print("\n" + "="*80)
    print("  📊 BASELINE: ZenithNet2D")
    print("="*80)
    
    model = ZenithNet2D(3, 9)  # PathMNIST tiene 9 clases
    trainer = ZenithTrainer(args.dataset, args.batch_size, args.lr, device, model)
    telemetry = ZenithTelemetry(f"baseline_{args.dataset}")
    
    best_acc = 0
    for epoch in range(1, args.epochs + 1):
        loss = trainer.run_epoch()
        acc = trainer.validate()
        telemetry.log(epoch, loss, acc)
        
        if acc > best_acc:
            best_acc = acc
        
        if epoch % 5 == 0:
            print(f"   Epoch {epoch:2d}: Loss = {loss:.4f}, Acc = {acc:.2f}%")
    
    print(f"\n✅ Baseline completado: Best Acc = {best_acc:.2f}%")
    return best_acc


def benchmark_discovered_neuron(args, device):
    """Benchmark con neurona descubierta"""
    print("\n" + "="*80)
    print("  🧬 DISCOVERED NEURON")
    print("="*80)
    
    # Descubrir neurona
    print("\n🧬 Descubriendo neurona...")
    lab = NeuronLaboratory(device=device, verbose=False)
    
    result = lab.discover_genetic(
        population_size=20,
        generations=10,
        auto_register=False
    )
    
    best_genome = lab.genetic_generator.best_genome
    print(f"   ✓ Neurona descubierta: {best_genome.to_string()}")
    print(f"   ✓ Score: {result['benchmark_results']['aggregate_score']:.2f}/100")
    
    # Crear modelo con neurona descubierta
    model = DiscoveredNeuronModel(3, 9, best_genome, device)
    trainer = ZenithTrainer(args.dataset, args.batch_size, args.lr, device, model)
    telemetry = ZenithTelemetry(f"discovered_{args.dataset}")
    
    best_acc = 0
    for epoch in range(1, args.epochs + 1):
        loss = trainer.run_epoch()
        acc = trainer.validate()
        telemetry.log(epoch, loss, acc)
        
        if acc > best_acc:
            best_acc = acc
        
        if epoch % 5 == 0:
            print(f"   Epoch {epoch:2d}: Loss = {loss:.4f}, Acc = {acc:.2f}%")
    
    print(f"\n✅ Discovered Neuron completado: Best Acc = {best_acc:.2f}%")
    return best_acc, best_genome.to_string()


def benchmark_meta_architecture(args, device):
    """Benchmark con meta-arquitectura"""
    print("\n" + "="*80)
    print("  🏗️ META-ARCHITECTURE")
    print("="*80)
    
    # Generar meta-arquitectura
    print("\n🏗️ Generando meta-arquitectura...")
    generator = MetaArchitectureGenerator(
        input_channels=3,
        num_classes=9,
        base_channels=32,  # Reducido para MedMNIST
        device=device
    )
    
    architecture = generator.generate_architecture(
        architecture_type='hybrid',
        complexity='low'  # Low para velocidad
    )
    
    summary = generator.get_architecture_summary()
    print(f"   ✓ Arquitectura generada: {summary['total_parameters']:,} parámetros")
    
    # Entrenar
    trainer = ZenithTrainer(args.dataset, args.batch_size, args.lr, device, generator)
    telemetry = ZenithTelemetry(f"meta_arch_{args.dataset}")
    
    best_acc = 0
    for epoch in range(1, args.epochs + 1):
        loss = trainer.run_epoch()
        acc = trainer.validate()
        telemetry.log(epoch, loss, acc)
        
        if acc > best_acc:
            best_acc = acc
        
        if epoch % 5 == 0:
            print(f"   Epoch {epoch:2d}: Loss = {loss:.4f}, Acc = {acc:.2f}%")
    
    print(f"\n✅ Meta-Architecture completado: Best Acc = {best_acc:.2f}%")
    return best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="pathmnist")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--mode", type=str, default="all", 
                       choices=["baseline", "discovered", "meta", "all"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "="*80)
    print("  🧪 MEDMNIST BENCHMARK - ZENITH")
    print("="*80)
    print(f"  Dataset: {args.dataset}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Device: {device}")
    print("="*80)
    
    results = {}
    
    # Baseline
    if args.mode in ["baseline", "all"]:
        results['baseline'] = benchmark_baseline(args, device)
    
    # Discovered Neuron
    if args.mode in ["discovered", "all"]:
        acc, formula = benchmark_discovered_neuron(args, device)
        results['discovered'] = {'accuracy': acc, 'formula': formula}
    
    # Meta-Architecture
    if args.mode in ["meta", "all"]:
        results['meta_architecture'] = benchmark_meta_architecture(args, device)
    
    # Resumen final
    print("\n" + "="*80)
    print("  📊 RESUMEN FINAL")
    print("="*80)
    
    if 'baseline' in results:
        print(f"  Baseline:           {results['baseline']:.2f}%")
    
    if 'discovered' in results:
        print(f"  Discovered Neuron:  {results['discovered']['accuracy']:.2f}%")
        print(f"    Formula: {results['discovered']['formula']}")
    
    if 'meta_architecture' in results:
        print(f"  Meta-Architecture:  {results['meta_architecture']:.2f}%")
    
    # Guardar resultados
    results_file = f"benchmarks/medmnist_2d/results_{args.dataset}_{int(time.time())}.json"
    with open(results_file, 'w') as f:
        json.dump({
            'timestamp': time.time(),
            'dataset': args.dataset,
            'epochs': args.epochs,
            'results': results
        }, f, indent=2)
    
    print(f"\n✅ Resultados guardados: {results_file}")
    print("="*80)


if __name__ == "__main__":
    main()
