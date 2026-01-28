"""
🏗️ TODAS LAS ARQUITECTURAS ZENITH PARA MEDMNIST
================================================
Benchmark completo con TODAS las arquitecturas de la investigación Zenith.

Arquitecturas incluidas:
1. ZenithNet2D (OmniNeuron + KAN) - Baseline
2. Pure OmniNeuron Network
3. Pure KAN Network
4. Discovered Neurons (Genetic)
5. NAS Neurons
6. Meta-Architectures (Hybrid, Deep, Wide, Fractal, Quantum)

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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from zenith_core.telemetry import ZenithTelemetry
from benchmarks.medmnist_2d.dataset import get_loader
from zenith_core.layers.omni import OmniNeuron
from zenith_core.layers.kan import ZenithKANLayer
from zenith_core.experimental import NeuronLaboratory
from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
from zenith_core.experimental.meta_architecture import MetaArchitectureGenerator


# ============================================================================
# ARQUITECTURA 1: ZenithNet2D (Baseline - OmniNeuron + KAN)
# ============================================================================

class ZenithNet2D(nn.Module):
    """Arquitectura baseline con OmniNeuron + KAN"""
    def __init__(self, in_channels, num_classes, base_dim=32):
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
        
        self.classifier = ZenithKANLayer(
            in_features=base_dim*8,
            out_features=num_classes,
            grid_size=5,
            spline_order=3
        )
        
    def forward(self, x):
        feats = self.features(x).flatten(1)
        return self.classifier(feats)


# ============================================================================
# ARQUITECTURA 2: Pure OmniNeuron Network
# ============================================================================

class PureOmniNet(nn.Module):
    """Red usando solo OmniNeurons (sin KAN)"""
    def __init__(self, in_channels, num_classes, base_dim=32):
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
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        feats = self.features(x)
        return self.classifier(feats)


# ============================================================================
# ARQUITECTURA 3: Pure KAN Network
# ============================================================================

class PureKANNet(nn.Module):
    """Red usando solo KAN layers"""
    def __init__(self, in_channels, num_classes, base_dim=32):
        super().__init__()
        
        # Features con conv + pooling
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim, base_dim*2, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim*2, base_dim*4, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Classifier con KAN layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            ZenithKANLayer(base_dim*4, 128, grid_size=5, spline_order=3),
            ZenithKANLayer(128, num_classes, grid_size=5, spline_order=3)
        )
        
    def forward(self, x):
        feats = self.features(x)
        return self.classifier(feats)


# ============================================================================
# ARQUITECTURA 4: Discovered Neuron Network
# ============================================================================

class DiscoveredNeuronNet(nn.Module):
    """Red usando neurona descubierta por algoritmo genético"""
    def __init__(self, in_channels, num_classes, neuron_genome, device='cuda', base_dim=32):
        super().__init__()
        self.device = device
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, 3, padding=1),
            CompiledNeuron(neuron_genome, num_channels=base_dim).to(device),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim, base_dim*2, 3, padding=1),
            CompiledNeuron(neuron_genome, num_channels=base_dim*2).to(device),
            nn.MaxPool2d(2),
            
            nn.Conv2d(base_dim*2, base_dim*4, 3, padding=1),
            CompiledNeuron(neuron_genome, num_channels=base_dim*4).to(device),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_dim*4, 128),
            CompiledNeuron(neuron_genome, num_channels=128).to(device),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        feats = self.features(x)
        return self.classifier(feats)


# ============================================================================
# TRAINER
# ============================================================================

class ZenithTrainer:
    def __init__(self, dataset, batch_size, lr, device, model, model_name):
        self.device = device
        self.dataset = dataset
        self.model_name = model_name
        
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


# ============================================================================
# BENCHMARK FUNCTIONS
# ============================================================================

def benchmark_architecture(args, device, model, model_name):
    """Benchmark genérico para cualquier arquitectura"""
    print(f"\n{'='*80}")
    print(f"  📊 {model_name}")
    print(f"{'='*80}")
    
    trainer = ZenithTrainer(args.dataset, args.batch_size, args.lr, device, model, model_name)
    telemetry = ZenithTelemetry(f"{model_name.lower().replace(' ', '_')}_{args.dataset}")
    
    # Contar parámetros
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Parámetros: {total_params:,}")
    
    best_acc = 0
    for epoch in range(1, args.epochs + 1):
        loss = trainer.run_epoch()
        acc = trainer.validate()
        telemetry.log(epoch, loss, acc)
        
        if acc > best_acc:
            best_acc = acc
        
        if epoch % 5 == 0:
            print(f"   Epoch {epoch:2d}: Loss = {loss:.4f}, Acc = {acc:.2f}%")
    
    print(f"\n✅ {model_name} completado: Best Acc = {best_acc:.2f}%")
    return {'accuracy': best_acc, 'parameters': total_params}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="pathmnist")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--architectures", type=str, default="all",
                       help="Comma-separated list or 'all': zenithnet,omni,kan,discovered,meta")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "="*80)
    print("  🏗️ BENCHMARK DE TODAS LAS ARQUITECTURAS ZENITH")
    print("="*80)
    print(f"  Dataset: {args.dataset}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Device: {device}")
    print("="*80)
    
    # Obtener info del dataset
    loaders, n_channels, n_classes = get_loader(args.dataset, args.batch_size)
    print(f"  Channels: {n_channels}, Classes: {n_classes}")
    
    results = {}
    arch_list = args.architectures.split(',') if args.architectures != 'all' else ['zenithnet', 'omni', 'kan', 'discovered', 'meta']
    
    # 1. ZenithNet2D (Baseline)
    if 'zenithnet' in arch_list:
        model = ZenithNet2D(n_channels, n_classes, base_dim=32)
        results['ZenithNet2D (OmniNeuron + KAN)'] = benchmark_architecture(
            args, device, model, "ZenithNet2D (OmniNeuron + KAN)"
        )
    
    # 2. Pure OmniNeuron
    if 'omni' in arch_list:
        model = PureOmniNet(n_channels, n_classes, base_dim=32)
        results['Pure OmniNeuron Network'] = benchmark_architecture(
            args, device, model, "Pure OmniNeuron Network"
        )
    
    # 3. Pure KAN
    if 'kan' in arch_list:
        model = PureKANNet(n_channels, n_classes, base_dim=32)
        results['Pure KAN Network'] = benchmark_architecture(
            args, device, model, "Pure KAN Network"
        )
    
    # 4. Discovered Neuron
    if 'discovered' in arch_list:
        print(f"\n{'='*80}")
        print(f"  🧬 Discovered Neuron Network")
        print(f"{'='*80}")
        print("\n🧬 Descubriendo neurona...")
        
        lab = NeuronLaboratory(device=device, verbose=False)
        result = lab.discover_genetic(
            population_size=20,
            generations=10,
            auto_register=False
        )
        
        best_genome = lab.genetic_generator.best_genome
        print(f"   ✓ Neurona descubierta: {best_genome.to_string()}")
        
        model = DiscoveredNeuronNet(n_channels, n_classes, best_genome, device, base_dim=32)
        results['Discovered Neuron Network'] = benchmark_architecture(
            args, device, model, "Discovered Neuron Network"
        )
        results['Discovered Neuron Network']['formula'] = best_genome.to_string()
    
    # 5. Meta-Architecture
    if 'meta' in arch_list:
        print(f"\n{'='*80}")
        print(f"  🏗️ Meta-Architecture (Hybrid)")
        print(f"{'='*80}")
        print("\n🏗️ Generando meta-arquitectura...")
        
        generator = MetaArchitectureGenerator(
            input_channels=n_channels,
            num_classes=n_classes,
            base_channels=32,
            device=device
        )
        
        architecture = generator.generate_architecture(
            architecture_type='hybrid',
            complexity='low'
        )
        
        summary = generator.get_architecture_summary()
        print(f"   ✓ Arquitectura generada: {summary['total_parameters']:,} parámetros")
        
        results['Meta-Architecture (Hybrid)'] = benchmark_architecture(
            args, device, generator, "Meta-Architecture (Hybrid)"
        )
    
    # Resumen final
    print("\n" + "="*80)
    print("  📊 RESUMEN COMPARATIVO")
    print("="*80)
    
    # Ordenar por accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for i, (name, result) in enumerate(sorted_results, 1):
        print(f"\n{i}. {name}")
        print(f"   Accuracy: {result['accuracy']:.2f}%")
        print(f"   Parameters: {result['parameters']:,}")
        if 'formula' in result:
            print(f"   Formula: {result['formula']}")
    
    # Guardar resultados
    results_file = f"benchmarks/medmnist_2d/all_architectures_{args.dataset}_{int(time.time())}.json"
    with open(results_file, 'w') as f:
        json.dump({
            'timestamp': time.time(),
            'dataset': args.dataset,
            'epochs': args.epochs,
            'results': {k: v for k, v in results.items()}
        }, f, indent=2)
    
    print(f"\n✅ Resultados guardados: {results_file}")
    print("="*80)


if __name__ == "__main__":
    main()
