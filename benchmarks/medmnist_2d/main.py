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

class ZenithTrainer:
    def __init__(self, dataset, batch_size, lr, device, compile_model=False, trial_id=None):
        self.device = device
        self.dataset = dataset
        self.trial_id = trial_id
        
        # Data
        self.loaders, self.n_channels, self.n_classes = get_loader(dataset, batch_size)
        
        # Model
        self.model = ZenithNet2D(self.n_channels, self.n_classes).to(device)
        if compile_model:
            print(f"⚡ [Trial {trial_id}] Compilando Modelo JIT...")
            self.model = torch.compile(self.model, mode="max-autotune")
            
        # Optimizer
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=lr, 
            steps_per_epoch=len(self.loaders['train']), epochs=10 # Base cycle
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="pathmnist")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = ZenithTrainer(args.dataset, args.batch_size, args.lr, device, args.compile)
    telemetry = ZenithTelemetry(f"zenith_manual_{args.dataset}")

    for epoch in range(1, args.epochs + 1):
        loss = trainer.run_epoch()
        acc = trainer.validate()
        telemetry.log(epoch, loss, acc)

if __name__ == "__main__":
    main()
