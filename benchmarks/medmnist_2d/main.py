import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import os
import subprocess
import sys

# Import Zenith Core
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from zenith_core.telemetry import ZenithTelemetry
from benchmarks.medmnist_2d.dataset import get_loader
from benchmarks.medmnist_2d.models import ZenithNet2D

def init_git():
    """Cumpliendo el mandato: Git debe existir en zenith/"""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    if not os.path.exists(os.path.join(root, '.git')):
        print("🔧 Inicializando Repositorio GIT Maestro en zenith/...")
        subprocess.run(['git', 'init'], cwd=root)
        subprocess.run(['git', 'add', '.'], cwd=root)
        subprocess.run(['git', 'commit', '-m', 'Initial Zenith System Deployment'], cwd=root)

def main():
    parser = argparse.ArgumentParser(description="Zenith MedMNIST 2D Solver")
    parser.add_argument("--dataset", type=str, default="pathmnist", help="MedMNIST dataset code")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()

    # 1. Setup
    init_git()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 ZENITH SYSTEM STARTUP | Dataset: {args.dataset} | Device: {device}")
    
    # 2. Data & Model
    loaders, n_channels, n_classes = get_loader(args.dataset, args.batch_size)
    model = ZenithNet2D(n_channels, n_classes).to(device)
    
    # 3. Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, 
                                              steps_per_epoch=len(loaders['train']), 
                                              epochs=args.epochs)
    
    # 4. Telemetry
    telemetry = ZenithTelemetry(f"medmnist2d_{args.dataset}")
    
    # 5. Training Loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device).squeeze()
            
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
            
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in loaders['val']:
                x, y = x.to(device), y.to(device).squeeze()
                out = model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        val_acc = 100 * correct / total
        
        # Log & Save
        is_best = telemetry.log(epoch, train_loss/len(loaders['train']), val_acc)
        if is_best:
            torch.save(model.state_dict(), os.path.join(telemetry.log_dir, "best_model.pth"))

    print("🏁 Misión Cumplida.")

if __name__ == "__main__":
    main()
