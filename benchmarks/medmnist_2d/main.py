import argparse
import copy
import os
import sys
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim

# Allow running as a standalone script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from zenith_core.telemetry import ZenithTelemetry
from benchmarks.medmnist_2d.dataset import get_loader
from benchmarks.medmnist_2d.models import ZenithNet2D


class ZenithTrainer:
    """Trainer for MedMNIST2D supporting both single-label and multi-label tasks."""

    def __init__(
        self,
        dataset: str,
        batch_size: int,
        lr: float,
        device: torch.device,
        epochs: int = 20,
        compile_model: bool = False,
        trial_id: Optional[int] = None,
        loaders: Optional[Dict] = None,
        n_channels: Optional[int] = None,
        n_classes: Optional[int] = None,
        task: Optional[str] = None,
    ):
        self.device = device
        self.dataset = dataset
        self.trial_id = trial_id
        self.epochs = max(int(epochs), 1)

        if loaders is None:
            self.loaders, self.n_channels, self.n_classes, self.task = get_loader(
                dataset, batch_size, return_task=True
            )
        else:
            self.loaders = loaders
            self.n_channels = int(n_channels)
            self.n_classes = int(n_classes)
            self.task = task or "multi-class"

        self.is_multilabel = self.task == "multi-label, binary-class"

        self.model = ZenithNet2D(self.n_channels, self.n_classes).to(device)
        if compile_model:
            print(f"⚡ [Trial {trial_id}] Compilando Modelo JIT...")
            self.model = torch.compile(self.model, mode="max-autotune")

        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        self.criterion = nn.BCEWithLogitsLoss() if self.is_multilabel else nn.CrossEntropyLoss()

        steps_per_epoch = max(len(self.loaders["train"]), 1)
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=lr,
            steps_per_epoch=steps_per_epoch,
            epochs=self.epochs,
        )

    def _prepare_targets(self, y: torch.Tensor) -> torch.Tensor:
        y = y.to(self.device, non_blocking=True)
        if self.is_multilabel:
            return y.float().reshape(y.size(0), -1)
        return y.reshape(-1).long()

    def run_epoch(self) -> float:
        self.model.train()
        train_loss = 0.0
        num_batches = len(self.loaders["train"])
        for x, y in self.loaders["train"]:
            x = x.to(self.device, non_blocking=True)
            y = self._prepare_targets(y)

            self.optimizer.zero_grad(set_to_none=True)
            out = self.model(x)
            loss = self.criterion(out, y)
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            train_loss += loss.item()
        return train_loss / max(num_batches, 1)

    def evaluate(self, split: str = "val") -> float:
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in self.loaders[split]:
                x = x.to(self.device, non_blocking=True)
                y = self._prepare_targets(y)
                out = self.model(x)
                if self.is_multilabel:
                    pred = (torch.sigmoid(out) >= 0.5).float()
                    correct += (pred == y).sum().item()
                    total += y.numel()
                else:
                    pred = out.argmax(dim=1)
                    correct += (pred == y).sum().item()
                    total += y.size(0)
        return 100.0 * correct / total if total > 0 else 0.0

    def validate(self) -> float:
        return self.evaluate("val")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="pathmnist")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--save_dir", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = ZenithTrainer(
        args.dataset,
        args.batch_size,
        args.lr,
        device,
        epochs=args.epochs,
        compile_model=args.compile,
    )
    telemetry = ZenithTelemetry(f"zenith_manual_{args.dataset}")

    best_val_acc = float("-inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        loss = trainer.run_epoch()
        val_acc = trainer.validate()
        current_lr = trainer.optimizer.param_groups[0]["lr"]
        is_best = telemetry.log(epoch, loss, val_acc, lr=current_lr)
        if is_best and val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(trainer.model.state_dict())

    if best_state is not None:
        trainer.model.load_state_dict(best_state)

    test_acc = trainer.evaluate("test")
    print(f"✅ Best Val Acc: {best_val_acc:.2f}% | Held-out Test Acc: {test_acc:.2f}%")

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        ckpt_path = os.path.join(args.save_dir, f"zenithnet2d_{args.dataset}.pt")
        torch.save(
            {
                "model_state_dict": trainer.model.state_dict(),
                "dataset": args.dataset,
                "best_val_acc": best_val_acc,
                "test_acc": test_acc,
            },
            ckpt_path,
        )
        print(f"💾 Checkpoint saved: {ckpt_path}")


if __name__ == "__main__":
    main()
