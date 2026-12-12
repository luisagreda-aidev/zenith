"""
🏆 ZENITH SOTA BENCHMARK - MedMNIST2D
======================================
Sistema optimizado para evaluar ZenithNet2D en MedMNIST2D.

Características:
- Soporta clasificación binaria, multi-clase y multi-etiqueta (chestmnist)
- Selección de hiperparámetros (Optuna) y mejor época estrictamente sobre `val`
- Reporte final imparcial sobre el split `test` oficial (sin fuga de datos)
- Mide Accuracy y ROC-AUC

Autor: Luis Agreda
"""

import argparse
import copy
import json
import os
import sys
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from sklearn.metrics import roc_auc_score as _sklearn_roc_auc_score
except Exception:
    _sklearn_roc_auc_score = None


def _binary_roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware binary ROC-AUC via trapezoidal integration (matches scikit-learn)."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = float(np.sum(y_true == 1.0))
    n_neg = float(np.sum(y_true == 0.0))
    if n_pos == 0.0 or n_neg == 0.0:
        raise ValueError("Only one class present in y_true. ROC AUC score is not defined.")

    order = np.argsort(-y_score, kind="mergesort")
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]

    distinct_idx = np.where(np.diff(y_score_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_true_sorted.size - 1]

    tps = np.cumsum(y_true_sorted)[threshold_idxs]
    fps = (1.0 + threshold_idxs) - tps
    tps = np.r_[0.0, tps]
    fps = np.r_[0.0, fps]

    tpr = tps / n_pos
    fpr = fps / n_neg
    return float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1])))


def roc_auc_score(y_true, y_score, multi_class: str = "raise", average: str = "macro", labels=None) -> float:
    """Computes ROC-AUC via scikit-learn when available, or exact NumPy fallback."""
    if _sklearn_roc_auc_score is not None:
        if multi_class == "raise":
            return float(_sklearn_roc_auc_score(y_true, y_score))
        return float(
            _sklearn_roc_auc_score(
                y_true, y_score, multi_class=multi_class, average=average, labels=labels
            )
        )

    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    if multi_class == "raise" or y_score_arr.ndim == 1:
        return _binary_roc_auc_numpy(y_true_arr, y_score_arr)

    class_list = list(labels) if labels is not None else list(range(y_score_arr.shape[1]))
    aucs = []
    for idx, cls in enumerate(class_list):
        binary_true = (y_true_arr == cls).astype(np.float64)
        aucs.append(_binary_roc_auc_numpy(binary_true, y_score_arr[:, idx]))
    return float(np.mean(aucs))

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from benchmarks.medmnist_2d.dataset import get_loader  # noqa: E402
from benchmarks.medmnist_2d.models import ZenithNet2D  # noqa: E402


class SOTATrainer:
    """Trainer que mide Accuracy y ROC-AUC en single-label y multi-label."""

    def __init__(
        self,
        dataset: str,
        batch_size: int,
        lr: float,
        device: torch.device,
        model: nn.Module,
        weight_decay: float = 1e-2,
        epochs: int = 30,
        loaders: Optional[Dict] = None,
        n_channels: Optional[int] = None,
        n_classes: Optional[int] = None,
        task: Optional[str] = None,
    ):
        self.device = device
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
        self.model = model.to(device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.criterion = nn.BCEWithLogitsLoss() if self.is_multilabel else nn.CrossEntropyLoss()
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.epochs
        )

    def _prepare_targets(self, y: torch.Tensor) -> torch.Tensor:
        y = y.to(self.device)
        if self.is_multilabel:
            return y.float().reshape(y.size(0), -1)
        return y.reshape(-1).long()

    def run_epoch(self) -> float:
        self.model.train()
        train_loss = 0.0
        num_batches = len(self.loaders["train"])
        for x, y in self.loaders["train"]:
            x = x.to(self.device)
            y = self._prepare_targets(y)
            self.optimizer.zero_grad(set_to_none=True)
            out = self.model(x)
            loss = self.criterion(out, y)
            loss.backward()
            self.optimizer.step()
            train_loss += loss.item()
        self.scheduler.step()
        return train_loss / max(num_batches, 1)

    def evaluate(self, split: str = "val") -> Tuple[float, float]:
        """Retorna (accuracy_pct, macro_auc) en el split indicado ('val' o 'test')."""
        self.model.eval()
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for x, y in self.loaders[split]:
                x = x.to(self.device)
                y = self._prepare_targets(y)
                out = self.model(x)

                if self.is_multilabel:
                    probs = torch.sigmoid(out)
                else:
                    probs = torch.softmax(out, dim=1)

                all_probs.append(probs.cpu().numpy())
                all_labels.append(y.cpu().numpy())

        if not all_probs:
            return 0.0, 0.0

        probs_np = np.concatenate(all_probs, axis=0)
        labels_np = np.concatenate(all_labels, axis=0)

        if self.is_multilabel:
            preds_np = (probs_np >= 0.5).astype(np.float32)
            accuracy = float(100.0 * (preds_np == labels_np).mean())
            aucs = []
            for c in range(labels_np.shape[1]):
                col_true = labels_np[:, c]
                if len(np.unique(col_true)) < 2:
                    continue
                aucs.append(float(roc_auc_score(col_true, probs_np[:, c])))
            auc = float(np.mean(aucs)) if aucs else 0.0
        else:
            preds_np = probs_np.argmax(axis=1)
            accuracy = float(100.0 * (preds_np == labels_np).mean())
            try:
                if self.n_classes == 2:
                    auc = float(roc_auc_score(labels_np, probs_np[:, 1]))
                else:
                    auc = float(
                        roc_auc_score(
                            labels_np,
                            probs_np,
                            multi_class="ovr",
                            average="macro",
                            labels=list(range(self.n_classes)),
                        )
                    )
            except ValueError as exc:
                print(f"⚠️ Could not compute ROC-AUC on split '{split}': {exc}")
                auc = 0.0

        return accuracy, auc

    def validate(self) -> Tuple[float, float]:
        return self.evaluate("val")


def objective(trial, dataset: str, device: torch.device, n_channels: int, n_classes: int, epochs: int = 20) -> float:
    """Función objetivo para Optuna evaluada estrictamente en `val`."""
    base_dim = trial.suggest_categorical("base_dim", [32, 48, 64])
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
    weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)

    model = ZenithNet2D(n_channels, n_classes, base_dim)
    trainer = SOTATrainer(
        dataset,
        batch_size,
        lr,
        device,
        model,
        weight_decay=weight_decay,
        epochs=epochs,
    )

    best_val_auc = 0.0
    for epoch in range(epochs):
        trainer.run_epoch()
        _, val_auc = trainer.validate()

        if val_auc > best_val_auc:
            best_val_auc = val_auc

        trial.report(val_auc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return best_val_auc


def run_benchmark(
    dataset: str,
    device: torch.device,
    n_trials: int = 10,
    epochs_per_trial: int = 10,
    final_epochs: int = 30,
    output_dir: str = "benchmarks/medmnist_2d/sota_results",
) -> Dict:
    """Ejecuta HPO en `val`, selecciona mejor checkpoint en `val` y reporta `test`."""
    print(f"\n{'=' * 80}")
    print(f"  🏆 BENCHMARK: ZenithNet2D on {dataset}")
    print(f"{'=' * 80}")

    arch_dir = os.path.join(output_dir, "ZenithNet2D", dataset)
    os.makedirs(arch_dir, exist_ok=True)

    from benchmarks.medmnist_2d.dataset import get_dataset_info

    n_channels, n_classes, task = get_dataset_info(dataset)
    print(f"   Channels: {n_channels}, Classes: {n_classes}, Task: {task}")

    print(f"\n🔬 Optimizando ({n_trials} trials)...")
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(),
    )

    study.optimize(
        lambda trial: objective(trial, dataset, device, n_channels, n_classes, epochs_per_trial),
        n_trials=n_trials,
        show_progress_bar=False,
    )

    print(f"✅ Best Val AUC (HPO): {study.best_value:.4f}")
    print(f"   Best params: {study.best_params}")

    print(f"\n🏆 Entrenando modelo final ({final_epochs} epochs)...")
    model = ZenithNet2D(n_channels, n_classes, study.best_params["base_dim"])
    trainer = SOTATrainer(
        dataset,
        study.best_params["batch_size"],
        study.best_params["lr"],
        device,
        model,
        weight_decay=study.best_params["weight_decay"],
        epochs=final_epochs,
    )

    best_val_acc, best_val_auc = 0.0, -1.0
    best_state = None
    best_epoch = 0
    history = []

    for epoch in range(final_epochs):
        loss = trainer.run_epoch()
        val_acc, val_auc = trainer.validate()
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(loss),
                "val_accuracy": float(val_acc),
                "val_auc": float(val_auc),
            }
        )

        if val_auc > best_val_auc:
            best_val_auc = float(val_auc)
            best_val_acc = float(val_acc)
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 10 == 0 or epoch == final_epochs - 1:
            print(
                f"   Epoch {epoch + 1}: Loss={loss:.4f}, Val Acc={val_acc:.2f}%, Val AUC={val_auc:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final unbiased evaluation on held-out TEST split
    test_acc, test_auc = trainer.evaluate("test")
    print(
        f"\n✅ Best Val (ep {best_epoch}): Acc={best_val_acc:.2f}%, AUC={best_val_auc:.4f}\n"
        f"🎯 Held-out Test:             Acc={test_acc:.2f}%, AUC={test_auc:.4f}"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "params": study.best_params,
            "best_val_accuracy": best_val_acc,
            "best_val_auc": best_val_auc,
            "test_accuracy": float(test_acc),
            "test_auc": float(test_auc),
            "best_epoch": best_epoch,
        },
        os.path.join(arch_dir, "best_model.pt"),
    )

    results = {
        "dataset": dataset,
        "task": task,
        "timestamp": datetime.now().isoformat(),
        "best_params": study.best_params,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "best_val_auc": best_val_auc,
        "test_accuracy": float(test_acc),
        "test_auc": float(test_auc),
        # Backwards-compatible aliases now reflecting held-out TEST metrics
        "best_accuracy": float(test_acc),
        "best_auc": float(test_auc),
        "history": history,
    }

    with open(os.path.join(arch_dir, "results.json"), "w", encoding="utf-8") as f:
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

    print("\n" + "=" * 80)
    print("  🏆 ZENITH SOTA BENCHMARK")
    print("=" * 80)
    print(f"  Dataset: {args.dataset}")
    print(f"  Device:  {device}")
    print("=" * 80)

    result = run_benchmark(
        args.dataset,
        device,
        args.n_trials,
        args.epochs_per_trial,
        args.final_epochs,
    )

    print("\n✅ Benchmark completado!")
    print(f"   Val  Accuracy: {result['best_val_accuracy']:.2f}% | Val  AUC: {result['best_val_auc']:.4f}")
    print(f"   Test Accuracy: {result['test_accuracy']:.2f}% | Test AUC: {result['test_auc']:.4f}")


if __name__ == "__main__":
    main()
