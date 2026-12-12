import json
import math
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import psutil
import torch


def _sanitize_number(value: Any) -> Any:
    """Convert non-finite floats (NaN/Inf) to None so JSON stays RFC 8259 compliant."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _sanitize_number(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_number(v) for v in value]
    return value


class ZenithTelemetry:
    """Structured JSONL telemetry logger with finite-metric guards."""

    def __init__(self, experiment_name: str, log_dir: str = "logs"):
        self.name = experiment_name
        self.start_time = time.time()
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(
            log_dir, f"telemetry_{experiment_name}_{int(self.start_time)}.jsonl"
        )
        self.best_acc = float("-inf")

        print(f"📡 ZENITH TELEMETRY ONLINE: {self.log_file}")

    def log(
        self,
        epoch: int,
        loss: float,
        acc: float,
        lr: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> bool:
        loss_val = float(loss)
        acc_val = float(acc)
        lr_val = float(lr) if lr is not None else None
        is_finite = math.isfinite(loss_val) and math.isfinite(acc_val)

        stats: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "epoch": int(epoch),
            "loss": _sanitize_number(loss_val),
            "acc": _sanitize_number(acc_val),
            "lr": _sanitize_number(lr_val),
            "ram_gb": psutil.virtual_memory().used / (1024**3),
            "gpu_mem_gb": (
                torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            ),
            "valid_metrics": is_finite,
        }
        if extra:
            stats.update(_sanitize_number(extra))

        # Only mark best / SOTA candidate when both loss and acc are finite
        is_best = False
        if is_finite and acc_val > self.best_acc:
            self.best_acc = acc_val
            is_best = True
            stats["sota_candidate"] = True

        sota_tag = "🔥 NEW BEST!" if is_best else ("⚠️ NON-FINITE" if not is_finite else "")
        print(f"Ep {epoch:03d} | Loss: {loss_val:.4f} | Acc: {acc_val:.2f}% | {sota_tag}")

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(stats, allow_nan=False) + "\n")

        return is_best

    def read_logs(self) -> List[Dict[str, Any]]:
        """Read all logged JSONL entries back as a list of dicts."""
        if not os.path.exists(self.log_file):
            return []
        entries: List[Dict[str, Any]] = []
        with open(self.log_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return entries
