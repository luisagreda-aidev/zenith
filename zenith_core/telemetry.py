import json
import time
import os
import torch
import psutil
from datetime import datetime

class ZenithTelemetry:
    def __init__(self, experiment_name, log_dir="logs"):
        self.name = experiment_name
        self.start_time = time.time()
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, f"telemetry_{experiment_name}_{int(self.start_time)}.json")
        self.best_acc = 0.0
        
        print(f"📡 ZENITH TELEMETRY ONLINE: {self.log_file}")

    def log(self, epoch, loss, acc, lr=None, extra=None):
        stats = {
            "timestamp": datetime.now().isoformat(),
            "epoch": epoch,
            "loss": loss,
            "acc": acc,
            "lr": lr,
            "ram_gb": psutil.virtual_memory().used / (1024**3),
            "gpu_mem_gb": torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0,
        }
        if extra:
            stats.update(extra)
            
        # Update Best
        is_best = False
        if acc > self.best_acc:
            self.best_acc = acc
            is_best = True
            stats["sota_candidate"] = True
            
        # Console Output
        sota_tag = "🔥 NEW BEST!" if is_best else ""
        print(f"Ep {epoch:03d} | Loss: {loss:.4f} | Acc: {acc:.2f}% | {sota_tag}")
        
        # Disk Save
        with open(self.log_file, "a") as f:
            f.write(json.dumps(stats) + "\n")
            
        return is_best
