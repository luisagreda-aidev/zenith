import optuna
import os
import sys
import subprocess
import torch
import json
from datetime import datetime

# Add path to import main
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from main import ZenithTrainer

DATASETS = ["pathmnist", "bloodmnist", "organmnist_axial", "dermamnist"]
TRIALS_PER_DATASET = 10
EPOCHS_PER_TRIAL = 5 # Optuna rápido

def run_system_check():
    print("🛠️  Running Pre-Flight System Checks...")
    res = subprocess.run(["python3", "../../tests/system_check.py"], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print("❌ System Check Failed. Aborting.")
        print(res.stderr)
        sys.exit(1)

def objective(trial, dataset):
    # Hyperparameter Space
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        trainer = ZenithTrainer(
            dataset=dataset,
            batch_size=batch_size,
            lr=lr,
            device=device,
            compile_model=False, # Disable compilation for fast trials
            trial_id=trial.number
        )
        
        best_acc = 0.0
        for epoch in range(EPOCHS_PER_TRIAL):
            loss = trainer.run_epoch()
            acc = trainer.validate()
            
            trial.report(acc, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            
            best_acc = max(best_acc, acc)
            
        return best_acc
        
    except Exception as e:
        print(f"⚠️ Trial Failed: {e}")
        return 0.0

def run_orchestrator():
    run_system_check()
    
    results = {}
    
    for dataset in DATASETS:
        print(f"\n🚀 STARTING OPTIMIZATION: {dataset.upper()}")
        print("="*40)
        
        study = optuna.create_study(
            direction="maximize",
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2)
        )
        
        study.optimize(lambda t: objective(t, dataset), n_trials=TRIALS_PER_DATASET)
        
        print(f"🏆 Best Trial for {dataset}: {study.best_value:.2f}%")
        print(f"   Params: {study.best_params}")
        
        results[dataset] = {
            "best_acc": study.best_value,
            "params": study.best_params
        }
        
        # Save Milestone
        with open("orchestrator_results.json", "w") as f:
            json.dump(results, f, indent=4)

    print("\n🌌 ORCHESTRATION COMPLETE.")

if __name__ == "__main__":
    run_orchestrator()
