#!/usr/bin/env python3
"""
🎯 ZENITH MASTER ORCHESTRATOR (CORREGIDO)
=========================================
Orquestador multiplataforma para ejecutar suites y experimentos de Zenith.

Correcciones aplicadas:
- Ruta dinámica del repositorio (sin `/home/zenith`)
- Usa `sys.executable` en vez de `python3` hardcodeado
- Construcción de rutas con `os.path.join` (Windows/Linux/macOS)
- Detección dinámica de rama Git y modo seguro (`auto_commit=False`, `auto_push=False` por defecto)
- Plan personalizado (opción 5) implementado
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchestrator.auto_commit import _current_branch, default_repo_path


class ZenithOrchestrator:
    """Orquestador maestro del sistema Zenith."""

    def __init__(
        self,
        repo_path: Optional[str] = None,
        auto_commit: bool = False,
        auto_push: bool = False,
    ):
        self.repo_path = repo_path or default_repo_path()
        self.auto_commit = auto_commit
        self.auto_push = auto_push
        self.execution_log: List[Dict] = []
        self.start_time: Optional[float] = None

    def log(self, message: str, level: str = "INFO"):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.execution_log.append({"timestamp": timestamp, "level": level, "message": message})

        colors = {
            "INFO": "\033[94m",
            "SUCCESS": "\033[92m",
            "WARNING": "\033[93m",
            "ERROR": "\033[91m",
            "RESET": "\033[0m",
        }
        color = colors.get(level, colors["RESET"])
        print(f"{color}[{timestamp}] [{level}] {message}{colors['RESET']}")

    def run_command(self, command: List[str], cwd: Optional[str] = None, timeout: int = 3600) -> Dict:
        try:
            self.log(f"Ejecutando: {' '.join(command)}")
            result = subprocess.run(
                command,
                cwd=cwd or self.repo_path,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return {
                "success": result.returncode == 0,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        except subprocess.TimeoutExpired:
            self.log(f"Comando excedió timeout de {timeout}s", "ERROR")
            return {"success": False, "returncode": -1, "stdout": "", "stderr": "Timeout"}
        except Exception as exc:
            self.log(f"Error ejecutando comando: {exc}", "ERROR")
            return {"success": False, "returncode": -1, "stdout": "", "stderr": str(exc)}

    def git_commit(self, message: str, files: Optional[List[str]] = None) -> bool:
        if not self.auto_commit:
            self.log("Auto-commit deshabilitado", "WARNING")
            return False

        try:
            if files:
                for file_path in files:
                    rel = (
                        os.path.relpath(file_path, self.repo_path)
                        if os.path.isabs(file_path)
                        else file_path
                    )
                    res = self.run_command(["git", "add", "--", rel])
                    if not res["success"]:
                        self.log(f"Error añadiendo {rel}", "ERROR")
            else:
                res = self.run_command(["git", "add", "-u"])
                if not res["success"]:
                    self.log("Error añadiendo archivos rastreados", "ERROR")
                    return False

            result = self.run_command(["git", "commit", "-m", message])
            if result["success"]:
                self.log(f"✅ Commit exitoso: {message.splitlines()[0]}", "SUCCESS")
                return True
            if "nothing to commit" in result["stdout"] or "nothing added to commit" in result["stdout"]:
                self.log("No hay cambios para commitear", "INFO")
                return True

            self.log(f"Error en commit: {result['stderr']}", "ERROR")
            return False
        except Exception as exc:
            self.log(f"Error en git_commit: {exc}", "ERROR")
            return False

    def git_push(self) -> bool:
        if not self.auto_push:
            self.log("Auto-push deshabilitado", "WARNING")
            return False

        try:
            branch = _current_branch(self.repo_path)
            result = self.run_command(["git", "push", "origin", branch])
            if result["success"]:
                self.log(f"✅ Push exitoso a origin/{branch}", "SUCCESS")
                return True
            self.log(f"Error en push: {result['stderr']}", "ERROR")
            return False
        except Exception as exc:
            self.log(f"Error en git_push: {exc}", "ERROR")
            return False

    def execute_experiment(self, name: str, script_path: str, description: str) -> Dict:
        self.log(f"\n{'=' * 80}", "INFO")
        self.log(f"🧪 EJECUTANDO: {name}", "INFO")
        self.log(f"📝 Descripción: {description}", "INFO")
        self.log(f"{'=' * 80}", "INFO")

        start_time = time.time()
        result = self.run_command([sys.executable, script_path])
        elapsed_time = time.time() - start_time

        experiment_result = {
            "name": name,
            "description": description,
            "script": script_path,
            "success": result["success"],
            "duration_seconds": elapsed_time,
            "timestamp": datetime.now().isoformat(),
            "stdout": result["stdout"][-1000:] if result["stdout"] else "",
            "stderr": result["stderr"][-1000:] if result["stderr"] else "",
        }

        if result["success"]:
            self.log(f"✅ {name} completado en {elapsed_time:.2f}s", "SUCCESS")
            if self.auto_commit:
                commit_msg = (
                    f"auto: {name} - {description}\n\n"
                    f"Duration: {elapsed_time:.2f}s\nTimestamp: {datetime.now().isoformat()}"
                )
                if self.git_commit(commit_msg) and self.auto_push:
                    self.git_push()
        else:
            self.log(f"❌ {name} falló", "ERROR")
            self.log(f"Error: {result['stderr']}", "ERROR")

        return experiment_result

    def execute_plan(self, plan_name: str, experiments: List[Dict]) -> Dict:
        self.log(f"\n{'=' * 80}", "INFO")
        self.log(f"🚀 INICIANDO PLAN: {plan_name}", "INFO")
        self.log(f"{'=' * 80}", "INFO")

        self.start_time = time.time()
        results = []

        for i, exp in enumerate(experiments, 1):
            self.log(f"\n[{i}/{len(experiments)}] Ejecutando: {exp['name']}", "INFO")
            results.append(
                self.execute_experiment(
                    name=exp["name"],
                    script_path=exp["script"],
                    description=exp["description"],
                )
            )
            if i < len(experiments):
                time.sleep(1)

        total_time = time.time() - self.start_time
        successful = sum(1 for r in results if r["success"])
        failed = len(results) - successful

        report = {
            "plan_name": plan_name,
            "timestamp": datetime.now().isoformat(),
            "total_duration_seconds": total_time,
            "total_experiments": len(results),
            "successful": successful,
            "failed": failed,
            "experiments": results,
            "execution_log": self.execution_log,
        }

        reports_dir = os.path.join(self.repo_path, "execution_reports")
        os.makedirs(reports_dir, exist_ok=True)
        report_path = os.path.join(reports_dir, f"plan_{plan_name}_{int(time.time())}.json")

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        self.log(f"📄 Reporte guardado: {report_path}", "SUCCESS")

        if self.auto_commit:
            if self.git_commit(
                f"auto: Execution report for plan '{plan_name}' ({successful}/{len(results)} OK)",
                files=[report_path],
            ):
                if self.auto_push:
                    self.git_push()

        return report


def get_plan_full_system() -> List[Dict]:
    return [
        {
            "name": "System Check",
            "script": os.path.join("tests", "system_check.py"),
            "description": "Verificación completa del sistema",
        },
        {
            "name": "Experimental Lab Tests",
            "script": os.path.join("tests", "test_experimental_lab.py"),
            "description": "Tests del laboratorio experimental",
        },
        {
            "name": "Integration Tests",
            "script": os.path.join("tests", "test_integration.py"),
            "description": "Tests de integración con sistema principal",
        },
        {
            "name": "Real Experiment",
            "script": os.path.join("tests", "test_real_experiment.py"),
            "description": "Experimento completo con generación de artefactos",
        },
        {
            "name": "MedMNIST Benchmark",
            "script": os.path.join("benchmarks", "medmnist_2d", "main.py"),
            "description": "Benchmark en dataset médico MedMNIST",
        },
    ]


def get_plan_experimental_only() -> List[Dict]:
    return [
        {
            "name": "Experimental Lab Tests",
            "script": os.path.join("tests", "test_experimental_lab.py"),
            "description": "Tests del laboratorio experimental",
        },
        {
            "name": "Integration Tests",
            "script": os.path.join("tests", "test_integration.py"),
            "description": "Tests de integración",
        },
        {
            "name": "Real Experiment - Genetic",
            "script": os.path.join("tests", "test_real_experiment.py"),
            "description": "Experimento con descubrimiento genético",
        },
    ]


def get_plan_benchmarks_only() -> List[Dict]:
    return [
        {
            "name": "MedMNIST PathMNIST",
            "script": os.path.join("benchmarks", "medmnist_2d", "main.py"),
            "description": "Benchmark PathMNIST",
        }
    ]


def get_plan_quick_validation() -> List[Dict]:
    return [
        {
            "name": "System Check",
            "script": os.path.join("tests", "system_check.py"),
            "description": "Verificación rápida del sistema",
        },
        {
            "name": "Experimental Lab Tests",
            "script": os.path.join("tests", "test_experimental_lab.py"),
            "description": "Tests del laboratorio experimental",
        },
    ]


def main():
    print("\n" + "=" * 80)
    print("  🎯 ZENITH MASTER ORCHESTRATOR")
    print("=" * 80)
    print("\nSelecciona un plan de ejecución:")
    print("  1. Full System - Ejecuta todo el sistema completo")
    print("  2. Experimental Only - Solo sistema experimental")
    print("  3. Benchmarks Only - Solo benchmarks")
    print("  4. Quick Validation - Validación rápida")
    print("  5. Custom - Seleccionar experimentos manualmente")
    print("  0. Salir")

    choice = input("\nOpción: ").strip()
    orchestrator = ZenithOrchestrator(auto_commit=False, auto_push=False)

    if choice == "1":
        orchestrator.execute_plan("full_system", get_plan_full_system())
    elif choice == "2":
        orchestrator.execute_plan("experimental_only", get_plan_experimental_only())
    elif choice == "3":
        orchestrator.execute_plan("benchmarks_only", get_plan_benchmarks_only())
    elif choice == "4":
        orchestrator.execute_plan("quick_validation", get_plan_quick_validation())
    elif choice == "5":
        catalog = get_plan_full_system()
        print("\nExperimentos disponibles:")
        for idx, exp in enumerate(catalog, 1):
            print(f"  {idx}. {exp['name']} ({exp['script']})")
        raw = input("Índices separados por coma (ej. 1,2): ").strip()
        selected = []
        for token in raw.split(","):
            if token.strip().isdigit():
                i = int(token.strip()) - 1
                if 0 <= i < len(catalog):
                    selected.append(catalog[i])
        if not selected:
            print("⚠️ No se seleccionaron experimentos válidos.")
            return
        orchestrator.execute_plan("custom", selected)
    elif choice == "0":
        print("\n👋 Hasta luego!")
        return
    else:
        print("\n⚠️ Opción inválida")
        return

    print("\n" + "=" * 80)
    print("  ✅ EJECUCIÓN COMPLETADA")
    print("=" * 80)


if __name__ == "__main__":
    main()
