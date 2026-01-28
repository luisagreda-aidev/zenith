#!/usr/bin/env python3
"""
🎯 ZENITH MASTER ORCHESTRATOR
==============================
Sistema maestro de orquestación que ejecuta todo el sistema Zenith de manera automatizada.

Características:
- Ejecuta todos los componentes del sistema
- Commits automáticos después de cada experimento
- Push automático a GitHub
- Logs detallados de todas las ejecuciones
- Manejo de errores y recuperación
- Reportes completos en JSON

Autor: Luis Agreda
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import subprocess
import json
import time
from datetime import datetime
from typing import Dict, List, Optional
import traceback


class ZenithOrchestrator:
    """
    Orquestador maestro del sistema Zenith.
    
    Ejecuta todos los componentes y automatiza commits/push.
    """
    
    def __init__(self, repo_path: str = "/home/zenith", auto_commit: bool = True, auto_push: bool = True):
        self.repo_path = repo_path
        self.auto_commit = auto_commit
        self.auto_push = auto_push
        self.execution_log = []
        self.start_time = None
        
    def log(self, message: str, level: str = "INFO"):
        """Log mensaje con timestamp"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = {
            "timestamp": timestamp,
            "level": level,
            "message": message
        }
        self.execution_log.append(log_entry)
        
        # Print con color
        colors = {
            "INFO": "\033[94m",  # Blue
            "SUCCESS": "\033[92m",  # Green
            "WARNING": "\033[93m",  # Yellow
            "ERROR": "\033[91m",  # Red
            "RESET": "\033[0m"
        }
        
        color = colors.get(level, colors["RESET"])
        print(f"{color}[{timestamp}] [{level}] {message}{colors['RESET']}")
    
    def run_command(self, command: List[str], cwd: Optional[str] = None) -> Dict:
        """Ejecuta comando y retorna resultado"""
        try:
            self.log(f"Ejecutando: {' '.join(command)}")
            
            result = subprocess.run(
                command,
                cwd=cwd or self.repo_path,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hora timeout
            )
            
            return {
                "success": result.returncode == 0,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr
            }
        except subprocess.TimeoutExpired:
            self.log("Comando excedió timeout de 1 hora", "ERROR")
            return {
                "success": False,
                "returncode": -1,
                "stdout": "",
                "stderr": "Timeout"
            }
        except Exception as e:
            self.log(f"Error ejecutando comando: {e}", "ERROR")
            return {
                "success": False,
                "returncode": -1,
                "stdout": "",
                "stderr": str(e)
            }
    
    def git_commit(self, message: str, files: Optional[List[str]] = None) -> bool:
        """Hace commit de cambios"""
        if not self.auto_commit:
            self.log("Auto-commit deshabilitado", "WARNING")
            return False
        
        try:
            # Add files
            if files:
                for file in files:
                    result = self.run_command(["git", "add", file])
                    if not result["success"]:
                        self.log(f"Error añadiendo {file}", "ERROR")
            else:
                # Add all
                result = self.run_command(["git", "add", "."])
                if not result["success"]:
                    self.log("Error añadiendo archivos", "ERROR")
                    return False
            
            # Commit
            result = self.run_command(["git", "commit", "-m", message])
            
            if result["success"]:
                self.log(f"✅ Commit exitoso: {message}", "SUCCESS")
                return True
            elif "nothing to commit" in result["stdout"]:
                self.log("No hay cambios para commitear", "INFO")
                return True
            else:
                self.log(f"Error en commit: {result['stderr']}", "ERROR")
                return False
                
        except Exception as e:
            self.log(f"Error en git_commit: {e}", "ERROR")
            return False
    
    def git_push(self) -> bool:
        """Hace push a GitHub"""
        if not self.auto_push:
            self.log("Auto-push deshabilitado", "WARNING")
            return False
        
        try:
            result = self.run_command(["git", "push", "origin", "master"])
            
            if result["success"]:
                self.log("✅ Push exitoso a GitHub", "SUCCESS")
                return True
            else:
                self.log(f"Error en push: {result['stderr']}", "ERROR")
                return False
                
        except Exception as e:
            self.log(f"Error en git_push: {e}", "ERROR")
            return False
    
    def execute_experiment(self, name: str, script_path: str, description: str) -> Dict:
        """Ejecuta un experimento y hace commit/push automático"""
        self.log(f"\n{'='*80}", "INFO")
        self.log(f"🧪 EJECUTANDO: {name}", "INFO")
        self.log(f"📝 Descripción: {description}", "INFO")
        self.log(f"{'='*80}", "INFO")
        
        start_time = time.time()
        
        # Ejecutar script
        result = self.run_command(["python3", script_path])
        
        elapsed_time = time.time() - start_time
        
        experiment_result = {
            "name": name,
            "description": description,
            "script": script_path,
            "success": result["success"],
            "duration_seconds": elapsed_time,
            "timestamp": datetime.now().isoformat(),
            "stdout": result["stdout"][-1000:] if result["stdout"] else "",  # Últimas 1000 chars
            "stderr": result["stderr"][-1000:] if result["stderr"] else ""
        }
        
        if result["success"]:
            self.log(f"✅ {name} completado en {elapsed_time:.2f}s", "SUCCESS")
            
            # Commit automático
            commit_message = f"auto: {name} - {description}\n\nDuration: {elapsed_time:.2f}s\nTimestamp: {datetime.now().isoformat()}"
            
            if self.git_commit(commit_message):
                # Push automático
                self.git_push()
        else:
            self.log(f"❌ {name} falló", "ERROR")
            self.log(f"Error: {result['stderr']}", "ERROR")
        
        return experiment_result
    
    def execute_plan(self, plan_name: str, experiments: List[Dict]) -> Dict:
        """Ejecuta un plan completo de experimentos"""
        self.log(f"\n{'='*80}", "INFO")
        self.log(f"🚀 INICIANDO PLAN: {plan_name}", "INFO")
        self.log(f"{'='*80}", "INFO")
        
        self.start_time = time.time()
        results = []
        
        for i, exp in enumerate(experiments, 1):
            self.log(f"\n[{i}/{len(experiments)}] Ejecutando: {exp['name']}", "INFO")
            
            result = self.execute_experiment(
                name=exp["name"],
                script_path=exp["script"],
                description=exp["description"]
            )
            
            results.append(result)
            
            # Pausa entre experimentos
            if i < len(experiments):
                self.log("Pausa de 5 segundos...", "INFO")
                time.sleep(5)
        
        total_time = time.time() - self.start_time
        
        # Resumen final
        successful = sum(1 for r in results if r["success"])
        failed = len(results) - successful
        
        self.log(f"\n{'='*80}", "INFO")
        self.log(f"📊 RESUMEN DEL PLAN: {plan_name}", "INFO")
        self.log(f"{'='*80}", "INFO")
        self.log(f"Total experimentos: {len(results)}", "INFO")
        self.log(f"✅ Exitosos: {successful}", "SUCCESS")
        self.log(f"❌ Fallidos: {failed}", "ERROR" if failed > 0 else "INFO")
        self.log(f"⏱️  Tiempo total: {total_time:.2f}s", "INFO")
        
        # Guardar reporte
        report = {
            "plan_name": plan_name,
            "timestamp": datetime.now().isoformat(),
            "total_duration_seconds": total_time,
            "total_experiments": len(results),
            "successful": successful,
            "failed": failed,
            "experiments": results,
            "execution_log": self.execution_log
        }
        
        report_path = f"{self.repo_path}/execution_reports/plan_{plan_name}_{int(time.time())}.json"
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.log(f"📄 Reporte guardado: {report_path}", "SUCCESS")
        
        # Commit final del reporte
        self.git_commit(
            f"auto: Execution report for plan '{plan_name}'\n\nTotal: {len(results)} experiments\nSuccessful: {successful}\nFailed: {failed}\nDuration: {total_time:.2f}s",
            files=[report_path]
        )
        self.git_push()
        
        return report


# ============================================================================
# PLANES DE EJECUCIÓN PREDEFINIDOS
# ============================================================================

def get_plan_full_system() -> List[Dict]:
    """Plan completo: Ejecuta todo el sistema"""
    return [
        {
            "name": "System Check",
            "script": "tests/system_check.py",
            "description": "Verificación completa del sistema"
        },
        {
            "name": "Experimental Lab Tests",
            "script": "tests/test_experimental_lab.py",
            "description": "Tests del laboratorio experimental"
        },
        {
            "name": "Integration Tests",
            "script": "tests/test_integration.py",
            "description": "Tests de integración con sistema principal"
        },
        {
            "name": "Real Experiment",
            "script": "tests/test_real_experiment.py",
            "description": "Experimento real completo con generación de artefactos"
        },
        {
            "name": "MedMNIST Benchmark",
            "script": "benchmarks/medmnist_2d/main.py",
            "description": "Benchmark en dataset médico MedMNIST"
        }
    ]


def get_plan_experimental_only() -> List[Dict]:
    """Plan experimental: Solo sistema experimental"""
    return [
        {
            "name": "Experimental Lab Tests",
            "script": "tests/test_experimental_lab.py",
            "description": "Tests del laboratorio experimental"
        },
        {
            "name": "Integration Tests",
            "script": "tests/test_integration.py",
            "description": "Tests de integración"
        },
        {
            "name": "Real Experiment - Genetic",
            "script": "tests/test_real_experiment.py",
            "description": "Experimento real con descubrimiento genético"
        }
    ]


def get_plan_benchmarks_only() -> List[Dict]:
    """Plan benchmarks: Solo benchmarks"""
    return [
        {
            "name": "MedMNIST PathMNIST",
            "script": "benchmarks/medmnist_2d/main.py",
            "description": "Benchmark PathMNIST"
        }
    ]


def get_plan_quick_validation() -> List[Dict]:
    """Plan rápido: Validación rápida del sistema"""
    return [
        {
            "name": "System Check",
            "script": "tests/system_check.py",
            "description": "Verificación rápida del sistema"
        },
        {
            "name": "Experimental Lab Tests",
            "script": "tests/test_experimental_lab.py",
            "description": "Tests del laboratorio experimental"
        }
    ]


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Función principal"""
    print("\n" + "="*80)
    print("  🎯 ZENITH MASTER ORCHESTRATOR")
    print("="*80)
    print("\nSelecciona un plan de ejecución:")
    print("  1. Full System - Ejecuta todo el sistema completo")
    print("  2. Experimental Only - Solo sistema experimental")
    print("  3. Benchmarks Only - Solo benchmarks")
    print("  4. Quick Validation - Validación rápida")
    print("  5. Custom - Seleccionar experimentos manualmente")
    print("  0. Salir")
    
    choice = input("\nOpción: ").strip()
    
    # Crear orchestrator
    orchestrator = ZenithOrchestrator(
        repo_path="/home/zenith",
        auto_commit=True,
        auto_push=True
    )
    
    if choice == '1':
        plan = get_plan_full_system()
        orchestrator.execute_plan("full_system", plan)
    elif choice == '2':
        plan = get_plan_experimental_only()
        orchestrator.execute_plan("experimental_only", plan)
    elif choice == '3':
        plan = get_plan_benchmarks_only()
        orchestrator.execute_plan("benchmarks_only", plan)
    elif choice == '4':
        plan = get_plan_quick_validation()
        orchestrator.execute_plan("quick_validation", plan)
    elif choice == '5':
        print("\n⚠️  Custom plan not implemented yet")
        return
    elif choice == '0':
        print("\n👋 Hasta luego!")
        return
    else:
        print("\n⚠️ Opción inválida")
        return
    
    print("\n" + "="*80)
    print("  ✅ EJECUCIÓN COMPLETADA")
    print("="*80)


if __name__ == "__main__":
    main()
