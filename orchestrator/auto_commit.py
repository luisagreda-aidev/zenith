"""
🔧 AUTO-COMMIT UTILITIES
========================
Utilidades para commits y push automáticos después de experimentos.

Uso:
    from orchestrator.auto_commit import AutoCommitContext
    
    with AutoCommitContext("Experimento completado") as ctx:
        # Tu código aquí
        run_experiment()
        # Al salir del context, se hace commit y push automático

Author: Luis Agreda
"""

import subprocess
import os
from datetime import datetime
from typing import Optional, List
import json


class AutoCommitContext:
    """
    Context manager para commits automáticos.
    
    Uso:
        with AutoCommitContext("Mensaje de commit") as ctx:
            # Código que genera resultados
            ctx.add_file("results.json")
    """
    
    def __init__(
        self,
        commit_message: str,
        repo_path: str = "/home/zenith",
        auto_push: bool = True,
        files_to_track: Optional[List[str]] = None
    ):
        self.commit_message = commit_message
        self.repo_path = repo_path
        self.auto_push = auto_push
        self.files_to_track = files_to_track or []
        self.additional_files = []
        self.metadata = {}
        
    def __enter__(self):
        """Entrada al context"""
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Salida del context - hace commit y push"""
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        
        # Si hubo error, no hacer commit
        if exc_type is not None:
            print(f"❌ Error durante ejecución: {exc_val}")
            return False
        
        # Preparar mensaje de commit completo
        full_message = f"{self.commit_message}\n\n"
        full_message += f"Timestamp: {self.end_time.isoformat()}\n"
        full_message += f"Duration: {duration:.2f}s\n"
        
        if self.metadata:
            full_message += f"\nMetadata:\n"
            for key, value in self.metadata.items():
                full_message += f"  {key}: {value}\n"
        
        # Add files
        all_files = self.files_to_track + self.additional_files
        
        try:
            if all_files:
                for file in all_files:
                    subprocess.run(
                        ["git", "add", file],
                        cwd=self.repo_path,
                        check=False,
                        capture_output=True
                    )
            else:
                # Add all changes in specific directories
                subprocess.run(
                    ["git", "add", "experiments/", "execution_reports/", "logs/"],
                    cwd=self.repo_path,
                    check=False,
                    capture_output=True
                )
            
            # Commit
            result = subprocess.run(
                ["git", "commit", "-m", full_message],
                cwd=self.repo_path,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                print(f"✅ Commit automático exitoso")
                
                # Push si está habilitado
                if self.auto_push:
                    push_result = subprocess.run(
                        ["git", "push", "origin", "master"],
                        cwd=self.repo_path,
                        capture_output=True,
                        text=True
                    )
                    
                    if push_result.returncode == 0:
                        print(f"✅ Push automático exitoso a GitHub")
                    else:
                        print(f"⚠️ Error en push: {push_result.stderr}")
            elif "nothing to commit" in result.stdout:
                print(f"ℹ️  No hay cambios para commitear")
            else:
                print(f"⚠️ Error en commit: {result.stderr}")
                
        except Exception as e:
            print(f"❌ Error en auto-commit: {e}")
        
        return False  # No suprimir excepciones
    
    def add_file(self, filepath: str):
        """Añade archivo para trackear"""
        self.additional_files.append(filepath)
    
    def add_metadata(self, key: str, value):
        """Añade metadata al commit"""
        self.metadata[key] = value


def auto_commit_decorator(commit_message: str, auto_push: bool = True):
    """
    Decorador para funciones que deben hacer commit automático.
    
    Uso:
        @auto_commit_decorator("Experimento completado")
        def run_experiment():
            # Tu código
            pass
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            with AutoCommitContext(commit_message, auto_push=auto_push) as ctx:
                result = func(*args, **kwargs)
                
                # Si la función retorna un dict con 'files', añadirlos
                if isinstance(result, dict) and 'files' in result:
                    for file in result['files']:
                        ctx.add_file(file)
                
                # Si retorna metadata, añadirla
                if isinstance(result, dict) and 'metadata' in result:
                    for key, value in result['metadata'].items():
                        ctx.add_metadata(key, value)
                
                return result
        return wrapper
    return decorator


def commit_and_push(
    message: str,
    files: Optional[List[str]] = None,
    repo_path: str = "/home/zenith"
) -> bool:
    """
    Función helper para commit y push rápido.
    
    Args:
        message: Mensaje de commit
        files: Lista de archivos (None = todos)
        repo_path: Path del repositorio
        
    Returns:
        True si exitoso
    """
    try:
        # Add files
        if files:
            for file in files:
                subprocess.run(
                    ["git", "add", file],
                    cwd=repo_path,
                    check=False,
                    capture_output=True
                )
        else:
            subprocess.run(
                ["git", "add", "."],
                cwd=repo_path,
                check=False,
                capture_output=True
            )
        
        # Commit
        result = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=repo_path,
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0 and "nothing to commit" not in result.stdout:
            print(f"⚠️ Error en commit: {result.stderr}")
            return False
        
        # Push
        push_result = subprocess.run(
            ["git", "push", "origin", "master"],
            cwd=repo_path,
            capture_output=True,
            text=True
        )
        
        if push_result.returncode == 0:
            print(f"✅ Commit y push exitosos")
            return True
        else:
            print(f"⚠️ Error en push: {push_result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
