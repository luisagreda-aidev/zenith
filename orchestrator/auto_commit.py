"""
🔧 AUTO-COMMIT UTILITIES
========================
Utilidades multiplataforma para commits y push controlados después de experimentos.

Correcciones aplicadas:
- Ruta dinámica del repositorio (sin `/home/zenith` hardcodeado)
- Detección dinámica de la rama Git actual (sin `master` hardcodeado)
- Filtra rutas existentes antes de ejecutar `git add`
- `auto_commit_decorator` preserva firma con `functools.wraps` y acepta `repo_path`
"""

import functools
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Optional


def default_repo_path() -> str:
    """Resuelve automáticamente la raíz del repositorio Zenith."""
    return str(Path(__file__).resolve().parent.parent)


def _current_branch(repo_path: str) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo_path,
        capture_output=True,
        text=True,
        check=False,
    )
    branch = res.stdout.strip()
    return branch if (res.returncode == 0 and branch and branch != "HEAD") else "master"


class AutoCommitContext:
    """Context manager multiplataforma para commits automáticos opcionales."""

    def __init__(
        self,
        commit_message: str,
        repo_path: Optional[str] = None,
        auto_push: bool = False,
        files_to_track: Optional[List[str]] = None,
    ):
        self.commit_message = commit_message
        self.repo_path = repo_path or default_repo_path()
        self.auto_push = auto_push
        self.files_to_track = list(files_to_track) if files_to_track else []
        self.additional_files: List[str] = []
        self.metadata = {}

    def __enter__(self):
        self.start_time = datetime.now()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()

        if exc_type is not None:
            print(f"❌ Error durante ejecución: {exc_val}")
            return False

        full_message = f"{self.commit_message}\n\n"
        full_message += f"Timestamp: {self.end_time.isoformat()}\n"
        full_message += f"Duration: {duration:.2f}s\n"
        if self.metadata:
            full_message += "\nMetadata:\n"
            for key, value in self.metadata.items():
                full_message += f"  {key}: {value}\n"

        all_files = self.files_to_track + self.additional_files

        try:
            paths_to_stage = all_files if all_files else ["execution_reports", "logs"]
            existing_paths = [
                p
                for p in paths_to_stage
                if os.path.exists(p if os.path.isabs(p) else os.path.join(self.repo_path, p))
            ]

            for path in existing_paths:
                subprocess.run(
                    ["git", "add", "--", path],
                    cwd=self.repo_path,
                    check=False,
                    capture_output=True,
                    text=True,
                )

            result = subprocess.run(
                ["git", "commit", "-m", full_message],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                check=False,
            )

            if result.returncode == 0:
                print("✅ Commit automático exitoso")
                if self.auto_push:
                    branch = _current_branch(self.repo_path)
                    push_result = subprocess.run(
                        ["git", "push", "origin", branch],
                        cwd=self.repo_path,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if push_result.returncode == 0:
                        print(f"✅ Push automático exitoso a origin/{branch}")
                    else:
                        print(f"⚠️ Error en push: {push_result.stderr}")
            elif "nothing to commit" in result.stdout or "nothing added to commit" in result.stdout:
                print("ℹ️  No hay cambios para commitear")
            else:
                print(f"⚠️ Error en commit: {result.stderr}")
        except Exception as exc:
            print(f"❌ Error en auto-commit: {exc}")

        return False

    def add_file(self, filepath: str):
        self.additional_files.append(filepath)

    def add_metadata(self, key: str, value):
        self.metadata[key] = value


def auto_commit_decorator(
    commit_message: str,
    repo_path: Optional[str] = None,
    auto_push: bool = False,
):
    """Decorador para funciones que registran resultados con commit opcional."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with AutoCommitContext(
                commit_message, repo_path=repo_path, auto_push=auto_push
            ) as ctx:
                result = func(*args, **kwargs)
                if isinstance(result, dict):
                    for file_path in result.get("files", []):
                        ctx.add_file(file_path)
                    for key, value in result.get("metadata", {}).items():
                        ctx.add_metadata(key, value)
                return result

        return wrapper

    return decorator


def commit_and_push(
    message: str,
    files: Optional[List[str]] = None,
    repo_path: Optional[str] = None,
    push: bool = True,
) -> bool:
    """Helper seguro para hacer commit (y push opcional) en la rama actual."""
    root = repo_path or default_repo_path()
    try:
        if files:
            for file_path in files:
                full = file_path if os.path.isabs(file_path) else os.path.join(root, file_path)
                if os.path.exists(full):
                    subprocess.run(
                        ["git", "add", "--", file_path],
                        cwd=root,
                        check=False,
                        capture_output=True,
                        text=True,
                    )
        else:
            subprocess.run(
                ["git", "add", "-u"],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
            )

        result = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )

        if (
            result.returncode != 0
            and "nothing to commit" not in result.stdout
            and "nothing added to commit" not in result.stdout
        ):
            print(f"⚠️ Error en commit: {result.stderr}")
            return False

        if not push:
            return True

        branch = _current_branch(root)
        push_result = subprocess.run(
            ["git", "push", "origin", branch],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if push_result.returncode == 0:
            print(f"✅ Commit y push exitosos a origin/{branch}")
            return True

        print(f"⚠️ Error en push: {push_result.stderr}")
        return False
    except Exception as exc:
        print(f"❌ Error: {exc}")
        return False
