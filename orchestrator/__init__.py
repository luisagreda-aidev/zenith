"""
🎯 ORCHESTRATOR MODULE
======================
Sistema de orquestación para ejecución automatizada de experimentos.

Uso:
    from orchestrator import ZenithOrchestrator

    orchestrator = ZenithOrchestrator(auto_commit=False, auto_push=False)
    orchestrator.execute_plan("quick_validation", get_plan_quick_validation())
"""

from .auto_commit import (
    AutoCommitContext,
    auto_commit_decorator,
    commit_and_push,
)
from .master_orchestrator import (
    ZenithOrchestrator,
    get_plan_benchmarks_only,
    get_plan_experimental_only,
    get_plan_full_system,
    get_plan_quick_validation,
)

__all__ = [
    "AutoCommitContext",
    "auto_commit_decorator",
    "commit_and_push",
    "ZenithOrchestrator",
    "get_plan_full_system",
    "get_plan_experimental_only",
    "get_plan_benchmarks_only",
    "get_plan_quick_validation",
]
