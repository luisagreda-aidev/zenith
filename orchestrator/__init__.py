"""
🎯 ORCHESTRATOR MODULE
======================
Sistema de orquestación para ejecución automatizada de experimentos.

Componentes:
- master_orchestrator: Orquestador principal
- auto_commit: Utilidades para commits automáticos
- execution_plans: Planes de ejecución predefinidos

Uso:
    from orchestrator import ZenithOrchestrator
    
    orchestrator = ZenithOrchestrator(auto_commit=True, auto_push=True)
    orchestrator.execute_plan("full_system", experiments)

Author: Luis Agreda
"""

from .auto_commit import (
    AutoCommitContext,
    auto_commit_decorator,
    commit_and_push
)

__all__ = [
    'AutoCommitContext',
    'auto_commit_decorator',
    'commit_and_push',
]
