"""
📚 NEURON REGISTRY
==================
Base de datos de neuronas descubiertas y sus métricas.

Correcciones aplicadas:
- Re-registro actualiza neurons/{id}.json, neurons/{id}.pt y leaderboard.json consistentemente
- search() y get_top() soportan submétricas anidadas (e.g. 'gradient_health' -> ['score'])
- export_neuron() sanitiza nombres de archivo contra caracteres inválidos y path traversal
- compare() alinea longitudes de métricas con None cuando alguna clave falta
"""

import hashlib
import json
import os
import re
import shutil
from datetime import datetime
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


def _sanitize_filename(name: str) -> str:
    base = os.path.basename(name)
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", base).strip("._")
    return cleaned or "neuron"


def _extract_metric_score(metrics: Dict[str, Any], metric_name: str) -> float:
    val = metrics.get(metric_name, 0.0)
    if isinstance(val, dict):
        val = val.get("score", 0.0)
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


class NeuronEntry:
    """Entrada individual en el registro."""

    def __init__(
        self,
        neuron_id: str,
        name: str,
        formula: str,
        source: str,
        metrics: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.neuron_id = neuron_id
        self.name = name
        self.formula = formula
        self.source = source
        self.metrics = metrics
        self.metadata = metadata or {}
        self.timestamp = datetime.now().isoformat()
        self.version = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "neuron_id": self.neuron_id,
            "name": self.name,
            "formula": self.formula,
            "source": self.source,
            "metrics": self.metrics,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NeuronEntry":
        entry = cls(
            neuron_id=data["neuron_id"],
            name=data["name"],
            formula=data["formula"],
            source=data["source"],
            metrics=data["metrics"],
            metadata=data.get("metadata", {}),
        )
        entry.timestamp = data.get("timestamp", entry.timestamp)
        entry.version = int(data.get("version", 1))
        return entry


class NeuronRegistry:
    """Registro centralizado de neuronas descubiertas."""

    def __init__(self, registry_dir: str = "registry"):
        self.registry_dir = registry_dir
        self.index_path = os.path.join(registry_dir, "index.json")
        self.neurons_dir = os.path.join(registry_dir, "neurons")
        self.leaderboard_path = os.path.join(registry_dir, "leaderboard.json")

        os.makedirs(self.neurons_dir, exist_ok=True)
        self.index = self._load_index()

        print(f"📚 Neuron Registry inicializado: {registry_dir}")
        print(f"   Total neuronas: {len(self.index)}")

    def _load_index(self) -> Dict[str, Any]:
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_index(self):
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self.index, f, indent=2)

    def _generate_id(self, formula: str) -> str:
        return hashlib.sha256(formula.encode("utf-8")).hexdigest()[:16]

    def register(
        self,
        name: str,
        formula: str,
        source: str,
        metrics: Dict[str, Any],
        neuron_module: Optional[nn.Module] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        neuron_id = self._generate_id(formula)

        if neuron_id in self.index:
            print(f"⚠️ Neurona ya existe: {neuron_id} — actualizando versión")
            entry = NeuronEntry.from_dict(self.index[neuron_id])
            entry.version += 1
            entry.metrics = metrics
            if metadata:
                entry.metadata.update(metadata)
            entry.timestamp = datetime.now().isoformat()
        else:
            entry = NeuronEntry(
                neuron_id=neuron_id,
                name=name,
                formula=formula,
                source=source,
                metrics=metrics,
                metadata=metadata,
            )

        neuron_json_path = os.path.join(self.neurons_dir, f"{neuron_id}.json")
        with open(neuron_json_path, "w", encoding="utf-8") as f:
            json.dump(entry.to_dict(), f, indent=2)

        if neuron_module is not None:
            neuron_pt_path = os.path.join(self.neurons_dir, f"{neuron_id}.pt")
            torch.save(neuron_module.state_dict(), neuron_pt_path)

        self.index[neuron_id] = entry.to_dict()
        self._save_index()
        self._update_leaderboard()

        print(f"✅ Neurona registrada: {entry.name} (ID: {neuron_id}, v{entry.version})")
        return neuron_id

    def get(self, neuron_id: str) -> Optional[NeuronEntry]:
        if neuron_id not in self.index:
            return None
        return NeuronEntry.from_dict(self.index[neuron_id])

    def search(
        self,
        source: Optional[str] = None,
        min_score: Optional[float] = None,
        metric_name: str = "aggregate_score",
        limit: int = 10,
    ) -> List[NeuronEntry]:
        results: List[NeuronEntry] = []

        for data in self.index.values():
            entry = NeuronEntry.from_dict(data)
            if source and entry.source != source:
                continue
            score = _extract_metric_score(entry.metrics, metric_name)
            if min_score is not None and score < min_score:
                continue
            results.append(entry)

        results.sort(
            key=lambda e: _extract_metric_score(e.metrics, metric_name),
            reverse=True,
        )
        return results[:limit]

    def get_top(self, n: int = 10, metric: str = "aggregate_score") -> List[NeuronEntry]:
        return self.search(min_score=None, metric_name=metric, limit=n)

    def compare(self, neuron_ids: List[str]) -> Dict[str, Any]:
        entries = [self.get(nid) for nid in neuron_ids]
        valid_entries = [e for e in entries if e is not None]

        all_metric_keys = sorted({k for e in valid_entries for k in e.metrics.keys()})
        comparison: Dict[str, Any] = {
            "neurons": [
                {
                    "id": e.neuron_id,
                    "name": e.name,
                    "formula": e.formula,
                    "source": e.source,
                }
                for e in valid_entries
            ],
            "metrics": {
                k: [e.metrics.get(k, None) for e in valid_entries] for k in all_metric_keys
            },
        }
        return comparison

    def _update_leaderboard(self):
        top_neurons = self.get_top(n=20)
        leaderboard = {
            "updated": datetime.now().isoformat(),
            "top_neurons": [
                {
                    "rank": i + 1,
                    "id": entry.neuron_id,
                    "name": entry.name,
                    "formula": entry.formula,
                    "source": entry.source,
                    "score": _extract_metric_score(entry.metrics, "aggregate_score"),
                    "timestamp": entry.timestamp,
                }
                for i, entry in enumerate(top_neurons)
            ],
        }
        with open(self.leaderboard_path, "w", encoding="utf-8") as f:
            json.dump(leaderboard, f, indent=2)

    def get_leaderboard(self) -> Dict[str, Any]:
        if os.path.exists(self.leaderboard_path):
            with open(self.leaderboard_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"top_neurons": []}

    def export_neuron(self, neuron_id: str, output_dir: str):
        entry = self.get(neuron_id)
        if entry is None:
            raise ValueError(f"Neurona no encontrada: {neuron_id}")

        os.makedirs(output_dir, exist_ok=True)
        safe_name = _sanitize_filename(entry.name)

        src_json = os.path.join(self.neurons_dir, f"{neuron_id}.json")
        dst_json = os.path.join(output_dir, f"{safe_name}.json")
        with open(src_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        with open(dst_json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        src_pt = os.path.join(self.neurons_dir, f"{neuron_id}.pt")
        if os.path.exists(src_pt):
            dst_pt = os.path.join(output_dir, f"{safe_name}.pt")
            shutil.copy(src_pt, dst_pt)

        print(f"✅ Neurona exportada a: {output_dir}")

    def delete(self, neuron_id: str):
        if neuron_id not in self.index:
            print(f"⚠️ Neurona no encontrada: {neuron_id}")
            return

        for ext in ("json", "pt"):
            path = os.path.join(self.neurons_dir, f"{neuron_id}.{ext}")
            if os.path.exists(path):
                os.remove(path)

        del self.index[neuron_id]
        self._save_index()
        self._update_leaderboard()
        print(f"✅ Neurona eliminada: {neuron_id}")

    def stats(self) -> Dict[str, Any]:
        sources: Dict[str, int] = {}
        total_score = 0.0
        count = 0

        for data in self.index.values():
            entry = NeuronEntry.from_dict(data)
            sources[entry.source] = sources.get(entry.source, 0) + 1
            total_score += _extract_metric_score(entry.metrics, "aggregate_score")
            count += 1

        avg_score = total_score / count if count > 0 else 0.0
        return {
            "total_neurons": len(self.index),
            "by_source": sources,
            "average_score": float(avg_score),
            "registry_dir": self.registry_dir,
        }

    def print_leaderboard(self, n: int = 10):
        leaderboard = self.get_leaderboard()
        print("\n" + "=" * 80)
        print(f"🏆 ZENITH NEURON LEADERBOARD (Top {n})")
        print("=" * 80)
        print(f"{'Rank':<6} {'Name':<25} {'Source':<12} {'Score':<8} {'Formula':<30}")
        print("-" * 80)

        for entry in leaderboard["top_neurons"][:n]:
            print(
                f"{entry['rank']:<6} {entry['name'][:24]:<25} {entry['source']:<12} "
                f"{entry['score']:<8.2f} {entry['formula'][:29]:<30}"
            )
        print("=" * 80)

    def export_report(self, output_path: str):
        report = {
            "generated": datetime.now().isoformat(),
            "statistics": self.stats(),
            "leaderboard": self.get_leaderboard(),
            "all_neurons": [entry.to_dict() for entry in self.search(limit=1000)],
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"✅ Reporte exportado a: {output_path}")
