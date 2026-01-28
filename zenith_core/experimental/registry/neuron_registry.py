"""
📚 NEURON REGISTRY
==================
Base de datos de neuronas descubiertas y sus métricas.

Funcionalidades:
- Registro de nuevas neuronas
- Búsqueda y filtrado
- Comparación de métricas
- Exportación de mejores candidatos
- Versionado y tracking

Author: Luis Agreda
"""

import torch
import torch.nn as nn
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import hashlib
import pickle


class NeuronEntry:
    """Entrada individual en el registro"""
    
    def __init__(
        self,
        neuron_id: str,
        name: str,
        formula: str,
        source: str,  # 'genetic', 'nas', 'manual'
        metrics: Dict,
        state_dict: Optional[Dict] = None,
        metadata: Optional[Dict] = None
    ):
        self.neuron_id = neuron_id
        self.name = name
        self.formula = formula
        self.source = source
        self.metrics = metrics
        self.state_dict = state_dict
        self.metadata = metadata or {}
        self.timestamp = datetime.now().isoformat()
        self.version = 1
        
    def to_dict(self) -> Dict:
        """Convierte a diccionario serializable"""
        return {
            'neuron_id': self.neuron_id,
            'name': self.name,
            'formula': self.formula,
            'source': self.source,
            'metrics': self.metrics,
            'metadata': self.metadata,
            'timestamp': self.timestamp,
            'version': self.version
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'NeuronEntry':
        """Crea desde diccionario"""
        entry = cls(
            neuron_id=data['neuron_id'],
            name=data['name'],
            formula=data['formula'],
            source=data['source'],
            metrics=data['metrics'],
            metadata=data.get('metadata', {})
        )
        entry.timestamp = data.get('timestamp', entry.timestamp)
        entry.version = data.get('version', 1)
        return entry


class NeuronRegistry:
    """
    Registro centralizado de neuronas descubiertas.
    
    Estructura:
    registry/
    ├── index.json          # Índice principal
    ├── neurons/            # Neuronas individuales
    │   ├── {id}.json       # Metadata
    │   └── {id}.pt         # State dict
    └── leaderboard.json    # Top neuronas
    """
    
    def __init__(self, registry_dir: str = "registry"):
        self.registry_dir = registry_dir
        self.index_path = os.path.join(registry_dir, "index.json")
        self.neurons_dir = os.path.join(registry_dir, "neurons")
        self.leaderboard_path = os.path.join(registry_dir, "leaderboard.json")
        
        # Crear directorios
        os.makedirs(self.neurons_dir, exist_ok=True)
        
        # Cargar índice
        self.index = self._load_index()
        
        print(f"📚 Neuron Registry inicializado: {registry_dir}")
        print(f"   Total neuronas: {len(self.index)}")
    
    def _load_index(self) -> Dict:
        """Carga el índice desde disco"""
        if os.path.exists(self.index_path):
            with open(self.index_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_index(self):
        """Guarda el índice a disco"""
        with open(self.index_path, 'w') as f:
            json.dump(self.index, f, indent=2)
    
    def _generate_id(self, formula: str) -> str:
        """Genera ID único basado en la fórmula"""
        hash_obj = hashlib.sha256(formula.encode())
        return hash_obj.hexdigest()[:16]
    
    def register(
        self,
        name: str,
        formula: str,
        source: str,
        metrics: Dict,
        neuron_module: Optional[nn.Module] = None,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Registra una nueva neurona.
        
        Args:
            name: Nombre descriptivo
            formula: Fórmula matemática o descripción
            source: Origen ('genetic', 'nas', 'manual')
            metrics: Diccionario de métricas (scores, accuracy, etc.)
            neuron_module: Módulo PyTorch (opcional, para guardar state_dict)
            metadata: Metadata adicional
            
        Returns:
            neuron_id: ID único de la neurona
        """
        # Generar ID
        neuron_id = self._generate_id(formula)
        
        # Verificar si ya existe
        if neuron_id in self.index:
            print(f"⚠️ Neurona ya existe: {neuron_id}")
            # Actualizar versión
            existing_entry = NeuronEntry.from_dict(self.index[neuron_id])
            existing_entry.version += 1
            existing_entry.metrics = metrics
            existing_entry.timestamp = datetime.now().isoformat()
            self.index[neuron_id] = existing_entry.to_dict()
            self._save_index()
            return neuron_id
        
        # Crear entrada
        entry = NeuronEntry(
            neuron_id=neuron_id,
            name=name,
            formula=formula,
            source=source,
            metrics=metrics,
            metadata=metadata
        )
        
        # Guardar metadata
        neuron_json_path = os.path.join(self.neurons_dir, f"{neuron_id}.json")
        with open(neuron_json_path, 'w') as f:
            json.dump(entry.to_dict(), f, indent=2)
        
        # Guardar state_dict si está disponible
        if neuron_module is not None:
            neuron_pt_path = os.path.join(self.neurons_dir, f"{neuron_id}.pt")
            torch.save(neuron_module.state_dict(), neuron_pt_path)
        
        # Actualizar índice
        self.index[neuron_id] = entry.to_dict()
        self._save_index()
        
        # Actualizar leaderboard
        self._update_leaderboard()
        
        print(f"✅ Neurona registrada: {name} (ID: {neuron_id})")
        return neuron_id
    
    def get(self, neuron_id: str) -> Optional[NeuronEntry]:
        """Obtiene una neurona por ID"""
        if neuron_id not in self.index:
            return None
        return NeuronEntry.from_dict(self.index[neuron_id])
    
    def search(
        self,
        source: Optional[str] = None,
        min_score: Optional[float] = None,
        metric_name: str = 'aggregate_score',
        limit: int = 10
    ) -> List[NeuronEntry]:
        """
        Busca neuronas con filtros.
        
        Args:
            source: Filtrar por origen ('genetic', 'nas', 'manual')
            min_score: Score mínimo
            metric_name: Nombre de la métrica para filtrar
            limit: Número máximo de resultados
            
        Returns:
            Lista de NeuronEntry ordenadas por score
        """
        results = []
        
        for neuron_id, data in self.index.items():
            entry = NeuronEntry.from_dict(data)
            
            # Filtros
            if source and entry.source != source:
                continue
            
            if min_score is not None:
                score = entry.metrics.get(metric_name, 0)
                if score < min_score:
                    continue
            
            results.append(entry)
        
        # Ordenar por score
        results.sort(
            key=lambda e: e.metrics.get(metric_name, 0),
            reverse=True
        )
        
        return results[:limit]
    
    def get_top(self, n: int = 10, metric: str = 'aggregate_score') -> List[NeuronEntry]:
        """Obtiene las top N neuronas"""
        return self.search(min_score=None, metric_name=metric, limit=n)
    
    def compare(self, neuron_ids: List[str]) -> Dict:
        """
        Compara múltiples neuronas.
        
        Returns:
            Dict con comparación de métricas
        """
        comparison = {
            'neurons': [],
            'metrics': {}
        }
        
        for neuron_id in neuron_ids:
            entry = self.get(neuron_id)
            if entry is None:
                continue
            
            comparison['neurons'].append({
                'id': neuron_id,
                'name': entry.name,
                'formula': entry.formula,
                'source': entry.source
            })
            
            # Agregar métricas
            for metric_name, metric_value in entry.metrics.items():
                if metric_name not in comparison['metrics']:
                    comparison['metrics'][metric_name] = []
                comparison['metrics'][metric_name].append(metric_value)
        
        return comparison
    
    def _update_leaderboard(self):
        """Actualiza el leaderboard con las mejores neuronas"""
        top_neurons = self.get_top(n=20)
        
        leaderboard = {
            'updated': datetime.now().isoformat(),
            'top_neurons': [
                {
                    'rank': i + 1,
                    'id': entry.neuron_id,
                    'name': entry.name,
                    'formula': entry.formula,
                    'source': entry.source,
                    'score': entry.metrics.get('aggregate_score', 0),
                    'timestamp': entry.timestamp
                }
                for i, entry in enumerate(top_neurons)
            ]
        }
        
        with open(self.leaderboard_path, 'w') as f:
            json.dump(leaderboard, f, indent=2)
    
    def get_leaderboard(self) -> Dict:
        """Obtiene el leaderboard actual"""
        if os.path.exists(self.leaderboard_path):
            with open(self.leaderboard_path, 'r') as f:
                return json.load(f)
        return {'top_neurons': []}
    
    def export_neuron(self, neuron_id: str, output_dir: str):
        """
        Exporta una neurona completa (metadata + weights).
        
        Args:
            neuron_id: ID de la neurona
            output_dir: Directorio de salida
        """
        entry = self.get(neuron_id)
        if entry is None:
            raise ValueError(f"Neurona no encontrada: {neuron_id}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Copiar metadata
        src_json = os.path.join(self.neurons_dir, f"{neuron_id}.json")
        dst_json = os.path.join(output_dir, f"{entry.name}.json")
        
        with open(src_json, 'r') as f:
            data = json.load(f)
        with open(dst_json, 'w') as f:
            json.dump(data, f, indent=2)
        
        # Copiar weights si existen
        src_pt = os.path.join(self.neurons_dir, f"{neuron_id}.pt")
        if os.path.exists(src_pt):
            dst_pt = os.path.join(output_dir, f"{entry.name}.pt")
            import shutil
            shutil.copy(src_pt, dst_pt)
        
        print(f"✅ Neurona exportada a: {output_dir}")
    
    def delete(self, neuron_id: str):
        """Elimina una neurona del registro"""
        if neuron_id not in self.index:
            print(f"⚠️ Neurona no encontrada: {neuron_id}")
            return
        
        # Eliminar archivos
        json_path = os.path.join(self.neurons_dir, f"{neuron_id}.json")
        pt_path = os.path.join(self.neurons_dir, f"{neuron_id}.pt")
        
        if os.path.exists(json_path):
            os.remove(json_path)
        if os.path.exists(pt_path):
            os.remove(pt_path)
        
        # Eliminar del índice
        del self.index[neuron_id]
        self._save_index()
        
        # Actualizar leaderboard
        self._update_leaderboard()
        
        print(f"✅ Neurona eliminada: {neuron_id}")
    
    def stats(self) -> Dict:
        """Estadísticas del registro"""
        sources = {}
        total_score = 0
        count = 0
        
        for data in self.index.values():
            entry = NeuronEntry.from_dict(data)
            
            # Contar por fuente
            sources[entry.source] = sources.get(entry.source, 0) + 1
            
            # Score promedio
            score = entry.metrics.get('aggregate_score', 0)
            total_score += score
            count += 1
        
        avg_score = total_score / count if count > 0 else 0
        
        return {
            'total_neurons': len(self.index),
            'by_source': sources,
            'average_score': avg_score,
            'registry_dir': self.registry_dir
        }
    
    def print_leaderboard(self, n: int = 10):
        """Imprime el leaderboard en consola"""
        leaderboard = self.get_leaderboard()
        
        print("\n" + "=" * 80)
        print(f"🏆 ZENITH NEURON LEADERBOARD (Top {n})")
        print("=" * 80)
        print(f"{'Rank':<6} {'Name':<25} {'Source':<12} {'Score':<8} {'Formula':<30}")
        print("-" * 80)
        
        for entry in leaderboard['top_neurons'][:n]:
            rank = entry['rank']
            name = entry['name'][:24]
            source = entry['source']
            score = entry['score']
            formula = entry['formula'][:29]
            
            print(f"{rank:<6} {name:<25} {source:<12} {score:<8.2f} {formula:<30}")
        
        print("=" * 80)
    
    def export_report(self, output_path: str):
        """Genera reporte completo del registro"""
        stats = self.stats()
        leaderboard = self.get_leaderboard()
        
        report = {
            'generated': datetime.now().isoformat(),
            'statistics': stats,
            'leaderboard': leaderboard,
            'all_neurons': [
                entry.to_dict() for entry in self.search(limit=1000)
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"✅ Reporte exportado a: {output_path}")
