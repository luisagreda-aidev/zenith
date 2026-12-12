"""
Zenith Frontier v3 — Typed DAG Cell Genome, Compiler & Standalone Codegen
=========================================================================
Represents an entire computational neural cell as a topologically ordered
Directed Acyclic Graph (DAG) of frontier primitives with multi-path merging
(`add`, `star_mul`, `gated_mix`, `residual_sub`).

Topological invariant (formally verified in Lean 4 `dag_topological_acyclic`):
- Index 0 is the cell input tensor `x`.
- Node `i` (1-indexed, stored at `nodes[i-1]`) may ONLY read from indices `< i`.
This guarantees acyclicity, bounded depth, and deadlock-free compilation.
"""

import ast
import copy
import hashlib
import json
import random as _random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from zenith_core.experimental.meta_architecture.meta_neurons import safe_group_norm
from zenith_core.frontier.primitives import (
    FRONTIER_OP_REGISTRY,
    create_frontier_op,
    get_op_family,
)

MERGE_OPS = ("add", "star_mul", "gated_mix", "residual_sub")
ALL_OP_NAMES = tuple(FRONTIER_OP_REGISTRY.keys())


@dataclass
class DAGNodeSpec:
    """Single node inside a FrontierCell DAG."""

    op_name: str
    inputs: Tuple[int, ...]  # 1 or 2 upstream indices in [0, node_idx - 1]
    merge_op: str = "add"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_name": self.op_name,
            "inputs": list(self.inputs),
            "merge_op": self.merge_op,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DAGNodeSpec":
        return cls(
            op_name=str(data["op_name"]),
            inputs=tuple(int(i) for i in data["inputs"]),
            merge_op=str(data.get("merge_op", "add")),
        )


class FrontierCellGenome:
    """
    Typed DAG specification of a Frontier Neural Cell.
    Combines multi-path frontier operators with semantic mutation and crossover.
    """

    def __init__(self, nodes: Sequence[DAGNodeSpec], out_nodes: Optional[Sequence[int]] = None):
        if not nodes:
            raise ValueError("FrontierCellGenome requires at least 1 DAG node")
        self.nodes: List[DAGNodeSpec] = [copy.deepcopy(n) for n in nodes]
        # Default output fuses the last node (and any unused sink nodes)
        if out_nodes is None:
            self.out_nodes: Tuple[int, ...] = (len(self.nodes),)
        else:
            self.out_nodes = tuple(int(i) for i in out_nodes)
        self.validate()

    def validate(self):
        """Enforce strict topological acyclicity and valid operator/merge names."""
        n = len(self.nodes)
        if n < 1:
            raise ValueError("DAG must contain at least one node")
        for idx, node in enumerate(self.nodes, start=1):
            if node.op_name not in FRONTIER_OP_REGISTRY:
                raise ValueError(f"Unknown op '{node.op_name}' at node {idx}")
            if node.merge_op not in MERGE_OPS:
                raise ValueError(f"Unknown merge_op '{node.merge_op}' at node {idx}")
            if not (1 <= len(node.inputs) <= 2):
                raise ValueError(f"Node {idx} must have 1 or 2 inputs, got {len(node.inputs)}")
            for src in node.inputs:
                if not (0 <= src < idx):
                    raise ValueError(
                        f"Topological cycle/out-of-range edge: node {idx} references {src}"
                    )
        if not self.out_nodes:
            raise ValueError("out_nodes must be non-empty")
        for out_idx in self.out_nodes:
            if not (1 <= out_idx <= n):
                raise ValueError(f"out_node {out_idx} out of range [1, {n}]")

    def family_signature(self) -> str:
        """Classify cell niche for MAP-Elites: pde, fast_weight, algebraic, spectral, or hybrid."""
        frontier_fams = {
            get_op_family(node.op_name)
            for node in self.nodes
            if get_op_family(node.op_name) != "spatial"
        }
        if not frontier_fams:
            return "algebraic"
        if len(frontier_fams) == 1:
            return next(iter(frontier_fams))
        return "hybrid"

    def fingerprint(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def describe(self) -> str:
        parts = []
        for idx, node in enumerate(self.nodes, start=1):
            if len(node.inputs) == 1:
                inp = f"n{node.inputs[0]}"
            else:
                inp = f"{node.merge_op}(n{node.inputs[0]}, n{node.inputs[1]})"
            parts.append(f"n{idx}={node.op_name}({inp})")
        outs = "+".join(f"n{i}" for i in self.out_nodes)
        return " ; ".join(parts) + f" => {outs}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "out_nodes": list(self.out_nodes),
            "family": self.family_signature(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrontierCellGenome":
        nodes = [DAGNodeSpec.from_dict(d) for d in data["nodes"]]
        return cls(nodes=nodes, out_nodes=data.get("out_nodes"))

    @classmethod
    def preset(cls, family: str) -> "FrontierCellGenome":
        """High-craft frontier seed genomes for each MAP-Elites niche."""
        presets = {
            "pde": cls(
                nodes=[
                    DAGNodeSpec("anisotropic_pde", (0,), "add"),
                    DAGNodeSpec("grad_mag", (1,), "add"),
                    DAGNodeSpec("laplacian_hessian", (0, 2), "gated_mix"),
                ],
                out_nodes=(2, 3),
            ),
            "fast_weight": cls(
                nodes=[
                    DAGNodeSpec("dwconv3", (0,), "add"),
                    DAGNodeSpec("fast_weight_delta", (1,), "add"),
                    DAGNodeSpec("selective_scan_2d", (0, 2), "add"),
                ],
                out_nodes=(2, 3),
            ),
            "algebraic": cls(
                nodes=[
                    DAGNodeSpec("star_bilinear", (0,), "add"),
                    DAGNodeSpec("complex_wave", (0, 1), "gated_mix"),
                    DAGNodeSpec("dwconv5", (1, 2), "star_mul"),
                ],
                out_nodes=(2, 3),
            ),
            "spectral": cls(
                nodes=[
                    DAGNodeSpec("dwconv3", (0,), "add"),
                    DAGNodeSpec("pade_rational", (1,), "add"),
                    DAGNodeSpec("chebyshev_spectral", (0, 2), "add"),
                ],
                out_nodes=(2, 3),
            ),
            "geometric": cls(
                nodes=[
                    DAGNodeSpec("d4_equivariant", (0,), "add"),
                    DAGNodeSpec("clifford_rotor", (1,), "add"),
                    DAGNodeSpec("d4_equivariant", (0, 2), "gated_mix"),
                ],
                out_nodes=(2, 3),
            ),
            "oscillatory": cls(
                nodes=[
                    DAGNodeSpec("dwconv3", (0,), "add"),
                    DAGNodeSpec("kuramoto_sync", (1,), "add"),
                    DAGNodeSpec("symplectic_flow", (0, 2), "add"),
                ],
                out_nodes=(2, 3),
            ),
            "hybrid": cls(
                nodes=[
                    DAGNodeSpec("d4_equivariant", (0,), "add"),
                    DAGNodeSpec("clifford_rotor", (1,), "add"),
                    DAGNodeSpec("kuramoto_sync", (0, 2), "gated_mix"),
                    DAGNodeSpec("tropical_morph", (1, 3), "add"),
                    DAGNodeSpec("pade_rational", (2, 4), "add"),
                ],
                out_nodes=(4, 5),
            ),
        }
        if family not in presets:
            raise ValueError(f"Unknown preset family '{family}'. Available: {list(presets.keys())}")
        return presets[family]

    @classmethod
    def random(
        cls,
        num_nodes: Optional[int] = None,
        allowed_ops: Optional[Sequence[str]] = None,
        rng: Optional[_random.Random] = None,
    ) -> "FrontierCellGenome":
        r = rng or _random
        ops = tuple(allowed_ops) if allowed_ops else ALL_OP_NAMES
        k = num_nodes if num_nodes is not None else r.randint(2, 4)
        k = max(2, min(k, 6))

        nodes: List[DAGNodeSpec] = []
        for idx in range(1, k + 1):
            op_name = r.choice(ops)
            if idx == 1 or r.random() < 0.45:
                src = r.randint(0, idx - 1)
                nodes.append(DAGNodeSpec(op_name=op_name, inputs=(src,), merge_op="add"))
            else:
                s1 = r.randint(0, idx - 1)
                s2 = r.randint(0, idx - 1)
                if s1 == s2:
                    s2 = (s1 + 1) % idx
                merge = r.choice(MERGE_OPS)
                nodes.append(DAGNodeSpec(op_name=op_name, inputs=(s1, s2), merge_op=merge))

        out_nodes = (k,) if k == 2 else (k - 1, k)
        return cls(nodes=nodes, out_nodes=out_nodes)

    def mutate(self, rng: Optional[_random.Random] = None) -> "FrontierCellGenome":
        """Apply a valid semantic structural mutation while preserving DAG acyclicity."""
        r = rng or _random
        child_nodes = [copy.deepcopy(n) for n in self.nodes]
        child_outs = list(self.out_nodes)
        action = r.choice(["mutate_op", "mutate_wiring", "mutate_merge", "add_node", "prune_node"])

        if action == "mutate_op":
            pos = r.randrange(len(child_nodes))
            child_nodes[pos].op_name = r.choice(ALL_OP_NAMES)

        elif action == "mutate_wiring" and len(child_nodes) >= 2:
            pos = r.randrange(1, len(child_nodes))
            idx = pos + 1
            if r.random() < 0.5:
                child_nodes[pos].inputs = (r.randint(0, idx - 1),)
            else:
                s1 = r.randint(0, idx - 1)
                s2 = r.randint(0, idx - 1)
                if s1 == s2:
                    s2 = (s1 + 1) % idx
                child_nodes[pos].inputs = (s1, s2)
                child_nodes[pos].merge_op = r.choice(MERGE_OPS)

        elif action == "mutate_merge":
            dual_positions = [i for i, n in enumerate(child_nodes) if len(n.inputs) == 2]
            if dual_positions:
                pos = r.choice(dual_positions)
                child_nodes[pos].merge_op = r.choice(MERGE_OPS)
            else:
                pos = r.randrange(len(child_nodes))
                child_nodes[pos].op_name = r.choice(ALL_OP_NAMES)

        elif action == "add_node" and len(child_nodes) < 5:
            new_idx = len(child_nodes) + 1
            s1 = new_idx - 1
            s2 = r.randint(0, new_idx - 1)
            inputs = (s1,) if s1 == s2 else (s1, s2)
            child_nodes.append(
                DAGNodeSpec(
                    op_name=r.choice(ALL_OP_NAMES),
                    inputs=inputs,
                    merge_op=r.choice(MERGE_OPS),
                )
            )
            child_outs = sorted(set(child_outs[-1:] + [new_idx]))

        elif action == "prune_node" and len(child_nodes) > 2:
            child_nodes.pop()
            max_idx = len(child_nodes)
            child_outs = sorted({min(i, max_idx) for i in child_outs})
            if not child_outs:
                child_outs = [max_idx]

        return FrontierCellGenome(nodes=child_nodes, out_nodes=child_outs)

    def crossover(self, other: "FrontierCellGenome", rng: Optional[_random.Random] = None) -> "FrontierCellGenome":
        """Subgraph-preserving topological crossover between two frontier DAGs."""
        r = rng or _random
        min_len = min(len(self.nodes), len(other.nodes))
        cut = r.randint(1, min_len) if min_len > 1 else 1

        new_nodes: List[DAGNodeSpec] = []
        for i in range(cut):
            new_nodes.append(copy.deepcopy(self.nodes[i]))
        for i in range(cut, len(other.nodes)):
            node = copy.deepcopy(other.nodes[i])
            idx = len(new_nodes) + 1
            fixed_inputs = tuple(min(src, idx - 1) for src in node.inputs)
            node.inputs = fixed_inputs
            new_nodes.append(node)

        max_idx = len(new_nodes)
        outs = (max_idx,) if max_idx == 1 else (max_idx - 1, max_idx)
        return FrontierCellGenome(nodes=new_nodes, out_nodes=outs)


# ============================================================================
# EXECUTABLE FRONTIER CELL (PyTorch Module)
# ============================================================================


class DropPath(nn.Module):
    """Stochastic depth per sample for strong regularization on small medical datasets."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor.div_(keep_prob)


class FrontierCell(nn.Module):
    """
    Compiles a `FrontierCellGenome` DAG into a residual-stabilized, LayerScaled,
    DropPath-regularized PyTorch module ready for `torch.compile`.
    """

    def __init__(
        self,
        genome: FrontierCellGenome,
        channels: int,
        drop_path: float = 0.0,
        layer_scale_init: float = 0.1,
    ):
        super().__init__()
        genome.validate()
        self.genome = genome
        self.channels = channels
        self.node_specs = genome.nodes
        self.out_nodes = genome.out_nodes

        self.ops = nn.ModuleList([create_frontier_op(spec.op_name, channels) for spec in self.node_specs])
        self.merge_gates = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, channels, 1, 1)) for _ in self.node_specs]
        )

        self.out_norm = safe_group_norm(channels)
        self.out_proj = (
            nn.Conv2d(channels * len(self.out_nodes), channels, kernel_size=1, bias=True)
            if len(self.out_nodes) > 1
            else nn.Identity()
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), float(layer_scale_init)))
        self.drop_path = DropPath(drop_path)

    @staticmethod
    def _merge(a: torch.Tensor, b: torch.Tensor, merge_op: str, gate_param: torch.Tensor) -> torch.Tensor:
        if merge_op == "add":
            return 0.5 * (a + b)
        if merge_op == "star_mul":
            return a * torch.tanh(b)
        if merge_op == "gated_mix":
            g = torch.sigmoid(gate_param)
            return g * a + (1.0 - g) * b
        if merge_op == "residual_sub":
            return a - 0.5 * b
        return 0.5 * (a + b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        states: List[torch.Tensor] = [x]
        for spec, op, gate in zip(self.node_specs, self.ops, self.merge_gates, strict=True):
            if len(spec.inputs) == 1:
                node_in = states[spec.inputs[0]]
            else:
                a = states[spec.inputs[0]]
                b = states[spec.inputs[1]]
                node_in = self._merge(a, b, spec.merge_op, gate)
            states.append(op(node_in))

        if len(self.out_nodes) == 1:
            fused = states[self.out_nodes[0]]
        else:
            fused = self.out_proj(torch.cat([states[i] for i in self.out_nodes], dim=1))

        delta = self.gamma * self.out_norm(fused)
        return x + self.drop_path(delta)


# ============================================================================
# STANDALONE PYTHON CODE GENERATOR
# ============================================================================


def compile_cell_to_python(genome: FrontierCellGenome, class_name: str = "DiscoveredFrontierCell") -> str:
    """
    Compiles any `FrontierCellGenome` into a clean, standalone, importable Python module
    verified by `ast.parse` (zero placeholders).
    """
    genome.validate()
    safe_cls = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in class_name)
    if not safe_cls or safe_cls[0].isdigit():
        safe_cls = f"FrontierCell_{safe_cls}"

    spec_json = json.dumps(genome.to_dict(), indent=4)
    code = f'''"""
{safe_cls} — Auto-compiled Zenith Frontier v3 Neural Cell
Family:      {genome.family_signature()}
Fingerprint: {genome.fingerprint()}
DAG:         {genome.describe()}
"""

from zenith_core.frontier.cell_genome import FrontierCell, FrontierCellGenome

GENOME_SPEC = {spec_json}


class {safe_cls}(FrontierCell):
    """Standalone compiled FrontierCell ready for drop-in use and torch.compile."""

    def __init__(self, channels: int, drop_path: float = 0.0, layer_scale_init: float = 0.1):
        genome = FrontierCellGenome.from_dict(GENOME_SPEC)
        super().__init__(
            genome=genome,
            channels=channels,
            drop_path=drop_path,
            layer_scale_init=layer_scale_init,
        )
'''
    ast.parse(code)
    return code
