"""
Zenith Frontier v5 — Ultra-Compact Recursive Reasoning LM (Edge AI / Tiny Recursive Models)
===========================================================================================
1D Sequence Port of Zenith Frontier v5 combining:
1. Looped Weight-Tied Recurrent Depth (`ZenithFrontierRecursiveLM`):
   Iterates ONE wider, richer `FrontierReasoningBlock` across K latent reasoning loops
   with anchored input injection beta_k in (0, 0.5) and convex relaxation alpha_k in (0, 1):
       H_in    = (1 - beta_k) * H_k + beta_k * X_0 + e_k
       H_{k+1} = (1 - alpha_k) * H_k + alpha_k * Block_bounded(H_in)
   Backed by Lean 4 `FrontierV5Looped.lean` (`looped_trajectory_bounded_all_K`,
   `looped_banach_contraction_step`, `looped_banach_geometric_decay`).

2. Causal Per-Sequence Fast-Weight Delta-Rule Memory (`CausalFastWeightDelta1DOp`):
   Maintains a per-head associative fast-weight state W_t updated causally at test time:
       W_t = (1 - lam_t) * W_{t-1} + eta_t * (v_t - W_{t-1} k_t) k_t^T,  ||k_t||_2 = 1
   Backed by Lean 4 `FrontierPrimitives.lean` (`fast_weight_delta_unit_key_contraction`).

3. Pole-Free Padé Rational Gated FFN (`PadeSwiGLUFFN`):
   Backed by Lean 4 `pade_denom_ge_one` — captures crisp symbolic/Boolean transitions.

4. Multi-Loop Deep Supervision + Adaptive Test-Time Compute + Entropy Early Halting:
   - Training supervises EVERY loop k = 1..K_train with monotone weights w_k = k / K_train.
   - Inference supports OOD Test-Time Compute Scaling (K_eval = 2x..3x K_train) and
     parameter-free Shannon-entropy early halting on confident samples.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def _apply_rope(q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotary Positional Embeddings (RoPE) on `[B, H, L, d_h]`."""
    _, _, L, d_h = q.shape
    half = d_h // 2
    if half == 0:
        return q, k
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(L, device=q.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # [L, half]
    cos = torch.cos(angles).to(dtype=q.dtype).view(1, 1, L, half)
    sin = torch.sin(angles).to(dtype=q.dtype).view(1, 1, L, half)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., :half], t[..., half : 2 * half]
        r = torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
        return torch.cat([r, t[..., 2 * half :]], dim=-1) if 2 * half < d_h else r

    return _rot(q), _rot(k)


class CausalRoPEAttention(nn.Module):
    """Multi-head causal self-attention with RoPE using Flash/SDPA kernels."""

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, d_h]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k)

        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, L, D))


@torch.jit.script
def _causal_delta_rule_scan(
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    keep_seq: torch.Tensor,
    eta_seq: torch.Tensor,
    w_init: torch.Tensor,
) -> torch.Tensor:
    """
    Exact TorchScript-compiled causal Delta-Rule associative memory scan:
        pred_t = W_{t-1} k_t
        W_t    = (1 - lam_t) * W_{t-1} + eta_t * (v_t - pred_t) k_t^T
        y_t    = W_t q_t
    Uses contiguous [L, B*H, R] layout and direct batched GEMM (torch.bmm) for
    zero Python loop overhead while preserving bit-exact Lean 4 contraction bounds.
    """
    seq_len = q_seq.size(0)
    W = w_init
    outs: List[torch.Tensor] = []
    for t in range(seq_len):
        kt = k_seq[t].unsqueeze(2)  # [BH, R, 1]
        qt = q_seq[t].unsqueeze(2)  # [BH, R, 1]
        pred = torch.bmm(W, kt).squeeze(2)  # [BH, R]
        err = (v_seq[t] - pred).unsqueeze(2)  # [BH, R, 1]
        W = keep_seq[t] * W + eta_seq[t] * torch.bmm(err, kt.transpose(1, 2))
        yt = torch.bmm(W, qt).squeeze(2)  # [BH, R]
        outs.append(yt)
    return torch.stack(outs, dim=0)  # [L, BH, R]


class CausalFastWeightDelta1DOp(nn.Module):
    """
    Causal Per-Sequence Fast-Weight Delta-Rule (Test-Time Associative Memory).
    For each token t = 0..L-1, updates a per-head rank-r associative matrix W_t:
        pred_t = W_{t-1} k_t
        W_t    = (1 - lam_t) * W_{t-1} + eta_t * (v_t - pred_t) k_t^T
        y_t    = W_t q_t
    With ||k_t||_2 = 1 and lam_t, eta_t in (0, 0.5] so lam_t + eta_t <= 1,
    strictly satisfying Lean 4 `fast_weight_delta_unit_key_contraction`.
    """

    def __init__(self, dim: int, n_heads: int = 4, state_dim: int = 16):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.state_dim = min(max(int(state_dim), 8), max(dim // n_heads, 8))
        total_r = self.n_heads * self.state_dim

        self.qkv = nn.Linear(dim, 3 * total_r, bias=False)
        self.gate_proj = nn.Linear(dim, 2 * self.n_heads, bias=True)
        self.out_proj = nn.Linear(total_r, dim, bias=False)
        self.w0 = nn.Parameter(torch.eye(self.state_dim).unsqueeze(0).repeat(self.n_heads, 1, 1) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        H, R = self.n_heads, self.state_dim
        BH = B * H

        qkv = self.qkv(x).view(B, L, 3, H, R)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, H, R]
        q_n = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k_n = F.normalize(k, p=2, dim=-1, eps=1e-6)
        v_b = torch.tanh(v)

        gates = 0.5 * torch.sigmoid(self.gate_proj(x)).view(B, L, H, 2)
        keep_seq = (1.0 - gates[..., 0]).permute(1, 0, 2).reshape(L, BH, 1, 1).contiguous()
        eta_seq = gates[..., 1].permute(1, 0, 2).reshape(L, BH, 1, 1).contiguous()

        q_seq = q_n.permute(1, 0, 2, 3).reshape(L, BH, R).contiguous()
        k_seq = k_n.permute(1, 0, 2, 3).reshape(L, BH, R).contiguous()
        v_seq = v_b.permute(1, 0, 2, 3).reshape(L, BH, R).contiguous()

        # Initialize fast-weight state per sequence & head: [B*H, R, R]
        w_init = self.w0.unsqueeze(0).expand(B, -1, -1, -1).reshape(BH, R, R).to(dtype=q_seq.dtype).contiguous()
        y_seq = _causal_delta_rule_scan(q_seq, k_seq, v_seq, keep_seq, eta_seq, w_init)
        y = y_seq.view(L, B, H, R).permute(1, 0, 2, 3).reshape(B, L, H * R)
        return self.out_proj(y)


class PadeRational1D(nn.Module):
    """Pole-free Padé Rational activation P(x) / (1 + |Q(x)|) (Lean 4 `pade_denom_ge_one`)."""

    def __init__(self, dim: int):
        super().__init__()
        self.p1 = nn.Parameter(torch.ones(dim))
        self.p2 = nn.Parameter(torch.full((dim,), 0.1))
        self.p3 = nn.Parameter(torch.zeros(dim))
        self.q1 = nn.Parameter(torch.zeros(dim))
        self.q2 = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x * x
        num = self.p1 * x + self.p2 * x2 + self.p3 * (x2 * x)
        den = 1.0 + torch.abs(self.q1 * x + self.q2 * x2)
        return num / den


class PadeSwiGLUFFN(nn.Module):
    """Gated bilinear FFN enhanced with pole-free Padé rational nonlinearity."""

    def __init__(self, dim: int, hidden_dim: int, use_pade: bool = True):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_val = nn.Linear(dim, hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, dim, bias=False)
        self.act = PadeRational1D(hidden_dim) if use_pade else nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(self.act(self.w_gate(x)) * torch.tanh(self.w_val(x)))


class FrontierReasoningBlock(nn.Module):
    """
    Unified 1D Frontier Reasoning Block:
    Causal RoPE Attention + optional Causal Fast-Weight Delta-Rule + Padé-SwiGLU FFN.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 4,
        ffn_mult: float = 2.5,
        use_fast_weight: bool = True,
        fast_weight_dim: int = 16,
        use_pade: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalRoPEAttention(dim, n_heads=n_heads, dropout=dropout)

        self.use_fast_weight = bool(use_fast_weight)
        if self.use_fast_weight:
            self.norm_fw = RMSNorm(dim)
            self.fast_weight = CausalFastWeightDelta1DOp(dim, n_heads=n_heads, state_dim=fast_weight_dim)
            self.fw_scale = nn.Parameter(torch.full((dim,), 0.5))

        hidden_dim = max(int(dim * ffn_mult), dim)
        self.norm2 = RMSNorm(dim)
        self.ffn = PadeSwiGLUFFN(dim, hidden_dim, use_pade=use_pade)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        if self.use_fast_weight:
            x = x + self.fw_scale * self.fast_weight(self.norm_fw(x))
        x = x + self.ffn(self.norm2(x))
        return x


class ZenithFrontierRecursiveLM(nn.Module):
    """
    Ultra-Compact Looped Recurrent-Depth Reasoning Language Model (Zenith Frontier v5).
    Trades parameter size (MB) for latent reasoning iterations (test-time compute).
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int = 128,
        n_heads: int = 4,
        ffn_mult: float = 2.5,
        num_loops: int = 6,
        max_loops: int = 24,
        use_fast_weight: bool = True,
        fast_weight_dim: int = 16,
        use_pade: bool = True,
        bound_scale: float = 6.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_loops = max(int(num_loops), 1)
        self.max_loops = max(int(max_loops), self.num_loops)
        self.bound_scale = float(bound_scale)

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.in_norm = RMSNorm(dim)

        # ONE weight-tied shared FrontierReasoningBlock reused across ALL K reasoning loops!
        self.core_block = FrontierReasoningBlock(
            dim=dim,
            n_heads=n_heads,
            ffn_mult=ffn_mult,
            use_fast_weight=use_fast_weight,
            fast_weight_dim=fast_weight_dim,
            use_pade=use_pade,
            dropout=dropout,
        )

        # Per-loop time embeddings & Banach-contraction relaxation/anchor gates
        self.step_embed = nn.Parameter(torch.zeros(self.max_loops, 1, 1, dim))
        self.alpha_logits = nn.Parameter(torch.full((self.max_loops,), 0.8))
        self.beta_logits = nn.Parameter(torch.full((self.max_loops,), -0.4))

        with torch.no_grad():
            for t in range(self.max_loops):
                for c in range(dim):
                    freq = (t + 1) / (10.0 ** (2.0 * (c // 2) / max(dim, 1)))
                    self.step_embed[t, 0, 0, c] = 0.05 * (math.sin(freq) if c % 2 == 0 else math.cos(freq))

        self.out_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        # Weight tying between token embeddings and output LM head
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        """GPT/LLaMA-style unit-scale init so tied logits start near ln(V) instead of saturated softmax."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _step_entropy(self, logits: torch.Tensor, eval_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Normalized Shannon entropy in [0, 1] per sample `[B]` (on answer positions if masked)."""
        probs = F.softmax(logits.float(), dim=-1).clamp(min=1e-7)
        ent = -(probs * torch.log(probs)).sum(dim=-1) / math.log(max(self.vocab_size, 2))  # [B, L]
        if eval_mask is not None:
            m = eval_mask.float()
            return (ent * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return ent[:, -1]

    def forward_with_loops(
        self,
        input_ids: torch.Tensor,
        num_loops: Optional[int] = None,
        halt_entropy_threshold: float = 0.0,
        eval_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, List[float]]:
        """
        Runs K latent reasoning loops and returns:
        - `final_logits`: `[B, L, V]`
        - `loop_logits`: list of K `[B, L, V]` tensors (for Deep Supervision)
        - `halt_steps`: `[B]` integer loop count where each sample halted
        - `mean_entropies`: per-loop average normalized entropy (diagnostic for crystallization)
        """
        K = self.num_loops if num_loops is None else max(int(num_loops), 1)
        x0 = self.in_norm(self.tok_emb(input_ids))
        h = x0
        B = input_ids.size(0)

        loop_logits: List[torch.Tensor] = []
        mean_entropies: List[float] = []
        halt_steps = torch.full((B,), K, dtype=torch.long, device=input_ids.device)
        halted_mask = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        frozen_logits: Optional[torch.Tensor] = None
        use_halt = (not self.training) and (halt_entropy_threshold > 0.0)

        for t in range(K):
            idx = min(t, self.max_loops - 1)
            alpha = torch.sigmoid(self.alpha_logits[idx])
            beta = 0.5 * torch.sigmoid(self.beta_logits[idx])
            if t >= self.num_loops:
                # Smoothly damp extra OOD test-time steps for contractive convergence
                alpha = alpha * (0.88 ** (t - self.num_loops + 1))

            h_in = (1.0 - beta) * h + beta * x0 + self.step_embed[idx]
            raw = self.core_block(h_in)
            upd = self.bound_scale * torch.tanh(raw / self.bound_scale)
            h = (1.0 - alpha) * h + alpha * upd

            logits_t = self.lm_head(self.out_norm(h))
            loop_logits.append(logits_t)

            with torch.no_grad():
                u = self._step_entropy(logits_t, eval_mask=eval_mask)
                mean_entropies.append(float(u.mean().item()))

            if use_halt and t >= 1:
                newly_halted = (~halted_mask) & (u <= halt_entropy_threshold)
                if frozen_logits is None:
                    frozen_logits = logits_t.clone()
                if newly_halted.any():
                    frozen_logits = torch.where(
                        newly_halted.view(B, 1, 1), logits_t, frozen_logits
                    )
                    halt_steps = torch.where(
                        newly_halted, torch.full_like(halt_steps, t + 1), halt_steps
                    )
                    halted_mask = halted_mask | newly_halted
                if halted_mask.all():
                    break

        if use_halt and frozen_logits is not None:
            final_logits = torch.where(halted_mask.view(B, 1, 1), frozen_logits, loop_logits[-1])
        else:
            final_logits = loop_logits[-1]

        return final_logits, loop_logits, halt_steps, mean_entropies

    def forward(self, input_ids: torch.Tensor, num_loops: Optional[int] = None) -> torch.Tensor:
        logits, _, _, _ = self.forward_with_loops(input_ids, num_loops=num_loops)
        return logits


class StandardTransformerLM(nn.Module):
    """
    Strictly Fair Matched-Parameter Baseline: standard unrolled Pre-RMSNorm + RoPE + SwiGLU Transformer
    (no weight-tied looping, no FastWeightDelta, no Deep Supervision).
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int = 96,
        n_layers: int = 4,
        n_heads: int = 4,
        ffn_mult: float = 2.5,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.in_norm = RMSNorm(dim)
        self.layers = nn.ModuleList(
            [
                FrontierReasoningBlock(
                    dim=dim,
                    n_heads=n_heads,
                    ffn_mult=ffn_mult,
                    use_fast_weight=False,
                    use_pade=False,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(self.tok_emb(input_ids))
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.out_norm(h))


def compute_lm_deep_supervision_loss(
    loop_logits: List[torch.Tensor],
    targets: torch.Tensor,
    ignore_index: int = -100,
    decay_power: float = 1.0,
) -> torch.Tensor:
    """Convex-weighted token cross-entropy across all K latent reasoning loops."""
    k = len(loop_logits)
    weights = [((t + 1) / float(k)) ** decay_power for t in range(k)]
    w_sum = sum(weights)
    total = None
    for w, lt in zip(weights, loop_logits, strict=True):
        loss_t = F.cross_entropy(
            lt.reshape(-1, lt.size(-1)),
            targets.reshape(-1),
            ignore_index=ignore_index,
        )
        term = (w / w_sum) * loss_t
        total = term if total is None else (total + term)
    return total


def count_lm_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lm_footprint_summary(model: nn.Module) -> Dict[str, float]:
    n = count_lm_parameters(model)
    return {
        "params": n,
        "fp32_mb": round(n * 4 / (1024 * 1024), 3),
        "bf16_mb": round(n * 2 / (1024 * 1024), 3),
        "int8_mb": round(n * 1 / (1024 * 1024), 3),
    }
