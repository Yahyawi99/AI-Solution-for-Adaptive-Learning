from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from adapters.schema import AUX_FEATURE_NAMES, STRUCT_FEATURE_NAMES
from kt.dataset import GRAN_TO_IDX, PAD_IDX, UNK_IDX

SHARED_BACKBONE_PREFIXES = (
    "q_blocks.",
    "y_blocks.",
    "retriever.",
    "outcome_proj.",
    "gran_emb.",
    "time_proj.",
)


@dataclass
class AKTConfig:
    num_concepts: int
    emb_dim: int = 384
    aux_dim: int = len(AUX_FEATURE_NAMES)
    struct_dim: int = len(STRUCT_FEATURE_NAMES)
    num_granularities: int = len(GRAN_TO_IDX)
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.25
    text_dropout: float = 0.35
    text_noise_std: float = 0.02
    residual_id_scale: float = 0.25
    concept_id_dropout: float = 0.50
    use_text_path: bool = True  # True = AKT-Hybrid, False = AKT-ID baseline
    # Multi-source safeguards (backward-compatible defaults for single-domain runs)
    num_domains: int = 1
    use_domain_heads: bool = False
    use_domain_emb: bool = False


def _safe_masked_softmax(logits: torch.Tensor, allow_mask: torch.Tensor) -> torch.Tensor:
    """
    Softmax over the last dimension where `allow_mask` is True.
    Rows with zero allowed keys (e.g., t=0 in strict causal cross-attention)
    return all zeros instead of NaN.
    """
    has_any = allow_mask.any(dim=-1, keepdim=True)
    masked = logits.masked_fill(~allow_mask, -1e9)
    probs = torch.softmax(masked, dim=-1)
    return torch.where(has_any, probs * allow_mask.to(probs.dtype), torch.zeros_like(probs))


def _make_prediction_head(d_model: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(d_model * 2),
        nn.Linear(d_model * 2, d_model),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_model, 1),
    )


class MonotonicMultiHeadAttention(nn.Module):
    """
    AKT-style context-aware monotonic attention with log-space exponential decay:
        logit'(t, tau) = (q_t . k_tau) / sqrt(d_k) - softplus(theta_h) * d(t, tau)
    where d(t, tau) = (t - tau) * sum_{j = tau+1}^{t} p_base(t, j).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        # Per-head learnable decay rate; softplus(-3.0) ≈ 0.048 avoids crushing long histories at init
        self.decay_theta = nn.Parameter(torch.full((1, n_heads, 1, 1), -3.0))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_valid_mask: torch.Tensor,
        strict_causal: bool = False,
    ) -> torch.Tensor:
        B, L, _ = q.shape
        device = q.device

        qh = self.q_proj(q).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        kh = self.k_proj(k).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        vh = self.v_proj(v).view(B, L, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.d_k)

        idx = torch.arange(L, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal_mask = (diff > 0) if strict_causal else (diff >= 0)
        allow_mask = causal_mask.unsqueeze(0).unsqueeze(0) & key_valid_mask[:, None, None, :]

        base_probs = _safe_masked_softmax(scores, allow_mask)
        rev_cum = torch.cumsum(base_probs.flip(-1), dim=-1).flip(-1)
        intervening = (rev_cum - base_probs).clamp(min=0.0)
        dist = diff.clamp(min=0).to(scores.dtype).unsqueeze(0).unsqueeze(0) * intervening

        gamma = F.softplus(self.decay_theta)
        decayed_scores = scores - gamma * dist

        attn = _safe_masked_softmax(decayed_scores, allow_mask)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, vh)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.out_proj(out)


class AKTBlock(nn.Module):
    """Pre-LN Transformer block with monotonic attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_k = nn.LayerNorm(d_model)
        self.norm_v = nn.LayerNorm(d_model)
        self.attn = MonotonicMultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_valid_mask: torch.Tensor,
        strict_causal: bool = False,
    ) -> torch.Tensor:
        attn_out = self.attn(
            self.norm_q(q),
            self.norm_k(k),
            self.norm_v(v),
            key_valid_mask=key_valid_mask,
            strict_causal=strict_causal,
        )
        x = q + self.drop1(attn_out)
        x = x + self.ff(self.norm_ff(x))
        return x


class HybridAKT(nn.Module):
    """
    Unified LMS-agnostic AKT (Monotonic Attention) model:
      - Text path (has_text=1): regularized linear projection of frozen semantic embeddings
      - Fallback path (has_text=0): learned concept_id embedding + Moodle structural signals
      - Strictly causal knowledge retriever (tau < t) with zero target leakage
      - Optional domain conditioning + domain-specific readout heads for joint multi-source training
    """

    def __init__(self, cfg: AKTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # 1. Concept representations
        self.id_emb = nn.Embedding(cfg.num_concepts, d, padding_idx=PAD_IDX)
        self.gran_emb = nn.Embedding(cfg.num_granularities, d)
        self.time_proj = nn.Linear(1, d, bias=False)

        # Safeguard 2a: Lightweight domain conditioning embedding
        if cfg.num_domains > 1 and cfg.use_domain_emb:
            self.domain_emb: nn.Embedding | None = nn.Embedding(cfg.num_domains, d)
            nn.init.normal_(self.domain_emb.weight, mean=0.0, std=0.02)
        else:
            self.domain_emb = None

        self.text_proj = nn.Linear(cfg.emb_dim, d)
        self.text_norm = nn.LayerNorm(d)
        self.text_drop = nn.Dropout(cfg.text_dropout)

        self.struct_proj = nn.Sequential(
            nn.Linear(cfg.struct_dim * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
        )

        # 2. Interaction encoder (post-attempt signals: strictly for history tau < t)
        outcome_in = 2 + cfg.aux_dim * 2
        self.outcome_proj = nn.Sequential(
            nn.Linear(outcome_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
        )

        # 3. AKT 3-module backbone
        self.q_blocks = nn.ModuleList([AKTBlock(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)])
        self.y_blocks = nn.ModuleList([AKTBlock(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)])
        self.retriever = AKTBlock(d, cfg.n_heads, cfg.dropout)

        # 4. Readiness prediction head(s) — Safeguard 2b: Per-domain readout heads
        self.use_multi_domain_heads = cfg.num_domains > 1 and cfg.use_domain_heads
        if self.use_multi_domain_heads:
            self.head = None
            self.domain_heads = nn.ModuleList(
                [_make_prediction_head(d, cfg.dropout) for _ in range(cfg.num_domains)]
            )
        else:
            self.head = _make_prediction_head(d, cfg.dropout)
            self.domain_heads = None

    @staticmethod
    def is_shared_param(name: str) -> bool:
        """Identify shared temporal backbone parameters protected by PCGrad."""
        return name.startswith(SHARED_BACKBONE_PREFIXES)

    def encode_concepts(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Build pre-attempt concept representation (safe for step t queries)."""
        id_rep = self.id_emb(batch["concept_idx"])
        gran_rep = self.gran_emb(batch["gran_idx"])

        struct_in = torch.cat([batch["struct"], batch["struct_mask"]], dim=-1)
        has_struct = (batch["struct_mask"].sum(dim=-1, keepdim=True) > 0).to(struct_in.dtype)
        struct_rep = self.struct_proj(struct_in) * has_struct

        if self.cfg.use_text_path:
            t_emb = batch["text_emb"]
            if self.training and self.cfg.text_noise_std > 0.0:
                t_emb = t_emb + torch.randn_like(t_emb) * self.cfg.text_noise_std
            text_rep = self.text_drop(self.text_norm(self.text_proj(t_emb)))
            h_txt = batch["has_text"].unsqueeze(-1)
            known_concept = (batch["concept_idx"] != UNK_IDX) & (batch["concept_idx"] != PAD_IDX)
            residual_mask = known_concept.unsqueeze(-1).to(id_rep.dtype)
            if self.training and self.cfg.concept_id_dropout > 0.0:
                keep_id = torch.rand_like(batch["has_text"]) >= self.cfg.concept_id_dropout
                residual_mask = residual_mask * keep_id.unsqueeze(-1).to(id_rep.dtype)
            residual_id = id_rep * residual_mask * self.cfg.residual_id_scale
            base_concept = h_txt * (text_rep + residual_id) + (1.0 - h_txt) * id_rep
        else:
            base_concept = id_rep

        time_rep = self.time_proj(batch["log_delta_t"].unsqueeze(-1))
        rep = base_concept + struct_rep + gran_rep + time_rep

        if self.domain_emb is not None and "domain_idx" in batch:
            d_rep = self.domain_emb(batch["domain_idx"]).unsqueeze(1)  # (B, 1, d)
            rep = rep + d_rep
        return rep

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        valid_mask = batch["valid_mask"]
        c_rep = self.encode_concepts(batch)

        outcome_in = torch.cat(
            [
                batch["score"].unsqueeze(-1),
                batch["passed"].unsqueeze(-1),
                batch["aux"],
                batch["aux_mask"],
            ],
            dim=-1,
        )
        y_rep = c_rep + self.outcome_proj(outcome_in)

        q_enc = c_rep
        for blk in self.q_blocks:
            q_enc = blk(q_enc, q_enc, q_enc, key_valid_mask=valid_mask, strict_causal=False)

        y_enc = y_rep
        for blk in self.y_blocks:
            y_enc = blk(y_enc, y_enc, y_enc, key_valid_mask=valid_mask, strict_causal=False)

        h_state = self.retriever(q_enc, q_enc, y_enc, key_valid_mask=valid_mask, strict_causal=True)
        feat = torch.cat([h_state, c_rep], dim=-1)

        if self.use_multi_domain_heads and self.domain_heads is not None:
            d_idx = batch["domain_idx"]
            first_d = int(d_idx[0].item())
            if bool((d_idx == first_d).all()):
                return self.domain_heads[first_d](feat).squeeze(-1)
            logits = feat.new_empty(feat.size(0), feat.size(1))
            for d_val in torch.unique(d_idx).tolist():
                sel = d_idx == d_val
                logits[sel] = self.domain_heads[int(d_val)](feat[sel]).squeeze(-1)
            return logits

        assert self.head is not None
        return self.head(feat).squeeze(-1)
