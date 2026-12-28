from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from kt.dataset import CAUSAL_HIST_DIM, NUM_AUX_FEATURES


@dataclass
class ModelConfig:
    """Configuration for the 100% Domain-Agnostic Semantic AKT model."""

    emb_dim: int = 384            # Frozen MiniLM-L6-v2 output dim
    d_model: int = 128            # Transformer hidden dimension
    n_heads: int = 4              # Attention heads (must divide d_model)
    n_encoder_layers: int = 2     # Causal self-attention layers over past interactions
    n_retriever_layers: int = 2   # Cross-attention layers (current concept -> past memory)
    d_ff: int = 256               # Feed-forward hidden dimension
    dropout: float = 0.2          # Dropout rate
    aux_dim: int = NUM_AUX_FEATURES    # 4 universal behavioral features
    hist_dim: int = CAUSAL_HIST_DIM    # 4 causal concept-history features
    use_monotonic_decay: bool = True   # AKT-style exponential temporal + semantic decay
    use_semantic_gate: bool = True     # Modulate decay by semantic similarity between concepts

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "ModelConfig":
        return cls(**d)


class MonotonicDecayMultiHeadAttention(nn.Module):
    """
    AKT-style causal multi-head attention with learnable per-head exponential decay.
    Decay distance between query step t and key step s (s <= t):
      - Base temporal distance: (t - s)
      - Optional semantic modulation: scales forgetting by (1 - cos_sim(q_t, q_s))
        so distant interactions on the SAME or semantically SIMILAR skill decay much slower
        than unrelated skills.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.2,
        use_monotonic_decay: bool = True,
        use_semantic_gate: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_monotonic_decay = use_monotonic_decay
        self.use_semantic_gate = use_semantic_gate

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        if use_monotonic_decay:
            # Initialize positive decay rates spread across short- and long-horizon heads
            init_gammas = torch.linspace(-2.5, -0.5, n_heads)
            self.log_gamma = nn.Parameter(init_gammas)

    def forward(
        self,
        q_in: torch.Tensor,                      # [B, L, D]
        k_in: torch.Tensor,                      # [B, L, D]
        v_in: torch.Tensor,                      # [B, L, D]
        key_pad_mask: Optional[torch.Tensor] = None,  # [B, L] (1=valid, 0=pad)
        sem_sim: Optional[torch.Tensor] = None,       # [B, L, L] cosine sim in [-1, 1]
    ) -> torch.Tensor:
        B, L, D = q_in.shape
        H, Dh = self.n_heads, self.d_head

        q = self.q_proj(q_in).view(B, L, H, Dh).transpose(1, 2)  # [B, H, L, Dh]
        k = self.k_proj(k_in).view(B, L, H, Dh).transpose(1, 2)
        v = self.v_proj(v_in).view(B, L, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)  # [B, H, L, L]

        # Strictly causal mask: position t attends only to s <= t
        # (Note: k_in / v_in are already right-shifted by 1 step in the main model,
        # so s <= t in shifted space corresponds strictly to original steps < t.)
        causal_mask = torch.triu(
            torch.ones(L, L, device=q_in.device, dtype=torch.bool), diagonal=1
        )

        if self.use_monotonic_decay:
            pos = torch.arange(L, device=q_in.device, dtype=scores.dtype)
            dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0)  # [L, L]
            # Log-compressed temporal distance for numerical stability on long sequences
            eff_dist = torch.log1p(dist).unsqueeze(0).unsqueeze(0)       # [1, 1, L, L]
            if self.use_semantic_gate and sem_sim is not None:
                # Dissimilar concepts decay faster; identical concepts (sim=1) decay slowly
                dissim = (1.0 - sem_sim.clamp(-1.0, 1.0)).unsqueeze(1)   # [B, 1, L, L]
                eff_dist = eff_dist * (0.25 + 0.75 * dissim)
            gamma = F.softplus(self.log_gamma).view(1, H, 1, 1)
            scores = scores - gamma * eff_dist

        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e4)

        if key_pad_mask is not None:
            # key_pad_mask: [B, L] where 0 indicates padding
            pad_bool = (key_pad_mask <= 0.5).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
            # Avoid all-masked rows on padded query positions (which would produce NaN softmax)
            pad_bool = pad_bool & (~torch.eye(L, device=q_in.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0))
            scores = scores.masked_fill(pad_bool, -1e4)

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)  # [B, H, L, Dh]
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


class PreLNTransformerBlock(nn.Module):
    """Pre-LayerNorm causal attention + GELU FFN block (supports self- or cross-attention)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.2,
        use_monotonic_decay: bool = True,
        use_semantic_gate: bool = True,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = MonotonicDecayMultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_monotonic_decay=use_monotonic_decay,
            use_semantic_gate=use_semantic_gate,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: Optional[torch.Tensor] = None,
        key_pad_mask: Optional[torch.Tensor] = None,
        sem_sim: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_norm = self.norm_q(q_in)
        kv_norm = q_norm if kv_in is None else self.norm_kv(kv_in)
        x = q_in + self.drop1(
            self.attn(q_norm, kv_norm, kv_norm, key_pad_mask=key_pad_mask, sem_sim=sem_sim)
        )
        x = x + self.ffn(self.norm2(x))
        return x


class DomainAgnosticSemanticAKT(nn.Module):
    """
    100% Domain-Agnostic Semantic Knowledge Tracing Model.

    Key design properties:
      - Zero concept_id embedding tables -> native zero-shot generalization to unseen
        concepts AND unseen LMS platforms.
      - Zero LMS/source embeddings -> cannot overfit to dataset identity.
      - Strictly causal right-shift on interaction outcomes (y, aux, aux_mask) ->
        predicting y[t] never sees y[t] or aux[t].
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model

        # 1. Semantic Concept Encoder (frozen 384-dim MiniLM -> d_model)
        self.concept_proj = nn.Sequential(
            nn.Linear(cfg.emb_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )

        # 2. Past Interaction Encoder: fuses (prev_concept_vec, prev_correct, prev_aux, prev_aux_mask)
        #    Input dim = D (concept) + 2 (one-hot/soft score [y, 1-y]) + 2*aux_dim (aux + mask)
        inter_in_dim = D + 2 + 2 * cfg.aux_dim
        self.interaction_proj = nn.Sequential(
            nn.Linear(inter_in_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )

        # Learnable <BOS> interaction state for t = 0 (before any past interaction exists)
        self.bos_interaction = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.normal_(self.bos_interaction, mean=0.0, std=0.02)

        # 3. Knowledge Encoder: causal self-attention over past interaction sequence
        self.encoder_layers = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                    use_monotonic_decay=cfg.use_monotonic_decay,
                    use_semantic_gate=cfg.use_semantic_gate,
                )
                for _ in range(cfg.n_encoder_layers)
            ]
        )

        # 4. Knowledge Retriever: cross-attention from current concept query q_t to encoded past memory
        self.retriever_layers = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                    use_monotonic_decay=cfg.use_monotonic_decay,
                    use_semantic_gate=cfg.use_semantic_gate,
                )
                for _ in range(cfg.n_retriever_layers)
            ]
        )

        # 5. Causal concept-history encoder (prior count, recency, seen flag, smoothed prior accuracy)
        self.hist_proj = nn.Sequential(
            nn.Linear(cfg.hist_dim, D // 4),
            nn.LayerNorm(D // 4),
            nn.GELU(),
        )

        # 6. Prediction Head: [retrieved_knowledge, current_concept, elementwise_interaction, hist_vec]
        head_in_dim = 3 * D + (D // 4)
        self.pred_head = nn.Sequential(
            nn.Linear(head_in_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, 1),
        )

    def forward(
        self,
        q_emb: torch.Tensor,       # [B, L, emb_dim]
        y: torch.Tensor,           # [B, L]
        aux: torch.Tensor,         # [B, L, 4]
        aux_mask: torch.Tensor,    # [B, L, 4]
        hist_feats: torch.Tensor,  # [B, L, 4]
        pad_mask: torch.Tensor,    # [B, L]
    ) -> torch.Tensor:
        """
        Returns:
            logits: [B, L] unnormalized log-odds for P(y_t = 1 | history_<t, concept_t)
        """
        B, L, _ = q_emb.shape

        # Project current concept embeddings
        c_vec = self.concept_proj(q_emb)  # [B, L, D]

        # Build interaction representations for steps 0 .. L-1, then RIGHT-SHIFT by 1
        # so position t ONLY receives interaction from step t-1 (and <BOS> at t=0).
        y_pair = torch.stack([y, 1.0 - y], dim=-1)                       # [B, L, 2]
        inter_raw = torch.cat([c_vec, y_pair, aux * aux_mask, aux_mask], dim=-1)
        inter_all = self.interaction_proj(inter_raw)                     # [B, L, D]

        bos = self.bos_interaction.expand(B, 1, -1)                      # [B, 1, D]
        if L > 1:
            prev_inter = torch.cat([bos, inter_all[:, :-1, :]], dim=1)   # [B, L, D]
            prev_q_emb = torch.cat(
                [torch.zeros_like(q_emb[:, :1, :]), q_emb[:, :-1, :]], dim=1
            )
            prev_pad_mask = torch.cat(
                [torch.ones((B, 1), device=pad_mask.device, dtype=pad_mask.dtype), pad_mask[:, :-1]],
                dim=1,
            )
        else:
            prev_inter = bos
            prev_q_emb = torch.zeros_like(q_emb)
            prev_pad_mask = torch.ones((B, 1), device=pad_mask.device, dtype=pad_mask.dtype)

        # Pairwise cosine similarity matrices (unit-norm MiniLM vectors)
        # 1) Past-to-past semantic similarity for Knowledge Encoder
        prev_q_norm = F.normalize(prev_q_emb, p=2, dim=-1, eps=1e-6)
        enc_sem_sim = torch.bmm(prev_q_norm, prev_q_norm.transpose(1, 2))  # [B, L, L]

        # 2) Current-query-to-past-key semantic similarity for Knowledge Retriever
        cur_q_norm = F.normalize(q_emb, p=2, dim=-1, eps=1e-6)
        ret_sem_sim = torch.bmm(cur_q_norm, prev_q_norm.transpose(1, 2))   # [B, L, L]

        # Encode past interaction history
        mem = prev_inter
        for layer in self.encoder_layers:
            mem = layer(mem, kv_in=None, key_pad_mask=prev_pad_mask, sem_sim=enc_sem_sim)

        # Retrieve knowledge state conditioned on current concept query c_vec
        h = c_vec
        for layer in self.retriever_layers:
            h = layer(h, kv_in=mem, key_pad_mask=prev_pad_mask, sem_sim=ret_sem_sim)

        hist_vec = self.hist_proj(hist_feats)
        fused = torch.cat([h, c_vec, h * c_vec, hist_vec], dim=-1)
        logits = self.pred_head(fused).squeeze(-1)  # [B, L]
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
