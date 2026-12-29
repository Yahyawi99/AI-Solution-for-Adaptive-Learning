from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from kt.dataset import CAUSAL_HIST_DIM, NUM_AUX_FEATURES

SEM_KERNEL_DIM: int = 4  # (sem_nbr_acc, sem_evid_vol, sem_max_sim, causal_global_acc)


@dataclass
class ModelConfig:
    """
    Configuration for Full Semantic AKT v5 (100% ID-Free, Domain-Agnostic).

    Key v5 upgrades over v4:
      1. Non-parametric semantic-kernel evidence readout + causal global student ability
         (domain-invariant cosine-addressed prior accuracy for 1st-attempt cold-start & zero-shot).
      2. Physically true cumulative elapsed-time decay using raw `dt_hours` (fallback to
         `softplus(log_delta_t)` when loading legacy v4 bundles).
      3. Decoupled learnable per-head semantic relevance bias (`+ beta_h * sem_sim`)
         allowing heads to specialize between global momentum and sharp semantic retrieval.
      4. Clean semantic `c_vec` decoupled from `delta_t_proj` (prevents time-gap leakage
         into the `h * c_vec` semantic readout interaction).
      5. Sweep-validated regularization defaults (`dropout=0.25`, `emb_dropout=0.15`,
         `emb_noise_std=0.03`).
    """

    emb_dim: int = 384                 # Frozen MiniLM output dim
    d_model: int = 128                 # Transformer hidden dimension
    n_heads: int = 4                   # Attention heads (must divide d_model)
    n_q_encoder_layers: int = 1        # Causal Question Encoder layers (q_blocks)
    n_encoder_layers: int = 2          # Causal Interaction Encoder layers (y_blocks)
    n_retriever_layers: int = 2        # Cross-attention layers (current query -> past memory)
    d_ff: int = 256                    # Feed-forward hidden dimension
    dropout: float = 0.25              # Transformer / head dropout (sweep winner)
    emb_dropout: float = 0.15          # Feature dropout on frozen q_emb during training
    emb_noise_std: float = 0.03        # Gaussian jitter on q_emb during training (unit-norm space)
    renorm_noisy_emb: bool = True      # Re-project noisy q_emb back onto unit sphere before dropout
    aux_dim: int = NUM_AUX_FEATURES    # 4 universal behavioral features
    hist_dim: int = CAUSAL_HIST_DIM    # 4 causal exact-concept history features
    use_monotonic_decay: bool = True   # AKT-style exponential step decay
    use_time_decay: bool = True        # Continuous physical elapsed-time decay (hours)
    use_semantic_bias: bool = True     # Learnable per-head semantic logit bias (+ beta_h * cos_sim)
    use_semantic_gate: bool = False    # Legacy v4 multiplicative decay gate (off by default in v5)
    use_delta_t: bool = True           # Temporal interval log-gap feature (decoupled from c_vec)
    use_sem_kernel_readout: bool = True  # Non-parametric cosine-kernel prior accuracy + global ability
    use_semantic_diff_head: bool = True  # Single linear semantic difficulty bias (ridge-shrunk)
    use_hist_skip: bool = True         # Direct linear skip from history (+ kernel) features to logit

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "ModelConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


class MonotonicDecayMultiHeadAttention(nn.Module):
    """
    Causal multi-head attention with:
      - Learnable per-head monotonic step decay: `- softplus(log_gamma_h) * log1p(t - s)`
      - Optional continuous physical time decay: `- softplus(log_gamma_time_h) * log1p(cum_t[t] - cum_t[s])`
      - Optional decoupled per-head semantic relevance bias: `+ sem_bias_scale_h * cos_sim(q_t, q_s)`
      - Optional legacy multiplicative semantic gate (`use_semantic_gate=True`)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.25,
        use_monotonic_decay: bool = True,
        use_time_decay: bool = True,
        use_semantic_bias: bool = True,
        use_semantic_gate: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_monotonic_decay = use_monotonic_decay
        self.use_time_decay = use_time_decay
        self.use_semantic_bias = use_semantic_bias
        self.use_semantic_gate = use_semantic_gate

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        if use_monotonic_decay:
            init_gammas = torch.linspace(-2.5, -0.5, n_heads)
            self.log_gamma = nn.Parameter(init_gammas)
            if use_time_decay:
                init_time_gammas = torch.linspace(-3.5, -1.5, n_heads)
                self.log_gamma_time = nn.Parameter(init_time_gammas)

        if use_semantic_bias:
            # Spread head init from global momentum (0.0) to sharp semantic retrieval (2.0)
            init_bias = torch.linspace(0.0, 2.0, n_heads)
            self.sem_bias_scale = nn.Parameter(init_bias)

    def forward(
        self,
        q_in: torch.Tensor,                           # [B, L, D]
        k_in: torch.Tensor,                           # [B, L, D]
        v_in: torch.Tensor,                           # [B, L, D]
        key_pad_mask: Optional[torch.Tensor] = None,  # [B, L] (1=valid, 0=pad)
        sem_sim: Optional[torch.Tensor] = None,       # [B, L, L] cosine sim in [-1, 1]
        q_time: Optional[torch.Tensor] = None,        # [B, L] cumulative physical hours
        k_time: Optional[torch.Tensor] = None,        # [B, L] cumulative physical hours
    ) -> torch.Tensor:
        B, L, D = q_in.shape
        H, Dh = self.n_heads, self.d_head

        q = self.q_proj(q_in).view(B, L, H, Dh).transpose(1, 2)  # [B, H, L, Dh]
        k = self.k_proj(k_in).view(B, L, H, Dh).transpose(1, 2)
        v = self.v_proj(v_in).view(B, L, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)  # [B, H, L, L]

        causal_mask = torch.triu(
            torch.ones(L, L, device=q_in.device, dtype=torch.bool), diagonal=1
        )

        sem_clamped = sem_sim.clamp(-1.0, 1.0) if sem_sim is not None else None

        if self.use_semantic_bias and sem_clamped is not None:
            beta = self.sem_bias_scale.view(1, H, 1, 1).to(scores.dtype)
            scores = scores + beta * sem_clamped.unsqueeze(1).to(scores.dtype)

        if self.use_monotonic_decay:
            pos = torch.arange(L, device=q_in.device, dtype=scores.dtype)
            dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0)
            eff_dist = torch.log1p(dist).unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]
            sem_mod = None
            if self.use_semantic_gate and sem_clamped is not None:
                dissim = (1.0 - sem_clamped).unsqueeze(1).to(scores.dtype)
                sem_mod = 0.25 + 0.75 * dissim
                eff_dist = eff_dist * sem_mod
            gamma = F.softplus(self.log_gamma).view(1, H, 1, 1).to(scores.dtype)
            scores = scores - gamma * eff_dist

            if self.use_time_decay and q_time is not None and k_time is not None:
                time_dist = (q_time.unsqueeze(2) - k_time.unsqueeze(1)).clamp(min=0.0)
                eff_time = torch.log1p(time_dist).unsqueeze(1).to(scores.dtype)
                if sem_mod is not None:
                    eff_time = eff_time * sem_mod
                gamma_t = F.softplus(self.log_gamma_time).view(1, H, 1, 1).to(scores.dtype)
                scores = scores - gamma_t * eff_time

        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e4)

        if key_pad_mask is not None:
            pad_bool = (key_pad_mask <= 0.5).unsqueeze(1).unsqueeze(2)
            # Keep diagonal unmasked to prevent NaN softmax on padded query positions
            eye = torch.eye(L, device=q_in.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
            pad_bool = pad_bool & (~eye)
            scores = scores.masked_fill(pad_bool, -1e4)

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


class PreLNTransformerBlock(nn.Module):
    """Pre-LayerNorm causal attention + GELU FFN block (self- or cross-attention)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.25,
        use_monotonic_decay: bool = True,
        use_time_decay: bool = True,
        use_semantic_bias: bool = True,
        use_semantic_gate: bool = False,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = MonotonicDecayMultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_monotonic_decay=use_monotonic_decay,
            use_time_decay=use_time_decay,
            use_semantic_bias=use_semantic_bias,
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
        q_time: Optional[torch.Tensor] = None,
        k_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_norm = self.norm_q(q_in)
        kv_norm = q_norm if kv_in is None else self.norm_kv(kv_in)
        x = q_in + self.drop1(
            self.attn(
                q_norm,
                kv_norm,
                kv_norm,
                key_pad_mask=key_pad_mask,
                sem_sim=sem_sim,
                q_time=q_time,
                k_time=k_time,
            )
        )
        x = x + self.ffn(self.norm2(x))
        return x


class DomainAgnosticSemanticAKT(nn.Module):
    """
    Full Semantic AKT v5 (100% ID-Free): Domain-Agnostic Knowledge Tracing.

    Design invariants:
      - Zero concept/item ID vocab tables -> unified pathway for warm, cold, and zero-shot LMS.
      - Zero LMS/source embeddings -> cannot overfit to dataset identity.
      - Strict causality -> predicting y[t] never sees y[t], aux[t], or future timestamps > t.
      - Non-parametric semantic-kernel readout -> domain-invariant 1st-attempt cold-start support.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        resp_dim = max(16, D // 4)
        aux_hid_dim = max(16, D // 4)
        dt_dim = max(16, D // 4) if cfg.use_delta_t else 0
        hist_in_dim = cfg.hist_dim + (SEM_KERNEL_DIM if cfg.use_sem_kernel_readout else 0)
        hist_dim_out = max(16, D // 4)

        # 1. Pure Semantic Concept Encoder (frozen 384d MiniLM -> d_model)
        self.concept_proj = nn.Sequential(
            nn.Linear(cfg.emb_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )

        # 1b. Decoupled temporal interval log-gap encoder (kept separate from semantic c_vec)
        if cfg.use_delta_t:
            self.delta_t_proj: Optional[nn.Module] = nn.Sequential(
                nn.Linear(1, dt_dim),
                nn.LayerNorm(dt_dim),
                nn.GELU(),
            )
        else:
            self.delta_t_proj = None

        # 2. Balanced Past Interaction Encoder (semantic c_vec + outcome + aux + optional dt_vec)
        self.resp_proj = nn.Linear(2, resp_dim)
        self.aux_proj = nn.Linear(2 * cfg.aux_dim, aux_hid_dim)
        self.interaction_proj = nn.Sequential(
            nn.Linear(D + resp_dim + aux_hid_dim + dt_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )

        # Learnable <BOS> interaction state for t = 0
        self.bos_interaction = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.normal_(self.bos_interaction, mean=0.0, std=0.02)

        # 3. Question Encoder (q_blocks): causal self-attention over concepts
        self.q_encoder_layers = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                    use_monotonic_decay=cfg.use_monotonic_decay,
                    use_time_decay=cfg.use_time_decay,
                    use_semantic_bias=cfg.use_semantic_bias,
                    use_semantic_gate=cfg.use_semantic_gate,
                )
                for _ in range(cfg.n_q_encoder_layers)
            ]
        )

        # 4. Interaction Encoder (y_blocks): causal self-attention over past interactions
        self.encoder_layers = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                    use_monotonic_decay=cfg.use_monotonic_decay,
                    use_time_decay=cfg.use_time_decay,
                    use_semantic_bias=cfg.use_semantic_bias,
                    use_semantic_gate=cfg.use_semantic_gate,
                )
                for _ in range(cfg.n_encoder_layers)
            ]
        )

        # 5. Knowledge Retriever: cross-attention from question state -> encoded past memory
        self.retriever_layers = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    dropout=cfg.dropout,
                    use_monotonic_decay=cfg.use_monotonic_decay,
                    use_time_decay=cfg.use_time_decay,
                    use_semantic_bias=cfg.use_semantic_bias,
                    use_semantic_gate=cfg.use_semantic_gate,
                )
                for _ in range(cfg.n_retriever_layers)
            ]
        )

        # 5b. Non-parametric Semantic-Kernel Evidence Retrieval scalars (5 scalars total)
        if cfg.use_sem_kernel_readout:
            self.sem_kernel_log_tau = nn.Parameter(torch.tensor(1.5))          # softplus ~ 1.7 -> sharp cosine gate
            self.sem_kernel_thresh = nn.Parameter(torch.tensor(0.45))          # similarity threshold
            self.sem_kernel_log_step_decay = nn.Parameter(torch.tensor(-2.0))  # softplus ~ 0.13
            self.sem_kernel_log_time_decay = nn.Parameter(torch.tensor(-3.0))  # softplus ~ 0.05
            self.sem_kernel_log_prior = nn.Parameter(torch.tensor(0.55))       # softplus ~ 1.0 pseudo-count

        # 6. Causal History (+ Non-Parametric Semantic Kernel) Encoder & Linear Skip
        self.hist_proj = nn.Sequential(
            nn.Linear(hist_in_dim, hist_dim_out),
            nn.LayerNorm(hist_dim_out),
            nn.GELU(),
        )
        if cfg.use_hist_skip:
            self.hist_skip: Optional[nn.Linear] = nn.Linear(hist_in_dim, 1)
            nn.init.zeros_(self.hist_skip.weight)
            nn.init.zeros_(self.hist_skip.bias)
        else:
            self.hist_skip = None

        # 7. Single-layer linear semantic difficulty head (ridge-shrunk in AdamW)
        if cfg.use_semantic_diff_head:
            self.sem_diff_head: Optional[nn.Linear] = nn.Linear(cfg.emb_dim, 1)
            nn.init.zeros_(self.sem_diff_head.weight)
            nn.init.zeros_(self.sem_diff_head.bias)
        else:
            self.sem_diff_head = None

        # 8. Unified Readout Head (pure semantic h*c_vec + hist/kernel + decoupled dt_vec)
        head_in_dim = 3 * D + hist_dim_out + dt_dim
        self.pred_head = nn.Sequential(
            nn.Linear(head_in_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, 1),
        )

    def _compute_semantic_kernel_features(
        self,
        ret_sem_sim: torch.Tensor,          # [B, L, L] cos_sim(q[t], prev_q[k])
        prev_y: torch.Tensor,               # [B, L] shifted outcomes (k=0 is BOS, k>=1 is y[k-1])
        prev_pad_mask: torch.Tensor,        # [B, L] (k=0 is BOS=1, k>=1 is pad_mask[k-1])
        cum_t: Optional[torch.Tensor],      # [B, L] cumulative physical hours
        prev_cum_t: Optional[torch.Tensor], # [B, L] shifted cumulative physical hours
        pad_mask: torch.Tensor,             # [B, L]
    ) -> torch.Tensor:
        """
        Strictly causal, domain-invariant non-parametric evidence retrieval over real past
        interactions s < t (keys 1 <= k <= t; explicitly excludes BOS k=0, future k>t, and pads).

        Returns [B, L, 4]:
          0: sem_nbr_acc   — cosine- & recency-weighted accuracy over past items (Laplace -> 0.5)
          1: sem_evid_vol  — log1p(effective semantic evidence weight)
          2: sem_max_sim   — max cosine similarity to any real past item in [0, 1]
          3: global_acc    — Laplace-smoothed causal global student accuracy across all s < t
        """
        B, L, _ = ret_sem_sim.shape
        device = ret_sem_sim.device

        # Exact mask of real past interactions: 1 <= k <= t and prev_pad_mask[k] > 0.5
        causal_past = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=0)
        not_bos = torch.arange(L, device=device) >= 1
        real_past_bool = (causal_past & not_bos.unsqueeze(0)).unsqueeze(0) & (prev_pad_mask > 0.5).unsqueeze(1)
        real_past = real_past_bool.float()  # [B, L, L] in fp32 for AMP stability

        sim_f = ret_sem_sim.float().clamp(-1.0, 1.0)
        prev_y_f = prev_y.float().unsqueeze(1)  # [B, 1, L]

        # Step distance between query t and real past step s = k - 1 -> (t - k) + 1 >= 1
        pos = torch.arange(L, device=device, dtype=torch.float32)
        step_gap = (pos.unsqueeze(1) - pos.unsqueeze(0) + 1.0).clamp(min=0.0)  # [L, L]
        log_step_gap = torch.log1p(step_gap).unsqueeze(0)  # [1, L, L]

        tau = F.softplus(self.sem_kernel_log_tau.float()) + 0.5
        thresh = self.sem_kernel_thresh.float().clamp(-0.5, 0.95)
        lam_s = F.softplus(self.sem_kernel_log_step_decay.float())
        prior = F.softplus(self.sem_kernel_log_prior.float()) + 0.1

        # Bounded smooth similarity kernel in [0, 1] (zero overflow risk under AMP)
        sim_gate = torch.sigmoid(tau * (sim_f - thresh))
        decay_term = lam_s * log_step_gap
        if cum_t is not None and prev_cum_t is not None:
            lam_t = F.softplus(self.sem_kernel_log_time_decay.float())
            time_gap = (cum_t.float().unsqueeze(2) - prev_cum_t.float().unsqueeze(1)).clamp(min=0.0)
            decay_term = decay_term + lam_t * torch.log1p(time_gap)

        w = real_past * sim_gate * torch.exp(-decay_term)  # [B, L, L] in [0, 1]
        w_sum = w.sum(dim=-1)                              # [B, L]
        w_pos = (w * prev_y_f).sum(dim=-1)                 # [B, L]

        sem_nbr_acc = (w_pos + 0.5 * prior) / (w_sum + prior)
        sem_evid_vol = torch.log1p(w_sum)

        # Max semantic similarity to any real past item (0.0 if no real past items exist)
        sim_masked = sim_f.masked_fill(~real_past_bool, -1.0)
        has_any_past = real_past_bool.any(dim=-1)
        sem_max_sim = torch.where(
            has_any_past,
            sim_masked.max(dim=-1).values.clamp(min=0.0, max=1.0),
            torch.zeros((B, L), device=device, dtype=torch.float32),
        )

        # Causal global student accuracy across all real past attempts s < t
        past_cnt = real_past.sum(dim=-1)
        past_pos = (real_past * prev_y_f).sum(dim=-1)
        global_acc = (past_pos + 1.0) / (past_cnt + 2.0)

        feats = torch.stack([sem_nbr_acc, sem_evid_vol, sem_max_sim, global_acc], dim=-1)  # [B, L, 4]
        return feats * pad_mask.float().unsqueeze(-1)

    def forward(
        self,
        q_emb: torch.Tensor,                        # [B, L, emb_dim]
        y: torch.Tensor,                            # [B, L]
        aux: torch.Tensor,                          # [B, L, 4]
        aux_mask: torch.Tensor,                     # [B, L, 4]
        hist_feats: torch.Tensor,                   # [B, L, 4]
        pad_mask: torch.Tensor,                     # [B, L]
        log_delta_t: Optional[torch.Tensor] = None, # [B, L] standardized log1p(dt_sec)
        dt_hours: Optional[torch.Tensor] = None,    # [B, L] raw physical elapsed hours (capped)
    ) -> torch.Tensor:
        """
        Returns:
            logits: [B, L] unnormalized log-odds for P(y_t = 1 | history_<t, item_t)
        """
        B, L, _ = q_emb.shape
        device = q_emb.device

        # Input regularization on frozen MiniLM embeddings (clean q_emb kept for sem_sim)
        if self.training:
            q_in = q_emb
            if self.cfg.emb_noise_std > 0.0:
                q_in = q_in + torch.randn_like(q_in) * self.cfg.emb_noise_std
                if self.cfg.renorm_noisy_emb:
                    q_in = F.normalize(q_in, p=2, dim=-1, eps=1e-6) * pad_mask.unsqueeze(-1).to(q_in.dtype)
            if self.cfg.emb_dropout > 0.0:
                q_in = F.dropout(q_in, p=self.cfg.emb_dropout, training=True)
        else:
            q_in = q_emb

        # 1. Pure semantic concept embedding (kept decoupled from dt_vec)
        c_vec = self.concept_proj(q_in) * pad_mask.unsqueeze(-1).to(q_in.dtype)  # [B, L, D]

        # 1b. Decoupled temporal interval log-gap embedding
        if self.delta_t_proj is not None:
            if log_delta_t is None:
                dt_in = torch.zeros((B, L, 1), device=device, dtype=c_vec.dtype)
            else:
                dt_in = log_delta_t.unsqueeze(-1).to(c_vec.dtype)
            dt_vec: Optional[torch.Tensor] = self.delta_t_proj(dt_in) * pad_mask.unsqueeze(-1).to(c_vec.dtype)
        else:
            dt_vec = None

        # 2. Build interaction representations, then RIGHT-SHIFT by 1 step (strict causality)
        y_pair = torch.stack([y, 1.0 - y], dim=-1)
        aux_pair = torch.cat([aux * aux_mask, aux_mask], dim=-1)
        inter_parts = [c_vec, self.resp_proj(y_pair), self.aux_proj(aux_pair)]
        if dt_vec is not None:
            inter_parts.append(dt_vec)
        inter_all = self.interaction_proj(torch.cat(inter_parts, dim=-1))  # [B, L, D]

        bos = self.bos_interaction.expand(B, 1, -1)
        if L > 1:
            prev_inter = torch.cat([bos, inter_all[:, :-1, :]], dim=1)
            prev_q_emb = torch.cat(
                [torch.zeros_like(q_emb[:, :1, :]), q_emb[:, :-1, :]], dim=1
            )
            prev_y = torch.cat(
                [torch.zeros((B, 1), device=device, dtype=y.dtype), y[:, :-1]], dim=1
            )
            prev_pad_mask = torch.cat(
                [torch.ones((B, 1), device=device, dtype=pad_mask.dtype), pad_mask[:, :-1]],
                dim=1,
            )
        else:
            prev_inter = bos
            prev_q_emb = torch.zeros_like(q_emb)
            prev_y = torch.zeros((B, 1), device=device, dtype=y.dtype)
            prev_pad_mask = torch.ones((B, 1), device=device, dtype=pad_mask.dtype)

        # Strictly causal cumulative physical elapsed time (hours) for forgetting decay
        if self.cfg.use_time_decay and (dt_hours is not None or log_delta_t is not None):
            if dt_hours is not None:
                step_gap = dt_hours.float().clamp(min=0.0) * pad_mask.float()
            else:
                step_gap = F.softplus(log_delta_t.float()) * pad_mask.float()
            cum_t: Optional[torch.Tensor] = torch.cumsum(step_gap, dim=1)  # [B, L]
            if L > 1:
                prev_cum_t: Optional[torch.Tensor] = torch.cat(
                    [torch.zeros((B, 1), device=device, dtype=cum_t.dtype), cum_t[:, :-1]],
                    dim=1,
                )
            else:
                prev_cum_t = torch.zeros((B, 1), device=device, dtype=cum_t.dtype)
        else:
            cum_t = None
            prev_cum_t = None

        # Pairwise cosine similarity matrices on clean unit-norm MiniLM embeddings
        cur_q_norm = F.normalize(q_emb, p=2, dim=-1, eps=1e-6)
        prev_q_norm = F.normalize(prev_q_emb, p=2, dim=-1, eps=1e-6)
        q_sem_sim = torch.bmm(cur_q_norm, cur_q_norm.transpose(1, 2))
        enc_sem_sim = torch.bmm(prev_q_norm, prev_q_norm.transpose(1, 2))
        ret_sem_sim = torch.bmm(cur_q_norm, prev_q_norm.transpose(1, 2))

        # 3. Causal Question Encoder (q_blocks)
        q_ctx = c_vec
        for layer in self.q_encoder_layers:
            q_ctx = layer(
                q_ctx, kv_in=None, key_pad_mask=pad_mask, sem_sim=q_sem_sim, q_time=cum_t, k_time=cum_t
            )

        # 4. Causal Interaction Encoder (y_blocks) over past shifted interactions
        mem = prev_inter
        for layer in self.encoder_layers:
            mem = layer(
                mem, kv_in=None, key_pad_mask=prev_pad_mask, sem_sim=enc_sem_sim, q_time=prev_cum_t, k_time=prev_cum_t
            )

        # 5. Causal Monotonic Knowledge Retriever
        h = q_ctx
        for layer in self.retriever_layers:
            h = layer(
                h, kv_in=mem, key_pad_mask=prev_pad_mask, sem_sim=ret_sem_sim, q_time=cum_t, k_time=prev_cum_t
            )

        # 6. Combine exact causal history + non-parametric semantic-kernel evidence
        if self.cfg.use_sem_kernel_readout:
            sem_k_feats = self._compute_semantic_kernel_features(
                ret_sem_sim=ret_sem_sim,
                prev_y=prev_y,
                prev_pad_mask=prev_pad_mask,
                cum_t=cum_t,
                prev_cum_t=prev_cum_t,
                pad_mask=pad_mask,
            ).to(hist_feats.dtype)
            hist_all = torch.cat([hist_feats, sem_k_feats], dim=-1)  # [B, L, 8]
        else:
            hist_all = hist_feats

        hist_vec = self.hist_proj(hist_all)

        # 7. Unified Readout + Linear Semantic Difficulty + Causal History/Kernel Skip
        fused_parts = [h, c_vec, h * c_vec, hist_vec]
        if dt_vec is not None:
            fused_parts.append(dt_vec)
        fused = torch.cat(fused_parts, dim=-1)
        logits = self.pred_head(fused).squeeze(-1)

        if self.sem_diff_head is not None:
            logits = logits + self.sem_diff_head(q_in).squeeze(-1)
        if self.hist_skip is not None:
            logits = logits + self.hist_skip(hist_all).squeeze(-1)

        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)