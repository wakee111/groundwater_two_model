"""HydroTimeXerNet: Patch-Temporal Exogenous Transformer with Residual Spectral Cycle Decomposition.

Orthogonal paradigm to CFD/ModernTCN, synthesizing four top-tier 2024-2026 mechanisms
to address the remaining R^2, overfitting, and climate-bias gaps diagnosed on GEMS-GER:

1. Endogenous Monthly-Patch Transformer + Global Bridge Token (TimeXer, NeurIPS 2024):
   - Segments the 52-week hydrological year into exactly P=13 non-overlapping 4-week monthly
     patches (Patch 0..2 align directly with the exact same 12 calendar weeks 1 year ago;
     Patch 12 is the current month at forecast origin t=51).
   - Each patch combines endogenous GWL, Fourier-cycle residual, and gated aligned local
     meteorology so multi-layer Patch Self-Attention directly performs year-over-year seasonal
     comparison (Patch 12 <-> Patch 0..2) and antecedent storm-response alignment.
   - A Global Endogenous Token queries the 15 variate-level exogenous meteorological tokens
     via O(C) Exogenous-to-Endogenous Cross-Attention in every layer and propagates climate
     context back into all 13 temporal patches.

2. Explicit Residual Cycle Decomposition + Origin-Anchored FITS
   (CycleNet, NeurIPS 2024 Spotlight; FITS, ICLR 2024 Spotlight; TimeKAN, ICLR 2025):
   - Explicitly separates the 52-week lookback into its deterministic K=6 real-DFT annual
     cycle (`gwl_cycle_in`) and non-periodic hydrological anomaly (`gwl_res = gwl_norm - gwl_cycle_in`).
   - An ungated FITS + smooth origin-anchored Legendre polynomial trend branch handles clean
     long-horizon periodic & recession continuation, freeing the 3-layer TimeXer Transformer to
     focus on non-periodic storm/drought anomalies and recharge shifts.

3. Dual-Normalized Exogenous Inputs + gwl_std-Calibrated Stock-Flux Anchor
   (XLinear, AAAI 2026; SAN, NeurIPS 2023):
   - Window-normalizes meteorology (`met_local`) to eliminate 2008-2022 climate-warming mean
     shift (`MedBeta = -0.15`), retains bounded annual climate anomaly `tanh(met_mean / 2)`
     inside the Global Token & slow exogenous tokens, keeps exact `y_t` anchoring, and calibrates
     exogenous output amplitude with `gwl_std + small learned floor`.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from experiment.instance_norm.layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "hydro_timexer",
    "base": "TimeXer (NeurIPS 2024) + CycleNet (NeurIPS 2024 Spotlight) + FITS (ICLR 2024) + Stock-Flux RevIN",
    "change": (
        "Orthogonal lightweight (~800k param) 3-layer 13-monthly-patch Temporal Transformer with "
        "Global Endogenous Token & Exogenous Variate Cross-Attention (TimeXer); explicit Fourier "
        "residual cycle decomposition (CycleNet + FITS + smooth polynomial trend); dual-normalized "
        "meteorology with bounded window climate anomaly and gwl_std-calibrated exogenous readout"
    ),
    "inputs": "16 pure dynamic channels (no well_id, no static features, no handcrafted features)",
}


def make_ffn(d_model, d_ff, dropout):
    return nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff, d_model),
        nn.Dropout(dropout),
    )


def build_fourier_cycle_and_trend_bases(seq_len, pred_len, n_harmonics, n_poly=2):
    """Exact deterministic real-DFT analysis/in-window synthesis + origin-anchored future bases.

    Returns:
      phi_in:        (L, 2K)           exact DFT analysis for cycle decomposition
      phi_in_synth:  (2K, L)           exact in-window cycle reconstruction (for CycleNet residual)
      basis_in:      (L, 2K + P)       DFT + orthonormal Legendre trend projectors
      basis_out:     (2K + P, H)       origin-anchored harmonics + smooth h/H, (h/H)^2 trends
    """
    t_in = torch.arange(seq_len, dtype=torch.float64)
    t_out = torch.arange(seq_len, seq_len + pred_len, dtype=torch.float64)
    t0 = float(seq_len - 1)

    phi_in_cols = []
    phi_in_synth_rows = []
    phi_out_rows = []
    for k in range(1, n_harmonics + 1):
        omega = 2.0 * math.pi * k / float(seq_len)
        c_in = torch.cos(omega * t_in)
        s_in = torch.sin(omega * t_in)
        phi_in_cols.append(c_in * (2.0 / float(seq_len)))
        phi_in_cols.append(s_in * (2.0 / float(seq_len)))
        phi_in_synth_rows.append(c_in)
        phi_in_synth_rows.append(s_in)
        phi_out_rows.append(torch.cos(omega * t_out) - math.cos(omega * t0))
        phi_out_rows.append(torch.sin(omega * t_out) - math.sin(omega * t0))

    phi_in = torch.stack(phi_in_cols, dim=1).to(torch.float32)              # (L, 2K)
    phi_in_synth = torch.stack(phi_in_synth_rows, dim=0).to(torch.float32)  # (2K, L)

    basis_in_cols = list(phi_in_cols)
    basis_out_rows = list(phi_out_rows)
    tau = 2.0 * t_in / float(seq_len - 1) - 1.0
    u = torch.arange(1, pred_len + 1, dtype=torch.float64) / float(pred_len)
    if n_poly >= 1:
        p1 = tau / (tau.pow(2).sum() + 1e-12)
        basis_in_cols.append(p1)
        basis_out_rows.append(u)
    if n_poly >= 2:
        p2 = 0.5 * (3.0 * tau.pow(2) - 1.0)
        p2 = p2 / (p2.pow(2).sum() + 1e-12)
        basis_in_cols.append(p2)
        basis_out_rows.append(u.pow(2))

    basis_in = torch.stack(basis_in_cols, dim=1).to(torch.float32)    # (L, 2K + P)
    basis_out = torch.stack(basis_out_rows, dim=0).to(torch.float32)  # (2K + P, H)
    return phi_in, phi_in_synth, basis_in, basis_out


class DeterministicMultiHeadAttention(nn.Module):
    """Explicit deterministic multi-head attention via cuBLAS matmul."""

    def __init__(self, d_model, n_heads, dropout=0.25):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, query, kv):
        bsz, q_len, _ = query.shape
        kv_len = kv.shape[1]
        q = self.q_proj(query).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_drop(self.out_proj(out))


class TimeXerEncoderLayer(nn.Module):
    """Canonical TimeXer (NeurIPS 2024) layer: Patch Self-Attention + Global-Exogenous Cross-Attention."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.25):
        super().__init__()
        # 1. Intra-series temporal self-attention across [13 monthly patches, 1 global token]
        self.sa_norm = nn.LayerNorm(d_model)
        self.self_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)

        # 2. Exogenous-to-endogenous cross-attention: global token (and recent patches) query 15 met variates
        self.ca_q_norm = nn.LayerNorm(d_model)
        self.ca_kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)

        # 3. Position-wise FFN
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = make_ffn(d_model, d_ff, dropout)

    def forward(self, endo_tokens, exog_tokens):
        # endo_tokens: (B, P+1, D) where index -1 is the Global Endogenous Token
        # exog_tokens: (B, 15, D)
        xn = self.sa_norm(endo_tokens)
        endo_tokens = endo_tokens + self.self_attn(xn, xn)

        # Global token + final quarter (patches 10..12) query exogenous variate tokens
        # In TimeXer, global token bridges exogenous -> patches; allowing the last 4 tokens
        # [patch 10, 11, 12, global] to directly query meteorology keeps complexity O(4*C) = O(C)
        # while giving the recent quarter direct access to macro weather drivers.
        q_slice = endo_tokens[:, -4:, :]
        ca_out = self.cross_attn(self.ca_q_norm(q_slice), self.ca_kv_norm(exog_tokens))
        endo_updated = torch.cat([endo_tokens[:, :-4, :], q_slice + ca_out], dim=1)

        endo_updated = endo_updated + self.ffn(self.ffn_norm(endo_updated))
        return endo_updated


class ExogenousVariateEncoder(nn.Module):
    """Embeds the 15 meteorological drivers into variate-level tokens with pairwise synergy."""

    def __init__(self, seq_len, met_dim, d_model, n_heads, d_ff, dropout=0.25):
        super().__init__()
        # Per-variable temporal kernel (15, L, D) + bounded window anomaly & log_std
        self.var_w = nn.Parameter(torch.empty(met_dim, seq_len, d_model))
        self.var_b = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.var_w, a=math.sqrt(5))
        self.var_stat_proj = nn.Linear(2, d_model)
        self.var_id_embed = nn.Parameter(torch.empty(1, met_dim, d_model))
        nn.init.normal_(self.var_id_embed, std=0.02)

        self.sa_norm = nn.LayerNorm(d_model)
        self.var_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = make_ffn(d_model, d_ff, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, met_local, met_anom, met_log_std):
        # met_local: (B, L, 15), met_anom: (B, 15), met_log_std: (B, 15)
        tok = torch.bmm(met_local.permute(2, 0, 1), self.var_w).permute(1, 0, 2) + self.var_b
        stats = torch.stack([met_anom, met_log_std], dim=-1)  # (B, 15, 2)
        tok = tok + self.var_stat_proj(stats) + self.var_id_embed
        tn = self.sa_norm(tok)
        tok = tok + self.var_attn(tn, tn)
        tok = tok + self.ffn(self.ffn_norm(tok))
        return self.out_norm(tok)  # (B, 15, D)


class HydroTimeXerNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.met_dim = config.enc_in - 1
        self.patch_len = int(getattr(config, "patch_len", 4))
        if self.seq_len % self.patch_len != 0:
            raise ValueError(f"seq_len={self.seq_len} must be divisible by patch_len={self.patch_len}")
        self.num_patches = self.seq_len // self.patch_len  # 52 // 4 = 13 monthly patches
        self.d_model = int(getattr(config, "d_model", 128))
        self.n_heads = int(getattr(config, "n_heads", 4))
        self.d_ff = int(getattr(config, "d_ff", 256))
        self.n_layers = int(getattr(config, "n_layers", 3))
        self.n_harmonics = int(getattr(config, "n_harmonics", 6))
        self.n_poly = int(getattr(config, "n_poly", 2))
        self.basis_dim = 2 * self.n_harmonics + self.n_poly
        self.regime_scale = float(getattr(config, "regime_scale", 2.0))
        self.dropout = float(getattr(config, "dropout", 0.25))

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)

        phi_in, phi_in_synth, basis_in, basis_out = build_fourier_cycle_and_trend_bases(
            self.seq_len, self.pred_len, self.n_harmonics, self.n_poly
        )
        self.register_buffer("phi_in", phi_in)              # (52, 2K)
        self.register_buffer("phi_in_synth", phi_in_synth)  # (2K, 52)
        self.register_buffer("basis_in", basis_in)          # (52, 2K+P)
        self.register_buffer("basis_out", basis_out)        # (2K+P, 12)

        # 1. Endogenous Monthly-Patch Embedding: [gwl_norm, gwl_res, delta_gwl] (3 * patch_len)
        #    plus gated time-aligned local meteorological patch summary (met_dim * patch_len)
        self.endo_patch_proj = nn.Linear(3 * self.patch_len, self.d_model)
        self.met_patch_proj = nn.Sequential(
            nn.Linear(self.met_dim * self.patch_len, self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.d_model),
        )
        self.patch_met_gate = nn.Linear(self.d_model, self.d_model)
        self.patch_pos_embed = nn.Parameter(torch.empty(1, self.num_patches, self.d_model))
        nn.init.normal_(self.patch_pos_embed, std=0.02)
        self.patch_drop = nn.Dropout(self.dropout)

        # 2. Global Endogenous Token seeded with volatility, seasonality, and bounded storage regime
        self.global_token_base = nn.Parameter(torch.empty(1, 1, self.d_model))
        nn.init.normal_(self.global_token_base, std=0.02)
        self.global_stat_mlp = nn.Sequential(
            nn.Linear(1 + self.n_harmonics + 2 + self.met_dim, max(self.d_model // 2, 32)),
            nn.GELU(),
            nn.Linear(max(self.d_model // 2, 32), self.d_model),
        )

        # 3. Exogenous Variate-Level Encoder (15 meteorological tokens)
        self.exog_encoder = ExogenousVariateEncoder(
            seq_len=self.seq_len,
            met_dim=self.met_dim,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            dropout=self.dropout,
        )

        # 4. Stacked TimeXer Transformer Layers (Patch Self-Attention + Exogenous Cross-Attention)
        self.layers = nn.ModuleList(
            [TimeXerEncoderLayer(self.d_model, self.n_heads, self.d_ff, dropout=self.dropout) for _ in range(self.n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

        # 5. Branch A — Ungated Clean FITS + Smooth Trend Basis (origin-anchored)
        self.gwl_basis_lin = nn.Linear(self.basis_dim, self.basis_dim)
        self.gwl_basis_head = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.basis_dim),
        )
        self.met_var_gate = nn.Linear(self.d_model, self.met_dim)
        self.met_signed_mix = nn.Linear(self.met_dim, 1, bias=False)
        self.met_basis_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.basis_dim),
        )

        # 6. Branch B — Patch-Flatten Horizon Head (TimeXer direct multi-horizon readout)
        #    Takes all 13 processed monthly patches + Global Token -> horizon deltas
        self.patch_horizon_mix = nn.Linear(self.num_patches + 1, self.pred_len)
        self.head_drop = nn.Dropout(self.dropout)
        self.tx_mem_head = nn.Linear(self.d_model, 1)
        self.tx_met_head = nn.Linear(self.d_model, 1)

        # 7. Branch C — Direct Year-Ago Seasonal Anchor Head (attending Patch 0,1,2 & Patch 12 -> L1..L12)
        #    Patch 0..2 are the exact same 12 weeks 1 year ago; Patch 12 is the current month.
        self.yoy_proj = nn.Sequential(
            nn.Linear(4 * self.d_model, self.d_ff),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_ff, 2 * self.pred_len),
        )

        # Well-state-conditioned horizon-wise branch gating (3 branches: SpectralTrend, TimeXer, YoY)
        self.mem_branch_gate = nn.Linear(self.d_model, 3 * self.pred_len)
        self.met_branch_gate = nn.Linear(self.d_model, 3 * self.pred_len)

        # Adaptive gwl_std-calibrated exogenous amplitude floor
        self.met_abs_floor = nn.Linear(self.d_model, 1)
        nn.init.constant_(self.met_abs_floor.bias, -2.0)

    def forward(self, x):
        bsz = x.shape[0]
        last_gwl_z = x[:, -1:, -1:]
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met_raw = x_norm[:, :, :-1]
        gwl_norm = x_norm[:, :, -1:]
        last_gwl_norm = gwl_norm[:, -1:, :]

        # Dual-normalized meteorology: zero-shift local pulses/seasonality + bounded climate anomaly
        met_mean = met_raw.mean(dim=1, keepdim=True)
        met_std = torch.sqrt(met_raw.var(dim=1, keepdim=True, unbiased=False) + 1e-4)
        met_local = (met_raw - met_mean) / met_std
        met_anom = torch.tanh(met_mean.squeeze(1) / self.regime_scale)  # (B, 15)
        met_log_std = torch.log(met_std.squeeze(1).clamp(min=1e-4))     # (B, 15)

        # CycleNet-style exact deterministic Fourier cycle / residual decomposition
        gwl_1d = gwl_norm.squeeze(-1)                                   # (B, 52)
        gwl_dft = torch.matmul(gwl_1d, self.phi_in)                     # (B, 2K)
        gwl_cycle_in = torch.matmul(gwl_dft, self.phi_in_synth)         # (B, 52)
        gwl_res = (gwl_1d - gwl_cycle_in).unsqueeze(-1)                 # (B, 52, 1)

        dgwl = torch.zeros_like(gwl_norm)
        dgwl[:, 1:, :] = gwl_norm[:, 1:, :] - gwl_norm[:, :-1, :]

        # Build 13 monthly endogenous patches (aligned with local meteorology in the same month)
        endo_seq = torch.cat([gwl_norm, gwl_res, dgwl], dim=-1)         # (B, 52, 3)
        endo_patches = endo_seq.reshape(bsz, self.num_patches, self.patch_len * 3)
        met_patches = met_local.reshape(bsz, self.num_patches, self.patch_len * self.met_dim)

        h_endo = self.endo_patch_proj(endo_patches)                     # (B, 13, D)
        h_met_p = self.met_patch_proj(met_patches)                      # (B, 13, D)
        h_patches = h_endo + h_met_p * torch.sigmoid(self.patch_met_gate(h_endo)) + self.patch_pos_embed
        h_patches = self.patch_drop(h_patches)

        # Build Global Endogenous Token
        spec_amp = torch.sqrt(gwl_dft.view(bsz, self.n_harmonics, 2).pow(2).sum(dim=-1) + 1e-6)
        log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))
        mean_regime = torch.tanh(gwl_mean.squeeze(-1) / self.regime_scale)
        last_regime = torch.tanh(last_gwl_z.squeeze(-1) / self.regime_scale)
        g_stats = torch.cat([log_std, spec_amp, mean_regime, last_regime, met_anom], dim=-1)
        global_tok = self.global_token_base + self.global_stat_mlp(g_stats).unsqueeze(1)  # (B, 1, D)

        # Exogenous Variate-Level Tokens (15 drivers)
        exog_tokens = self.exog_encoder(met_local, met_anom, met_log_std)  # (B, 15, D)

        # Stacked TimeXer Transformer layers
        tokens = torch.cat([h_patches, global_tok], dim=1)  # (B, 14, D)
        for layer in self.layers:
            tokens = layer(tokens, exog_tokens)
        tokens = self.final_norm(tokens)

        h_global = tokens[:, -1, :]  # (B, D)

        # Branch A: Ungated clean FITS + smooth polynomial trend continuation
        gwl_basis_in = torch.matmul(gwl_1d, self.basis_in)  # (B, 2K+P)
        coeff_mem = self.gwl_basis_lin(gwl_basis_in) + self.gwl_basis_head(h_global)
        d_mem_spec = torch.matmul(coeff_mem, self.basis_out)  # (B, 12)

        v_gate = torch.sigmoid(self.met_var_gate(h_global)).unsqueeze(-1)
        h_met_agg = self.met_signed_mix((exog_tokens * v_gate).transpose(1, 2)).squeeze(-1)
        coeff_met = self.met_basis_head(h_met_agg)
        d_met_spec = torch.matmul(coeff_met, self.basis_out)  # (B, 12)

        # Branch B: TimeXer full-year patch-to-horizon projection
        h_fut = self.head_drop(self.patch_horizon_mix(tokens.transpose(1, 2)).transpose(1, 2))  # (B, 12, D)
        d_mem_tx = self.tx_mem_head(h_fut).squeeze(-1)  # (B, 12)
        d_met_tx = self.tx_met_head(h_fut).squeeze(-1)  # (B, 12)

        # Branch C: Year-over-Year aligned seasonal readout (Patch 0,1,2 = same 12w last year; Patch 12 = now)
        yoy_feat = torch.cat([tokens[:, 0, :], tokens[:, 1, :], tokens[:, 2, :], tokens[:, 12, :]], dim=-1)
        yoy_out = self.yoy_proj(yoy_feat)
        d_mem_yoy = yoy_out[:, : self.pred_len]
        d_met_yoy = yoy_out[:, self.pred_len :]

        mem_stack = torch.stack([d_mem_spec, d_mem_tx, d_mem_yoy], dim=1)  # (B, 3, 12)
        met_stack = torch.stack([d_met_spec, d_met_tx, d_met_yoy], dim=1)  # (B, 3, 12)

        g_mem = torch.sigmoid(self.mem_branch_gate(h_global)).view(bsz, 3, self.pred_len)
        g_met = torch.sigmoid(self.met_branch_gate(h_global)).view(bsz, 3, self.pred_len)

        delta_mem = (mem_stack * g_mem).sum(dim=1).unsqueeze(-1)
        delta_met = (met_stack * g_met).sum(dim=1).unsqueeze(-1)

        # Exact y_t anchored stock-flux reconstruction with gwl_std-calibrated exogenous amplitude
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        met_scale = gwl_std + 0.25 * F.softplus(self.met_abs_floor(h_global)).unsqueeze(-1)
        return y_mem + delta_met * met_scale


def build_model(config):
    return HydroTimeXerNet(config)
