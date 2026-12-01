"""DualDomainTimeSpectralNet: Fusing Full Multi-Rate Time Pyramid with Seasonality-Gated FITS.

Synthesizes the verified strengths of our two milestone models while fixing every flaw
exposed by validation error decomposition and internal probing:
- Milestone A (`12_msh_noml_s421`, Test Med NSE 0.6968 / Mean NSE 0.6345 / Val MSE 0.3549):
  Full causal multi-rate time-domain pyramid (preserving monotonic recession and deep-well
  dominance `ac12 Q4 = 0.812`, tight variance calibration `MedAlpha = 0.876`, L1-L6 peak).
- Milestone B (`12_sms_cfd_fits`, Test Med NSE 0.7025 / L12 Med NSE 0.4665 / Med R2 0.7211):
  Zero-RNN speed + origin-anchored Low-Pass Fourier Annual-Cycle Interpolation (`FITS`,
  ICLR 2024) + quarterly scale `s=13`, pushing L12 Med NSE +0.0366 over Milestone A.

Targeted diagnostic fixes applied cleanly:
1. Restore full causal block-averaged multi-rate time-domain pyramid (`scales=[13, 4, 2, 1]`)
   instead of strict CFD difference bands (which starved `s=4/2/1` endogenous signals to
   0.009-0.025 and cost -0.0049 Mean NSE and -0.085 on non-seasonal deep wells).
2. Fix un-gated `FITS` oscillation on non-seasonal wells: apply dropout + well-state
   seasonality gating directly to `gwl_spec_lin` so `seas_power Q1` deep wells suppress
   spurious sine waves while `seas_power Q2-Q4` seasonal wells keep full L8-L12 gain.
3. Confine bounded climatological storage state (`tanh(gwl_mean/2), tanh(last_gwl_z/2)`)
   strictly to the coarsest quarterly linear-trend scale `s=13` (whose interpolation basis
   `h / 12` naturally scales from 1/12 at L1 to 1.0 at L12), keeping `s=4/2/1` and `FITS`
   purely local/unbiased (protecting L1-L6 and worst-well Min NSE under multi-year drought).
4. Prune MoE (E=1 beat E=4 by +0.0018 Med NSE and -0.0043 Val MSE).
5. Clean single-variable ablation switch `variate_fusion` in {"self_attn", "star"} comparing
   Pre-LN Multi-Head Self-Attention (Milestone A) vs SOFTS STAR (NeurIPS 2024, Milestone B).
"""
import math

import torch
from torch import nn

from experiment.instance_norm.layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "dual_domain",
    "base": "Fusion of 12_msh_noml_s421 (Val 0.3549 / Mean 0.6345) + 12_sms_cfd_fits (Med 0.7025 / L12 0.4665)",
    "change": (
        "100% RNN-free Dual-Domain Time-Spectral architecture: full causal multi-rate time "
        "pyramid (scales=[13,4,2,1]) + seasonality-gated origin-anchored FITS low-pass Fourier "
        "branch (K=6) + storage-regime confined strictly to quarterly trend scale s=13 (h/12) "
        "+ clean ablation between Multi-Head Self-Attention and SOFTS STAR climate-core fusion"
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


def build_anchored_interp_matrix(pred_len, scale):
    """Deterministic piecewise-linear matrix (K, pred_len) anchored at (h=0, delta=0)."""
    if scale >= pred_len:
        return torch.arange(1, pred_len + 1, dtype=torch.float32).unsqueeze(0) / float(pred_len)
    if pred_len % scale != 0:
        raise ValueError(f"pred_len={pred_len} must be divisible by scale={scale}")
    num_knots = pred_len // scale
    mat = torch.zeros(num_knots, pred_len, dtype=torch.float32)
    if scale == 1:
        mat.copy_(torch.eye(pred_len, dtype=torch.float32))
        return mat
    for h in range(1, pred_len + 1):
        seg = (h - 1) // scale
        pos = (h - seg * scale) / float(scale)
        if seg == 0:
            mat[0, h - 1] = pos
        else:
            mat[seg - 1, h - 1] = 1.0 - pos
            mat[seg, h - 1] = pos
    return mat


def build_fourier_bases(seq_len, pred_len, n_harmonics):
    """Exact deterministic real-DFT analysis & origin-anchored future synthesis matrices."""
    t_in = torch.arange(seq_len, dtype=torch.float64)
    t_out = torch.arange(seq_len, seq_len + pred_len, dtype=torch.float64)
    t0 = float(seq_len - 1)
    phi_in_cols = []
    phi_out_rows = []
    for k in range(1, n_harmonics + 1):
        omega = 2.0 * math.pi * k / float(seq_len)
        phi_in_cols.append(torch.cos(omega * t_in) * (2.0 / float(seq_len)))
        phi_in_cols.append(torch.sin(omega * t_in) * (2.0 / float(seq_len)))
        phi_out_rows.append(torch.cos(omega * t_out) - math.cos(omega * t0))
        phi_out_rows.append(torch.sin(omega * t_out) - math.sin(omega * t0))
    return (
        torch.stack(phi_in_cols, dim=1).to(torch.float32),   # (L, 2K)
        torch.stack(phi_out_rows, dim=0).to(torch.float32),  # (2K, H)
    )


class DeterministicMultiHeadAttention(nn.Module):
    """Explicit deterministic multi-head attention supporting self- and cross-attention."""

    def __init__(self, d_model, n_heads, dropout=0.2):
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


class SelfAttnVariateSynergy(nn.Module):
    """Shared Pre-LN variate self-attention + FFN (from 12_msh_noml_s421)."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.2):
        super().__init__()
        self.sa_norm = nn.LayerNorm(d_model)
        self.self_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = make_ffn(d_model, d_ff, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        xn = self.sa_norm(x)
        x = x + self.self_attn(xn, xn)
        x = x + self.ffn(self.ffn_norm(x))
        return self.out_norm(x)


class StarVariateSynergy(nn.Module):
    """SOFTS (NeurIPS 2024) STar Aggregate-Redistribute (STAR) for O(C) climate-core fusion."""

    def __init__(self, d_model, d_core, d_ff, dropout=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.core_proj = nn.Sequential(
            nn.Linear(d_model, d_core),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.core_weight = nn.Linear(d_core, 1)
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model + d_core, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = make_ffn(d_model, d_ff, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        xn = self.norm1(x)
        h_core = self.core_proj(xn)
        w = torch.softmax(self.core_weight(h_core), dim=1)
        core = (h_core * w).sum(dim=1, keepdim=True).expand(-1, x.shape[1], -1)
        x = x + self.fuse_proj(torch.cat([xn, core], dim=-1))
        x = x + self.ffn(self.norm2(x))
        return self.out_norm(x)


class GatedSpectralAnnualBranch(nn.Module):
    """Seasonality-gated, origin-anchored FITS (ICLR 2024) low-pass Fourier branch.

    Fixes non-seasonal deep-well over-oscillation by applying dropout + well-state
    harmonic gating directly to the FITS spectral interpolation coefficients and keeping
    context purely local (`s_local`, zero climatological mean-reversion bias).
    """

    def __init__(self, seq_len, pred_len, met_dim, n_harmonics, d_model, d_ff, dropout):
        super().__init__()
        self.n_harmonics = int(n_harmonics)
        self.spec_dim = 2 * self.n_harmonics
        self.head_drop = nn.Dropout(dropout)

        phi_in, phi_out = build_fourier_bases(seq_len, pred_len, self.n_harmonics)
        self.register_buffer("phi_in", phi_in)
        self.register_buffer("phi_out", phi_out)

        # Endogenous seasonality-gated spectral interpolation
        self.gwl_spec_lin = nn.Linear(self.spec_dim, self.spec_dim)
        self.gwl_spec_gate = nn.Linear(d_model, self.spec_dim)
        self.gwl_ctx_proj = nn.Sequential(
            nn.Linear(d_model + self.spec_dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.gwl_spec_norm = nn.LayerNorm(d_model)
        self.gwl_spec_head = nn.Linear(d_model, self.spec_dim)

        # Exogenous low-pass seasonal forcing continuation
        self.met_var_w = nn.Parameter(torch.empty(met_dim, self.spec_dim, d_model))
        self.met_var_b = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.met_var_w, a=math.sqrt(5))
        self.met_var_gate = nn.Linear(d_model, met_dim)
        self.met_signed_mix = nn.Linear(met_dim, 1, bias=False)
        self.met_norm = nn.LayerNorm(d_model)
        self.met_ffn = make_ffn(d_model, d_ff, dropout)
        self.met_out_norm = nn.LayerNorm(d_model)
        self.met_sens_gate = nn.Linear(d_model, d_model)
        self.met_spec_head = nn.Linear(d_model, self.spec_dim)

    def forward(self, met, gwl_norm, s_local, shared_synergy):
        gwl_spec = torch.matmul(gwl_norm.squeeze(-1), self.phi_in)      # (B, 2K)
        met_spec = torch.matmul(met.transpose(1, 2), self.phi_in)       # (B, 15, 2K)

        # Gated & dropout-regularized FITS continuation (suppresses fake waves on non-seasonal wells)
        h_gwl = self.gwl_spec_norm(s_local + self.gwl_ctx_proj(torch.cat([s_local, gwl_spec], dim=-1)))
        base_coeff = self.gwl_spec_lin(self.head_drop(gwl_spec)) * torch.sigmoid(self.gwl_spec_gate(s_local))
        coeff_mem = base_coeff + self.gwl_spec_head(self.head_drop(h_gwl))
        delta_mem_spec = torch.matmul(coeff_mem, self.phi_out)          # (B, 12)

        # Exogenous seasonal forcing continuation
        var_tokens = torch.bmm(met_spec.permute(1, 0, 2), self.met_var_w).permute(1, 0, 2) + self.met_var_b
        exog_tokens = shared_synergy(var_tokens)
        v_gate = torch.sigmoid(self.met_var_gate(s_local)).unsqueeze(-1)
        h_met = self.met_signed_mix((exog_tokens * v_gate).transpose(1, 2)).squeeze(-1)
        h_met = self.met_out_norm(h_met + self.met_ffn(self.met_norm(h_met)))
        h_met = h_met * torch.sigmoid(self.met_sens_gate(s_local))
        coeff_met = self.met_spec_head(self.head_drop(h_met))
        delta_met_spec = torch.matmul(coeff_met, self.phi_out)          # (B, 12)
        return delta_mem_spec, delta_met_spec


class MultiRateTimeBlock(nn.Module):
    """Full causal block-averaged multi-rate time-domain block (preserving recession & trend)."""

    def __init__(self, seq_len, pred_len, scale, met_dim, d_model, n_heads, d_ff, dropout):
        super().__init__()
        if seq_len % scale != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by scale={scale}")
        self.scale = scale
        self.sub_len = seq_len // scale
        self.num_knots = 1 if scale >= pred_len else (pred_len // scale)
        self.d_model = d_model

        self.register_buffer("interp_mat", build_anchored_interp_matrix(pred_len, scale))
        self.head_drop = nn.Dropout(dropout)

        # Endogenous scale-s branch
        self.gwl_scale_lin = nn.Linear(self.sub_len, d_model)
        self.gwl_scale_norm = nn.LayerNorm(d_model)
        self.gwl_scale_ffn = make_ffn(d_model, d_ff, dropout)
        self.gwl_scale_out = nn.LayerNorm(d_model)
        self.mem_knot_head = nn.Linear(d_model, self.num_knots)

        # Exogenous scale-s per-variable kernels
        self.var_weight = nn.Parameter(torch.empty(met_dim, self.sub_len, d_model))
        self.var_bias = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.var_weight, a=math.sqrt(5))
        self.scale_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.scale_embed, std=0.02)

        # Dual exogenous retrieval: signed water-balance mixer + knot-conditioned cross-attention
        self.var_gate = nn.Linear(d_model, met_dim)
        self.signed_var_mix = nn.Linear(met_dim, self.num_knots, bias=False)
        self.knot_embed = nn.Parameter(torch.empty(1, self.num_knots, d_model))
        nn.init.normal_(self.knot_embed, std=0.02)
        self.q_norm = nn.LayerNorm(d_model)
        self.cross_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)

        self.forcing_ffn_norm = nn.LayerNorm(d_model)
        self.forcing_ffn = make_ffn(d_model, d_ff, dropout)
        self.forcing_out_norm = nn.LayerNorm(d_model)

        # Post-LN sensitivity gate + per-knot readout
        self.sensitivity_gate = nn.Linear(d_model, d_model)
        self.met_readout_w = nn.Parameter(torch.empty(1, self.num_knots, d_model))
        self.met_readout_b = nn.Parameter(torch.zeros(1, self.num_knots))
        nn.init.kaiming_uniform_(self.met_readout_w, a=math.sqrt(5))

    def _causal_block_mean(self, seq):
        if self.scale == 1:
            return seq
        bsz, _, ch = seq.shape
        return seq.reshape(bsz, self.sub_len, self.scale, ch).mean(dim=2)

    def forward(self, met, gwl_norm, s_ctx, shared_synergy):
        met_s = self._causal_block_mean(met)
        gwl_s = self._causal_block_mean(gwl_norm)

        h_mem = self.gwl_scale_norm(self.gwl_scale_lin(gwl_s.squeeze(-1)) + s_ctx)
        h_mem = self.gwl_scale_out(h_mem + self.gwl_scale_ffn(h_mem))
        mem_knots = self.mem_knot_head(self.head_drop(h_mem))
        delta_mem_s = torch.matmul(mem_knots, self.interp_mat)

        var_tokens = torch.bmm(met_s.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        exog_tokens = shared_synergy(var_tokens + self.scale_embed)

        v_gate = torch.sigmoid(self.var_gate(s_ctx)).unsqueeze(-1)
        h_mix = self.signed_var_mix((exog_tokens * v_gate).transpose(1, 2)).transpose(1, 2)

        q = self.q_norm(s_ctx.unsqueeze(1) + self.knot_embed)
        h_attn = self.cross_attn(q, exog_tokens)

        h_forcing = h_attn + h_mix
        h_forcing = h_forcing + self.forcing_ffn(self.forcing_ffn_norm(h_forcing))
        h_forcing = self.forcing_out_norm(h_forcing)
        h_forcing = h_forcing * torch.sigmoid(self.sensitivity_gate(s_ctx)).unsqueeze(1)

        met_knots = (self.head_drop(h_forcing) * self.met_readout_w).sum(dim=-1) + self.met_readout_b
        delta_met_s = torch.matmul(met_knots, self.interp_mat)
        return delta_mem_s, delta_met_s


class DualDomainTimeSpectralNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.met_dim = config.enc_in - 1
        self.d_model = int(getattr(config, "d_model", 128))
        self.d_core = int(getattr(config, "d_core", 64))
        self.n_heads = int(getattr(config, "n_heads", 4))
        self.d_ff = int(getattr(config, "d_ff", 256))
        self.regime_scale = float(getattr(config, "regime_scale", 2.0))
        self.scales = tuple(int(s) for s in getattr(config, "scales", [13, 4, 2, 1]))
        self.n_harmonics = int(getattr(config, "n_harmonics", 6))
        self.variate_fusion = str(getattr(config, "variate_fusion", "self_attn"))
        self.storage_cutoff = int(getattr(config, "storage_cutoff", 13))

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)

        phi_in, _ = build_fourier_bases(self.seq_len, self.pred_len, self.n_harmonics)
        self.register_buffer("well_phi_in", phi_in)

        # 100% RNN-free Local Well-State Encoder (scale-invariant + seasonality spectrum)
        self.gwl_linear = nn.Linear(self.seq_len, self.d_model)
        self.local_stat_mlp = nn.Sequential(
            nn.Linear(1 + self.n_harmonics, max(self.d_model // 2, 32)),
            nn.GELU(),
            nn.Linear(max(self.d_model // 2, 32), self.d_model),
        )
        self.well_in_norm = nn.LayerNorm(self.d_model)
        self.well_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.well_out_norm = nn.LayerNorm(self.d_model)

        # Bounded climatological storage state (strictly confined to scales >= storage_cutoff, default s=13)
        self.storage_mlp = nn.Sequential(
            nn.Linear(2, max(self.d_model // 2, 32)),
            nn.GELU(),
            nn.Linear(max(self.d_model // 2, 32), self.d_model),
        )
        self.slow_norm = nn.LayerNorm(self.d_model)

        if self.variate_fusion == "self_attn":
            self.shared_synergy = SelfAttnVariateSynergy(self.d_model, self.n_heads, self.d_ff, dropout=config.dropout)
        elif self.variate_fusion == "star":
            self.shared_synergy = StarVariateSynergy(self.d_model, self.d_core, self.d_ff, dropout=config.dropout)
        else:
            raise ValueError(f"Unsupported variate_fusion: {self.variate_fusion}")

        # Full multi-rate time-domain pyramid
        self.time_blocks = nn.ModuleList(
            [
                MultiRateTimeBlock(
                    seq_len=self.seq_len,
                    pred_len=self.pred_len,
                    scale=s,
                    met_dim=self.met_dim,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=config.dropout,
                )
                for s in self.scales
            ]
        )

        # Seasonality-gated FITS spectral annual-cycle branch
        self.spectral_branch = GatedSpectralAnnualBranch(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            met_dim=self.met_dim,
            n_harmonics=self.n_harmonics,
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout=config.dropout,
        )

        # Well-state-conditioned additive branch-horizon gates (S time scales + 1 spectral branch)
        self.num_branches = len(self.scales) + 1
        self.mem_branch_gate = nn.Linear(self.d_model, self.num_branches * self.pred_len)
        self.met_branch_gate = nn.Linear(self.d_model, self.num_branches * self.pred_len)

    def forward(self, x):
        last_gwl_z = x[:, -1:, -1:]
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met = x_norm[:, :, :-1]
        gwl_norm = x_norm[:, :, -1:]
        last_gwl_norm = gwl_norm[:, -1:, :]

        # Local well-state summary with explicit harmonic amplitude signature
        gwl_spec = torch.matmul(gwl_norm.squeeze(-1), self.well_phi_in)
        spec_amp = torch.sqrt(gwl_spec.view(-1, self.n_harmonics, 2).pow(2).sum(dim=-1) + 1e-6)
        log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))

        s_local = self.well_in_norm(
            self.gwl_linear(gwl_norm.squeeze(-1)) + self.local_stat_mlp(torch.cat([log_std, spec_amp], dim=-1))
        )
        s_local = self.well_out_norm(s_local + self.well_ffn(s_local))

        # Bounded climatological storage state (confined to coarse trend scale s >= storage_cutoff)
        mean_regime = torch.tanh(gwl_mean.squeeze(-1) / self.regime_scale)
        last_regime = torch.tanh(last_gwl_z.squeeze(-1) / self.regime_scale)
        s_slow = self.slow_norm(s_local + self.storage_mlp(torch.cat([mean_regime, last_regime], dim=-1)))

        mem_comps = []
        met_comps = []
        for block in self.time_blocks:
            s_ctx = s_slow if block.scale >= self.storage_cutoff else s_local
            d_mem_s, d_met_s = block(met, gwl_norm, s_ctx, self.shared_synergy)
            mem_comps.append(d_mem_s)
            met_comps.append(d_met_s)

        # Seasonality-gated FITS branch (purely local s_local, unbiased phase continuation)
        d_mem_spec, d_met_spec = self.spectral_branch(met, gwl_norm, s_local, self.shared_synergy)
        mem_comps.append(d_mem_spec)
        met_comps.append(d_met_spec)

        mem_stack = torch.stack(mem_comps, dim=1)
        met_stack = torch.stack(met_comps, dim=1)

        bsz = x.shape[0]
        g_mem = torch.sigmoid(self.mem_branch_gate(s_local)).view(bsz, self.num_branches, self.pred_len)
        g_met = torch.sigmoid(self.met_branch_gate(s_local)).view(bsz, self.num_branches, self.pred_len)

        delta_mem = (mem_stack * g_mem).sum(dim=1).unsqueeze(-1)
        delta_met = (met_stack * g_met).sum(dim=1).unsqueeze(-1)

        # Exact y_t anchored stock-flux scale-split reconstruction
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        return y_mem + delta_met


def build_model(config):
    return DualDomainTimeSpectralNet(config)
