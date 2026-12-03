"""CoupledSpectralTCNNet: Time-Aligned System-ID + Dual-Norm Spectral-Trend CFD Architecture.

Directly addresses the three quantitative flaws uncovered by validation-set (2008-2012)
branch probing & Murphy-Epstein NSE error decomposition of `12_sms_cfd_fits` (Test Med NSE 0.7025)
and `12_duald_sa` (Test Mean NSE 0.6324):

1. Missing Time-Aligned GWL-Met Coupling & In-Context Aquifer System Identification
   (ModernTCN, ICLR 2024; Hydrological Transfer-Function Modeling, Pastas / Collenteur et al. 2019):
   - Prior models projected each meteorological variable across time before cross-variate fusion
     and computed `s_local` strictly from GWL alone, so `GWL(t)` and `Met(t)` never interacted
     at aligned weeks `t = 1..52`.
   - `CoupledModernTCNEncoder` takes `[gwl_norm(t), delta_gwl_norm(t), met_local(t)]` at every
     week `t`, computes pointwise nonlinear water-balance & GWL-forcing coincidences, and applies
     2-stage strictly-causal multi-kernel depthwise-separable convolutions (k=3, 7, 15 weeks)
     to infer each well's hidden infiltration lag and recharge gain on the fly without `well_id`
     or static attributes, plus emits a direct time-aligned impulse-response forecast branch.

2. Climate-Shift Mean Bias & Exogenous Amplitude Calibration
   (XLinear, AAAI 2026; SAN, NeurIPS 2023):
   - Validation Murphy-Epstein decomposition revealed `MedBeta = -0.1505` / `MeanBias2 = 0.0750`
     at L12 (vs XLinear 0.0160) because raw 1991-2007 Z-score meteorology drifted under warming
     and `delta_met` was unscaled relative to each well's natural variance `gwl_std`.
   - Feeds per-window normalized `met_local` into temporal/CFD/spectral streams (zero climate
     mean-shift bias), isolates bounded window climate anomaly `tanh(met_mean / 2)` strictly to
     `s_slow`, and scales `delta_met` via an adaptive `gwl_std + small learned floor` factor.

3. Fine-Scale L12 Noise Leakage & Non-Seasonal Gibbs Ringing
   (TimeKAN, ICLR 2025; FITS, ICLR 2024 Spotlight):
   - Branch probing showed CFD `s=1` leaked `0.2618` RMS noise into L12 (largest of any branch!)
     and pure periodic Fourier basis caused ringing on non-seasonal recession wells.
   - Adds physically-grounded learnable monotonic horizon attenuation `exp(-softplus(lam) * u)`
     on fine high-frequency CFD bands (`s < 4`), upgrades variate fusion to pairwise
     `VariateSelfAttentionFusion` (-0.0202 Val MSE vs STAR), and augments ungated FITS harmonics
     with origin-anchored smooth Legendre-polynomial trend modes (linear + quadratic).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "coupled_spectral_tcn",
    "base": "experiment/spectral_multiscale (12_sms_cfd_fits: Test Med NSE 0.7025) + validation diagnostics",
    "change": (
        "Add time-aligned causal multi-kernel ModernTCN (ICLR 2024) for pointwise water balance & "
        "in-context aquifer system identification (Pastas); window-normalize meteorology with "
        "bounded climate-anomaly context + gwl_std-calibrated exogenous amplitude (XLinear/SAN); "
        "augment ungated FITS (ICLR 2024) with origin-anchored smooth polynomial trend basis "
        "(TimeKAN, ICLR 2025); add learnable horizon decay on fine CFD bands (s<4); use pairwise "
        "VariateSelfAttentionFusion"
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


def build_upsample_matrix(seq_len, scale):
    """Deterministic piecewise-linear upsampling matrix (sub_len, seq_len) with column sum == 1."""
    if seq_len % scale != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by scale={scale}")
    sub_len = seq_len // scale
    if scale == 1:
        return torch.eye(seq_len, dtype=torch.float32)
    centers = [(k + 0.5) * scale - 0.5 for k in range(sub_len)]
    mat = torch.zeros(sub_len, seq_len, dtype=torch.float32)
    for t in range(seq_len):
        if t <= centers[0]:
            mat[0, t] = 1.0
        elif t >= centers[-1]:
            mat[sub_len - 1, t] = 1.0
        else:
            k = int((t - centers[0]) // scale)
            k = min(max(k, 0), sub_len - 2)
            alpha = (t - centers[k]) / float(scale)
            mat[k, t] = 1.0 - alpha
            mat[k + 1, t] = alpha
    return mat


def build_spectral_trend_bases(seq_len, pred_len, n_harmonics, n_poly=2):
    """Exact deterministic real-DFT + origin-anchored polynomial trend bases.

    Returns:
      phi_in:  (seq_len, 2*K + n_poly)  Fourier harmonics + orthonormal Legendre trend projectors
      phi_out: (2*K + n_poly, pred_len) Origin-anchored harmonics + smooth h/H, (h/H)^2 trends
    Guarantees Delta(h=0) == 0 with 100% deterministic cuBLAS matmul.
    """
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

    # Smooth non-periodic trend basis (Legendre input analysis, origin-anchored monomial synthesis)
    tau = 2.0 * t_in / float(seq_len - 1) - 1.0  # [-1, 1]
    u = torch.arange(1, pred_len + 1, dtype=torch.float64) / float(pred_len)  # (0, 1]
    if n_poly >= 1:
        p1 = tau
        p1 = p1 / (p1.pow(2).sum() + 1e-12)
        phi_in_cols.append(p1)
        phi_out_rows.append(u)
    if n_poly >= 2:
        p2 = 0.5 * (3.0 * tau.pow(2) - 1.0)
        p2 = p2 / (p2.pow(2).sum() + 1e-12)
        phi_in_cols.append(p2)
        phi_out_rows.append(u.pow(2))

    phi_in = torch.stack(phi_in_cols, dim=1).to(torch.float32)    # (L, 2K + n_poly)
    phi_out = torch.stack(phi_out_rows, dim=0).to(torch.float32)  # (2K + n_poly, H)
    return phi_in, phi_out


class DeterministicMultiHeadAttention(nn.Module):
    """Explicit deterministic multi-head attention via cuBLAS matmul."""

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


class VariateSelfAttentionFusion(nn.Module):
    """Shared Pre-LN pairwise variate self-attention + FFN over the 15 meteorological drivers."""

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


class MultiKernelCausalModernTCNBlock(nn.Module):
    """ModernTCN-inspired (ICLR 2024) multi-kernel strictly-causal depthwise-separable block."""

    def __init__(self, d_model, d_ff, kernels=(3, 7, 15), dropout=0.2):
        super().__init__()
        self.kernels = tuple(int(k) for k in kernels)
        self.norm1 = nn.LayerNorm(d_model)
        self.dw_convs = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=k, groups=d_model) for k in self.kernels]
        )
        self.pw_fuse = nn.Sequential(
            nn.Linear(d_model * len(self.kernels), d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = make_ffn(d_model, d_ff, dropout)

    def forward(self, x):
        # x: (B, L, D)
        xn = self.norm1(x).transpose(1, 2)  # (B, D, L)
        outs = []
        for k, conv in zip(self.kernels, self.dw_convs):
            # Strictly causal left padding preserves exact phase at forecast origin t=L-1
            outs.append(conv(F.pad(xn, (k - 1, 0))).transpose(1, 2))
        x = x + self.pw_fuse(torch.cat(outs, dim=-1))
        x = x + self.ffn(self.norm2(x))
        return x


class CoupledModernTCNStream(nn.Module):
    """Time-aligned coupled water-balance & in-context aquifer system identification stream.

    Processes [gwl_norm(t), delta_gwl_norm(t), met_local(t)] along the exact 52-week timeline
    to (a) extract pointwise nonlinear recharge fluxes (P-ET, rain/snow, soil saturation),
    (b) infer each well's hidden transfer-function lag & gain (`h_sysid`) without `well_id`,
    and (c) emit a direct time-aligned impulse-response forecast branch.
    """

    def __init__(self, in_dim, pred_len, d_model, d_ff, kernels=(3, 7, 15), n_layers=2, recent_k=13, dropout=0.2, use_head=True):
        super().__init__()
        self.recent_k = int(recent_k)
        self.pred_len = pred_len
        self.use_head = bool(use_head)
        self.in_embed = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [MultiKernelCausalModernTCNBlock(d_model, d_ff, kernels=kernels, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)

        # Attention-pooled + origin-state summary -> in-context aquifer system-ID representation
        self.pool_score = nn.Linear(d_model, 1)
        self.sysid_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.sysid_norm = nn.LayerNorm(d_model)

        # Direct time-aligned impulse-response readout from the final quarter (recent_k weeks)
        if self.use_head:
            self.recent_mix = nn.Linear(self.recent_k, pred_len, bias=False)
            self.head_drop = nn.Dropout(dropout)
            self.tcn_mem_head = nn.Linear(d_model, 1)
            self.tcn_met_head = nn.Linear(d_model, 1)
        else:
            self.recent_mix = None
            self.head_drop = None
            self.tcn_mem_head = None
            self.tcn_met_head = None

    def forward(self, gwl_norm, met_local):
        # gwl_norm: (B, L, 1), met_local: (B, L, 15)
        dgwl = torch.zeros_like(gwl_norm)
        dgwl[:, 1:, :] = gwl_norm[:, 1:, :] - gwl_norm[:, :-1, :]
        coupled = torch.cat([gwl_norm, dgwl, met_local], dim=-1)  # (B, L, 17)

        h = self.in_embed(coupled)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)  # (B, L, D)

        # In-context aquifer system-ID summary (origin state + attention-pooled impulse history)
        w_pool = torch.softmax(self.pool_score(h), dim=1)  # (B, L, 1)
        h_pool = (h * w_pool).sum(dim=1)                   # (B, D)
        h_last = h[:, -1, :]                               # (B, D)
        h_sysid = self.sysid_norm(h_last + self.sysid_proj(torch.cat([h_last, h_pool], dim=-1)))

        if not self.use_head:
            return h_sysid, None, None

        # Direct horizon-aligned impulse-response prediction from final quarter
        h_recent = h[:, -self.recent_k :, :]  # (B, 13, D)
        h_fut = self.recent_mix(h_recent.transpose(1, 2)).transpose(1, 2)  # (B, 12, D)
        h_fut = self.head_drop(h_fut)
        delta_mem_tcn = self.tcn_mem_head(h_fut).squeeze(-1)  # (B, 12)
        delta_met_tcn = self.tcn_met_head(h_fut).squeeze(-1)  # (B, 12)
        return h_sysid, delta_mem_tcn, delta_met_tcn


class SpectralTrendBranch(nn.Module):
    """Ungated clean FITS (ICLR 2024) + origin-anchored smooth polynomial trend branch (TimeKAN).

    Combines exact low-pass Fourier annual harmonics (k=1..6) with smooth non-periodic linear &
    quadratic trend modes so both seasonal and non-seasonal recession aquifers extrapolate cleanly.
    """

    def __init__(self, seq_len, pred_len, met_dim, n_harmonics, n_poly, d_model, d_ff, dropout):
        super().__init__()
        self.n_harmonics = int(n_harmonics)
        self.n_poly = int(n_poly)
        self.basis_dim = 2 * self.n_harmonics + self.n_poly
        self.head_drop = nn.Dropout(dropout)

        phi_in, phi_out = build_spectral_trend_bases(seq_len, pred_len, self.n_harmonics, self.n_poly)
        self.register_buffer("phi_in", phi_in)    # (52, 2K + P)
        self.register_buffer("phi_out", phi_out)  # (2K + P, 12)

        # Endogenous direct ungated spectral+trend interpolation + well-conditioned refinement
        self.gwl_spec_lin = nn.Linear(self.basis_dim, self.basis_dim)
        self.gwl_ctx_proj = nn.Sequential(
            nn.Linear(d_model + self.basis_dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.gwl_spec_norm = nn.LayerNorm(d_model)
        self.gwl_spec_head = nn.Linear(d_model, self.basis_dim)

        # Exogenous low-pass seasonal + trend forcing continuation
        self.met_var_w = nn.Parameter(torch.empty(met_dim, self.basis_dim, d_model))
        self.met_var_b = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.met_var_w, a=math.sqrt(5))
        self.met_var_gate = nn.Linear(d_model, met_dim)
        self.met_signed_mix = nn.Linear(met_dim, 1, bias=False)
        self.met_norm = nn.LayerNorm(d_model)
        self.met_ffn = make_ffn(d_model, d_ff, dropout)
        self.met_out_norm = nn.LayerNorm(d_model)
        self.met_sens_gate = nn.Linear(d_model, d_model)
        self.met_spec_head = nn.Linear(d_model, self.basis_dim)

    def forward(self, met_local, gwl_norm, s_slow, shared_fusion):
        gwl_coeff_in = torch.matmul(gwl_norm.squeeze(-1), self.phi_in)       # (B, 2K+P)
        met_coeff_in = torch.matmul(met_local.transpose(1, 2), self.phi_in)  # (B, 15, 2K+P)

        h_gwl = self.gwl_spec_norm(s_slow + self.gwl_ctx_proj(torch.cat([s_slow, gwl_coeff_in], dim=-1)))
        coeff_mem = self.gwl_spec_lin(gwl_coeff_in) + self.gwl_spec_head(self.head_drop(h_gwl))
        delta_mem_spec = torch.matmul(coeff_mem, self.phi_out)               # (B, 12)

        var_tokens = torch.bmm(met_coeff_in.permute(1, 0, 2), self.met_var_w).permute(1, 0, 2) + self.met_var_b
        exog_tokens = shared_fusion(var_tokens)                              # (B, 15, D)
        v_gate = torch.sigmoid(self.met_var_gate(s_slow)).unsqueeze(-1)
        h_met = self.met_signed_mix((exog_tokens * v_gate).transpose(1, 2)).squeeze(-1)
        h_met = self.met_out_norm(h_met + self.met_ffn(self.met_norm(h_met)))
        h_met = h_met * torch.sigmoid(self.met_sens_gate(s_slow))
        coeff_met = self.met_spec_head(self.head_drop(h_met))
        delta_met_spec = torch.matmul(coeff_met, self.phi_out)               # (B, 12)
        return delta_mem_spec, delta_met_spec


class CFDScaleBlock(nn.Module):
    """Exact band-pass CFD scale block with physically-grounded fine-band horizon attenuation."""

    def __init__(
        self,
        seq_len,
        pred_len,
        scale,
        met_dim,
        d_model,
        n_heads,
        d_ff,
        dropout,
        fine_decay=True,
        use_cross_attn=True,
    ):
        super().__init__()
        if seq_len % scale != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by scale={scale}")
        self.scale = scale
        self.sub_len = seq_len // scale
        self.num_knots = 1 if scale >= pred_len else (pred_len // scale)
        self.d_model = d_model
        self.use_decay = bool(fine_decay and scale < 4)
        self.use_cross_attn = bool(use_cross_attn)

        self.register_buffer("interp_mat", build_anchored_interp_matrix(pred_len, scale))
        self.register_buffer(
            "horizon_u", torch.linspace(0.0, 1.0, pred_len, dtype=torch.float32).unsqueeze(0)
        )
        if self.use_decay:
            # Initialized so fine weekly bands decay smoothly toward L12 (exp(-1.5) ~ 0.22 at L12)
            init_raw = 1.2 if scale == 1 else 0.5
            self.decay_mem_raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
            self.decay_met_raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))

        self.head_drop = nn.Dropout(dropout)

        # Endogenous band-pass branch
        self.gwl_scale_lin = nn.Linear(self.sub_len, d_model)
        self.gwl_scale_norm = nn.LayerNorm(d_model)
        self.gwl_scale_ffn = make_ffn(d_model, d_ff, dropout)
        self.gwl_scale_out = nn.LayerNorm(d_model)
        self.mem_knot_head = nn.Linear(d_model, self.num_knots)

        # Exogenous band-pass per-variable kernels (15, sub_len, D)
        self.var_weight = nn.Parameter(torch.empty(met_dim, self.sub_len, d_model))
        self.var_bias = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.var_weight, a=math.sqrt(5))
        self.scale_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.scale_embed, std=0.02)

        # Dual exogenous retrieval: signed water-balance mixer + optional knot-conditioned cross-attention
        self.var_gate = nn.Linear(d_model, met_dim)
        self.signed_var_mix = nn.Linear(met_dim, self.num_knots, bias=False)
        if self.use_cross_attn:
            self.knot_embed = nn.Parameter(torch.empty(1, self.num_knots, d_model))
            nn.init.normal_(self.knot_embed, std=0.02)
            self.q_norm = nn.LayerNorm(d_model)
            self.cross_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)
        else:
            self.knot_embed = None
            self.q_norm = None
            self.cross_attn = None

        self.forcing_ffn_norm = nn.LayerNorm(d_model)
        self.forcing_ffn = make_ffn(d_model, d_ff, dropout)
        self.forcing_out_norm = nn.LayerNorm(d_model)

        self.sensitivity_gate = nn.Linear(d_model, d_model)
        self.knot_w = nn.Parameter(torch.empty(1, self.num_knots, d_model))
        self.knot_b = nn.Parameter(torch.zeros(1, self.num_knots))
        nn.init.kaiming_uniform_(self.knot_w, a=math.sqrt(5))

    def forward(self, met_band, gwl_band, s_ctx, shared_fusion):
        h_mem = self.gwl_scale_norm(self.gwl_scale_lin(gwl_band.squeeze(-1)) + s_ctx)
        h_mem = self.gwl_scale_out(h_mem + self.gwl_scale_ffn(h_mem))
        mem_knots = self.mem_knot_head(self.head_drop(h_mem))
        delta_mem_s = torch.matmul(mem_knots, self.interp_mat)

        var_tokens = torch.bmm(met_band.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        exog_tokens = shared_fusion(var_tokens + self.scale_embed)

        v_gate = torch.sigmoid(self.var_gate(s_ctx)).unsqueeze(-1)
        h_mix = self.signed_var_mix((exog_tokens * v_gate).transpose(1, 2)).transpose(1, 2)

        if self.use_cross_attn:
            q = self.q_norm(s_ctx.unsqueeze(1) + self.knot_embed)
            h_attn = self.cross_attn(q, exog_tokens)
            h_forcing = h_attn + h_mix
        else:
            h_forcing = h_mix
        h_forcing = h_forcing + self.forcing_ffn(self.forcing_ffn_norm(h_forcing))
        h_forcing = self.forcing_out_norm(h_forcing)
        h_forcing = h_forcing * torch.sigmoid(self.sensitivity_gate(s_ctx)).unsqueeze(1)

        met_knots = (self.head_drop(h_forcing) * self.knot_w).sum(dim=-1) + self.knot_b
        delta_met_s = torch.matmul(met_knots, self.interp_mat)

        if self.use_decay:
            decay_mem = torch.exp(-F.softplus(self.decay_mem_raw) * self.horizon_u)
            decay_met = torch.exp(-F.softplus(self.decay_met_raw) * self.horizon_u)
            delta_mem_s = delta_mem_s * decay_mem
            delta_met_s = delta_met_s * decay_met

        return delta_mem_s, delta_met_s


class CoupledSpectralTCNNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.met_dim = config.enc_in - 1
        self.d_model = int(getattr(config, "d_model", 128))
        self.n_heads = int(getattr(config, "n_heads", 4))
        self.d_ff = int(getattr(config, "d_ff", 256))
        self.regime_scale = float(getattr(config, "regime_scale", 2.0))
        self.scales = tuple(int(s) for s in getattr(config, "scales", [13, 4, 2, 1]))
        self.n_harmonics = int(getattr(config, "n_harmonics", 6))
        self.n_poly = int(getattr(config, "n_poly", 2))
        self.tcn_kernels = tuple(int(k) for k in getattr(config, "tcn_kernels", [3, 7, 15]))
        self.tcn_layers = int(getattr(config, "tcn_layers", 2))
        self.fine_decay = bool(getattr(config, "fine_decay", True))
        self.met_win_norm = bool(getattr(config, "met_win_norm", True))
        self.use_tcn = bool(getattr(config, "use_tcn", True))
        self.use_tcn_head = bool(getattr(config, "use_tcn_head", True)) and self.use_tcn
        self.use_spectral_trend = bool(getattr(config, "use_spectral_trend", True))
        self.use_met_std_scale = bool(getattr(config, "use_met_std_scale", True))
        self.use_met_anom = bool(getattr(config, "use_met_anom", self.met_win_norm))
        self.use_cross_attn = bool(getattr(config, "use_cross_attn", True))

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)

        for s in self.scales:
            if s > 1:
                self.register_buffer(f"up_mat_{s}", build_upsample_matrix(self.seq_len, s))

        phi_in, _ = build_spectral_trend_bases(self.seq_len, self.pred_len, self.n_harmonics, n_poly=0)
        self.register_buffer("well_phi_in", phi_in)

        # Stream 1: Time-aligned Coupled ModernTCN (pointwise water balance + in-context system ID)
        if self.use_tcn:
            self.coupled_tcn = CoupledModernTCNStream(
                in_dim=self.met_dim + 2,
                pred_len=self.pred_len,
                d_model=self.d_model,
                d_ff=self.d_ff,
                kernels=self.tcn_kernels,
                n_layers=self.tcn_layers,
                recent_k=13,
                dropout=config.dropout,
                use_head=self.use_tcn_head,
            )
        else:
            self.coupled_tcn = None

        # Local scale-invariant well state s_local: fuses GWL shape + spectral signature + TCN system-ID
        self.gwl_linear = nn.Linear(self.seq_len, self.d_model)
        self.local_stat_mlp = nn.Sequential(
            nn.Linear(1 + self.n_harmonics, max(self.d_model // 2, 32)),
            nn.GELU(),
            nn.Linear(max(self.d_model // 2, 32), self.d_model),
        )
        self.sysid_gate = nn.Linear(self.d_model, self.d_model) if self.use_tcn else None
        self.well_in_norm = nn.LayerNorm(self.d_model)
        self.well_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.well_out_norm = nn.LayerNorm(self.d_model)

        # Bounded climatological storage + window climate-anomaly state (isolated to slow/spectral branches)
        storage_in_dim = 2 + (self.met_dim if self.use_met_anom else 0)
        self.storage_mlp = nn.Sequential(
            nn.Linear(storage_in_dim, max(self.d_model // 2, 32)),
            nn.GELU(),
            nn.Linear(max(self.d_model // 2, 32), self.d_model),
        )
        self.slow_norm = nn.LayerNorm(self.d_model)

        # Shared pairwise variate self-attention over the 15 meteorological drivers
        self.shared_fusion = VariateSelfAttentionFusion(
            self.d_model, self.n_heads, self.d_ff, dropout=config.dropout
        )

        # Stream 2: Exact telescoping CFD scale blocks with fine-scale horizon attenuation
        self.scale_blocks = nn.ModuleList(
            [
                CFDScaleBlock(
                    seq_len=self.seq_len,
                    pred_len=self.pred_len,
                    scale=s,
                    met_dim=self.met_dim,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=config.dropout,
                    fine_decay=self.fine_decay,
                    use_cross_attn=self.use_cross_attn,
                )
                for s in self.scales
            ]
        )

        # Stream 3: Clean ungated FITS + origin-anchored smooth polynomial trend branch
        if self.use_spectral_trend:
            self.spectral_branch = SpectralTrendBranch(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                met_dim=self.met_dim,
                n_harmonics=self.n_harmonics,
                n_poly=self.n_poly,
                d_model=self.d_model,
                d_ff=self.d_ff,
                dropout=config.dropout,
            )
        else:
            self.spectral_branch = None

        # Well-state-conditioned branch-horizon gates: S CFD scales + optional SpectralTrend + optional CoupledTCN head
        self.num_branches = len(self.scales) + int(self.use_spectral_trend) + int(self.use_tcn_head)
        self.mem_branch_gate = nn.Linear(self.d_model, self.num_branches * self.pred_len)
        self.met_branch_gate = nn.Linear(self.d_model, self.num_branches * self.pred_len)

        # Adaptive gwl_std-calibrated exogenous amplitude floor (prevents flat-window dead-zone while curbing over-dispersion)
        if self.use_met_std_scale:
            self.met_abs_floor = nn.Linear(self.d_model, 1)
            nn.init.constant_(self.met_abs_floor.bias, -2.0)
        else:
            self.met_abs_floor = None

    def _block_mean(self, seq, scale):
        if scale == 1:
            return seq
        bsz, seq_len, ch = seq.shape
        return seq.reshape(bsz, seq_len // scale, scale, ch).mean(dim=2)

    def _lowpass_reconstruct(self, seq, scale):
        if scale == 1:
            return seq
        coarse = self._block_mean(seq, scale)
        up_mat = getattr(self, f"up_mat_{scale}")
        return torch.matmul(coarse.transpose(1, 2), up_mat).transpose(1, 2)

    def _build_cfd_bands(self, seq):
        bands = []
        prev_low = None
        for s in self.scales:
            band_full = seq if prev_low is None else (seq - prev_low)
            bands.append(self._block_mean(band_full, s))
            if s > 1:
                prev_low = self._lowpass_reconstruct(seq, s)
        return bands

    def forward(self, x):
        last_gwl_z = x[:, -1:, -1:]
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met_raw = x_norm[:, :, :-1]
        gwl_norm = x_norm[:, :, -1:]
        last_gwl_norm = gwl_norm[:, -1:, :]

        # Dual-normalized meteorology: zero-shift local seasonality/pulses + bounded window anomaly
        met_mean = met_raw.mean(dim=1, keepdim=True)
        met_std = torch.sqrt(met_raw.var(dim=1, keepdim=True, unbiased=False) + 1e-4)
        met_local = (met_raw - met_mean) / met_std if self.met_win_norm else met_raw
        met_anom = torch.tanh(met_mean.squeeze(1) / self.regime_scale)  # (B, 15)

        # Stream 1: Time-aligned coupled ModernTCN -> in-context system ID + impulse-response forecast
        if self.use_tcn:
            h_sysid, d_mem_tcn, d_met_tcn = self.coupled_tcn(gwl_norm, met_local)
        else:
            h_sysid, d_mem_tcn, d_met_tcn = None, None, None

        # Local scale-invariant well state s_local (GWL shape + spectral power + inferred aquifer system-ID)
        gwl_spec = torch.matmul(gwl_norm.squeeze(-1), self.well_phi_in)
        spec_amp = torch.sqrt(gwl_spec.view(-1, self.n_harmonics, 2).pow(2).sum(dim=-1) + 1e-6)
        log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))

        h_gwl_base = self.gwl_linear(gwl_norm.squeeze(-1)) + self.local_stat_mlp(
            torch.cat([log_std, spec_amp], dim=-1)
        )
        if self.use_tcn:
            s_local = self.well_in_norm(h_gwl_base + h_sysid * torch.sigmoid(self.sysid_gate(h_gwl_base)))
        else:
            s_local = self.well_in_norm(h_gwl_base)
        s_local = self.well_out_norm(s_local + self.well_ffn(s_local))

        # Bounded slow climatological storage + wet/dry year climate-anomaly context
        mean_regime = torch.tanh(gwl_mean.squeeze(-1) / self.regime_scale)
        last_regime = torch.tanh(last_gwl_z.squeeze(-1) / self.regime_scale)
        storage_in = (
            torch.cat([mean_regime, last_regime, met_anom], dim=-1)
            if self.use_met_anom
            else torch.cat([mean_regime, last_regime], dim=-1)
        )
        s_slow = self.slow_norm(s_local + self.storage_mlp(storage_in))

        # Stream 2: Exact telescoping CFD scale blocks
        met_bands = self._build_cfd_bands(met_local)
        gwl_bands = self._build_cfd_bands(gwl_norm)

        mem_comps = []
        met_comps = []
        for idx, block in enumerate(self.scale_blocks):
            s_ctx = s_slow if block.scale >= 4 else s_local
            d_mem_s, d_met_s = block(met_bands[idx], gwl_bands[idx], s_ctx, self.shared_fusion)
            mem_comps.append(d_mem_s)
            met_comps.append(d_met_s)

        # Stream 3: Clean ungated FITS + smooth polynomial trend branch
        if self.use_spectral_trend:
            d_mem_spec, d_met_spec = self.spectral_branch(met_local, gwl_norm, s_slow, self.shared_fusion)
            mem_comps.append(d_mem_spec)
            met_comps.append(d_met_spec)

        # Append Stream 1 direct coupled impulse-response branch
        if self.use_tcn_head:
            mem_comps.append(d_mem_tcn)
            met_comps.append(d_met_tcn)

        mem_stack = torch.stack(mem_comps, dim=1)  # (B, num_branches, 12)
        met_stack = torch.stack(met_comps, dim=1)  # (B, num_branches, 12)

        bsz = x.shape[0]
        g_mem = torch.sigmoid(self.mem_branch_gate(s_local)).view(bsz, self.num_branches, self.pred_len)
        g_met = torch.sigmoid(self.met_branch_gate(s_local)).view(bsz, self.num_branches, self.pred_len)

        delta_mem = (mem_stack * g_mem).sum(dim=1).unsqueeze(-1)
        delta_met = (met_stack * g_met).sum(dim=1).unsqueeze(-1)

        # Exact y_t anchored stock-flux reconstruction with optional gwl_std-calibrated exogenous amplitude
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        if self.use_met_std_scale:
            met_scale = gwl_std + 0.25 * F.softplus(self.met_abs_floor(s_local)).unsqueeze(-1)
            return y_mem + delta_met * met_scale
        return y_mem + delta_met


def build_model(config):
    return CoupledSpectralTCNNet(config)
