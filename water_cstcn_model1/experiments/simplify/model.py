"""FirstPrinciplesHydroNet: Minimalist Hydrology-Informed Architecture for Large-Scale GWL Forecasting.

Derived directly from three irreducible axioms of unobserved-parameter groundwater dynamics:
  S_y * dh/dt = -(h - h_eq) / tau + (g * Phi(u))(t)

1. Shift-Scale Equivariance & Climate-Drift Removal (Symmetry Axiom):
   - WindowRevIN normalizes GWL to zero-mean/unit-std; meteorology is split into
     zero-shift local forcing `met_local` and bounded window climate anomaly `met_anom`.
   - Forecast reconstruction obeys exact stock-flux equivariance anchored at forecast origin:
     h_hat(t+h) = h(t) + sigma_h * Delta(h)  (optional learned floor only if enabled).

2. Time-Aligned Causal Coupled System Identification & Impulse Readout (Information-Bottleneck Axiom):
   - Without `well_id` or static hydrogeology, aquifer infiltration lag and recharge gain live
     exclusively in time-aligned (u(t), dh(t)) pairs.
   - A 2-layer strictly-causal multi-kernel depthwise-separable TCN directly produces both the
     latent aquifer state `s_local = h_sysid` (no handcrafted spectral/stat feature patching)
     and a single coupled in-transit impulse-response readout `delta_tcn`.

3. Multi-Scale Bandpass & Low-Pass Fourier Dynamics (Multi-Time-Constant Axiom):
   - Exact telescoping multi-scale CFD blocks capture band-limited recession and signed
     water-balance forcing (no redundant cross-attention, no triple-nested sensitivity gates)
     with uniform learnable monotonic horizon attenuation (no arbitrary scale<4 cutoff).
   - Ungated pure low-pass Fourier harmonics extrapolate smooth annual seasonality (no n_poly).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "first_principles_hydro_net",
    "base": "First-principles structural simplification of CoupledSpectralTCNNet",
    "change": (
        "Remove n_poly, CFD cross_attn, handcrafted s_local stat/spectral patches, "
        "redundant sensitivity gates, dual TCN mem/met head split, magic met_abs_floor constants, "
        "and arbitrary scale<4 decay threshold; keep 3 orthogonal first-principles operators"
    ),
    "inputs": "16 pure dynamic channels (no well_id, no static features)",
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
            k = min(max(int((t - centers[0]) // scale), 0), sub_len - 2)
            alpha = (t - centers[k]) / float(scale)
            mat[k, t] = 1.0 - alpha
            mat[k + 1, t] = alpha
    return mat


def build_fourier_bases(seq_len, pred_len, n_harmonics):
    """Exact deterministic real-DFT analysis & origin-anchored synthesis bases."""
    t_in = torch.arange(seq_len, dtype=torch.float64)
    t_out = torch.arange(seq_len, seq_len + pred_len, dtype=torch.float64)
    t0 = float(seq_len - 1)
    phi_in_cols, phi_out_rows = [], []
    for k in range(1, n_harmonics + 1):
        omega = 2.0 * math.pi * k / float(seq_len)
        phi_in_cols.append(torch.cos(omega * t_in) * (2.0 / float(seq_len)))
        phi_in_cols.append(torch.sin(omega * t_in) * (2.0 / float(seq_len)))
        phi_out_rows.append(torch.cos(omega * t_out) - math.cos(omega * t0))
        phi_out_rows.append(torch.sin(omega * t_out) - math.sin(omega * t0))
    return (
        torch.stack(phi_in_cols, dim=1).to(torch.float32),
        torch.stack(phi_out_rows, dim=0).to(torch.float32),
    )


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

    def forward(self, query, kv=None):
        if kv is None:
            kv = query
        bsz, q_len, _ = query.shape
        kv_len = kv.shape[1]
        q = self.q_proj(query).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = self.attn_drop(torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_drop(self.out_proj(out))


class VariateSelfAttention(nn.Module):
    """Shared Pre-LN pairwise variate self-attention + FFN over meteorological drivers."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.2):
        super().__init__()
        self.sa_norm = nn.LayerNorm(d_model)
        self.self_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = make_ffn(d_model, d_ff, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + self.self_attn(self.sa_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return self.out_norm(x)


class CausalMultiKernelBlock(nn.Module):
    """Strictly-causal multi-kernel depthwise-separable temporal block."""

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
        xn = self.norm1(x).transpose(1, 2)
        outs = [conv(F.pad(xn, (k - 1, 0))).transpose(1, 2) for k, conv in zip(self.kernels, self.dw_convs)]
        x = x + self.pw_fuse(torch.cat(outs, dim=-1))
        x = x + self.ffn(self.norm2(x))
        return x


class CoupledCausalTCN(nn.Module):
    """Time-aligned coupled water-balance encoder: infers aquifer state `h_sysid` + impulse response."""

    def __init__(self, in_dim, pred_len, d_model, d_ff, kernels=(3, 7, 15), n_layers=2, recent_k=13, dropout=0.2):
        super().__init__()
        self.recent_k = int(recent_k)
        self.in_embed = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [CausalMultiKernelBlock(d_model, d_ff, kernels=kernels, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)

        self.pool_score = nn.Linear(d_model, 1)
        self.sysid_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.sysid_norm = nn.LayerNorm(d_model)

        self.recent_mix = nn.Linear(self.recent_k, pred_len, bias=False)
        self.head_drop = nn.Dropout(dropout)
        self.tcn_head = nn.Linear(d_model, 1)

    def forward(self, gwl_norm, met_local):
        dgwl = torch.zeros_like(gwl_norm)
        dgwl[:, 1:, :] = gwl_norm[:, 1:, :] - gwl_norm[:, :-1, :]
        h = self.in_embed(torch.cat([gwl_norm, dgwl, met_local], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        w_pool = torch.softmax(self.pool_score(h), dim=1)
        h_pool = (h * w_pool).sum(dim=1)
        h_last = h[:, -1, :]
        h_sysid = self.sysid_norm(h_last + self.sysid_proj(torch.cat([h_last, h_pool], dim=-1)))

        h_fut = self.recent_mix(h[:, -self.recent_k :, :].transpose(1, 2)).transpose(1, 2)
        delta_tcn = self.tcn_head(self.head_drop(h_fut)).squeeze(-1)  # (B, pred_len)
        return h_sysid, delta_tcn


class CleanCFDScaleBlock(nn.Module):
    """Band-pass multi-scale CFD block supporting shared scale-invariant physics operators."""

    def __init__(
        self,
        seq_len,
        pred_len,
        scale,
        met_dim,
        d_model,
        d_ff,
        dropout,
        decay_mode="all",
        decay_init=0.0,
        shared_scale_ops=False,
    ):
        super().__init__()
        if seq_len % scale != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by scale={scale}")
        self.scale = scale
        self.sub_len = seq_len // scale
        self.num_knots = 1 if scale >= pred_len else (pred_len // scale)
        self.shared_scale_ops = bool(shared_scale_ops)
        self.use_decay = (decay_mode == "all") or (decay_mode == "fine" and scale < 4)

        self.register_buffer("interp_mat", build_anchored_interp_matrix(pred_len, scale))
        self.register_buffer("horizon_u", torch.linspace(0.0, 1.0, pred_len, dtype=torch.float32).unsqueeze(0))
        if self.use_decay:
            init_raw = float(decay_init) if decay_mode == "all" else (1.2 if scale == 1 else 0.5)
            self.decay_mem_raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
            self.decay_met_raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))

        self.head_drop = nn.Dropout(dropout)

        # Endogenous band-pass recession projection
        self.gwl_lin = nn.Linear(self.sub_len, d_model)
        self.gwl_norm = nn.LayerNorm(d_model)
        self.gwl_ffn = None if self.shared_scale_ops else make_ffn(d_model, d_ff, dropout)
        self.gwl_out_norm = nn.LayerNorm(d_model)
        self.mem_head = nn.Linear(d_model, self.num_knots)

        # Exogenous band-pass per-variable linear projection
        self.var_weight = nn.Parameter(torch.empty(met_dim, self.sub_len, d_model))
        self.var_bias = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.var_weight, a=math.sqrt(5))
        self.scale_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.scale_embed, std=0.02)

        if self.shared_scale_ops:
            # Single clean knot-conditioned cross-attention retrieval (shared operator, zero dual-retrieval)
            self.knot_embed = nn.Parameter(torch.empty(1, self.num_knots, d_model))
            nn.init.normal_(self.knot_embed, std=0.02)
            self.var_gate = None
            self.signed_var_mix = None
            self.forcing_norm = None
            self.forcing_ffn = None
        else:
            self.knot_embed = None
            self.var_gate = nn.Linear(d_model, met_dim)
            self.signed_var_mix = nn.Linear(met_dim, self.num_knots, bias=False)
            self.forcing_norm = nn.LayerNorm(d_model)
            self.forcing_ffn = make_ffn(d_model, d_ff, dropout)

        self.forcing_out_norm = nn.LayerNorm(d_model)
        self.knot_w = nn.Parameter(torch.empty(1, self.num_knots, d_model))
        self.knot_b = nn.Parameter(torch.zeros(1, self.num_knots))
        nn.init.kaiming_uniform_(self.knot_w, a=math.sqrt(5))

    def forward(self, met_band, gwl_band, s_ctx, shared_fusion, shared_ops=None):
        gwl_ffn = shared_ops["gwl_ffn"] if self.shared_scale_ops else self.gwl_ffn
        gwl_in = self.gwl_lin(gwl_band.squeeze(-1)) + s_ctx
        if self.shared_scale_ops:
            gwl_in = gwl_in + self.scale_embed.squeeze(1)
        h_mem = self.gwl_norm(gwl_in)
        h_mem = self.gwl_out_norm(h_mem + gwl_ffn(h_mem))
        delta_mem_s = torch.matmul(self.mem_head(self.head_drop(h_mem)), self.interp_mat)

        var_tokens = torch.bmm(met_band.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        exog_tokens = shared_fusion(var_tokens + self.scale_embed)
        if self.shared_scale_ops:
            q = shared_ops["q_norm"](s_ctx.unsqueeze(1) + self.knot_embed + self.scale_embed)
            h_f = shared_ops["cross_attn"](q, exog_tokens)
            h_f = self.forcing_out_norm(h_f + shared_ops["forcing_ffn"](shared_ops["forcing_norm"](h_f)))
        else:
            v_gate = torch.sigmoid(self.var_gate(s_ctx)).unsqueeze(-1)
            h_f = self.signed_var_mix((exog_tokens * v_gate).transpose(1, 2)).transpose(1, 2)
            h_f = self.forcing_out_norm(h_f + self.forcing_ffn(self.forcing_norm(h_f)))
        met_knots = (self.head_drop(h_f) * self.knot_w).sum(dim=-1) + self.knot_b
        delta_met_s = torch.matmul(met_knots, self.interp_mat)

        if self.use_decay:
            delta_mem_s = delta_mem_s * torch.exp(-F.softplus(self.decay_mem_raw) * self.horizon_u)
            delta_met_s = delta_met_s * torch.exp(-F.softplus(self.decay_met_raw) * self.horizon_u)
        return delta_mem_s, delta_met_s


class PureFourierBranch(nn.Module):
    """Ungated pure low-pass Fourier harmonic extrapolation (no polynomial overshoot)."""

    def __init__(self, seq_len, pred_len, met_dim, n_harmonics, d_model, d_ff, dropout, shared_scale_ops=False):
        super().__init__()
        self.basis_dim = 2 * int(n_harmonics)
        self.shared_scale_ops = bool(shared_scale_ops)
        self.head_drop = nn.Dropout(dropout)
        phi_in, phi_out = build_fourier_bases(seq_len, pred_len, int(n_harmonics))
        self.register_buffer("phi_in", phi_in)
        self.register_buffer("phi_out", phi_out)

        self.gwl_spec_lin = nn.Linear(self.basis_dim, self.basis_dim)
        self.gwl_ctx_proj = nn.Sequential(
            nn.Linear(d_model + self.basis_dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.gwl_spec_norm = nn.LayerNorm(d_model)
        self.gwl_spec_head = nn.Linear(d_model, self.basis_dim)

        self.met_var_w = nn.Parameter(torch.empty(met_dim, self.basis_dim, d_model))
        self.met_var_b = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.met_var_w, a=math.sqrt(5))
        if self.shared_scale_ops:
            self.spec_embed = nn.Parameter(torch.empty(1, 1, d_model))
            nn.init.normal_(self.spec_embed, std=0.02)
            self.met_var_gate = None
            self.met_signed_mix = None
            self.met_norm = None
            self.met_ffn = None
        else:
            self.spec_embed = None
            self.met_var_gate = nn.Linear(d_model, met_dim)
            self.met_signed_mix = nn.Linear(met_dim, 1, bias=False)
            self.met_norm = nn.LayerNorm(d_model)
            self.met_ffn = make_ffn(d_model, d_ff, dropout)
        self.met_out_norm = nn.LayerNorm(d_model)
        self.met_spec_head = nn.Linear(d_model, self.basis_dim)

    def forward(self, met_local, gwl_norm, s_ctx, shared_fusion, shared_ops=None):
        gwl_c = torch.matmul(gwl_norm.squeeze(-1), self.phi_in)
        met_c = torch.matmul(met_local.transpose(1, 2), self.phi_in)

        h_gwl = self.gwl_spec_norm(s_ctx + self.gwl_ctx_proj(torch.cat([s_ctx, gwl_c], dim=-1)))
        coeff_mem = self.gwl_spec_lin(gwl_c) + self.gwl_spec_head(self.head_drop(h_gwl))
        delta_mem = torch.matmul(coeff_mem, self.phi_out)

        var_tokens = torch.bmm(met_c.permute(1, 0, 2), self.met_var_w).permute(1, 0, 2) + self.met_var_b
        if self.shared_scale_ops:
            exog_tokens = shared_fusion(var_tokens + self.spec_embed)
            q = shared_ops["q_norm"](s_ctx.unsqueeze(1) + self.spec_embed)
            h_met = shared_ops["cross_attn"](q, exog_tokens)
            h_met = self.met_out_norm(h_met + shared_ops["forcing_ffn"](shared_ops["forcing_norm"](h_met))).squeeze(1)
        else:
            exog_tokens = shared_fusion(var_tokens)
            v_gate = torch.sigmoid(self.met_var_gate(s_ctx)).unsqueeze(-1)
            h_met = self.met_signed_mix((exog_tokens * v_gate).transpose(1, 2)).squeeze(-1)
            h_met = self.met_out_norm(h_met + self.met_ffn(self.met_norm(h_met)))
        delta_met = torch.matmul(self.met_spec_head(self.head_drop(h_met)), self.phi_out)
        return delta_mem, delta_met


class FirstPrinciplesHydroNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.met_dim = config.enc_in - 1
        self.d_model = int(getattr(config, "d_model", 128))
        self.n_heads = int(getattr(config, "n_heads", 4))
        self.d_ff = int(getattr(config, "d_ff", 256))
        self.scales = tuple(int(s) for s in getattr(config, "scales", [13, 4, 2, 1]))
        self.n_harmonics = int(getattr(config, "n_harmonics", 6))
        self.tcn_kernels = tuple(int(k) for k in getattr(config, "tcn_kernels", [3, 7, 15]))
        self.tcn_layers = int(getattr(config, "tcn_layers", 2))
        self.decay_mode = str(getattr(config, "decay_mode", "all"))       # "all" | "fine" | "none"
        self.decay_init = float(getattr(config, "decay_init", 0.0))
        self.state_mode = str(getattr(config, "state_mode", "dual"))      # "dual" | "unified"
        self.shared_scale_ops = bool(getattr(config, "shared_scale_ops", False))
        self.use_dualnorm = bool(getattr(config, "use_dualnorm", True))
        self.use_tcn = bool(getattr(config, "use_tcn", True))
        self.use_spectral = bool(getattr(config, "use_spectral", True))
        self.floor_mode = str(getattr(config, "floor_mode", "none"))      # "none" | "scalar" | "linear"
        if bool(getattr(config, "use_abs_floor", False)) and self.floor_mode == "none":
            self.floor_mode = "linear"

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)
        for s in self.scales:
            if s > 1:
                self.register_buffer(f"up_mat_{s}", build_upsample_matrix(self.seq_len, s))

        # Operator 1: Time-aligned causal coupled encoder -> aquifer state s_local + coupled impulse readout
        if self.use_tcn:
            self.coupled_tcn = CoupledCausalTCN(
                in_dim=self.met_dim + 2,
                pred_len=self.pred_len,
                d_model=self.d_model,
                d_ff=self.d_ff,
                kernels=self.tcn_kernels,
                n_layers=self.tcn_layers,
                recent_k=13,
                dropout=config.dropout,
            )
            self.gwl_fallback = None
        else:
            self.coupled_tcn = None
            self.gwl_fallback = nn.Sequential(
                nn.Linear(self.seq_len, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
                nn.LayerNorm(self.d_model),
            )

        # Bounded climate/storage regime modulation (zero magic scale constants beyond 2-sigma Z normalization)
        storage_in = 2 + (self.met_dim if self.use_dualnorm else 0)
        self.storage_mlp = nn.Sequential(
            nn.Linear(storage_in, max(self.d_model // 2, 32)),
            nn.GELU(),
            nn.Linear(max(self.d_model // 2, 32), self.d_model),
        )
        self.slow_norm = nn.LayerNorm(self.d_model)

        # Operator 2 & 3: Shared scale-invariant physics operators + CFD blocks + pure Fourier harmonics
        self.shared_fusion = VariateSelfAttention(self.d_model, self.n_heads, self.d_ff, dropout=config.dropout)
        if self.shared_scale_ops:
            self.shared_ops = nn.ModuleDict(
                {
                    "gwl_ffn": make_ffn(self.d_model, self.d_ff, config.dropout),
                    "q_norm": nn.LayerNorm(self.d_model),
                    "cross_attn": DeterministicMultiHeadAttention(self.d_model, self.n_heads, dropout=config.dropout),
                    "forcing_norm": nn.LayerNorm(self.d_model),
                    "forcing_ffn": make_ffn(self.d_model, self.d_ff, config.dropout),
                }
            )
        else:
            self.shared_ops = None

        self.scale_blocks = nn.ModuleList(
            [
                CleanCFDScaleBlock(
                    seq_len=self.seq_len,
                    pred_len=self.pred_len,
                    scale=s,
                    met_dim=self.met_dim,
                    d_model=self.d_model,
                    d_ff=self.d_ff,
                    dropout=config.dropout,
                    decay_mode=self.decay_mode,
                    decay_init=self.decay_init,
                    shared_scale_ops=self.shared_scale_ops,
                )
                for s in self.scales
            ]
        )
        if self.use_spectral:
            self.spectral_branch = PureFourierBranch(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                met_dim=self.met_dim,
                n_harmonics=self.n_harmonics,
                d_model=self.d_model,
                d_ff=self.d_ff,
                dropout=config.dropout,
                shared_scale_ops=self.shared_scale_ops,
            )
        else:
            self.spectral_branch = None

        # Single unified well-horizon gate over all distinct physical components
        self.num_mem_comps = len(self.scales) + int(self.use_spectral)
        self.num_met_comps = len(self.scales) + int(self.use_spectral)
        self.num_total_comps = self.num_mem_comps + self.num_met_comps + int(self.use_tcn)
        self.branch_gate = nn.Linear(self.d_model, self.num_total_comps * self.pred_len)

        self.sigma_floor = (
            nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
            if (self.floor_mode == "scalar" and self.use_dualnorm)
            else None
        )
        self.met_abs_floor = (
            nn.Linear(self.d_model, 1)
            if (self.floor_mode == "linear" and self.use_dualnorm)
            else None
        )

    def _block_mean(self, seq, scale):
        if scale == 1:
            return seq
        bsz, seq_len, ch = seq.shape
        return seq.reshape(bsz, seq_len // scale, scale, ch).mean(dim=2)

    def _build_cfd_bands(self, seq):
        bands = []
        prev_low = None
        for s in self.scales:
            band_full = seq if prev_low is None else (seq - prev_low)
            bands.append(self._block_mean(band_full, s))
            if s > 1:
                coarse = self._block_mean(seq, s)
                prev_low = torch.matmul(coarse.transpose(1, 2), getattr(self, f"up_mat_{s}")).transpose(1, 2)
        return bands

    def forward(self, x):
        last_gwl_z = x[:, -1:, -1:]
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met_raw = x_norm[:, :, :-1]
        gwl_norm = x_norm[:, :, -1:]
        last_gwl_norm = gwl_norm[:, -1:, :]

        # Axiom 1: Shift-invariant local meteorology + bounded window climate anomaly
        if self.use_dualnorm:
            met_mean = met_raw.mean(dim=1, keepdim=True)
            met_std = torch.sqrt(met_raw.var(dim=1, keepdim=True, unbiased=False) + 1e-4)
            met_local = (met_raw - met_mean) / met_std
            met_anom = torch.tanh(met_mean.squeeze(1) / 2.0)
        else:
            met_local = met_raw
            met_anom = None

        # Axiom 2: Time-aligned causal coupled encoder -> aquifer state s_local + direct impulse readout
        if self.use_tcn:
            s_local, delta_tcn = self.coupled_tcn(gwl_norm, met_local)
        else:
            s_local = self.gwl_fallback(gwl_norm.squeeze(-1))
            delta_tcn = None

        mean_regime = torch.tanh(gwl_mean.squeeze(-1) / 2.0)
        last_regime = torch.tanh(last_gwl_z.squeeze(-1) / 2.0)
        storage_in = (
            torch.cat([mean_regime, last_regime, met_anom], dim=-1)
            if self.use_dualnorm
            else torch.cat([mean_regime, last_regime], dim=-1)
        )
        s_slow = self.slow_norm(s_local + self.storage_mlp(storage_in))
        s_gate = s_slow if self.state_mode == "unified" else s_local

        # Axiom 3: Multi-scale CFD + pure low-pass Fourier extrapolation
        met_bands = self._build_cfd_bands(met_local)
        gwl_bands = self._build_cfd_bands(gwl_norm)

        mem_comps, met_comps = [], []
        for idx, block in enumerate(self.scale_blocks):
            s_ctx = s_slow if (self.state_mode == "unified" or block.scale >= 4) else s_local
            d_mem_s, d_met_s = block(met_bands[idx], gwl_bands[idx], s_ctx, self.shared_fusion, self.shared_ops)
            mem_comps.append(d_mem_s)
            met_comps.append(d_met_s)

        if self.use_spectral:
            d_mem_spec, d_met_spec = self.spectral_branch(
                met_local, gwl_norm, s_slow, self.shared_fusion, self.shared_ops
            )
            mem_comps.append(d_mem_spec)
            met_comps.append(d_met_spec)

        all_comps = mem_comps + met_comps + ([delta_tcn] if self.use_tcn else [])
        comp_stack = torch.stack(all_comps, dim=1)  # (B, C, pred_len)
        gates = torch.sigmoid(self.branch_gate(s_gate)).view(x.shape[0], self.num_total_comps, self.pred_len)
        weighted = comp_stack * gates

        delta_mem = weighted[:, : self.num_mem_comps, :].sum(dim=1).unsqueeze(-1)
        delta_exog = weighted[:, self.num_mem_comps :, :].sum(dim=1).unsqueeze(-1)

        # Exact stock-flux shift-scale equivariant reconstruction
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        if not self.use_dualnorm:
            return y_mem + delta_exog
        if self.floor_mode == "scalar":
            return y_mem + delta_exog * (gwl_std + F.softplus(self.sigma_floor))
        if self.floor_mode == "linear":
            return y_mem + delta_exog * (gwl_std + F.softplus(self.met_abs_floor(s_gate)).unsqueeze(-1))
        return y_mem + delta_exog * gwl_std


def build_model(config):
    return FirstPrinciplesHydroNet(config)
