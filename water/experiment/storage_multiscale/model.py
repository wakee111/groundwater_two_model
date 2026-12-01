"""StorageState & MultiScale Hierarchical Scale-Split Networks (Plan A & Plan B).

Controlled ablation pair built directly on the verified Stage 3 scale-split base
(`experiment/decoupled_v3`, Test Joint-12 Med NSE 0.6847, strict y_t anchor):

1. Plan A (`arch_mode="storage_state"`):
   Minimal single-variable upgrade on `decoupled_v3`:
   - Strictly retains `WindowRevIN(mode="gwl")`, stock-flux `scale_split`, and the exact
     `y_t` hard anchor (`y_mem = revin.denormalize(last_gwl_norm + delta_mem); y = y_mem + delta_met`),
     avoiding the non-stationary drought drift caused by AR(1) mean-reversion anchors.
   - Restores the long-term climatological aquifer storage state discarded by per-window
     mean subtraction: `[log(gwl_std), tanh(gwl_mean / 2.0), tanh(last_gwl_z / 2.0)]`,
     computed strictly from the 52-week dynamic GWL channel (no well_id, no static inputs).
     Bounded `tanh(z / 2.0)` preserves linear sensitivity across [-2sigma, +2sigma] while
     reflecting physical base-level/surface-rejection bounds under extreme multi-year droughts.

2. Plan B (`arch_mode="storage_multiscale"`):
   Hydrological Multi-Scale Hierarchical Scale-Split Network:
   - Same `WindowRevIN(mode="gwl")` + bounded climatological storage state `s_well` +
     exact `y_t` hard anchor + `scale_split`.
   - Exact dyadic mass-conserving temporal pyramid `s in {4, 2, 1}` weeks (13 monthly /
     26 bi-weekly / 52 weekly blocks — exact divisors of `seq_len=52` and `pred_len=12`,
     grounded in N-HiTS [Challu et al., AAAI 2023], TimeMixer [Wang et al., ICLR 2024],
     and WMO-No. 1090 1-month baseline).
   - Within each scale `s`: variable-decoupled transfer kernels `(15, L_s, D)` + causal
     scale-pooled coupled climate LSTM token + shared variate-synergy self-attention/FFN +
     dual exogenous retrieval combining (a) well-state-gated signed water-balance channel
     mixing (allowing P - ET - runoff signed superposition) and (b) knot-conditioned
     multi-head cross-attention, followed by Post-LN aquifer sensitivity gating.
   - Deterministic piecewise-linear trajectory reconstruction anchored at (h=0, delta=0)
     from `12/s` knots (`3 / 6 / 12` knots for `s = 4 / 2 / 1`) with well-state-conditioned
     additive scale-horizon gates for H1/H2 adaptation.
"""
import math

import torch
from torch import nn

from experiment.instance_norm.layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "storage_multiscale",
    "base": "experiment/decoupled_v3 (WindowRevIN-gwl + scale_split + exact y_t anchor)",
    "change": (
        "Plan A (storage_state): inject bounded climatological storage state "
        "[log(gwl_std), tanh(gwl_mean/2), tanh(last_gwl_z/2)] into decoupled_v3; "
        "Plan B (storage_multiscale): add dyadic mass-conserving multi-scale pyramid "
        "(s=4,2,1 weeks -> 3,6,12 knots), signed water-balance channel mixing + "
        "knot-conditioned cross-attention, deterministic linear trajectory interpolation, "
        "and well-state-conditioned additive scale-horizon gates"
    ),
    "inputs": "16 pure dynamic channels (no well_id, no static features, no handcrafted features)",
}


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
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)
        return self.out_drop(self.out_proj(out))


def make_ffn(d_model, d_ff, dropout):
    return nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff, d_model),
        nn.Dropout(dropout),
    )


def build_anchored_interp_matrix(pred_len, scale):
    """Build deterministic piecewise-linear matrix M of shape (K, pred_len) anchored at (h=0, 0).

    Knots sit at weeks t_k = k * scale for k = 1..K (K = pred_len // scale), with fixed
    origin knot (h=0, delta=0) so reconstructed increments start continuously from y_t.
    """
    if pred_len % scale != 0:
        raise ValueError(f"pred_len={pred_len} must be divisible by scale={scale}")
    num_knots = pred_len // scale
    mat = torch.zeros(num_knots, pred_len, dtype=torch.float32)
    if scale == 1:
        mat.copy_(torch.eye(pred_len, dtype=torch.float32))
        return mat

    for h in range(1, pred_len + 1):
        seg = (h - 1) // scale  # 0-based segment index in [0, num_knots - 1]
        pos = (h - seg * scale) / float(scale)  # in (0, 1]
        if seg == 0:
            # Interpolate between (h=0, 0) and knot 0 (at h=scale)
            mat[0, h - 1] = pos
        else:
            # Interpolate between knot seg-1 and knot seg
            mat[seg - 1, h - 1] = 1.0 - pos
            mat[seg, h - 1] = pos
    return mat


class BoundedStorageStateEncoder(nn.Module):
    """Encodes [log(gwl_std), tanh(gwl_mean / 2), tanh(last_gwl_z / 2)] into d_model."""

    def __init__(self, d_model, regime_scale=2.0):
        super().__init__()
        self.regime_scale = float(regime_scale)
        mid = max(d_model // 2, 32)
        self.net = nn.Sequential(
            nn.Linear(3, mid),
            nn.GELU(),
            nn.Linear(mid, d_model),
        )

    def forward(self, gwl_mean, gwl_std, last_gwl_z):
        # Inputs: (B, 1, 1) -> squeeze to (B, 1)
        log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))
        mean_regime = torch.tanh(gwl_mean.squeeze(-1) / self.regime_scale)
        last_regime = torch.tanh(last_gwl_z.squeeze(-1) / self.regime_scale)
        feats = torch.cat([log_std, mean_regime, last_regime], dim=-1)  # (B, 3)
        return self.net(feats)


class StorageStateDecoupledV3(nn.Module):
    """Plan A: Controlled single-variable upgrade on decoupled_v3 with bounded storage state."""

    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.met_dim = config.enc_in - 1
        self.d_model = int(getattr(config, "d_model", 192))
        self.gwl_hidden = int(getattr(config, "gwl_hidden_size", 96))
        self.met_hidden = int(getattr(config, "hidden_size", 192))
        self.n_heads = int(getattr(config, "n_heads", 6))
        self.d_ff = int(getattr(config, "d_ff", 384))
        self.regime_scale = float(getattr(config, "regime_scale", 2.0))

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)
        self.head_drop = nn.Dropout(config.dropout)

        # Branch A: Endogenous GWL memory + bounded climatological storage state
        self.gwl_linear = nn.Linear(self.seq_len, self.d_model)
        self.gwl_lstm = nn.LSTM(
            input_size=1,
            hidden_size=self.gwl_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.gwl_lstm_proj = nn.Linear(self.gwl_hidden, self.d_model)
        self.storage_encoder = BoundedStorageStateEncoder(self.d_model, regime_scale=self.regime_scale)
        self.gwl_in_norm = nn.LayerNorm(self.d_model)
        self.gwl_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.gwl_out_norm = nn.LayerNorm(self.d_model)
        self.mem_head = nn.Linear(self.d_model, self.pred_len)

        # Branch B: 15 variable-specific 52w transfer kernels + 1 coupled met LSTM token
        self.var_weight = nn.Parameter(torch.empty(self.met_dim, self.seq_len, self.d_model))
        self.var_bias = nn.Parameter(torch.zeros(self.met_dim, self.d_model))
        nn.init.kaiming_uniform_(self.var_weight, a=math.sqrt(5))

        self.met_lstm = nn.LSTM(
            input_size=self.met_dim,
            hidden_size=self.met_hidden,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.met_lstm_proj = (
            nn.Identity()
            if self.met_hidden == self.d_model
            else nn.Linear(self.met_hidden, self.d_model)
        )

        # Exogenous variate synergy layer
        self.exog_sa_norm = nn.LayerNorm(self.d_model)
        self.exog_self_attn = DeterministicMultiHeadAttention(self.d_model, self.n_heads, dropout=config.dropout)
        self.exog_ffn_norm = nn.LayerNorm(self.d_model)
        self.exog_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.exog_out_norm = nn.LayerNorm(self.d_model)

        # Lead-conditioned multi-query cross-variate interaction
        self.lead_embed = nn.Parameter(torch.empty(1, self.pred_len, self.d_model))
        nn.init.normal_(self.lead_embed, std=0.02)
        self.q_norm = nn.LayerNorm(self.d_model)
        self.cross_attn = DeterministicMultiHeadAttention(self.d_model, self.n_heads, dropout=config.dropout)
        self.forcing_ffn_norm = nn.LayerNorm(self.d_model)
        self.forcing_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.forcing_out_norm = nn.LayerNorm(self.d_model)

        # Post-LN sensitivity gating + per-horizon readout + per-horizon forcing gate
        self.sensitivity_gate = nn.Linear(self.d_model, self.d_model)
        self.met_readout_w = nn.Parameter(torch.empty(1, self.pred_len, self.d_model))
        self.met_readout_b = nn.Parameter(torch.zeros(1, self.pred_len, 1))
        nn.init.kaiming_uniform_(self.met_readout_w, a=math.sqrt(5))
        self.horizon_gate = nn.Linear(self.d_model, self.pred_len)

    def forward(self, x):
        last_gwl_z = x[:, -1:, -1:]  # (B, 1, 1) in training Z-score space
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met = x_norm[:, :, :-1]
        gwl_norm = x_norm[:, :, -1:]
        last_gwl_norm = gwl_norm[:, -1:, :]

        # Branch A: Endogenous GWL memory + bounded climatological storage state
        h_gwl_lin = self.gwl_linear(gwl_norm.squeeze(-1))
        gwl_out, _ = self.gwl_lstm(gwl_norm)
        h_gwl_seq = self.gwl_lstm_proj(gwl_out[:, -1, :])
        h_storage = self.storage_encoder(gwl_mean, gwl_std, last_gwl_z)
        h_gwl = self.gwl_in_norm(h_gwl_lin + h_gwl_seq + h_storage)
        h_gwl = self.gwl_out_norm(h_gwl + self.gwl_ffn(h_gwl))

        # Branch B: Variable-decoupled exogenous tokens + synergy
        var_tokens = torch.bmm(met.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        met_out, _ = self.met_lstm(met)
        met_seq_token = self.met_lstm_proj(met_out[:, -1:, :])
        exog = torch.cat([var_tokens, met_seq_token], dim=1)

        exog_n = self.exog_sa_norm(exog)
        exog = exog + self.exog_self_attn(exog_n, exog_n)
        exog = exog + self.exog_ffn(self.exog_ffn_norm(exog))
        exog_tokens = self.exog_out_norm(exog)

        # Lead-conditioned cross-variate retrieval
        q = self.q_norm(h_gwl.unsqueeze(1) + self.lead_embed)
        h_forcing = self.cross_attn(q, exog_tokens)
        h_forcing = h_forcing + self.forcing_ffn(self.forcing_ffn_norm(h_forcing))
        h_forcing = self.forcing_out_norm(h_forcing)

        # Post-LN sensitivity gating + per-horizon readout
        h_forcing_gated = h_forcing * torch.sigmoid(self.sensitivity_gate(h_gwl)).unsqueeze(1)
        delta_met = (self.head_drop(h_forcing_gated) * self.met_readout_w).sum(dim=-1, keepdim=True) + self.met_readout_b
        delta_met = delta_met * torch.sigmoid(self.horizon_gate(h_gwl)).unsqueeze(-1)

        # Exact y_t anchored scale-split reconstruction
        delta_mem = self.mem_head(self.head_drop(h_gwl)).unsqueeze(-1)
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        return y_mem + delta_met


class HydroScaleBlock(nn.Module):
    """Single timescale branch (s in {4, 2, 1} weeks) with decoupled endogenous/exogenous paths."""

    def __init__(self, seq_len, pred_len, scale, met_dim, d_model, n_heads, d_ff, dropout):
        super().__init__()
        if seq_len % scale != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by scale={scale}")
        if pred_len % scale != 0:
            raise ValueError(f"pred_len={pred_len} must be divisible by scale={scale}")
        self.scale = scale
        self.sub_len = seq_len // scale
        self.num_knots = pred_len // scale
        self.num_exog = met_dim + 1
        self.d_model = d_model

        self.register_buffer("interp_mat", build_anchored_interp_matrix(pred_len, scale))
        self.head_drop = nn.Dropout(dropout)

        # Endogenous scale-s branch: sub_len linear + s_well -> num_knots
        self.gwl_scale_lin = nn.Linear(self.sub_len, d_model)
        self.gwl_scale_norm = nn.LayerNorm(d_model)
        self.gwl_scale_ffn = make_ffn(d_model, d_ff, dropout)
        self.gwl_scale_out = nn.LayerNorm(d_model)
        self.mem_knot_head = nn.Linear(d_model, self.num_knots)

        # Exogenous scale-s branch: per-variable temporal kernels (15, sub_len, D)
        self.var_weight = nn.Parameter(torch.empty(met_dim, self.sub_len, d_model))
        self.var_bias = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.var_weight, a=math.sqrt(5))
        self.scale_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.scale_embed, std=0.02)

        # Dual exogenous retrieval:
        # (1) Well-state-gated signed water-balance channel mixer (arbitrary-sign linear superposition)
        self.var_gate = nn.Linear(d_model, self.num_exog)
        self.signed_var_mix = nn.Linear(self.num_exog, self.num_knots, bias=False)
        # (2) Knot-conditioned multi-head cross-attention
        self.knot_embed = nn.Parameter(torch.empty(1, self.num_knots, d_model))
        nn.init.normal_(self.knot_embed, std=0.02)
        self.q_norm = nn.LayerNorm(d_model)
        self.cross_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)

        self.forcing_ffn_norm = nn.LayerNorm(d_model)
        self.forcing_ffn = make_ffn(d_model, d_ff, dropout)
        self.forcing_out_norm = nn.LayerNorm(d_model)

        # Post-LN aquifer sensitivity gating + per-knot readout
        self.sensitivity_gate = nn.Linear(d_model, d_model)
        self.met_readout_w = nn.Parameter(torch.empty(1, self.num_knots, d_model))
        self.met_readout_b = nn.Parameter(torch.zeros(1, self.num_knots))
        nn.init.kaiming_uniform_(self.met_readout_w, a=math.sqrt(5))

    def _causal_block_mean(self, seq):
        # seq: (B, L, C) -> exact causal average pooling without AvgPool1d CUDA nondeterminism
        if self.scale == 1:
            return seq
        bsz, _, ch = seq.shape
        return seq.reshape(bsz, self.sub_len, self.scale, ch).mean(dim=2)

    def forward(self, met, gwl_norm, met_lstm_seq, s_well, shared_synergy):
        # Multi-scale mass-conserving downsampling
        met_s = self._causal_block_mean(met)           # (B, L_s, 15)
        gwl_s = self._causal_block_mean(gwl_norm)      # (B, L_s, 1)
        # Causal coupled climate token: average over the most recent `scale` weeks of met_lstm_seq
        met_seq_tok = met_lstm_seq[:, -self.scale :, :].mean(dim=1, keepdim=True)  # (B, 1, D)

        # Endogenous scale-s increment (knots -> deterministic linear interpolation)
        h_mem = self.gwl_scale_norm(self.gwl_scale_lin(gwl_s.squeeze(-1)) + s_well)
        h_mem = self.gwl_scale_out(h_mem + self.gwl_scale_ffn(h_mem))
        mem_knots = self.mem_knot_head(self.head_drop(h_mem))            # (B, K_s)
        delta_mem_s = torch.matmul(mem_knots, self.interp_mat)           # (B, 12)

        # Exogenous scale-s variable-decoupled tokens + shared variate synergy
        var_tokens = torch.bmm(met_s.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        exog = torch.cat([var_tokens, met_seq_tok], dim=1) + self.scale_embed  # (B, 16, D)
        exog_tokens = shared_synergy(exog)                                     # (B, 16, D)

        # Path 1: Well-state-gated signed water-balance mixing across all 16 tokens
        v_gate = torch.sigmoid(self.var_gate(s_well)).unsqueeze(-1)            # (B, 16, 1)
        gated_exog = exog_tokens * v_gate                                      # (B, 16, D)
        # (B, D, 16) -> Linear(16, K_s) -> (B, K_s, D)
        h_mix = self.signed_var_mix(gated_exog.transpose(1, 2)).transpose(1, 2)

        # Path 2: Knot-conditioned cross-variate attention
        q = self.q_norm(s_well.unsqueeze(1) + self.knot_embed)                 # (B, K_s, D)
        h_attn = self.cross_attn(q, exog_tokens)                               # (B, K_s, D)

        # Combine + FFN + Post-LN sensitivity gate -> knots -> linear interpolation
        h_forcing = h_attn + h_mix
        h_forcing = h_forcing + self.forcing_ffn(self.forcing_ffn_norm(h_forcing))
        h_forcing = self.forcing_out_norm(h_forcing)
        h_forcing = h_forcing * torch.sigmoid(self.sensitivity_gate(s_well)).unsqueeze(1)

        met_knots = (self.head_drop(h_forcing) * self.met_readout_w).sum(dim=-1) + self.met_readout_b  # (B, K_s)
        delta_met_s = torch.matmul(met_knots, self.interp_mat)                 # (B, 12)
        return delta_mem_s, delta_met_s


class SharedVariateSynergy(nn.Module):
    """Shared Pre-LN variate self-attention + FFN capturing scale-invariant physical synergies."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.sa_norm = nn.LayerNorm(d_model)
        self.self_attn = DeterministicMultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = make_ffn(d_model, d_ff, dropout)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, exog):
        exog_n = self.sa_norm(exog)
        exog = exog + self.self_attn(exog_n, exog_n)
        exog = exog + self.ffn(self.ffn_norm(exog))
        return self.out_norm(exog)


class StorageMultiScaleHierarchicalNet(nn.Module):
    """Plan B: Hydrological Multi-Scale Hierarchical Scale-Split Network."""

    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.met_dim = config.enc_in - 1
        self.d_model = int(getattr(config, "d_model", 128))
        self.gwl_hidden = int(getattr(config, "gwl_hidden_size", 64))
        self.met_hidden = int(getattr(config, "hidden_size", 128))
        self.n_heads = int(getattr(config, "n_heads", 4))
        self.d_ff = int(getattr(config, "d_ff", 256))
        self.regime_scale = float(getattr(config, "regime_scale", 2.0))
        self.scales = tuple(int(s) for s in getattr(config, "scales", [4, 2, 1]))

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)

        # Shared Well-State & Storage-Regime Encoder s_well (strictly dynamic GWL input)
        self.gwl_linear = nn.Linear(self.seq_len, self.d_model)
        self.gwl_lstm = nn.LSTM(
            input_size=1,
            hidden_size=self.gwl_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.gwl_lstm_proj = nn.Linear(self.gwl_hidden, self.d_model)
        self.storage_encoder = BoundedStorageStateEncoder(self.d_model, regime_scale=self.regime_scale)
        self.well_in_norm = nn.LayerNorm(self.d_model)
        self.well_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.well_out_norm = nn.LayerNorm(self.d_model)

        # Shared coupled meteorological LSTM (causal sequence pooled at each scale)
        self.met_lstm = nn.LSTM(
            input_size=self.met_dim,
            hidden_size=self.met_hidden,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.met_lstm_proj = (
            nn.Identity()
            if self.met_hidden == self.d_model
            else nn.Linear(self.met_hidden, self.d_model)
        )

        # Shared variate synergy across scales (physical P/ET/T/snow/soil interactions)
        self.shared_synergy = SharedVariateSynergy(self.d_model, self.n_heads, self.d_ff, config.dropout)

        # Dyadic multi-scale blocks: coarse (4w) -> medium (2w) -> fine (1w)
        self.scale_blocks = nn.ModuleList(
            [
                HydroScaleBlock(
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

        # Well-state-conditioned additive scale-horizon gates (H1/H2)
        num_scales = len(self.scales)
        self.mem_scale_gate = nn.Linear(self.d_model, num_scales * self.pred_len)
        self.met_scale_gate = nn.Linear(self.d_model, num_scales * self.pred_len)

    def forward(self, x):
        last_gwl_z = x[:, -1:, -1:]
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met = x_norm[:, :, :-1]
        gwl_norm = x_norm[:, :, -1:]
        last_gwl_norm = gwl_norm[:, -1:, :]

        # Shared well-state & storage-regime summary s_well
        h_lin = self.gwl_linear(gwl_norm.squeeze(-1))
        gwl_out, _ = self.gwl_lstm(gwl_norm)
        h_seq = self.gwl_lstm_proj(gwl_out[:, -1, :])
        h_storage = self.storage_encoder(gwl_mean, gwl_std, last_gwl_z)
        s_well = self.well_in_norm(h_lin + h_seq + h_storage)
        s_well = self.well_out_norm(s_well + self.well_ffn(s_well))  # (B, D)

        # Shared coupled meteorological trajectory
        met_out, _ = self.met_lstm(met)
        met_lstm_seq = self.met_lstm_proj(met_out)  # (B, 52, D)

        # Multi-scale decoupled trajectory components
        mem_comps = []
        met_comps = []
        for block in self.scale_blocks:
            d_mem_s, d_met_s = block(met, gwl_norm, met_lstm_seq, s_well, self.shared_synergy)
            mem_comps.append(d_mem_s)
            met_comps.append(d_met_s)

        # Stack: (B, S, 12)
        mem_stack = torch.stack(mem_comps, dim=1)
        met_stack = torch.stack(met_comps, dim=1)

        # Well-state-conditioned additive scale-horizon gating
        bsz = x.shape[0]
        num_scales = len(self.scales)
        g_mem = torch.sigmoid(self.mem_scale_gate(s_well)).view(bsz, num_scales, self.pred_len)
        g_met = torch.sigmoid(self.met_scale_gate(s_well)).view(bsz, num_scales, self.pred_len)

        delta_mem = (mem_stack * g_mem).sum(dim=1).unsqueeze(-1)  # (B, 12, 1)
        delta_met = (met_stack * g_met).sum(dim=1).unsqueeze(-1)  # (B, 12, 1)

        # Exact y_t anchored stock-flux scale-split reconstruction
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        return y_mem + delta_met


def build_model(config):
    arch_mode = getattr(config, "arch_mode", "storage_state")
    if arch_mode == "storage_state":
        return StorageStateDecoupledV3(config)
    if arch_mode == "storage_multiscale":
        return StorageMultiScaleHierarchicalNet(config)
    raise ValueError(f"Unsupported arch_mode: {arch_mode}")
