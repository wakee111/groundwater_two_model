"""HierMultiScaleNet: Coarse-to-Fine Backcast Residual & Optional met_lstm Ablation.

Builds directly on the verified Plan B base (`experiment/storage_multiscale`,
`12_planB_ms_hier`: Val MSE 0.3512, Test Joint-12 Med NSE 0.6876 / Mean NSE 0.6283),
adding clean single-variable architectural switches for systematic ablation and
scale-sensitivity analysis:
1. `use_met_lstm` (bool): toggles the 52-step coupled meteorological LSTM token on/off
   to isolate its exact contribution to L12 generalization and training runtime.
2. `use_backcast` (bool): enables N-HiTS-style coarse-to-fine endogenous residual
   backcast subtraction (each coarse scale reconstructs a smooth 52-week low-frequency
   backcast via deterministic linear upsampling and subtracts it before finer scales,
   preventing high-frequency weekly noise from contaminating L8-L12 forecasts).
3. `scales` (list[int]): exact divisors of `seq_len=52` in coarse-to-fine order, e.g.
   `[1]`, `[2, 1]`, `[4, 2, 1]` (maximal exact dyadic pyramid), or `[13, 4, 2, 1]`
   (adding the quarterly 13-week / WMO 3-month seasonal linear-trend scale with 1 knot
   at h=12 anchored at (h=0, delta=0)).
"""
import math

import torch
from torch import nn

from experiment.instance_norm.layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "hier_multiscale",
    "base": "experiment/storage_multiscale (12_planB_ms_hier: Val MSE 0.3512, Test Med NSE 0.6876)",
    "change": (
        "Modularize Plan B with configurable scales (supporting quarterly s=13 trend), "
        "optional coarse-to-fine endogenous backcast residual subtraction, and optional "
        "met_lstm switch for clean single-variable ablation and speedup"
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

    - If `scale >= pred_len` (e.g. quarterly scale s=13 for pred_len=12): K=1 single linear
      seasonal-trend knot at h=pred_len, so M[0, h-1] = h / pred_len.
    - Otherwise `pred_len` must be divisible by `scale`: K = pred_len // scale knots at
      weeks t_k = k * scale, linearly interpolated from (h=0, 0).
    """
    if scale >= pred_len:
        mat = torch.arange(1, pred_len + 1, dtype=torch.float32).unsqueeze(0) / float(pred_len)
        return mat

    if pred_len % scale != 0:
        raise ValueError(f"pred_len={pred_len} must be divisible by scale={scale} (or scale >= pred_len)")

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


def build_backcast_upsample_matrix(seq_len, scale):
    """Build deterministic piecewise-linear upsampling matrix (sub_len, seq_len) for backcast."""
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
            # Find segment centers[k] <= t <= centers[k + 1]
            k = int((t - centers[0]) // scale)
            k = min(max(k, 0), sub_len - 2)
            alpha = (t - centers[k]) / float(scale)
            mat[k, t] = 1.0 - alpha
            mat[k + 1, t] = alpha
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
        log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))
        mean_regime = torch.tanh(gwl_mean.squeeze(-1) / self.regime_scale)
        last_regime = torch.tanh(last_gwl_z.squeeze(-1) / self.regime_scale)
        feats = torch.cat([log_std, mean_regime, last_regime], dim=-1)
        return self.net(feats)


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


class HierHydroScaleBlock(nn.Module):
    """Single timescale branch with decoupled endogenous/exogenous paths and optional backcast."""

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
        use_met_lstm=False,
        emit_backcast=False,
    ):
        super().__init__()
        if seq_len % scale != 0:
            raise ValueError(f"seq_len={seq_len} must be divisible by scale={scale}")
        self.scale = scale
        self.sub_len = seq_len // scale
        self.num_knots = 1 if scale >= pred_len else (pred_len // scale)
        self.use_met_lstm = bool(use_met_lstm)
        self.emit_backcast = bool(emit_backcast)
        self.num_exog = met_dim + (1 if self.use_met_lstm else 0)
        self.d_model = d_model

        self.register_buffer("interp_mat", build_anchored_interp_matrix(pred_len, scale))
        if self.emit_backcast:
            self.register_buffer("bc_interp_mat", build_backcast_upsample_matrix(seq_len, scale))
        self.head_drop = nn.Dropout(dropout)

        # Endogenous scale-s branch
        self.gwl_scale_lin = nn.Linear(self.sub_len, d_model)
        self.gwl_scale_norm = nn.LayerNorm(d_model)
        self.gwl_scale_ffn = make_ffn(d_model, d_ff, dropout)
        self.gwl_scale_out = nn.LayerNorm(d_model)
        self.mem_knot_head = nn.Linear(d_model, self.num_knots)
        if self.emit_backcast:
            self.backcast_head = nn.Linear(d_model, self.sub_len)
            nn.init.normal_(self.backcast_head.weight, std=0.01)
            nn.init.zeros_(self.backcast_head.bias)

        # Exogenous scale-s branch: per-variable temporal kernels (15, sub_len, D)
        self.var_weight = nn.Parameter(torch.empty(met_dim, self.sub_len, d_model))
        self.var_bias = nn.Parameter(torch.zeros(met_dim, d_model))
        nn.init.kaiming_uniform_(self.var_weight, a=math.sqrt(5))
        self.scale_embed = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.scale_embed, std=0.02)

        # Dual exogenous retrieval:
        # (1) Well-state-gated signed water-balance channel mixer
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
        if self.scale == 1:
            return seq
        bsz, _, ch = seq.shape
        return seq.reshape(bsz, self.sub_len, self.scale, ch).mean(dim=2)

    def forward(self, met, gwl_res, met_lstm_seq, s_well, shared_synergy):
        met_s = self._causal_block_mean(met)       # (B, L_s, 15)
        gwl_s = self._causal_block_mean(gwl_res)   # (B, L_s, 1)

        # Endogenous scale-s forecast + optional smooth low-frequency backcast
        h_mem = self.gwl_scale_norm(self.gwl_scale_lin(gwl_s.squeeze(-1)) + s_well)
        h_mem = self.gwl_scale_out(h_mem + self.gwl_scale_ffn(h_mem))
        mem_knots = self.mem_knot_head(self.head_drop(h_mem))  # (B, K_s)
        delta_mem_s = torch.matmul(mem_knots, self.interp_mat)  # (B, 12)

        if self.emit_backcast:
            bc_coarse = self.backcast_head(h_mem)  # (B, L_s)
            bc_full = torch.matmul(bc_coarse, self.bc_interp_mat).unsqueeze(-1)  # (B, 52, 1)
            next_gwl_res = gwl_res - bc_full
        else:
            next_gwl_res = gwl_res

        # Exogenous scale-s variable-decoupled tokens + shared variate synergy
        var_tokens = torch.bmm(met_s.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        if self.use_met_lstm:
            met_seq_tok = met_lstm_seq[:, -self.scale :, :].mean(dim=1, keepdim=True)
            exog = torch.cat([var_tokens, met_seq_tok], dim=1) + self.scale_embed
        else:
            exog = var_tokens + self.scale_embed
        exog_tokens = shared_synergy(exog)  # (B, num_exog, D)

        # Path 1: Well-state-gated signed water-balance mixing
        v_gate = torch.sigmoid(self.var_gate(s_well)).unsqueeze(-1)
        gated_exog = exog_tokens * v_gate
        h_mix = self.signed_var_mix(gated_exog.transpose(1, 2)).transpose(1, 2)

        # Path 2: Knot-conditioned cross-variate attention
        q = self.q_norm(s_well.unsqueeze(1) + self.knot_embed)
        h_attn = self.cross_attn(q, exog_tokens)

        # Combine + FFN + Post-LN sensitivity gate -> knots -> linear interpolation
        h_forcing = h_attn + h_mix
        h_forcing = h_forcing + self.forcing_ffn(self.forcing_ffn_norm(h_forcing))
        h_forcing = self.forcing_out_norm(h_forcing)
        h_forcing = h_forcing * torch.sigmoid(self.sensitivity_gate(s_well)).unsqueeze(1)

        met_knots = (self.head_drop(h_forcing) * self.met_readout_w).sum(dim=-1) + self.met_readout_b
        delta_met_s = torch.matmul(met_knots, self.interp_mat)  # (B, 12)
        return delta_mem_s, delta_met_s, next_gwl_res


class HierMultiScaleNet(nn.Module):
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
        self.use_met_lstm = bool(getattr(config, "use_met_lstm", False))
        self.use_backcast = bool(getattr(config, "use_backcast", False))

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)

        # Shared Well-State & Storage-Regime Encoder s_well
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

        # Optional coupled meteorological LSTM
        if self.use_met_lstm:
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
        else:
            self.met_lstm = None
            self.met_lstm_proj = None

        # Shared variate synergy across scales
        self.shared_synergy = SharedVariateSynergy(self.d_model, self.n_heads, self.d_ff, config.dropout)

        # Coarse-to-fine scale blocks (last/finest block does not need a backcast head)
        num_scales = len(self.scales)
        self.scale_blocks = nn.ModuleList(
            [
                HierHydroScaleBlock(
                    seq_len=self.seq_len,
                    pred_len=self.pred_len,
                    scale=s,
                    met_dim=self.met_dim,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=config.dropout,
                    use_met_lstm=self.use_met_lstm,
                    emit_backcast=(self.use_backcast and idx < num_scales - 1),
                )
                for idx, s in enumerate(self.scales)
            ]
        )

        # Well-state-conditioned additive scale-horizon gates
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
        s_well = self.well_out_norm(s_well + self.well_ffn(s_well))

        # Optional coupled meteorological trajectory
        if self.use_met_lstm:
            met_out, _ = self.met_lstm(met)
            met_lstm_seq = self.met_lstm_proj(met_out)
        else:
            met_lstm_seq = None

        # Coarse-to-fine multi-scale decoupled prediction (with optional backcast subtraction)
        gwl_res = gwl_norm
        mem_comps = []
        met_comps = []
        for block in self.scale_blocks:
            d_mem_s, d_met_s, gwl_res = block(met, gwl_res, met_lstm_seq, s_well, self.shared_synergy)
            mem_comps.append(d_mem_s)
            met_comps.append(d_met_s)

        mem_stack = torch.stack(mem_comps, dim=1)  # (B, S, 12)
        met_stack = torch.stack(met_comps, dim=1)  # (B, S, 12)

        bsz = x.shape[0]
        num_scales = len(self.scales)
        g_mem = torch.sigmoid(self.mem_scale_gate(s_well)).view(bsz, num_scales, self.pred_len)
        g_met = torch.sigmoid(self.met_scale_gate(s_well)).view(bsz, num_scales, self.pred_len)

        delta_mem = (mem_stack * g_mem).sum(dim=1).unsqueeze(-1)
        delta_met = (met_stack * g_met).sum(dim=1).unsqueeze(-1)

        # Exact y_t anchored stock-flux scale-split reconstruction
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        return y_mem + delta_met


def build_model(config):
    return HierMultiScaleNet(config)
