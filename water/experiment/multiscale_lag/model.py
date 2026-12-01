"""Stage 2: Adaptive Multi-Scale Meteorological Lag built on the winning Stage 3 base (12_v3_d192).

Retains the exact winning Stage 3 backbone (`experiment/decoupled_v3`, `12_v3_d192`,
Test Joint-12 Med NSE 0.6847) and unlocks the full 52-week meteorological forcing
sequence (`met` + full `H_met[:, 0:52, :]`) via two hydrologically grounded lag routes
selected by `--model-kwargs '{"lag_mode": "gamma_irf"|"wmo_ms"}'`:

1. `gamma_irf` (Zero hard-coded cutoffs; Besbes & de Marsily 1984; von Asmuth et al. 2002;
   Collenteur et al. 2019 Pastas):
   Endogenous state `h_gwl` + lead embedding `e_h` dynamically predict continuous Gamma
   (Pearson Type III) impulse response parameters (alpha >= 1, beta > 0) and routing weights
   across M=4 parallel paths (2 fast, 2 slow), convolving causal lag kernels over all 52 weeks.
2. `wmo_ms` (WMO-No. 1090 standard timescales; Svoboda et al. 2012; Bloomfield & Marchant 2013):
   Aggregates the 52-week forcing trajectory over the 4 canonical WMO SPI timescales
   {4, 13, 26, 52} weeks (1, 3, 6, 12 months) and routes them per well and per horizon.

Both routes pair fast paths with full 12-week resolution readouts and slow paths with
deterministic 4-knot linear hierarchical interpolation (N-HiTS inspired) to suppress
L10-L12 high-frequency overfitting, with LayerNorm strictly before routing/gating.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from experiment.decoupled_v3.model import DeterministicMultiHeadAttention, make_ffn
from experiment.instance_norm.layers.revin import WindowRevIN

WMO_SCALES = (4, 13, 26, 52)  # 1, 3, 6, 12 months (WMO-No. 1090 SPI User Guide)

PROVENANCE = {
    "experiment": "multiscale_lag",
    "base": "experiment/decoupled_v3 (12_v3_d192, d_model=192)",
    "change": (
        "Add Stage 2 adaptive multi-scale meteorological lag branch over full 52-week "
        "forcing + LSTM hidden sequence H_met (continuous well-conditioned Gamma-IRF vs "
        "WMO {4,13,26,52}-week routing) with fast full-res + slow 4-knot linear readout"
    ),
    "inputs": "16 pure dynamic channels (no well_id, no static features, no handcrafted features)",
}


def build_linear_interp_basis(n_knots, pred_len):
    """Exact piecewise-linear interpolation matrix (n_knots, pred_len) for deterministic GEMM."""
    u = torch.linspace(0.0, float(n_knots - 1), pred_len)
    basis = torch.zeros(n_knots, pred_len, dtype=torch.float32)
    for h in range(pred_len):
        i0 = int(torch.floor(u[h]).item())
        i1 = min(i0 + 1, n_knots - 1)
        t = float(u[h].item() - i0)
        basis[i0, h] += 1.0 - t
        basis[i1, h] += t
    return basis


def build_wmo_causal_kernels(seq_len, scales=WMO_SCALES):
    """Exact causal averaging kernels (len(scales), seq_len) for WMO standard timescales."""
    kernels = torch.zeros(len(scales), seq_len, dtype=torch.float32)
    for idx, k in enumerate(scales):
        if k > seq_len or k < 1:
            raise ValueError(f"Invalid WMO scale {k} for seq_len={seq_len}")
        kernels[idx, seq_len - k :] = 1.0 / float(k)
    return kernels


class AdaptiveMultiScaleLagModel(nn.Module):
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
        self.lag_mode = getattr(config, "lag_mode", "gamma_irf")
        self.n_lag_paths = 4  # 2 fast + 2 slow
        self.n_slow_knots = int(getattr(config, "n_slow_knots", 4))
        if self.lag_mode not in ("gamma_irf", "wmo_ms"):
            raise ValueError(f"Unsupported lag_mode: {self.lag_mode}")

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)
        self.head_drop = nn.Dropout(config.dropout)

        # --- Stage 3 Winning Backbone (identical to 12_v3_d192) ---
        # Branch A: Endogenous GWL memory
        self.gwl_linear = nn.Linear(self.seq_len, self.d_model)
        self.gwl_lstm = nn.LSTM(
            input_size=1,
            hidden_size=self.gwl_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.gwl_lstm_proj = nn.Linear(self.gwl_hidden, self.d_model)
        self.std_proj = nn.Linear(1, self.d_model)
        self.gwl_in_norm = nn.LayerNorm(self.d_model)
        self.gwl_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.gwl_out_norm = nn.LayerNorm(self.d_model)
        self.mem_head = nn.Linear(self.d_model, self.pred_len)

        # Branch B (Variable dimension): 15 per-variable kernels + coupled met LSTM + variate synergy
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

        self.exog_sa_norm = nn.LayerNorm(self.d_model)
        self.exog_self_attn = DeterministicMultiHeadAttention(self.d_model, self.n_heads, dropout=config.dropout)
        self.exog_ffn_norm = nn.LayerNorm(self.d_model)
        self.exog_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.exog_out_norm = nn.LayerNorm(self.d_model)

        self.lead_embed = nn.Parameter(torch.empty(1, self.pred_len, self.d_model))
        nn.init.normal_(self.lead_embed, std=0.02)
        self.q_norm = nn.LayerNorm(self.d_model)
        self.cross_attn = DeterministicMultiHeadAttention(self.d_model, self.n_heads, dropout=config.dropout)
        self.forcing_ffn_norm = nn.LayerNorm(self.d_model)
        self.forcing_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.forcing_out_norm = nn.LayerNorm(self.d_model)

        self.sensitivity_gate = nn.Linear(self.d_model, self.d_model)
        self.met_readout_w = nn.Parameter(torch.empty(1, self.pred_len, self.d_model))
        self.met_readout_b = nn.Parameter(torch.zeros(1, self.pred_len, 1))
        nn.init.kaiming_uniform_(self.met_readout_w, a=math.sqrt(5))
        self.horizon_gate = nn.Linear(self.d_model, self.pred_len)

        # --- Stage 2 Adaptive Multi-Scale Meteorological Lag Branch ---
        # Unlocks full 52-week forcing + H_met[:, 0:52, :] sequence
        self.lag_met_proj = nn.Linear(self.met_dim, self.d_model)
        self.lag_seq_norm = nn.LayerNorm(self.d_model)
        self.lag_feat_norm = nn.LayerNorm(self.d_model)
        self.lag_sensitivity_gate = nn.Linear(self.d_model, self.d_model)

        # Deterministic 4-knot linear interpolation basis for slow-scale smooth readout
        self.register_buffer("interp_basis", build_linear_interp_basis(self.n_slow_knots, self.pred_len))

        router_hidden = self.d_model // 2
        if self.lag_mode == "gamma_irf":
            # Causal lag steps dt = [51, 50, ..., 1, 0] so index 51 is forecast origin (dt=0)
            lag_dt = torch.arange(self.seq_len - 1, -1, -1, dtype=torch.float32).view(1, 1, 1, self.seq_len)
            self.register_buffer("lag_dt", lag_dt)
            self.register_buffer("log_lag_dt", torch.log(lag_dt + 1.0))

            self.gamma_param_net = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, router_hidden),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(router_hidden, 3 * self.n_lag_paths),
            )
            # Softplus-space initial biases spanning fast immediate decay to slow delayed peak
            # Path 0..1 (fast): alpha~1.05..1.3, beta~2..6w; Path 2..3 (slow): alpha~1.6..2.2, beta~14..32w
            self.alpha_bias = nn.Parameter(torch.tensor([-3.0, -1.0, -0.4, 0.3], dtype=torch.float32))
            self.beta_bias = nn.Parameter(torch.tensor([1.5, 5.5, 13.5, 31.5], dtype=torch.float32))
        else:
            self.register_buffer("wmo_kernel", build_wmo_causal_kernels(self.seq_len, WMO_SCALES))
            self.wmo_scale_proj = nn.Parameter(torch.empty(self.n_lag_paths, self.d_model, self.d_model))
            self.wmo_scale_bias = nn.Parameter(torch.zeros(self.n_lag_paths, self.d_model))
            nn.init.kaiming_uniform_(self.wmo_scale_proj, a=math.sqrt(5))
            self.wmo_router = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, router_hidden),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(router_hidden, self.n_lag_paths),
            )

        # Frequency-matched readouts: fast paths -> full 12 steps, slow paths -> 4 smooth knots
        self.lag_fast_w = nn.Parameter(torch.empty(1, self.pred_len, self.d_model))
        self.lag_fast_b = nn.Parameter(torch.zeros(1, self.pred_len, 1))
        nn.init.kaiming_uniform_(self.lag_fast_w, a=math.sqrt(5))
        self.lag_slow_knots = nn.Linear(self.d_model, self.n_slow_knots)

    def _compute_stage2_lag(self, met, h_met_seq, h_gwl):
        # met: (B, 52, 15), h_met_seq: (B, 52, D), h_gwl: (B, D)
        bsz = met.shape[0]
        seq_feat = self.lag_seq_norm(self.lag_met_proj(met) + h_met_seq)  # (B, 52, D)
        q_ctx = h_gwl.unsqueeze(1) + self.lead_embed  # (B, 12, D)

        if self.lag_mode == "gamma_irf":
            raw = self.gamma_param_net(q_ctx)  # (B, 12, 3*M)
            raw_alpha, raw_beta, route_logits = raw.chunk(3, dim=-1)  # each (B, 12, M)
            alpha = 1.0 + F.softplus(raw_alpha + self.alpha_bias.view(1, 1, -1))
            beta = 0.5 + F.softplus(raw_beta + self.beta_bias.view(1, 1, -1))
            route_w = torch.softmax(route_logits, dim=-1)  # (B, 12, M)

            # Log-space continuous Gamma (Pearson Type III) kernel over 52 causal weeks
            log_k = (alpha.unsqueeze(-1) - 1.0) * self.log_lag_dt - self.lag_dt / beta.unsqueeze(-1)
            kernel = torch.softmax(log_k, dim=-1)  # (B, 12, M, 52)
            lag_feats = torch.bmm(
                kernel.view(bsz, self.pred_len * self.n_lag_paths, self.seq_len),
                seq_feat,
            ).view(bsz, self.pred_len, self.n_lag_paths, self.d_model)
        else:
            # WMO-No. 1090 standard {4, 13, 26, 52}-week causal aggregation
            pooled = torch.matmul(self.wmo_kernel, seq_feat)  # (B, 4, D)
            # Per-scale deterministic batched linear transform: (4, B, D) @ (4, D, D) -> (B, 4, D)
            scaled = torch.bmm(pooled.permute(1, 0, 2), self.wmo_scale_proj).permute(1, 0, 2) + self.wmo_scale_bias
            lag_feats = scaled.unsqueeze(1).expand(bsz, self.pred_len, self.n_lag_paths, self.d_model)
            route_w = torch.softmax(self.wmo_router(q_ctx), dim=-1)  # (B, 12, 4)

        # Normalize BEFORE weighting by router and aquifer sensitivity gate (never erase gates!)
        lag_feats = self.lag_feat_norm(lag_feats)  # (B, 12, 4, D)
        lag_gate = torch.sigmoid(self.lag_sensitivity_gate(h_gwl))  # (B, D)

        # Fast paths (indices 0, 1) -> full 12-week resolution readout
        w_fast = route_w[:, :, :2].unsqueeze(-1)  # (B, 12, 2, 1)
        h_fast = (w_fast * lag_feats[:, :, :2, :]).sum(dim=2) * lag_gate.unsqueeze(1)  # (B, 12, D)
        delta_fast = (self.head_drop(h_fast) * self.lag_fast_w).sum(dim=-1, keepdim=True) + self.lag_fast_b

        # Slow paths (indices 2, 3) -> 4-knot smooth linear interpolation across 12 weeks
        w_slow = route_w[:, :, 2:].unsqueeze(-1)  # (B, 12, 2, 1)
        h_slow = (w_slow * lag_feats[:, :, 2:, :]).sum(dim=2).mean(dim=1) * lag_gate  # (B, D)
        knots = self.lag_slow_knots(self.head_drop(h_slow))  # (B, 4)
        delta_slow = torch.matmul(knots, self.interp_basis).unsqueeze(-1)  # (B, 12, 1)

        return delta_fast + delta_slow

    def forward(self, x):
        # x: (B, 52, 16); channels 0..14 are meteorological/land-surface, channel 15 is GWL.
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met = x_norm[:, :, :-1]        # (B, 52, 15)
        gwl_norm = x_norm[:, :, -1:]   # (B, 52, 1)
        last_gwl_norm = gwl_norm[:, -1:, :]  # (B, 1, 1)

        # Branch A: Endogenous GWL memory
        h_gwl_lin = self.gwl_linear(gwl_norm.squeeze(-1))
        gwl_out, _ = self.gwl_lstm(gwl_norm)
        h_gwl_seq = self.gwl_lstm_proj(gwl_out[:, -1, :])
        log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))
        h_gwl = self.gwl_in_norm(h_gwl_lin + h_gwl_seq + self.std_proj(log_std))
        h_gwl = self.gwl_out_norm(h_gwl + self.gwl_ffn(h_gwl))  # (B, D)

        # Branch B (Stage 3 variable dimension): 15 variable kernels + coupled met LSTM + variate synergy
        var_tokens = torch.bmm(met.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        met_out, _ = self.met_lstm(met)
        h_met_seq = self.met_lstm_proj(met_out)  # (B, 52, D)
        exog = torch.cat([var_tokens, h_met_seq[:, -1:, :]], dim=1)  # (B, 16, D)

        exog_n = self.exog_sa_norm(exog)
        exog = exog + self.exog_self_attn(exog_n, exog_n)
        exog = exog + self.exog_ffn(self.exog_ffn_norm(exog))
        exog_tokens = self.exog_out_norm(exog)

        q = self.q_norm(h_gwl.unsqueeze(1) + self.lead_embed)  # (B, 12, D)
        h_var = self.cross_attn(q, exog_tokens)
        h_var = h_var + self.forcing_ffn(self.forcing_ffn_norm(h_var))
        h_var = self.forcing_out_norm(h_var)
        h_var_gated = h_var * torch.sigmoid(self.sensitivity_gate(h_gwl)).unsqueeze(1)
        delta_var = (self.head_drop(h_var_gated) * self.met_readout_w).sum(dim=-1, keepdim=True) + self.met_readout_b

        # Branch C (Stage 2 timescale dimension): adaptive multi-scale lag over full 52 weeks
        delta_lag = self._compute_stage2_lag(met, h_met_seq, h_gwl)  # (B, 12, 1)

        # Combine variable-dimension + timescale-dimension exogenous forcing with per-horizon gate
        delta_met = (delta_var + delta_lag) * torch.sigmoid(self.horizon_gate(h_gwl)).unsqueeze(-1)

        # Scale-split anchored reconstruction
        delta_mem = self.mem_head(self.head_drop(h_gwl)).unsqueeze(-1)
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        return y_mem + delta_met


def build_model(config):
    return AdaptiveMultiScaleLagModel(config)
