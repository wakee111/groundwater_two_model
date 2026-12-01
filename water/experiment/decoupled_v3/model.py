"""VarDecoupledRevINLSTMv3: Stage 3 refined variable-decoupled endogenous/exogenous model.

Builds directly on the winning Stage 3 base (`experiment/decoupled_v2`, `12_scale_split`,
Test Joint-12 Med NSE 0.6790 / Val MSE 0.3611), applying three targeted Stage 3 refinements
while keeping a clean orthogonal interface for Stage 2 multi-scale lag upgrades:
1. Post-LN aquifer sensitivity gating: moves feature sensitivity gating AFTER
   `forcing_out_norm` (preventing LayerNorm from erasing well-regime amplitude attenuation)
   and adds an interpretable per-horizon forcing gate `g_h(h_gwl) in (0, 1)^12`.
2. Exogenous variate synergy + endogenous nonlinearity: adds 1 Pre-LN Self-Attention + FFN
   layer across the 16 exogenous tokens (computing effective recharge/evaporative stress
   interactions such as P - ET - runoff, P x soil_moist, T x snowpack before cross-attention)
   and 1 Pre-LN FFN on endogenous `h_gwl`.
3. Lead-conditioned multi-query cross-variate attention: upgrades the single shared query to
   12 lead-conditioned queries `Q_h = h_gwl + lead_embed[h]` (h=1..12) with per-horizon
   readout weights so short vs long horizons can select different driving variables.
"""
import math

import torch
from torch import nn

from experiment.instance_norm.layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "decoupled_v3",
    "base": "experiment/decoupled_v2 (12_scale_split)",
    "change": (
        "Post-LN sensitivity gating + per-horizon forcing gate, 1-layer Pre-LN exogenous "
        "variate self-attention/FFN + endogenous FFN, and 12 lead-conditioned multi-query "
        "cross-variate attention on top of WindowRevIN(mode='gwl') scale-split reconstruction"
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
        # query: (B, Q, D), kv: (B, M, D)
        bsz, q_len, _ = query.shape
        kv_len = kv.shape[1]

        q = self.q_proj(query).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, kv_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, Q, M)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v)  # (B, H, Q, head_dim)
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


class VarDecoupledRevINLSTMv3(nn.Module):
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

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)
        self.head_drop = nn.Dropout(config.dropout)

        # Branch A: Endogenous GWL memory (full 52w linear + GWL LSTM + log(gwl_std) + Pre-LN FFN)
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

        # Exogenous variate synergy layer (16 tokens interact before endogenous retrieval)
        self.exog_sa_norm = nn.LayerNorm(self.d_model)
        self.exog_self_attn = DeterministicMultiHeadAttention(self.d_model, self.n_heads, dropout=config.dropout)
        self.exog_ffn_norm = nn.LayerNorm(self.d_model)
        self.exog_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.exog_out_norm = nn.LayerNorm(self.d_model)

        # Lead-conditioned multi-query cross-variate interaction (12 queries -> 16 exogenous tokens)
        self.lead_embed = nn.Parameter(torch.empty(1, self.pred_len, self.d_model))
        nn.init.normal_(self.lead_embed, std=0.02)
        self.q_norm = nn.LayerNorm(self.d_model)
        self.cross_attn = DeterministicMultiHeadAttention(self.d_model, self.n_heads, dropout=config.dropout)
        self.forcing_ffn_norm = nn.LayerNorm(self.d_model)
        self.forcing_ffn = make_ffn(self.d_model, self.d_ff, config.dropout)
        self.forcing_out_norm = nn.LayerNorm(self.d_model)

        # Post-LN aquifer sensitivity gating (no subsequent LayerNorm erases attenuation)
        self.sensitivity_gate = nn.Linear(self.d_model, self.d_model)
        self.met_readout_w = nn.Parameter(torch.empty(1, self.pred_len, self.d_model))
        self.met_readout_b = nn.Parameter(torch.zeros(1, self.pred_len, 1))
        nn.init.kaiming_uniform_(self.met_readout_w, a=math.sqrt(5))
        self.horizon_gate = nn.Linear(self.d_model, self.pred_len)

    def forward(self, x):
        # x: (B, 52, 16); channels 0..14 are meteorological/land-surface, channel 15 is GWL.
        x_norm, gwl_mean, gwl_std = self.revin.normalize(x)
        met = x_norm[:, :, :-1]        # (B, 52, 15)
        gwl_norm = x_norm[:, :, -1:]   # (B, 52, 1)
        last_gwl_norm = gwl_norm[:, -1:, :]  # (B, 1, 1)

        # Branch A: Endogenous GWL memory with Pre-LN FFN
        h_gwl_lin = self.gwl_linear(gwl_norm.squeeze(-1))  # (B, D)
        gwl_out, _ = self.gwl_lstm(gwl_norm)
        h_gwl_seq = self.gwl_lstm_proj(gwl_out[:, -1, :])  # (B, D)
        log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))  # (B, 1)
        h_gwl = self.gwl_in_norm(h_gwl_lin + h_gwl_seq + self.std_proj(log_std))
        h_gwl = self.gwl_out_norm(h_gwl + self.gwl_ffn(h_gwl))  # (B, D)

        # Branch B: 15 variable-specific kernels + 1 coupled LSTM token + variate self-attention
        var_tokens = torch.bmm(met.permute(2, 0, 1), self.var_weight).permute(1, 0, 2) + self.var_bias
        met_out, _ = self.met_lstm(met)
        met_seq_token = self.met_lstm_proj(met_out[:, -1:, :])  # (B, 1, D)
        exog = torch.cat([var_tokens, met_seq_token], dim=1)    # (B, 16, D)

        exog_n = self.exog_sa_norm(exog)
        exog = exog + self.exog_self_attn(exog_n, exog_n)
        exog = exog + self.exog_ffn(self.exog_ffn_norm(exog))
        exog_tokens = self.exog_out_norm(exog)  # (B, 16, D)

        # Lead-conditioned cross-variate retrieval (12 horizon queries -> 16 exogenous tokens)
        q = self.q_norm(h_gwl.unsqueeze(1) + self.lead_embed)  # (B, 12, D)
        h_forcing = self.cross_attn(q, exog_tokens)            # (B, 12, D)
        h_forcing = h_forcing + self.forcing_ffn(self.forcing_ffn_norm(h_forcing))
        h_forcing = self.forcing_out_norm(h_forcing)           # (B, 12, D)

        # Post-LN sensitivity gating + per-horizon readout + per-horizon forcing gate
        h_forcing_gated = h_forcing * torch.sigmoid(self.sensitivity_gate(h_gwl)).unsqueeze(1)
        delta_met = (self.head_drop(h_forcing_gated) * self.met_readout_w).sum(dim=-1, keepdim=True) + self.met_readout_b
        delta_met = delta_met * torch.sigmoid(self.horizon_gate(h_gwl)).unsqueeze(-1)  # (B, 12, 1)

        # Scale-split anchored reconstruction
        delta_mem = self.mem_head(self.head_drop(h_gwl)).unsqueeze(-1)  # (B, 12, 1)
        y_mem = self.revin.denormalize(last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        return y_mem + delta_met


def build_model(config):
    return VarDecoupledRevINLSTMv3(config)
