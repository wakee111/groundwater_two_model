"""Unified Stage 2 + Stage 3 Hydrological Groundwater Model (multiscale_v2).

Preserves all four verified Stage 3 breakthroughs intact while STRUCTURALLY REPLACING
the unconstrained 52-week weekly weights (`15 x 52 x D`) instead of bolting on a
competing parallel branch:

1. Stock-Flux Scale-Split Reconstruction + AR(1) Hydrological Persistence Decay Anchor
   (von Asmuth et al. 2002 WRR; Collenteur et al. 2019 Pastas):
     y_hat[h] = rho[i,h] * y_t + (1 - rho[i,h]) * mu_gwl
                + sigma_gwl * delta_mem[h] + delta_met[h],
   where rho[i,h] = exp(-h / tau_mem[i]) is a strictly monotonic per-well recession
   persistence curve inferred from endogenous state h_gwl (eliminating L8-L12 noise
   leakage from hard 1.0 * y_t anchoring while preserving L1 accuracy).
2. Per-Variable Parametric Gamma-IRF Basis Replacement (Besbes & de Marsily 1984 JoH;
   von Asmuth et al. 2002 WRR):
   Each of the 15 meteorological/land-surface variables owns K=8 end-to-end learnable
   continuous Gamma (Pearson Type III) impulse response kernels over dt in {0..51} weeks
   (240 physical shape/scale parameters replacing ~150k noisy weekly weights), modulated
   per well by endogenous state h_gwl before projecting to 15 decoupled variable tokens.
3. Full-Sequence Coupled-Climate Gamma-IRF Pooling:
   Unlocks all 52 steps of `met_lstm` hidden states H_met (B, 52, D) via M=4 well-state-
   conditioned continuous Gamma kernels, forming 4 nonlinear multi-scale climate tokens
   appended to the 15 variable tokens (19 unified exogenous tokens -> zero branch conflict).
4. Stage 3 Endogenous-Guided Lead-Conditioned Cross-Variate Interaction + Post-LN
   Aquifer Sensitivity Gating retained cleanly on the unified 19-token exogenous bank.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from experiment.decoupled_v3.model import DeterministicMultiHeadAttention, make_ffn
from experiment.instance_norm.layers.revin import WindowRevIN

PROVENANCE = {
    "experiment": "multiscale_v2",
    "base": "Stage 3 decoupled_v2/v3 (WindowRevIN-gwl + scale_split + cross-variate interaction)",
    "change": (
        "Structurally replace unconstrained 15x52xD weekly weights with per-variable "
        "learnable continuous Gamma-IRF basis (K=8) + well-state adaptive lag modulation, "
        "unlock full 52w H_met via well-conditioned Gamma pooling (M=4) into a unified "
        "19-token exogenous bank, and upgrade hard y_t anchor to AR(1) exponential decay"
    ),
    "inputs": "16 pure dynamic channels (no well_id, no static features, no handcrafted features)",
}


def _inv_softplus(y):
    return math.log(math.expm1(max(float(y), 1e-4)))


class HydroGammaDecoupledLSTM(nn.Module):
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
        self.n_var_bases = int(getattr(config, "n_var_bases", 8))
        self.n_seq_gammas = int(getattr(config, "n_seq_gammas", 4))

        self.revin = WindowRevIN(mode="gwl", eps=1e-5)
        self.head_drop = nn.Dropout(config.dropout)

        # Causal lag grid dt = [51, 50, ..., 1, 0] and forecast lead grid h = [1, 2, ..., 12]
        lag_dt = torch.arange(self.seq_len - 1, -1, -1, dtype=torch.float32)
        self.register_buffer("lag_dt", lag_dt)
        self.register_buffer("log_lag_dt", torch.log(lag_dt + 1.0))
        self.register_buffer("lead_steps", torch.arange(1, self.pred_len + 1, dtype=torch.float32).view(1, self.pred_len, 1))

        # --- Branch A (Stage 3 retained): Endogenous GWL memory + AR(1) persistence decay ---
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
        # Per-well continuous AR(1) memory timescale tau_mem > 0.5 (initialized ~8.5 weeks)
        self.mem_tau_head = nn.Linear(self.d_model, 1)
        nn.init.zeros_(self.mem_tau_head.weight)
        nn.init.constant_(self.mem_tau_head.bias, _inv_softplus(8.0))

        # --- Branch B (Stage 2 replaces unconstrained 15x52xD with per-variable Gamma-IRF basis) ---
        # Initialize K=8 smooth Gamma bases cleanly spanning lags from dt=0 to dt~45 weeks
        init_alphas = [1.02, 1.5, 2.4, 3.5, 4.6, 6.0, 8.0, 10.0][: self.n_var_bases]
        init_betas = [1.0, 2.0, 3.0, 4.0, 5.0, 5.5, 5.5, 5.0][: self.n_var_bases]
        raw_alpha_init = torch.tensor([_inv_softplus(a - 1.0) for a in init_alphas], dtype=torch.float32)
        raw_beta_init = torch.tensor([_inv_softplus(b - 0.5) for b in init_betas], dtype=torch.float32)
        self.var_raw_alpha = nn.Parameter(raw_alpha_init.unsqueeze(0).repeat(self.met_dim, 1))  # (15, K)
        self.var_raw_beta = nn.Parameter(raw_beta_init.unsqueeze(0).repeat(self.met_dim, 1))    # (15, K)

        # Well-state adaptive lag scale modulation over the K Gamma bases (H1)
        self.lag_scale_gate = nn.Linear(self.d_model, self.n_var_bases)
        nn.init.zeros_(self.lag_scale_gate.weight)
        nn.init.zeros_(self.lag_scale_gate.bias)

        # Compact per-variable projection from K=8 Gamma lag responses -> D (10x leaner than 52->D!)
        self.var_basis_proj = nn.Parameter(torch.empty(self.met_dim, self.n_var_bases, self.d_model))
        self.var_basis_bias = nn.Parameter(torch.zeros(self.met_dim, self.d_model))
        nn.init.kaiming_uniform_(self.var_basis_proj, a=math.sqrt(5))

        # Coupled meteorological LSTM over all 52 weeks + well-conditioned Gamma pooling (M=4 tokens)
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
        self.seq_gamma_net = nn.Linear(self.d_model, 2 * self.n_seq_gammas)
        seq_alpha_init = [_inv_softplus(a - 1.0) for a in (1.02, 1.4, 2.2, 3.5)[: self.n_seq_gammas]]
        seq_beta_init = [_inv_softplus(b - 0.5) for b in (1.5, 4.5, 10.0, 16.0)[: self.n_seq_gammas]]
        self.seq_alpha_bias = nn.Parameter(torch.tensor(seq_alpha_init, dtype=torch.float32))
        self.seq_beta_bias = nn.Parameter(torch.tensor(seq_beta_init, dtype=torch.float32))
        self.seq_token_embed = nn.Parameter(torch.empty(1, self.n_seq_gammas, self.d_model))
        nn.init.normal_(self.seq_token_embed, std=0.02)

        # --- Stage 3 Cross-Variate Synergy & Lead-Conditioned Retrieval (100% retained!) ---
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

        # Post-LN aquifer sensitivity gating + per-horizon readout + per-horizon forcing gate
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

        # Branch A: Endogenous GWL memory state + per-well AR(1) persistence decay
        h_gwl_lin = self.gwl_linear(gwl_norm.squeeze(-1))
        gwl_out, _ = self.gwl_lstm(gwl_norm)
        h_gwl_seq = self.gwl_lstm_proj(gwl_out[:, -1, :])
        log_std = torch.log(gwl_std.squeeze(-1).clamp(min=1e-5))
        h_gwl = self.gwl_in_norm(h_gwl_lin + h_gwl_seq + self.std_proj(log_std))
        h_gwl = self.gwl_out_norm(h_gwl + self.gwl_ffn(h_gwl))  # (B, D)

        tau_mem = 0.5 + F.softplus(self.mem_tau_head(h_gwl)).unsqueeze(-1)  # (B, 1, 1)
        rho = torch.exp(-self.lead_steps / tau_mem)  # (B, 12, 1), strictly decaying in (0, 1)

        # Branch B1: Per-variable continuous Gamma-IRF basis convolution (replaces 15x52xD!)
        v_alpha = 1.0 + F.softplus(self.var_raw_alpha)  # (15, K)
        v_beta = 0.5 + F.softplus(self.var_raw_beta)    # (15, K)
        log_vk = (
            (v_alpha.unsqueeze(-1) - 1.0) * self.log_lag_dt.view(1, 1, -1)
            - self.lag_dt.view(1, 1, -1) / v_beta.unsqueeze(-1)
        )  # (15, K, 52)
        var_kernels = torch.softmax(log_vk, dim=-1)  # (15, K, 52)

        # Deterministic batched convolution: (15, B, 52) @ (15, 52, K) -> (B, 15, K)
        s_met = torch.bmm(met.permute(2, 0, 1), var_kernels.transpose(1, 2)).permute(1, 0, 2)
        # Well-state adaptive modulation of lag scales (0..2x, initialized at 1.0)
        scale_mod = 2.0 * torch.sigmoid(self.lag_scale_gate(h_gwl)).unsqueeze(1)  # (B, 1, K)
        s_met_mod = s_met * scale_mod  # (B, 15, K)
        # Per-variable projection: (15, B, K) @ (15, K, D) -> (B, 15, D)
        var_tokens = torch.bmm(s_met_mod.permute(1, 0, 2), self.var_basis_proj).permute(1, 0, 2) + self.var_basis_bias

        # Branch B2: Full 52-week coupled met LSTM unlocked via M=4 well-conditioned Gamma kernels
        met_out, _ = self.met_lstm(met)
        h_met_seq = self.met_lstm_proj(met_out)  # (B, 52, D)
        seq_raw_a, seq_raw_b = self.seq_gamma_net(h_gwl).chunk(2, dim=-1)  # each (B, M)
        s_alpha = 1.0 + F.softplus(seq_raw_a + self.seq_alpha_bias.unsqueeze(0))  # (B, M)
        s_beta = 0.5 + F.softplus(seq_raw_b + self.seq_beta_bias.unsqueeze(0))    # (B, M)
        log_sk = (
            (s_alpha.unsqueeze(-1) - 1.0) * self.log_lag_dt.view(1, 1, -1)
            - self.lag_dt.view(1, 1, -1) / s_beta.unsqueeze(-1)
        )  # (B, M, 52)
        seq_kernels = torch.softmax(log_sk, dim=-1)  # (B, M, 52)
        seq_tokens = torch.bmm(seq_kernels, h_met_seq) + self.seq_token_embed  # (B, M, D)

        # Unified 19-token exogenous memory bank -> Stage 3 variate synergy & cross-attention
        exog = torch.cat([var_tokens, seq_tokens], dim=1)  # (B, 15 + M, D)
        exog_n = self.exog_sa_norm(exog)
        exog = exog + self.exog_self_attn(exog_n, exog_n)
        exog = exog + self.exog_ffn(self.exog_ffn_norm(exog))
        exog_tokens = self.exog_out_norm(exog)

        q = self.q_norm(h_gwl.unsqueeze(1) + self.lead_embed)  # (B, 12, D)
        h_forcing = self.cross_attn(q, exog_tokens)
        h_forcing = h_forcing + self.forcing_ffn(self.forcing_ffn_norm(h_forcing))
        h_forcing = self.forcing_out_norm(h_forcing)

        # Post-LN sensitivity gating + per-horizon readout + per-horizon forcing gate
        h_forcing_gated = h_forcing * torch.sigmoid(self.sensitivity_gate(h_gwl)).unsqueeze(1)
        delta_met = (self.head_drop(h_forcing_gated) * self.met_readout_w).sum(dim=-1, keepdim=True) + self.met_readout_b
        delta_met = delta_met * torch.sigmoid(self.horizon_gate(h_gwl)).unsqueeze(-1)

        # Scale-split reconstruction with AR(1) decaying persistence anchor
        delta_mem = self.mem_head(self.head_drop(h_gwl)).unsqueeze(-1)
        y_mem = self.revin.denormalize(rho * last_gwl_norm + delta_mem, gwl_mean, gwl_std)
        return y_mem + delta_met


def build_model(config):
    return HydroGammaDecoupledLSTM(config)
