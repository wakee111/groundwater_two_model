"""Extracted required components from https://github.com/Zaiwen/XLinear.
Git commit: 8398e656e945da84a79e8b2f64af8f3f68842e19
Source files: models/XLinear.py
Adaptation: extract original features=MS historical-exogenous branch unchanged; GWL is last variable; omit unused multivariate branch
Copyright (c) 2026 Zaiwen feng; MIT; see baseline/LICENSE for full applicable license text.
"""
import torch
from torch import nn

PROVENANCE = {'paper': 'https://doi.org/10.1609/aaai.v40i24.39121', 'repository': 'https://github.com/Zaiwen/XLinear', 'commit': '8398e656e945da84a79e8b2f64af8f3f68842e19', 'file': 'models/XLinear.py', 'adaptation': 'extract original features=MS historical-exogenous branch unchanged; GWL is last variable; omit unused multivariate branch', 'internal_normalization': 'original per-window per-variable normalization retained'}

PROVENANCE["arithmetic_note"] = "Replace in-place normalization division with identical out-of-place division so input gradients can be checked; no forward arithmetic or core mechanism changed."

class XLinear(nn.Module):

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.channel = configs.enc_in
        self.t_ff = configs.t_ff
        self.c_ff = configs.c_ff
        self.norm = configs.usenorm
        self.embed_dropout = configs.embed_dropout
        self.head_dropout = configs.head_dropout
        self.t_dropout = configs.t_dropout
        self.c_dropout = configs.c_dropout
        self.feature = configs.features
        self.backbone = Forcast_with_exogenous(self.seq_len, self.d_model, self.channel, self.t_ff, self.c_ff, self.t_dropout, self.c_dropout, self.embed_dropout)
        self.head = nn.Sequential(nn.Dropout(self.head_dropout), nn.Linear(2 * self.d_model, self.pred_len))

    def forcast_exogenous(self, x_enc):
        if self.norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-05)
            x_enc = x_enc / stdev  # Out-of-place equivalent: permit input-gradient verification.
        x_enc = x_enc.permute(0, 2, 1)
        en = self.backbone(x_enc)
        dec_out = self.head(en).permute(0, 2, 1)
        if self.norm:
            dec_out = dec_out * stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out

    def forward(self, x, well_ids=None):
        return self.forcast_exogenous(x)

class Forcast_with_exogenous(nn.Module):

    def __init__(self, seq_len, d_model, channel, t_ff, c_ff, t_dropout, c_dropout, embed_dropout):
        super().__init__()
        self.d_model = d_model
        self.channel = channel
        self.projection = nn.Sequential(nn.Linear(seq_len, d_model), nn.Dropout(embed_dropout))
        self.global_token = nn.Parameter(torch.ones([1, 1, d_model], dtype=torch.float))
        self.temproal = Gating_Block(2 * d_model, t_ff, t_dropout)
        self.cross = Gating_Block(channel, c_ff, c_dropout)

    def forward(self, x):
        b, _, _ = x.shape
        embed = self.projection(x)
        en = embed[:, -1:, :]
        ex = embed[:, :-1, :]
        glob = self.global_token.repeat([b, 1, 1])
        en_d = torch.concat([en, glob], dim=-1)
        en_atten = self.temproal(en_d)
        origin_atten = en_atten[:, :, :self.d_model]
        glob = en_atten[:, :, self.d_model:]
        ex_d = torch.concat([ex, glob], dim=1)
        ex_atten = self.cross(ex_d.permute(0, 2, 1))
        glob = ex_atten[:, :, -1:]
        en_data = torch.concat([origin_atten, glob.permute(0, 2, 1)], dim=-1)
        return en_data

class Gating_Block(nn.Module):

    def __init__(self, d_model, hf, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.weight = nn.Sequential(nn.Linear(d_model, hf), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hf, d_model), nn.Sigmoid())

    def forward(self, x):
        weight = self.weight(x)
        return x * weight
