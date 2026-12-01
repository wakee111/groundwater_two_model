"""Extracted required components from https://github.com/thuml/Time-Series-Library.
Git commit: 4e938a1767106324dd753b2a44832bf870a0252e
Source files: models/iTransformer.py
Adaptation: original inverted variable attention, no time marks; select last GWL output and train only its 12-week loss
Copyright (c) 2021 THUML @ Tsinghua University; MIT; see baseline/LICENSE for full applicable license text.
"""
import torch
from torch import nn
from baseline.layers.encoder import Encoder, EncoderLayer
from baseline.layers.attention import FullAttention, AttentionLayer
from baseline.layers.embedding import PatchEmbedding, DataEmbedding_inverted

PROVENANCE = {'paper': 'https://arxiv.org/abs/2310.06625', 'repository': 'https://github.com/thuml/Time-Series-Library', 'commit': '4e938a1767106324dd753b2a44832bf870a0252e', 'file': 'models/iTransformer.py', 'adaptation': 'original inverted variable attention, no time marks; select last GWL output and train only its 12-week loss', 'internal_normalization': 'per-window per-variable mean/std, epsilon=1e-5, retained'}

PROVENANCE["arithmetic_note"] = "Replace in-place normalization division with identical out-of-place division so input gradients can be checked; no forward arithmetic or core mechanism changed."

class iTransformer(nn.Module):

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.encoder = Encoder([EncoderLayer(AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False), configs.d_model, configs.n_heads), configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation) for l in range(configs.e_layers)], norm_layer=torch.nn.LayerNorm(configs.d_model))
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-05)
        x_enc = x_enc / stdev  # Out-of-place equivalent: permit input-gradient verification.
        _, _, N = x_enc.shape
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out

    def forward(self, x, well_ids=None):
        return self.forecast(x, None, None, None)[:, :, -1:]
