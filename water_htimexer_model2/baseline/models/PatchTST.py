"""Extracted required components from https://github.com/thuml/Time-Series-Library.
Git commit: 4e938a1767106324dd753b2a44832bf870a0252e
Source files: models/PatchTST.py
Adaptation: multivariate-to-GWL adaptation: original channel-independent patch Transformer and shared temporal head, then a learned 16-to-1 linear channel fusion after internal de-normalization; only GWL loss
Copyright (c) 2021 THUML @ Tsinghua University; MIT; see baseline/LICENSE for full applicable license text.
"""
import torch
from torch import nn
from baseline.layers.encoder import Encoder, EncoderLayer
from baseline.layers.attention import FullAttention, AttentionLayer
from baseline.layers.embedding import PatchEmbedding, DataEmbedding_inverted

PROVENANCE = {'paper': 'https://arxiv.org/abs/2211.14730', 'repository': 'https://github.com/thuml/Time-Series-Library', 'commit': '4e938a1767106324dd753b2a44832bf870a0252e', 'file': 'models/PatchTST.py', 'adaptation': 'multivariate-to-GWL adaptation: original channel-independent patch Transformer and shared temporal head, then a learned 16-to-1 linear channel fusion after internal de-normalization; only GWL loss', 'internal_normalization': 'per-window per-variable mean/std, epsilon=1e-5, retained'}

class Transpose(nn.Module):

    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = (dims, contiguous)

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)

class FlattenHead(nn.Module):

    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

PROVENANCE["arithmetic_note"] = "Replace in-place normalization division with identical out-of-place division so input gradients can be checked; no forward arithmetic or core mechanism changed."

class PatchTST(nn.Module):

    def __init__(self, configs, patch_len=16, stride=8):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        padding = stride
        self.patch_embedding = PatchEmbedding(configs.d_model, patch_len, stride, padding, configs.dropout)
        self.encoder = Encoder([EncoderLayer(AttentionLayer(FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False), configs.d_model, configs.n_heads), configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation) for l in range(configs.e_layers)], norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2)))
        self.head_nf = configs.d_model * int((configs.seq_len - patch_len) / stride + 2)
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.dropout)
        self.channel_fusion = nn.Linear(configs.enc_in, 1)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-05)
        x_enc = x_enc / stdev  # Out-of-place equivalent: permit input-gradient verification.
        x_enc = x_enc.permute(0, 2, 1)
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out, attns = self.encoder(enc_out)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)
        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out

    def forward(self, x, well_ids=None):
        return self.channel_fusion(self.forecast(x, None, None, None))
