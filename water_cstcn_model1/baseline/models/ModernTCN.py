"""Extracted required components from https://github.com/luodhhh/ModernTCN.
Paper: Donghao Luo and Xue Wang, "ModernTCN: A Modern Pure Convolution Structure
for General Time Series Analysis", ICLR 2024 Spotlight (https://openreview.net/forum?id=vpJMJerXHU).
Git commit: 56a9a2c018385cd5acef015378cae7f084d1b11c
Source files:
  - ModernTCN-Long-term-forecasting/models/ModernTCN.py
  - ModernTCN-Long-term-forecasting/models/ModernTCN_Layer.py
  - ModernTCN-Long-term-forecasting/layers/RevIN.py
Adaptation: retain exact single-stage ModernTCN backbone (RevIN + patch stem +
ReparamLargeKernelConv + BatchNorm1d + ConvFFN1 + ConvFFN2 + Flatten_Head) from
the official weather.sh configuration; omit unused multi-stage/FPN/time-encoding
submodules that are inactive when num_stage=1, use_multi_scale=False, te=None;
slice target GWL channel (last channel) after RevIN denormalization for MS forecasting.
Copyright (c) 2024 luodhhh; MIT; see baseline/LICENSE for full applicable license text.
"""
import torch
from torch import nn

PROVENANCE = {
    "paper": "https://openreview.net/forum?id=vpJMJerXHU",
    "repository": "https://github.com/luodhhh/ModernTCN",
    "commit": "56a9a2c018385cd5acef015378cae7f084d1b11c",
    "files": [
        "ModernTCN-Long-term-forecasting/models/ModernTCN.py",
        "ModernTCN-Long-term-forecasting/models/ModernTCN_Layer.py",
        "ModernTCN-Long-term-forecasting/layers/RevIN.py",
    ],
    "adaptation": (
        "Retain exact single-stage ModernTCN architecture (RevIN, patch Conv1d stem, "
        "ReparamLargeKernelConv, ConvFFN1, ConvFFN2, Flatten_Head) matching official weather.sh; "
        "omit inactive multi-stage/FPN/te_patch layers and slice target GWL channel (index -1) after RevIN denorm"
    ),
    "internal_normalization": "original RevIN (affine=True, subtract_last=False) across all 16 channels retained",
}


class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True, subtract_last=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x, mode: str):
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise NotImplementedError(mode)

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = (x - self.last) if self.subtract_last else (x - self.mean)
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        return (x + self.last) if self.subtract_last else (x + self.mean)


def conv_bn(in_channels, out_channels, kernel_size, stride, padding, groups, dilation=1, bias=False):
    if padding is None:
        padding = kernel_size // 2
    result = nn.Sequential()
    result.add_module(
        "conv",
        nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        ),
    )
    result.add_module("bn", nn.BatchNorm1d(out_channels))
    return result


class ReparamLargeKernelConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, small_kernel):
        super().__init__()
        self.kernel_size = kernel_size
        self.small_kernel = small_kernel
        padding = kernel_size // 2
        self.lkb_origin = conv_bn(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=1,
            groups=groups,
            bias=False,
        )
        if small_kernel is not None:
            assert small_kernel <= kernel_size, "small_kernel must be <= large kernel_size"
            self.small_conv = conv_bn(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=small_kernel,
                stride=stride,
                padding=small_kernel // 2,
                groups=groups,
                dilation=1,
                bias=False,
            )

    def forward(self, inputs):
        out = self.lkb_origin(inputs)
        if hasattr(self, "small_conv"):
            out = out + self.small_conv(inputs)
        return out


class Block(nn.Module):
    def __init__(self, large_size, small_size, dmodel, dff, nvars, drop=0.1):
        super().__init__()
        self.dw = ReparamLargeKernelConv(
            in_channels=nvars * dmodel,
            out_channels=nvars * dmodel,
            kernel_size=large_size,
            stride=1,
            groups=nvars * dmodel,
            small_kernel=small_size,
        )
        self.norm = nn.BatchNorm1d(dmodel)

        # ConvFFN1: feature-channel mixing per variable
        self.ffn1pw1 = nn.Conv1d(nvars * dmodel, nvars * dff, kernel_size=1, stride=1, padding=0, groups=nvars)
        self.ffn1act = nn.GELU()
        self.ffn1pw2 = nn.Conv1d(nvars * dff, nvars * dmodel, kernel_size=1, stride=1, padding=0, groups=nvars)
        self.ffn1drop1 = nn.Dropout(drop)
        self.ffn1drop2 = nn.Dropout(drop)

        # ConvFFN2: cross-variable mixing per feature channel
        self.ffn2pw1 = nn.Conv1d(nvars * dmodel, nvars * dff, kernel_size=1, stride=1, padding=0, groups=dmodel)
        self.ffn2act = nn.GELU()
        self.ffn2pw2 = nn.Conv1d(nvars * dff, nvars * dmodel, kernel_size=1, stride=1, padding=0, groups=dmodel)
        self.ffn2drop1 = nn.Dropout(drop)
        self.ffn2drop2 = nn.Dropout(drop)

    def forward(self, x):
        residual = x
        bsz, nvars, dmodel, n_patches = x.shape
        x = self.dw(x.reshape(bsz, nvars * dmodel, n_patches))
        x = self.norm(x.reshape(bsz * nvars, dmodel, n_patches)).reshape(bsz, nvars * dmodel, n_patches)

        x = self.ffn1drop1(self.ffn1pw1(x))
        x = self.ffn1act(x)
        x = self.ffn1drop2(self.ffn1pw2(x))
        x = x.reshape(bsz, nvars, dmodel, n_patches)

        x = x.permute(0, 2, 1, 3).reshape(bsz, dmodel * nvars, n_patches)
        x = self.ffn2drop1(self.ffn2pw1(x))
        x = self.ffn2act(x)
        x = self.ffn2drop2(self.ffn2pw2(x))
        x = x.reshape(bsz, dmodel, nvars, n_patches).permute(0, 2, 1, 3)
        return residual + x


class FlattenHead(nn.Module):
    def __init__(self, nf, target_window, head_dropout=0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        return self.dropout(self.linear(self.flatten(x)))


class ModernTCN(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.nvars = configs.enc_in
        self.patch_size = configs.patch_size
        self.patch_stride = configs.patch_stride
        self.d_model = configs.d_model
        self.ffn_ratio = configs.ffn_ratio
        self.d_ff = self.d_model * self.ffn_ratio
        self.e_layers = configs.e_layers
        self.large_size = configs.large_size
        self.small_size = configs.small_size
        self.revin = bool(configs.usenorm)

        if self.revin:
            self.revin_layer = RevIN(self.nvars, affine=True, subtract_last=False)

        self.stem = nn.Sequential(
            nn.Conv1d(1, self.d_model, kernel_size=self.patch_size, stride=self.patch_stride),
            nn.BatchNorm1d(self.d_model),
        )
        self.blocks = nn.ModuleList(
            [
                Block(
                    large_size=self.large_size,
                    small_size=self.small_size,
                    dmodel=self.d_model,
                    dff=self.d_ff,
                    nvars=self.nvars,
                    drop=configs.dropout,
                )
                for _ in range(self.e_layers)
            ]
        )

        patch_num = self.seq_len // self.patch_stride
        self.head = FlattenHead(self.d_model * patch_num, self.pred_len, head_dropout=configs.head_dropout)

    def forward(self, x, well_ids=None):
        if self.revin:
            x = self.revin_layer(x, "norm")
        # x: (B, L, M) -> (B, M, L)
        x = x.permute(0, 2, 1)
        bsz, nvars, seq_len = x.shape
        x = x.reshape(bsz * nvars, 1, seq_len)
        if self.patch_size != self.patch_stride:
            pad_len = self.patch_size - self.patch_stride
            x = torch.cat([x, x[:, :, -1:].repeat(1, 1, pad_len)], dim=-1)
        x = self.stem(x)
        _, d_model, n_patches = x.shape
        x = x.reshape(bsz, nvars, d_model, n_patches)
        for blk in self.blocks:
            x = blk(x)
        # (B, M, pred_len) -> (B, pred_len, M)
        out = self.head(x).permute(0, 2, 1)
        if self.revin:
            out = self.revin_layer(out, "denorm")
        # Target GWL is the last variable
        return out[:, :, -1:]
