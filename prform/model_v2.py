"""
PRFormNeXt — PRF prediction model v2.

ConvNeXt-style 1D backbone designed as a drop-in replacement for the SpliceAI-style
PRForm_* models in `model.py`. Same constructor signature, same input/output shape,
same receptive fields. Faster (depthwise + 1x1 expansion) and uses LayerNorm + GELU
for cleaner DeepLIFT / Integrated Gradients attribution than BatchNorm + ReLU.

Block:
    x -> DWConv1d(N, k=W, dilation=D, groups=N, padding=same)
      -> LayerNorm1d (over channels)
      -> PWConv1d(N -> 4N) -> GELU -> PWConv1d(4N -> N)
      -> LayerScale (per-channel learned scalar, init 1e-6)
      -> DropPath
      -> + skip

Each ConvNeXt block contributes one spatial conv (vs. two in SpliceAI's pre-activation
ResidualBlock), so we use 8 blocks per stage instead of 4 to preserve receptive fields:

    PRFormNeXt_10k   ->  RF 10001  (8 x [11,1] + 8 x [11,4] + 8 x [21,10] + 8 x [41,25])
    PRFormNeXt_2k    ->  RF  2001  (8 x [11,1] + 8 x [11,4] + 8 x [21,10])
    PRFormNeXt_400nt ->  RF   401  (8 x [11,1] + 8 x [11,4])
    PRFormNeXt_80nt  ->  RF    81  (8 x [11,1])

Constructor signature matches PRForm_*:
    Model(in_channels, mid_channels=32, out_channels=3, dropout=0.1)

Output is center-cropped by `crop = (RF - 1) // 2` to match the SpliceAI behavior.

Interpretability:
  Only conv, channel-wise LayerNorm, GELU, learned scalar (LayerScale), and add ops
  are present. DeepLIFT and Integrated Gradients (Captum) work without architectural
  changes; LayerNorm uses the standard non-linear-rule fallback in DeepLIFT.
"""

import torch
import torch.nn as nn


class LayerNorm1d(nn.Module):
    """Channel-axis LayerNorm for (B, C, L) tensors (channels-first, ConvNeXt style)."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).pow(2).mean(dim=1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[None, :, None] * x + self.bias[None, :, None]


class DropPath(nn.Module):
    """Per-sample stochastic depth (Huang et al., 2016). No-op when drop_prob == 0."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class ConvNeXt1D(nn.Module):
    """ConvNeXt-style 1D residual block. Depthwise W-tap conv followed by 1x1 inverted
    bottleneck (expand 4x, GELU, contract). LayerScale + DropPath on the residual."""

    def __init__(self, channels, kernel_size, dilation, drop_path=0.0,
                 expand=4, layer_scale_init=1e-6):
        super().__init__()
        self.dwconv = nn.Conv1d(
            channels, channels,
            kernel_size=kernel_size, dilation=dilation,
            padding="same", groups=channels,
        )
        self.norm = LayerNorm1d(channels)
        self.pwconv1 = nn.Conv1d(channels, expand * channels, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(expand * channels, channels, 1)
        if layer_scale_init > 0:
            self.gamma = nn.Parameter(layer_scale_init * torch.ones(channels))
        else:
            self.gamma = None
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma[None, :, None] * x
        x = self.drop_path(x)
        return residual + x


_STAGE_DEPTH = 8


def _build_stage(channels, kernel_size, dilation, drop_path_rates):
    return nn.Sequential(*[
        ConvNeXt1D(channels, kernel_size, dilation, drop_path=dpr)
        for dpr in drop_path_rates
    ])


class _PRFormNeXtBase(nn.Module):
    """Shared backbone: stem -> N stages with ConvNeXt blocks + per-stage 1x1 skips
    -> trunk + skip-pyramid sum -> 1x1 expand head -> 1x1 to out_channels -> center crop."""

    _stages: list  # [(kernel_size, dilation), ...]

    def __init__(self, in_channels=4, mid_channels=32, out_channels=3, dropout=0.1):
        super().__init__()

        total_blocks = _STAGE_DEPTH * len(self._stages)
        if total_blocks > 0 and dropout > 0:
            dp_rates = torch.linspace(0.0, float(dropout), total_blocks).tolist()
        else:
            dp_rates = [0.0] * total_blocks

        self.initial_conv = nn.Conv1d(in_channels, mid_channels, 1)

        self.skip_projs = nn.ModuleList()
        self.stages = nn.ModuleList()
        for i, (k, d) in enumerate(self._stages):
            self.skip_projs.append(nn.Conv1d(mid_channels, mid_channels, 1))
            stage_dp = dp_rates[i * _STAGE_DEPTH:(i + 1) * _STAGE_DEPTH]
            self.stages.append(_build_stage(mid_channels, k, d, stage_dp))

        self.head_proj = nn.Conv1d(mid_channels, 2 * mid_channels, 1)
        self.head_act = nn.GELU()
        self.head_drop = nn.Dropout(dropout)
        self.head_out = nn.Conv1d(2 * mid_channels, out_channels, 1)

        rf = 1
        for k, d in self._stages:
            rf += _STAGE_DEPTH * (k - 1) * d
        self.receptive_field = rf
        self.crop = (rf - 1) // 2

    def forward(self, x):
        x = self.initial_conv(x)
        skip = None
        for proj, stage in zip(self.skip_projs, self.stages):
            s = proj(x)
            skip = s if skip is None else skip + s
            x = stage(x)
        x = x + skip
        x = self.head_proj(x)
        x = self.head_act(x)
        x = self.head_drop(x)
        x = self.head_out(x)
        if x.size(2) > 2 * self.crop:
            x = x[:, :, self.crop:-self.crop]
        return x


class PRFormNeXt_10k(_PRFormNeXtBase):
    """ConvNeXt-style PRF model with 10k receptive field. Drop-in for PRForm_10k."""
    _stages = [(11, 1), (11, 4), (21, 10), (41, 25)]


class PRFormNeXt_2k(_PRFormNeXtBase):
    """ConvNeXt-style PRF model with 2k receptive field. Drop-in for PRForm_2k."""
    _stages = [(11, 1), (11, 4), (21, 10)]


class PRFormNeXt_400nt(_PRFormNeXtBase):
    """ConvNeXt-style PRF model with 400nt receptive field. Drop-in for PRForm_400nt."""
    _stages = [(11, 1), (11, 4)]


class PRFormNeXt_80nt(_PRFormNeXtBase):
    """ConvNeXt-style PRF model with 80nt receptive field. Drop-in for PRForm_80nt."""
    _stages = [(11, 1)]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = [
        (PRFormNeXt_10k,   5000, "10k",   10001),
        (PRFormNeXt_2k,    1000, "2k",     2001),
        (PRFormNeXt_400nt, 200,  "400nt",   401),
        (PRFormNeXt_80nt,  40,   "80nt",     81),
    ]

    for in_ch in [4, 6, 8]:
        for ModelClass, flank, name, expected_rf in variants:
            model = ModelClass(
                in_channels=in_ch, mid_channels=32, out_channels=3, dropout=0.1,
            ).to(device).eval()

            assert model.receptive_field == expected_rf, (
                f"{name}: expected RF {expected_rf}, got {model.receptive_field}"
            )

            block_len = 5000
            x = torch.randn(2, in_ch, block_len + 2 * flank, device=device)
            with torch.no_grad():
                y = model(x)
            assert y.shape == (2, 3, block_len), (
                f"{name} (in_channels={in_ch}): expected (2, 3, {block_len}), got {tuple(y.shape)}"
            )
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(
                f"PRFormNeXt_{name} (in_channels={in_ch}): "
                f"input {tuple(x.shape)} -> output {tuple(y.shape)} | "
                f"RF={model.receptive_field} | params={n_params:,}"
            )

    # Edge case: input = 2*flank+1 must produce output length 1.
    for ModelClass, flank, name, _ in variants:
        m = ModelClass(in_channels=4, mid_channels=16, out_channels=3, dropout=0.0).to(device).eval()
        x = torch.randn(1, 4, 2 * flank + 1, device=device)
        with torch.no_grad():
            y = m(x)
        assert y.shape == (1, 3, 1), f"{name}: expected (1, 3, 1), got {tuple(y.shape)}"

    print("All PRFormNeXt model tests passed!")
