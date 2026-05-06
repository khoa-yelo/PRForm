"""
PRFormNeXt — PRF prediction model v2 (revised).

Drop-in replacement for PRForm_* in model.py. Same constructor signature,
same input/output shape, same receptive fields.

Improvements over the original ConvNeXt-style v1:

  Normalization
    GroupNorm(groups=8) replaces per-position LayerNorm. With batch_size~32-64
    and mid_channels=32, LayerNorm over 32 channels gives noisy gradient
    statistics (~32 values per statistic). GroupNorm normalizes over
    (channels/8, L) — orders of magnitude more values per statistic.

  Gating (GLU bottleneck)
    The GELU inverted bottleneck is replaced with a Gated Linear Unit:
      PWConv(C -> 8C) -> split (4C gate, 4C value) -> sigmoid(gate)*value
      -> PWConv(4C -> C)
    Explicit multiplicative gating improves gradient flow and is used in
    modern LLMs (PaLM, LLaMA). Interpretable: IG integrates through both
    sigmoid and the elementwise multiply; DeepLIFT uses the RevealCancel
    rule for the product. The bounded sigmoid gate [0,1] has a clear
    per-channel meaning in attribution: how much each feature is "opened."

  Squeeze-and-Excitation channel attention
    After each bottleneck, a lightweight SE block globally pools the
    sequence, learns per-channel importance weights via a small FC
    bottleneck (reduction 4), and applies sigmoid gates. The SE gate
    is directly interpretable: IG/DeepLIFT attributions through it show
    which channels the model emphasizes globally for each input sequence.

  LayerScale init 1e-6 -> 1e-2
    The 1e-6 init was designed for 300-epoch ImageNet training. With
    50-epoch genomics runs and small batch sizes, residual blocks barely
    contribute before training ends. 1e-2 lets blocks meaningfully
    influence the output from early epochs.

  Standard Dropout instead of DropPath
    DropPath drops entire residual paths. With dropout=0.1-0.4 on a
    linear schedule, later blocks are killed 10-40% of the time and are
    near-zero due to LayerScale — a double penalty. Standard Dropout on
    the residual output is far less destructive for genomics datasets.

  Hybrid full / depthwise spatial conv
    Local stages (dilation 1, 4) use full Conv1d (groups=1): spatial and
    cross-channel interactions are coupled in one op, which is important
    for nucleotide-level motif detection (specific A/C/G/T patterns at
    specific relative offsets require joint spatial+channel reasoning).
    Long-range stages (dilation >= 10) keep depthwise Conv1d for
    efficiency — at these scales the role is capturing distant context
    rather than fine-grained local motif structure.

Block:
    x -> Conv1d(N, k=W, dilation=D, groups=N or 1)
      -> GroupNorm(groups=8)
      -> PWConv1d(N -> 8N) -> split (4N gate, 4N value)
      -> sigmoid(gate) * value                            [GLU gate]
      -> PWConv1d(4N -> N)
      -> SE channel attention (global avg -> /4 -> x4 -> sigmoid -> scale)
      -> LayerScale (per-channel learned scalar, init 1e-2)
      -> Dropout
      -> + skip

Receptive fields (8 blocks per stage, one spatial conv per block):
    PRFormNeXt_10k   -> RF 10001  (8x[11,1] + 8x[11,4] + 8x[21,10] + 8x[41,25])
    PRFormNeXt_2k    -> RF  2001  (8x[11,1] + 8x[11,4] + 8x[21,10])
    PRFormNeXt_400nt -> RF   401  (8x[11,1] + 8x[11,4])
    PRFormNeXt_80nt  -> RF    81  (8x[11,1])

Interpretability:
    All operations are differentiable. DeepLIFT and IntegratedGradients
    (Captum) work without architectural modifications:
      - GroupNorm: linear approximation fallback (same as LayerNorm)
      - GLU sigmoid gate: RevealCancel rule for the elementwise product
      - SE sigmoid gate: RevealCancel rule; gate values are directly inspectable
      - Conv, Add, Dropout: standard linear/passthrough rules
"""

import torch
import torch.nn as nn


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for (B, C, L) tensors.

    Global-average-pools the sequence, passes through a small FC bottleneck
    (reduction r), and sigmoid-gates each channel. The sigmoid output is
    directly interpretable as per-channel global importance.
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, mid, 1),
            nn.ReLU(),
            nn.Conv1d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = x.mean(dim=2, keepdim=True)   # (B, C, 1) — global avg pool over sequence
        return x * self.fc(w)


class ConvNeXt1D(nn.Module):
    """ConvNeXt-style 1D block with GLU gating, GroupNorm, and SE attention.

    Args:
        channels: number of feature channels.
        kernel_size: spatial kernel width.
        dilation: dilation for the spatial conv.
        dropout: Dropout rate on the residual branch before the skip add.
        expand: channel expansion factor in the GLU bottleneck. After gating,
            the intermediate has expand*channels features before contracting.
            pwconv1 projects to 2*expand*channels to accommodate gating.
        layer_scale_init: initial value for the per-channel LayerScale parameter.
        depthwise: if True, use depthwise spatial conv (groups=channels);
            if False, use full Conv1d (groups=1).
        se_reduction: channel reduction factor for the SE bottleneck.
    """

    def __init__(self, channels, kernel_size, dilation, dropout=0.0,
                 expand=4, layer_scale_init=1e-2, depthwise=True, se_reduction=4):
        super().__init__()
        groups = channels if depthwise else 1
        self.conv = nn.Conv1d(
            channels, channels,
            kernel_size=kernel_size, dilation=dilation,
            padding="same", groups=groups,
        )
        # GroupNorm: normalizes over (C/num_groups, L) per sample element.
        # With channels=32 and groups=8, each group covers 4 channels over
        # the full sequence — far more stable than per-position 32-channel LN.
        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        # GLU bottleneck: project to 2*expand*C, split to (gate, value) each expand*C
        self.pwconv1 = nn.Conv1d(channels, 2 * expand * channels, 1)
        self.pwconv2 = nn.Conv1d(expand * channels, channels, 1)
        self.se = SEBlock1D(channels, reduction=se_reduction)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(channels))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.conv(x)
        x = self.norm(x)
        # GLU: sigmoid-gate the value half of the projected features
        x = self.pwconv1(x)
        gate, value = x.chunk(2, dim=1)
        x = torch.sigmoid(gate) * value
        x = self.pwconv2(x)
        # SE channel attention
        x = self.se(x)
        # LayerScale + dropout on residual branch before skip add
        x = self.gamma[None, :, None] * x
        x = self.dropout(x)
        return residual + x


_STAGE_DEPTH = 8


def _build_stage(channels, kernel_size, dilation, drop_rates, depthwise=True):
    return nn.Sequential(*[
        ConvNeXt1D(channels, kernel_size, dilation, dropout=dr, depthwise=depthwise)
        for dr in drop_rates
    ])


class _PRFormNeXtBase(nn.Module):
    """Shared backbone: stem -> N stages with GLU ConvNeXt blocks + per-stage 1x1 skips
    -> trunk + skip-pyramid sum -> expand head -> out_channels -> center crop.

    Stages with dilation < 10 use full Conv1d; stages with dilation >= 10 use
    depthwise Conv1d (see module docstring for rationale).
    """

    _stages: list  # [(kernel_size, dilation), ...]

    def __init__(self, in_channels=4, mid_channels=32, out_channels=3, dropout=0.1):
        super().__init__()

        total_blocks = _STAGE_DEPTH * len(self._stages)
        dp_rates = (
            torch.linspace(0.0, float(dropout), total_blocks).tolist()
            if total_blocks > 0 and dropout > 0
            else [0.0] * total_blocks
        )

        self.initial_conv = nn.Conv1d(in_channels, mid_channels, 1)

        self.skip_projs = nn.ModuleList()
        self.stages = nn.ModuleList()
        for i, (k, d) in enumerate(self._stages):
            self.skip_projs.append(nn.Conv1d(mid_channels, mid_channels, 1))
            stage_dp = dp_rates[i * _STAGE_DEPTH:(i + 1) * _STAGE_DEPTH]
            use_depthwise = (d >= 10)
            self.stages.append(_build_stage(mid_channels, k, d, stage_dp, depthwise=use_depthwise))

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

    # Edge case: minimum-length input (2*flank+1) must produce output length 1.
    for ModelClass, flank, name, _ in variants:
        m = ModelClass(in_channels=4, mid_channels=16, out_channels=3, dropout=0.0).to(device).eval()
        x = torch.randn(1, 4, 2 * flank + 1, device=device)
        with torch.no_grad():
            y = m(x)
        assert y.shape == (1, 3, 1), f"{name}: expected (1, 3, 1), got {tuple(y.shape)}"

    print("All PRFormNeXt model tests passed!")
