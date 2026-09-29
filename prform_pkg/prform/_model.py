"""
PRForm architectures — 1D residual networks over one-hot nucleotides.

Vendored from the training repo (model.py). Output is 3-class logits per
nucleotide [no_PRF, dir-1, dir+1].

  PRForm_10k : receptive field 10001 (crop 5000) — the default bundled model.
  PRForm_2k  : receptive field  2001 (crop 1000) — the narrow-context model.

Both consume (block_len + 2*flank) input and emit block_len positions, so
they are interchangeable behind PRFormPredictor.
"""

import torch.nn as nn


class _ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, dropout=0.1):
        super().__init__()
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                               padding="same", dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                               padding="same", dilation=dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(out)))
        out = self.dropout(out)
        return x + out


class PRForm_10k(nn.Module):
    def __init__(self, in_channels=4, mid_channels=32, out_channels=3, dropout=0.1):
        super().__init__()
        self.initial_conv = nn.Conv1d(in_channels, mid_channels, 1)
        self.conv11_1 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.rb11_1 = nn.Sequential(
            *[_ResidualBlock(mid_channels, 11, 1, dropout) for _ in range(4)]
        )
        self.conv11_4 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.rb11_4 = nn.Sequential(
            *[_ResidualBlock(mid_channels, 11, 4, dropout) for _ in range(4)]
        )
        self.conv21_10 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.rb21_10 = nn.Sequential(
            *[_ResidualBlock(mid_channels, 21, 10, dropout) for _ in range(4)]
        )
        self.conv41_25 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.rb41_25 = nn.Sequential(
            *[_ResidualBlock(mid_channels, 41, 25, dropout) for _ in range(4)]
        )
        self.final_conv1 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.final_conv2 = nn.Conv1d(mid_channels, out_channels, 1)
        self.dropout = nn.Dropout(dropout)

        rf = 1 + 4 * 2 * (11 - 1) * 1 + 4 * 2 * (11 - 1) * 4 \
               + 4 * 2 * (21 - 1) * 10 + 4 * 2 * (41 - 1) * 25
        self.receptive_field = rf       # 10001
        self.crop = (rf - 1) // 2       # 5000

    def forward(self, x):
        x = self.initial_conv(x)
        skip = self.conv11_1(x)
        x = self.rb11_1(x)
        skip = skip + self.conv11_4(x)
        x = self.rb11_4(x)
        skip = skip + self.conv21_10(x)
        x = self.rb21_10(x)
        skip = skip + self.conv41_25(x)
        x = self.rb41_25(x)
        x = self.final_conv1(x) + skip
        x = self.dropout(x)
        x = self.final_conv2(x)
        if x.size(2) > 2 * self.crop:
            x = x[:, :, self.crop:-self.crop]
        return x


class PRForm_2k(nn.Module):
    """Receptive field 2001 — the same trunk as PRForm_10k without the
    dilation-25 stage, so context is +/-1000 instead of +/-5000."""

    def __init__(self, in_channels=4, mid_channels=32, out_channels=3, dropout=0.1):
        super().__init__()
        self.initial_conv = nn.Conv1d(in_channels, mid_channels, 1)
        self.conv11_1 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.rb11_1 = nn.Sequential(
            *[_ResidualBlock(mid_channels, 11, 1, dropout) for _ in range(4)]
        )
        self.conv11_4 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.rb11_4 = nn.Sequential(
            *[_ResidualBlock(mid_channels, 11, 4, dropout) for _ in range(4)]
        )
        self.conv21_10 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.rb21_10 = nn.Sequential(
            *[_ResidualBlock(mid_channels, 21, 10, dropout) for _ in range(4)]
        )
        self.final_conv1 = nn.Conv1d(mid_channels, mid_channels, 1)
        self.final_conv2 = nn.Conv1d(mid_channels, out_channels, 1)
        self.dropout = nn.Dropout(dropout)

        rf = 1 + 4 * 2 * (11 - 1) * 1 + 4 * 2 * (11 - 1) * 4 \
               + 4 * 2 * (21 - 1) * 10
        self.receptive_field = rf       # 2001
        self.crop = (rf - 1) // 2       # 1000

    def forward(self, x):
        x = self.initial_conv(x)
        skip = self.conv11_1(x)
        x = self.rb11_1(x)
        skip = skip + self.conv11_4(x)
        x = self.rb11_4(x)
        skip = skip + self.conv21_10(x)
        x = self.rb21_10(x)
        x = self.final_conv1(x) + skip
        x = self.dropout(x)
        x = self.final_conv2(x)
        if x.size(2) > 2 * self.crop:
            x = x[:, :, self.crop:-self.crop]
        return x
