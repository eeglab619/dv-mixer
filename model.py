"""DV-Mixer for zero-calibration cross-subject SSVEP decoding.

Example: model = build_model(time_points=250)
         logits = model(time_view, spectral_view)
         loss = classification_loss(logits, labels)
The input views and zero-based target indices are returned by benchmark.py.
"""
import torch
from torch import nn


class ChannelAttention(nn.Module):
    """SE-style channel attention."""
    def __init__(self, n_channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_channels, n_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(n_channels // reduction, n_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        channel_stats = x.mean(dim=-1)
        weights = self.fc(channel_stats)
        weights = weights.unsqueeze(-1)
        return x * weights


class MultiScaleConv(nn.Module):
    """Multi-scale Conv1d with parallel branches (kernel_size, //2, //4)."""
    def __init__(self, token_num, token_dim, kernel_sizes, dropout):
        super().__init__()
        self.target_len = token_dim
        self.conv_layers = nn.ModuleList()
        for k in kernel_sizes:
            self.conv_layers.append(nn.ModuleDict({
                'conv': nn.Conv1d(token_num, token_num, kernel_size=k, padding=k // 2, groups=1),
                'norm': nn.LayerNorm(token_dim),
                'act': nn.GELU(),
                'drop': nn.Dropout(dropout),
            }))

    def forward(self, x):
        out = 0
        for layer in self.conv_layers:
            branch_out = layer['conv'](x)
            if branch_out.shape[-1] != self.target_len:
                branch_out = branch_out[..., :self.target_len]
            branch_out = layer['norm'](branch_out)
            branch_out = layer['act'](branch_out)
            branch_out = layer['drop'](branch_out)
            out = out + branch_out
        return out


class TimeMixing(nn.Module):
    """Time-mixing MLP (across token dimension)."""
    def __init__(self, token_num, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(token_num, token_num),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x_t = x.transpose(1, 2)
        x_t = self.net(x_t)
        return x_t.transpose(1, 2)


class FeatureMixing(nn.Module):
    """Feature-mixing MLP (across feature dimension)."""
    def __init__(self, token_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class MixerBlock(nn.Module):
    """Multi-scale conv + time-mixing + feature-mixing, each residual."""
    def __init__(self, token_num, token_dim, kernel_size, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(token_dim)
        kernel_sizes = [kernel_size, kernel_size // 2, kernel_size // 4]
        self.attn = MultiScaleConv(token_num, token_dim, kernel_sizes, dropout)
        self.time_mix = TimeMixing(token_num, dropout)
        self.feature_mix = FeatureMixing(token_dim, dropout)
        self.norm2 = nn.LayerNorm(token_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.time_mix(x)
        x = x + self.feature_mix(self.norm2(x))
        return x


class AttentionPool(nn.Module):
    """Attention-based pooling over tokens."""
    def __init__(self, token_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(token_dim, token_dim // 4),
            nn.Tanh(),
            nn.Linear(token_dim // 4, 1),
        )

    def forward(self, x):
        weights = self.attn(x)
        weights = torch.softmax(weights, dim=1)
        return (x * weights).sum(dim=1)


class DVMixer(nn.Module):
    """Dual-branch (time + Laplacian complex-spectrum) SSVEP classifier."""

    def __init__(self, depth=2, kernel_size=31, chs_num=9, class_num=40, dropout=0.3,
                 time_points=250, frequency_components=560):
        super().__init__()
        token_num = chs_num * 2
        self.time_dim = time_points
        self.freq_dim = frequency_components

        self.channel_attn = ChannelAttention(chs_num)

        self.to_patch_embedding_time = nn.Sequential(
            nn.Conv1d(chs_num, token_num, 1, padding=0, groups=1),
            nn.LayerNorm(self.time_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.transformer_time = nn.ModuleList([
            MixerBlock(token_num, self.time_dim, kernel_size, dropout)
            for _ in range(depth)
        ])

        self.to_patch_embedding_freq = nn.Sequential(
            nn.Conv1d(chs_num, token_num, 1, padding=0, groups=1),
            nn.LayerNorm(self.freq_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.transformer_freq = nn.ModuleList([
            MixerBlock(token_num, self.freq_dim, kernel_size, dropout)
            for _ in range(depth)
        ])

        # Fusion: project time branch to freq dimension, concatenate, then mix again
        self.time_proj = nn.Linear(self.time_dim, self.freq_dim)
        pool_dim = self.freq_dim * 2
        self.transformer_fusion = nn.ModuleList([
            MixerBlock(token_num, pool_dim, kernel_size, dropout)
            for _ in range(depth)
        ])

        self.attn_pool = AttentionPool(pool_dim)
        self.mlp_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pool_dim, class_num * 6),
            nn.LayerNorm(class_num * 6),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(class_num * 6, class_num)
        )

        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)

    def forward(self, x_time, x_freq):
        """
        Parameters
        ----------
        x_time : torch.Tensor, shape (B, C, T)
        x_freq : torch.Tensor, shape (B, C, F)

        Returns
        -------
        logits : torch.Tensor, shape (B, num_classes)
        """
        x_time = self.channel_attn(x_time)
        x_time = self.to_patch_embedding_time(x_time)
        for block in self.transformer_time:
            x_time = block(x_time)

        x_freq = self.to_patch_embedding_freq(x_freq)
        for block in self.transformer_freq:
            x_freq = block(x_freq)

        x_time_proj = self.time_proj(x_time)
        x_fused = torch.cat([x_time_proj, x_freq], dim=2)
        for block in self.transformer_fusion:
            x_fused = block(x_fused)

        x_pooled = self.attn_pool(x_fused)
        return self.mlp_head(x_pooled)


def build_model(*, time_points=250, num_channels=9, num_classes=40, depth=2,
                kernel_size=31, dropout=0.3, frequency_components=560):
    """Build a decoder for one observation length (samples at 250 Hz).

    Paper configuration: 2C tokens, 31/15/7 convolution widths and 0.3 dropout.
    The recovered implementation stacks two Mix Blocks in each of the temporal,
    spectral, and joint stages. Each window length requires matching weights.
    """
    return DVMixer(depth=depth, kernel_size=kernel_size, chs_num=num_channels,
                   class_num=num_classes, dropout=dropout, time_points=time_points,
                   frequency_components=frequency_components)


def classification_loss(logits, targets, *, label_smoothing=0.0):
    """Mean cross-entropy on raw logits and zero-based integer class labels.

    Plain cross-entropy is the manuscript default. Set label_smoothing=0.03
    to use the loss configuration of the archived V3 trainer.
    """
    return nn.functional.cross_entropy(logits, targets, label_smoothing=label_smoothing)
