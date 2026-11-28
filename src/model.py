from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        frequencies = torch.exp(-torch.log(torch.tensor(10000.0, device=t.device)) * torch.arange(half, device=t.device) / max(half - 1, 1))
        angles = t.float()[:, None] * frequencies[None, :]
        return self.net(torch.cat([angles.sin(), angles.cos()], dim=1))


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(temb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SmallUNet(nn.Module):
    """Compact UNet with an explicit encoder cache for inference experiments."""
    def __init__(self, base_channels: int = 64, time_emb_dim: int = 256):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.time = TimeEmbedding(time_emb_dim)
        self.in_conv = nn.Conv2d(3, c1, 3, padding=1)
        self.enc1 = ResBlock(c1, c1, time_emb_dim)
        self.down1 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)
        self.enc2 = ResBlock(c2, c2, time_emb_dim)
        self.down2 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)
        self.enc3 = ResBlock(c3, c3, time_emb_dim)
        self.mid = ResBlock(c3, c3, time_emb_dim)
        self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.dec2 = ResBlock(c2 + c2, c2, time_emb_dim)
        self.up1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.dec1 = ResBlock(c1 + c1, c1, time_emb_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, 3, 3, padding=1))

    def encode(self, x: torch.Tensor, t: torch.Tensor):
        temb = self.time(t)
        h1 = self.enc1(self.in_conv(x), temb)
        h2 = self.enc2(self.down1(h1), temb)
        mid = self.mid(self.enc3(self.down2(h2), temb), temb)
        return h1, h2, mid

    def decode(self, features, temb: torch.Tensor):
        h1, h2, mid = features
        x = self.up2(mid)
        x = self.dec2(torch.cat([x, h2], dim=1), temb)
        x = self.up1(x)
        x = self.dec1(torch.cat([x, h1], dim=1), temb)
        return self.out(x)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cached_features=None):
        temb = self.time(t)
        features = cached_features if cached_features is not None else self.encode(x, t)
        return self.decode(features, temb), features
