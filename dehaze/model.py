"""
MicroDehazeNet - Lightweight real-time video dehazing model for Jetson
Based on gUNet-T architecture (arxiv:2209.11448) with SimpleGate from NAFNet (arxiv:2204.04676)
Target: <1M params, ~10 GMACs @512x512, 30fps on Jetson Orin

Architecture:
- 5-stage U-Net (not 7 to save compute)
- gConv blocks with DWConv k=5 + SimpleGate (no Sigmoid for INT8 friendliness)
- SK Fusion skip connections
- Global residual learning: output = input + model(input)
- BatchNorm (fuses into conv at inference for TensorRT)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGate(nn.Module):
    """From NAFNet: element-wise product of two halves. No nonlinear activation.
    Better for INT8 quantization on Jetson than Sigmoid gating."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class gConvBlock(nn.Module):
    """Gated convolution block inspired by gUNet (arxiv:2209.11448).
    Uses SimpleGate instead of Sigmoid for edge-friendliness.
    BN → PWConv (expand 2x) → DWConv(k=5) → SimpleGate → PWConv (project back) + residual
    """
    def __init__(self, channels, dw_kernel=5):
        super().__init__()
        expanded = channels * 2
        self.norm = nn.BatchNorm2d(channels)
        self.pw_expand = nn.Conv2d(channels, expanded, 1)
        self.dw_conv = nn.Conv2d(expanded, expanded, dw_kernel,
                                  padding=dw_kernel // 2, groups=expanded)
        self.gate = SimpleGate()  # halves channels: expanded -> channels
        self.pw_project = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.pw_expand(x)
        x = self.dw_conv(x)
        x = self.gate(x)
        x = self.pw_project(x)
        return x + residual


class SKFusion(nn.Module):
    """Selective Kernel Fusion from gUNet for skip connections.
    Adaptively weights skip vs. decoder features."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, mid, 1)
        self.fc2 = nn.Conv2d(mid, channels * 2, 1)

    def forward(self, skip, decoder):
        combined = skip + decoder
        attn = self.gap(combined)
        attn = F.relu(self.fc1(attn))
        attn = self.fc2(attn)  # [B, 2C, 1, 1]
        a, b = attn.chunk(2, dim=1)
        weights = torch.softmax(torch.stack([a, b], dim=0), dim=0)
        return weights[0] * skip + weights[1] * decoder


class DownSample(nn.Module):
    """Strided conv for spatial downsampling + channel expansion."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class UpSample(nn.Module):
    """Pixel shuffle upsampling (avoids checkerboard artifacts from deconv)."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c * 4, 1)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x):
        return self.ps(self.conv(x))


class MicroDehazeNet(nn.Module):
    """
    Lightweight dehazing U-Net for real-time Jetson deployment.

    Architecture:
        Encoder: 3→N→2N→4N→8N (4 stages)
        Bottleneck: 8N (2 blocks)
        Decoder: 8N→4N→2N→N→3 (4 stages)
        SK Fusion at each skip connection

    Default config (N=16, blocks_per_stage=2):
        ~0.35M params, ~2.5 GMACs @512x512

    Larger config (N=24, blocks_per_stage=2):
        ~0.78M params, ~5.5 GMACs @512x512
    """
    def __init__(self, base_channels=24, num_blocks=2, in_channels=3):
        super().__init__()
        N = base_channels
        channels = [N, 2*N, 4*N, 8*N]  # 24, 48, 96, 192

        # Input projection
        self.input_proj = nn.Conv2d(in_channels, N, 3, padding=1)

        # Encoder stages
        self.enc_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        for i in range(len(channels) - 1):
            stage = nn.Sequential(*[gConvBlock(channels[i]) for _ in range(num_blocks)])
            self.enc_blocks.append(stage)
            self.downsamplers.append(DownSample(channels[i], channels[i+1]))

        # Bottleneck
        self.bottleneck = nn.Sequential(
            *[gConvBlock(channels[-1]) for _ in range(num_blocks * 2)]
        )

        # Decoder stages
        self.dec_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        self.sk_fusions = nn.ModuleList()
        for i in range(len(channels) - 2, -1, -1):
            self.upsamplers.append(UpSample(channels[i+1], channels[i]))
            self.sk_fusions.append(SKFusion(channels[i]))
            stage = nn.Sequential(*[gConvBlock(channels[i]) for _ in range(num_blocks)])
            self.dec_blocks.append(stage)

        # Output projection
        self.output_proj = nn.Conv2d(N, in_channels, 3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Args:
            x: hazy image [B, 3, H, W]
        Returns:
            dehazed image [B, 3, H, W] (global residual: x + residual)
        """
        # Input
        feat = self.input_proj(x)

        # Encoder
        skips = []
        for enc, down in zip(self.enc_blocks, self.downsamplers):
            feat = enc(feat)
            skips.append(feat)
            feat = down(feat)

        # Bottleneck
        feat = self.bottleneck(feat)

        # Decoder with SK fusion
        for up, sk, dec, skip in zip(
            self.upsamplers, self.sk_fusions, self.dec_blocks, reversed(skips)
        ):
            feat = up(feat)
            feat = sk(skip, feat)
            feat = dec(feat)

        # Output with global residual
        residual = self.output_proj(feat)
        return x + residual


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_flops(model, input_size=(1, 3, 512, 512)):
    """Rough FLOPs estimation via thop if available, else manual."""
    try:
        from thop import profile
        x = torch.randn(input_size)
        flops, params = profile(model, inputs=(x,), verbose=False)
        return flops, params
    except ImportError:
        return None, count_params(model)


if __name__ == "__main__":
    # Test model
    model = MicroDehazeNet(base_channels=24, num_blocks=2)
    print(f"Parameters: {count_params(model):,}")
    
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    
    # Test smaller config
    model_small = MicroDehazeNet(base_channels=16, num_blocks=2)
    print(f"\nSmall config params: {count_params(model_small):,}")
    
    # Try to estimate FLOPs
    flops_info = estimate_flops(model)
    if flops_info[0]:
        print(f"GMACs @512x512: {flops_info[0]/1e9:.2f}")
