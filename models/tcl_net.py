import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBNReLU, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class HLFPE(nn.Module):
    def __init__(self, in_channels):
        super(HLFPE, self).__init__()
        self.low_freq = ConvBNReLU(in_channels, in_channels, kernel_size=3, padding=1)
        self.high_freq = ConvBNReLU(in_channels, in_channels, kernel_size=1, padding=0)

    def forward(self, x):
        original_size = x.shape[2:]

        low = self.low_freq(F.avg_pool2d(x, kernel_size=2))
        low = F.interpolate(low, size=original_size, mode='bilinear', align_corners=False)

        high_residual = x - F.interpolate(F.avg_pool2d(x, 2), size=original_size, mode='bilinear', align_corners=False)
        high = self.high_freq(high_residual)

        # Ensure both tensors match the input size
        low = F.interpolate(low, size=original_size, mode='bilinear', align_corners=False)
        high = F.interpolate(high, size=original_size, mode='bilinear', align_corners=False)

        # Debug (optional)
        # print(f"[DEBUG] low: {low.shape}, high: {high.shape}, x: {x.shape}")

        return low + high

class HLFPF(nn.Module):
    def __init__(self, in_channels):
        super(HLFPF, self).__init__()
        self.fuse = ConvBNReLU(in_channels, in_channels)

    def forward(self, x):
        return self.fuse(x)

class MAA(nn.Module):
    def __init__(self, in_channels):
        super(MAA, self).__init__()
        self.conv = ConvBNReLU(in_channels, in_channels)

    def forward(self, x):
        return self.conv(x)

class TCLNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, base_channels=32):
        super(TCLNet, self).__init__()
        self.enc1 = ConvBNReLU(in_channels, base_channels)
        self.hlfpe = HLFPE(base_channels)
        self.hlfpf = HLFPF(base_channels)
        self.maa = MAA(base_channels)
        self.final = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.enc1(x)
        x = self.hlfpe(x)
        x = self.hlfpf(x)
        x = self.maa(x)
        return self.final(x)
