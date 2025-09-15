
import torch.nn as nn
from utils.metrics import ssim

class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, output, target):
        return self.l1(output, target) + (1 - ssim(output, target))
