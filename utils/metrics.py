import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def psnr(pred, target):
    pred = pred.clamp(0, 1).cpu().numpy()
    target = target.clamp(0, 1).cpu().numpy()
    psnr_val = 0.0
    for i in range(pred.shape[0]):
        psnr_val += peak_signal_noise_ratio(target[i].transpose(1,2,0), pred[i].transpose(1,2,0), data_range=1.0)
    return psnr_val / pred.shape[0]

def ssim(pred, target):
    pred = pred.clamp(0, 1).detach().cpu().numpy()
    target = target.clamp(0, 1).detach().cpu().numpy()
    ssim_val = 0.0
    for i in range(pred.shape[0]):
        ssim_val += structural_similarity(
            target[i].transpose(1,2,0),
            pred[i].transpose(1,2,0),
            data_range=1.0,
            channel_axis=-1
        )
    return torch.tensor(ssim_val / pred.shape[0])
