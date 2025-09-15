import torch

def get_amp_scaler():
    return torch.cuda.amp.GradScaler()
