import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from models.tcl_net import TCLNet
from utils.metrics import psnr, ssim
from utils.amp_utils import get_amp_scaler
from train.loss import CombinedLoss
import os
from tqdm import tqdm
import time

def train(model, train_loader, val_loader, device, epochs=32, save_path="/content/drive/MyDrive/dehazing_mini_project/tclnet_final.pth", use_amp=False):
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scaler = get_amp_scaler()
    criterion = CombinedLoss()

    best_ssim = 0.0

    # Resume logic
    if os.path.exists(save_path):
        print(f"✅ Resuming from checkpoint: {save_path}")
        model.load_state_dict(torch.load(save_path, map_location=device))

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        for hazy, clear in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            hazy, clear = hazy.to(device), clear.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(hazy)
                loss = criterion(output, clear)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        print(f"Epoch {epoch+1}: Train Loss = {running_loss/len(train_loader):.4f}")
        val_ssim = evaluate(model, val_loader, device)

        # Save best
        if val_ssim > best_ssim:
            best_ssim = val_ssim
            torch.save(model.state_dict(), save_path)
            print("✅ Best model saved with SSIM:", best_ssim)

        # Optional: save every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"checkpoint_epoch{epoch+1}.pth")

        end_time = time.time()
        print(f"⏱️ Epoch {epoch+1} completed in {(end_time - start_time)/60:.2f} minutes\n")


def evaluate(model, val_loader, device):
    model.eval()
    total_ssim = 0.0
    with torch.no_grad():
        for hazy, clear in val_loader:
            hazy, clear = hazy.to(device), clear.to(device)
            output = model(hazy)
            total_ssim += ssim(output, clear).item()
    avg_ssim = total_ssim / len(val_loader)
    print(f"Validation SSIM: {avg_ssim:.4f}")
    return avg_ssim
