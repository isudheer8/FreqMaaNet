import torch
from models.tcl_net import TCLNet
from train.train import train
from dataset.prepare_reside import RESIDEDataset
from torch.utils.data import DataLoader
import os

def load_data():
    train_dataset = RESIDEDataset(
        hazy_dir="/content/drive/MyDrive/dehazing_mini_project/dataset/RESIDE/train/hazy",
        clear_dir="/content/drive/MyDrive/dehazing_mini_project/dataset/RESIDE/train/clear"
    )
    val_dataset = RESIDEDataset(
        hazy_dir="/content/drive/MyDrive/dehazing_mini_project/dataset/RESIDE/val/hazy",
        clear_dir="/content/drive/MyDrive/dehazing_mini_project/dataset/RESIDE/val/clear"
    )

    # You can increase batch size if T4 memory allows (e.g., 8 or 16)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)
    return train_loader, val_loader

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = TCLNet().to(device)

    train_loader, val_loader = load_data()

    train(
        model, 
        train_loader, 
        val_loader, 
        device, 
        epochs=32,  # 🔁 Full training
        save_path="/content/drive/MyDrive/dehazing_mini_project/tclnet_final.pth",
        use_amp=use_amp
    )
