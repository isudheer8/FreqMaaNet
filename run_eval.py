import torch
from models.tcl_net import TCLNet
from dataset.prepare_reside import RESIDEDataset
from torch.utils.data import DataLoader
from utils.metrics import psnr, ssim
from torchvision.utils import save_image
import os

def load_test_data():
    test_dataset = RESIDEDataset(
        "/content/drive/MyDrive/dehazing_mini_project/dataset/RESIDE/test/hazy",
        "/content/drive/MyDrive/dehazing_mini_project/dataset/RESIDE/test/clear"
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    return test_loader

def evaluate_model(model, test_loader, device, save_dir="results/"):
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    total_psnr = 0.0
    total_ssim = 0.0
    with torch.no_grad():
        for i, (hazy, clear) in enumerate(test_loader):
            hazy, clear = hazy.to(device), clear.to(device)
            output = model(hazy)
            total_psnr += psnr(output, clear).item()
            total_ssim += ssim(output, clear).item()

            # Save results
            save_image(hazy, os.path.join(save_dir, f"hazy_{i}.png"))
            save_image(output, os.path.join(save_dir, f"dehazed_{i}.png"))
            save_image(clear, os.path.join(save_dir, f"clear_{i}.png"))

    print(f"Average PSNR: {total_psnr / len(test_loader):.4f}")
    print(f"Average SSIM: {total_ssim / len(test_loader):.4f}")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TCLNet().to(device)
    model.load_state_dict(torch.load("/content/drive/MyDrive/dehazing_mini_project/tclnet_test.pth", map_location=device))

    test_loader = load_test_data()
    evaluate_model(model, test_loader, device)
