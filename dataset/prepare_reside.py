
import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class RESIDEDataset(Dataset):
    def __init__(self, hazy_dir, clear_dir, transform=None):
        self.hazy_paths = sorted([os.path.join(hazy_dir, x) for x in os.listdir(hazy_dir)])
        self.clear_paths = sorted([os.path.join(clear_dir, x) for x in os.listdir(clear_dir)])
        self.transform = transform or transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.hazy_paths)

    def __getitem__(self, idx):
        hazy_image = Image.open(self.hazy_paths[idx]).convert("RGB")
        clear_image = Image.open(self.clear_paths[idx]).convert("RGB")
        return self.transform(hazy_image), self.transform(clear_image)
