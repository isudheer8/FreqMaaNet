from PIL import Image
import torch
from torchvision import transforms
from models.tcl_net import TCLNet
import os

def dehaze_image(image_path, model, device, output_path):
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    input_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
    output_image = output.squeeze().permute(1, 2, 0).cpu().numpy().clip(0, 1)
    output_image = (output_image * 255).astype("uint8")
    Image.fromarray(output_image).save(output_path)
    print(f"✅ Dehazed image saved to: {output_path}")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TCLNet().to(device)
    model.load_state_dict(torch.load("/content/drive/MyDrive/dehazing_mini_project/tclnet_test.pth", map_location=device))
    model.eval()

    # 🔁 Change these paths
    input_image = "/content/drive/MyDrive/reside-6k/RESIDE-6K/test/hazy/0001_0.8_0.2.jpg"
    output_image = "/content/drive/MyDrive/dehazing_mini_project/demo_outputs/0001_dehazed.jpg"

    os.makedirs(os.path.dirname(output_image), exist_ok=True)
    dehaze_image(input_image, model, device, output_image)
