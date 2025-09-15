
import torch
from torchvision import transforms
from PIL import Image
from models.tcl_net import TCLNet

def run_inference(model_path, image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TCLNet()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    input_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor).squeeze().cpu().clamp(0, 1)
    output_image = transforms.ToPILImage()(output)
    output_image.save("dehazed_result.png")
    print("Saved output to dehazed_result.png")
