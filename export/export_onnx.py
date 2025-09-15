
import torch
from models.tcl_net import TCLNet

def export_onnx(model_path, output_path="tcl_net.onnx"):
    model = TCLNet()
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()

    dummy_input = torch.randn(1, 3, 256, 256)
    torch.onnx.export(model, dummy_input, output_path,
                      input_names=['input'], output_names=['output'],
                      dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
                      opset_version=11)
    print(f"Model exported to {output_path}")
