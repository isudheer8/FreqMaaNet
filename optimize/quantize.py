
import torch

def apply_quantization(model, data_loader, device):
    model.eval()
    model.to('cpu')
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model, inplace=True)

    print("Calibrating quantization...")
    with torch.no_grad():
        for i, (inputs, _) in enumerate(data_loader):
            if i > 10: break
            model(inputs)

    torch.quantization.convert(model, inplace=True)
    print("Quantization complete.")
    return model
