import torch

model = torch.load("models/CSRNet.pth", map_location="cpu")

print(type(model))

if isinstance(model, dict):
    print(model.keys())