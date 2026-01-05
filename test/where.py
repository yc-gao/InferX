import torch
import torch.nn as nn


class Demo(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x0, x1, x2):
        return torch.where(x0, x1, x2)


model = Demo()
torch_inputs = (torch.randn(1024, 1024) > 0, torch.randn(
    1024, 1024), torch.randn(1024, 1024))
input_names = ("x0", "x1", "x2")
output_names = ("y",)
