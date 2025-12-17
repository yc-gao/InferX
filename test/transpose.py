import torch
import torch.nn as nn


class Demo(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.permute(x, (1, 0))
        return x


model = Demo()
torch_inputs = (torch.randn(32, 32), )
input_names = ("x",)
output_names = ("y",)
