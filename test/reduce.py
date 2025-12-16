import torch
import torch.nn as nn


class Demo(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.sum(x, -1)
        return x


model = Demo()
torch_inputs = (torch.randn(2, 10), )
input_names = ("x",)
output_names = ("y",)
