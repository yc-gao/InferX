import torch
import torch.nn as nn


class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.ReLU()

    def forward(self, x):
        x = self.f(x)
        return x


model = Demo()
torch_inputs = (torch.randn(10), )
input_names = ("x",)
output_names = ("y",)
