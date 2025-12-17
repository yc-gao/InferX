import torch
import torch.nn as nn


class Demo(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Linear(1024, 1024)

    def forward(self, x):
        x = self.f(x)
        return x


model = Demo()
torch_inputs = (torch.randn(10240, 1024), )
input_names = ("x",)
output_names = ("y",)
