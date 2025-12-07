#!/usr/bin/env python3
import torch
import torch.nn as nn


class Demo(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(x)
        return x


model = Demo()
torch_inputs = (torch.rand(2, 3, 4),)
input_names = ["x"]
output_names = ["y"]

