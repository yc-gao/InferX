#!/usr/bin/env python3
import importlib.util
import os
import sys
import argparse

import onnx
import torch
from onnxsim import simplify


def import_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--half', action='store_true')
    parser.add_argument('-o', '--output')
    parser.add_argument('model_file')
    return parser.parse_args()


def main():
    options = parse_options()
    module = import_from_path('model_module', options.model_file)

    model = module.model
    torch_inputs = module.torch_inputs
    input_names = module.input_names
    output_names = module.output_names

    if options.half:
        model = model.half()
        torch_inputs = (x.half() if torch.is_floating_point(x)
                        else x for x in torch_inputs)

    torch_outputs = model(*torch_inputs)
    if not isinstance(torch_outputs, (tuple, list)):
        torch_outputs = [torch_outputs]

    if options.output:
        os.makedirs(options.output)
        onnx_path = os.path.join(options.output, 'model.onnx')
        torch.onnx.export(
            model,
            torch_inputs,
            onnx_path,
            input_names=input_names,
            output_names=output_names
        )
        onnx_model = onnx.load(onnx_path)
        onnx_model, _ = simplify(onnx_model)
        onnx.save(onnx_model, onnx_path)

        for name, torch_input in zip(input_names, torch_inputs):
            torch_input.numpy().tofile(
                os.path.join(options.output, f"{name}.npy"))
        for name, torch_output in zip(output_names, torch_outputs):
            torch_output.detach().numpy().tofile(
                os.path.join(options.output, f"{name}.npy"))


if __name__ == "__main__":
    main()
