#!/usr/bin/env python3
import importlib.util
import os
import sys
import argparse
import tempfile

import onnx
import torch
from onnxsim import simplify
import py_inferx


def import_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def simplify_inplace(onnx_path):
    onnx_model = onnx.load(onnx_path)
    onnx_model, _ = simplify(onnx_model)
    onnx.save(onnx_model, onnx_path)


def create_session(module):
    model = module.model
    torch_inputs = module.torch_inputs
    input_names = module.input_names
    output_names = module.output_names

    with tempfile.TemporaryDirectory() as temp_dir:
        onnx_path = os.path.join(temp_dir, 'model.onnx')
        torch.onnx.export(
            model,
            torch_inputs,
            onnx_path,
            input_names=input_names,
            output_names=output_names
        )

        simplify_inplace(onnx_path)
        engine = py_inferx.InferEngine()
        sess = engine.load_onnx(onnx_path)
        return sess


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('model_file')
    return parser.parse_args()


def main():
    options = parse_options()
    module = import_from_path('model_module', options.model_file)

    model = module.model
    torch_inputs = module.torch_inputs
    input_names = module.input_names
    output_names = module.output_names

    sess = create_session(module)

    model = model.cuda()
    torch_inputs = [x.cuda() for x in torch_inputs]
    torch_outputs = model(*torch_inputs)
    if not isinstance(torch_outputs, (tuple, list)):
        torch_outputs = [torch_outputs]

    inferx_outputs = [torch.empty_like(x) for x in torch_outputs]
    for input_name, torch_input in zip(input_names, torch_inputs):
        sess.set_value(input_name, torch_input.data_ptr())
    sess.execute_sync()
    for output_name, inferx_output in zip(output_names, inferx_outputs):
        sess.fetch_value(
            output_name, inferx_output.data_ptr())

    for input_name, torch_input in zip(input_names, torch_inputs):
        print(input_name, torch_input)
    for output_name, inferx_output in zip(output_names, inferx_outputs):
        print(output_name, inferx_output)


if __name__ == "__main__":
    main()
