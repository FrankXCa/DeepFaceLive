"""Prepare native Torch checkpoints for a local DFM or the bundled ONNX models."""

import argparse
from pathlib import Path

import torch

from modelhub.assets import MODEL_FILES
from modelhub.torch.graph import build_module
from modelhub.torch.importer import import_model
from modelhub.torch.session import NATIVE_DETECTORS


def convert(path, output, *, dfm=True):
    model = import_model(path)
    if dfm and (not model['inputs'] or 'in_face' not in model['inputs'][0][0] or len(model['outputs']) != 3):
        raise ValueError('Expected a DFM model with three outputs')
    build_module(model)
    with output.open('xb') as f:
        torch.save(model, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('model', nargs='?', type=Path)
    source.add_argument('--bundled', action='store_true',
                        help='Prepare missing .onnx.pt files next to the bundled models.')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.bundled:
        if args.out:
            parser.error('--out applies to a single DFM')
        for _, path in MODEL_FILES:
            if path.suffix != '.onnx' or path.name in NATIVE_DETECTORS:
                continue
            output = path.with_suffix('.onnx.pt')
            if not output.exists():
                convert(path, output, dfm=False)
                print('Wrote', output)
        return
    output = args.out or args.model.with_suffix('.dfm.pt')
    convert(args.model, output)
    print('Wrote', output)


if __name__ == '__main__':
    main()
