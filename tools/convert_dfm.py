"""Export a local .dfm to a .dfm.pt checkpoint for native Torch loading."""

import argparse
from pathlib import Path

import torch

from modelhub.torch.importer import import_model
from modelhub.torch.graph import build_module


def convert(path, output):
    model = import_model(path)
    if not model['inputs'] or 'in_face' not in model['inputs'][0][0] or len(model['outputs']) != 3:
        raise ValueError('Expected a DFM model with three outputs')
    build_module(model)
    with output.open('xb') as f:
        torch.save(model, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    output = args.out or args.model.with_suffix('.dfm.pt')
    convert(args.model, output)
    print('Wrote', output)


if __name__ == '__main__':
    main()
