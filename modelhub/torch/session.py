"""Run native Torch modules behind the existing NumPy model interface."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import warnings

import numpy as np
import torch

from xlib import appargs
from xlib.file import SplittedFile
from .graph import build_module


@dataclass
class TensorInfo:
    name: str
    shape: tuple = ()


def torch_device(spec):
    if spec.runtime != 'torch' or spec.backend not in ('cpu', 'cuda'):
        raise ValueError(f'Unsupported Torch device: {spec}')
    if spec.is_cpu():
        return torch.device('cpu')
    if (appargs.get_arg_bool('NO_CUDA') or not torch.cuda.is_available()
            or not 0 <= spec.index < torch.cuda.device_count()):
        warnings.warn(f'{spec} unavailable, using Torch CPU', RuntimeWarning, stacklevel=2)
        return torch.device('cpu')
    # cuDNN may enable TF32 even with float32 inputs. DFM feeds pass one's
    # quantized crop back into the encoder, amplifying small rounding changes.
    if not torch.version.hip:
        torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    return torch.device('cuda', spec.index)


def _detector(name):
    if name == 'CenterFace':
        from .CenterFace.CenterFace import CenterFaceNet
        model = CenterFaceNet()
        outputs = ('heatmap', 'scale', 'offset')
    else:
        from .S3FD.S3FD import S3FDNet
        model = S3FDNet()
        outputs = tuple(f'{kind}{i}' for i in range(1, 7) for kind in ('cls', 'reg'))
    path = Path(__file__).parent / name / (name + '.pth')
    if not path.exists():
        SplittedFile.merge(path, delete_parts=False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.eval()
    if name == 'CenterFace':
        # The reference export uses batch statistics. Keep them per frame,
        # without updating any running buffers during inference.
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.running_mean = layer.running_var = None
    return model, outputs


def load_checkpoint(path):
    if path.suffix == '.pt':
        checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if checkpoint['format'] != 1:
            raise ValueError('Unsupported Torch checkpoint version')
        return checkpoint
    cached = path.with_suffix('.dfm.pt')
    if path.suffix.lower() == '.dfm' and cached.is_file():
        checkpoint = load_checkpoint(cached)
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() == checkpoint['sha256']:
                return checkpoint
        warnings.warn('DFM checkpoint out of date, importing the current model', RuntimeWarning)
    from .importer import import_model
    return import_model(path)


class TorchSession:
    def __init__(self, path, spec):
        path = Path(path)
        self.device = torch_device(spec)
        if path.name in ('CenterFace.onnx', 'S3FD.onnx'):
            net, names = _detector(path.stem)
            self.inputs = [TensorInfo('in', (0, 3, 0, 0))]
        else:
            data = load_checkpoint(path)
            self.inputs = [TensorInfo(*entry) for entry in data['inputs']]
            names = data['outputs']
            net = build_module(data)
        self.net = net.to(self.device).requires_grad_(False)
        self.outputs = [TensorInfo(n) for n in names]

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    @torch.inference_mode()
    def run(self, names, feed):
        args = [torch.as_tensor(np.ascontiguousarray(feed[item.name]), device=self.device)
                for item in self.inputs]
        if 'in_face' in self.inputs[0].name and len(args[0]) > 1:
            # DFM shape subgraphs are specialized to one crop, as in the live worker.
            parts = [self.net(row, *args[1:]) for row in args[0].split(1)]
            values = [torch.cat(group) for group in zip(*parts)]
        else:
            values = self.net(*args)
        outputs = {item.name: value for item, value in zip(self.outputs, values, strict=True)}
        return [outputs[name].float().cpu().contiguous().numpy() for name in (names or outputs)]
