"""Visible-face weights from the original aligned crop."""

from pathlib import Path

import torch
from torch.fx.subgraph_rewriter import replace_pattern

from xlib.torch import image as im
from .graph import build_module
from .importer import import_model


# Pin the exact exports whose layouts and normalization are handled below.
_SOURCES = {
    'occluder.onnx': (
        'https://huggingface.co/OwlMaster/AllFilesRope/resolve/'
        'd783e61585b3d83a85c91ca8a3b299e8ade94d72/occluder.onnx',
        '79f5c2edf10b83458693d122dd51488b210fb80c059c5d56347a047710d44a78',
    ),
    'xseg_2.onnx': (
        'https://huggingface.co/facefusion/models-3.1.0/resolve/'
        'c9e3a503d8e84e91c5cd89ee2d510fe5e793e570/xseg_2.onnx',
        'cd9a0879eaf43841d765472cf1f8c330dbf9dcb03da0eace93e95f3bcc399042',
    ),
}


def download_mask(path):
    from xlib.net import ThreadFileDownloader

    url, sha256 = _SOURCES[path.name]
    return ThreadFileDownloader(url, path, sha256=sha256)


def _xseg_normalization(x, eps, scale, bias, threshold):
    """Filter response normalization and threshold in the exported graph."""
    power = torch.mean(torch.mul(x, x), dim=(2, 3), keepdim=True)
    gain = torch.mul(scale, torch.reciprocal(torch.sqrt(torch.add(power, eps))))
    return torch.maximum(torch.add(torch.mul(x, gain), bias), threshold)


def _mixed_normalization(x, eps, scale, bias, threshold):
    # Squaring XSeg activations can overflow FP16. Accumulate in FP32
    # without materializing a full-resolution FP32 square.
    norm = torch.linalg.vector_norm(x, dim=(2, 3), keepdim=True, dtype=torch.float32)
    power = norm.square() / (x.size(2) * x.size(3))
    gain = scale * torch.rsqrt(power + eps)
    return torch.maximum(torch.addcmul(bias, x, gain).half(), threshold)


class OcclusionMask:
    def __init__(self, path, device):
        model = import_model(path)
        self.xseg = Path(path).name == 'xseg_2.onnx'
        expected = ('input', (0, 256, 256, 3)) if self.xseg else ('img', (1, 3, 256, 256))
        if model['inputs'] != [expected] or model['outputs'] != ['output']:
            raise ValueError('Unexpected occlusion model inputs or outputs')

        self.path = path
        self.dtype = torch.float16 if device.type == 'cuda' and not torch.version.hip else torch.float32
        self.net = build_module(model).to(device=device, dtype=self.dtype, memory_format=torch.channels_last)
        if self.xseg and self.dtype == torch.float16:
            matches = replace_pattern(self.net, _xseg_normalization, _mixed_normalization)
            if len(matches) != 36:
                raise ValueError('Unexpected XSeg 2 normalization graph')

        # Validate the selected model before it sees a live frame.
        probe = self.net(torch.zeros((1, *expected[1][1:]), device=device, dtype=self.dtype))[0]
        shape = (1, 256, 256, 1) if self.xseg else (1, 1, 256, 256)
        if probe.shape != shape or not torch.isfinite(probe).all():
            raise ValueError('Expected a finite, single-channel occlusion mask')

    def __call__(self, aligned):
        # Alignment uses BGR bytes. Keep the resize and the final soft edge in FP32.
        size = aligned.shape[:2]
        image = im.resize(aligned.permute(2, 0, 1).float(), (256, 256))
        if aligned.dtype == torch.uint8:
            image = image.round() / 255.
        if self.xseg:
            bgr = image.permute(1, 2, 0).unsqueeze(0).to(self.dtype).contiguous()
            score = self.net(bgr)[0][..., 0].float()
        else:
            rgb = image.flip(0).unsqueeze(0).to(dtype=self.dtype, memory_format=torch.channels_last)
            score = self.net(rgb)[0][0].float().sigmoid()
        return ((im.resize(score, size) - .2) / .6).clamp(0, 1)
