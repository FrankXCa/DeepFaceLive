"""Visible-face weights from the original aligned crop."""

import torch

from xlib.torch import image as im
from .graph import build_module
from .importer import import_model


class OcclusionMask:
    def __init__(self, path, device):
        model = import_model(path)
        if model['inputs'] != [('img', (1, 3, 256, 256))] or model['outputs'] != ['output']:
            raise ValueError('Expected the 256-pixel Occluder model')

        self.path = path
        self.dtype = torch.float16 if device.type == 'cuda' and not torch.version.hip else torch.float32
        self.net = build_module(model).to(device=device, dtype=self.dtype, memory_format=torch.channels_last)
        # Validate the selected model before it sees a live frame.
        probe = self.net(torch.zeros((1, 3, 256, 256), device=device, dtype=self.dtype))[0]
        if probe.shape != (1, 1, 256, 256) or not torch.isfinite(probe).all():
            raise ValueError('Expected a finite, single-channel occlusion mask')

    def __call__(self, aligned):
        # Alignment uses BGR bytes. Keep the resize and the final soft edge in FP32.
        size = aligned.shape[:2]
        image = im.resize(aligned.permute(2, 0, 1).float(), (256, 256))
        if aligned.dtype == torch.uint8:
            image = image.round() / 255.
        rgb = image.flip(0).unsqueeze(0).to(dtype=self.dtype, memory_format=torch.channels_last)
        score = self.net(rgb)[0][0].float().sigmoid()
        return ((im.resize(score, size) - .2) / .6).clamp(0, 1)
