"""Runtime selection shared by the original model wrappers and control sheets."""

from dataclasses import dataclass
from importlib.util import find_spec

from xlib import appargs, onnxruntime as ort


@dataclass(frozen=True)
class DeviceSpec:
    runtime: str
    backend: str
    index: int = 0

    def is_cpu(self):
        return self.backend == 'cpu'

    def __str__(self):
        label = self.backend.upper()
        if self.runtime == 'torch' and self.backend == 'cuda':
            import torch
            if torch.version.hip:
                label = 'ROCm'
        if not self.is_cpu():
            label += f':{self.index}'
        return f'{self.runtime.title()} {label}'


Device = ort.ORTDeviceInfo | DeviceSpec


def torch_devices():
    """Enumerate PyTorch devices independently of the ONNX Runtime provider list."""
    if find_spec('torch') is None:
        return []
    devices = [DeviceSpec('torch', 'cpu')]
    if not appargs.get_arg_bool('NO_CUDA'):
        import torch
        # PyTorch on ROCm uses the same device API and logical indices as CUDA.
        if torch.cuda.is_available():
            devices.extend(DeviceSpec('torch', 'cuda', i) for i in range(torch.cuda.device_count()))
    return devices


def get_available_devices_info(include_cpu=True):
    return ort.get_available_devices_info(include_cpu=include_cpu) + torch_devices()


def create_session(path, device):
    if isinstance(device, DeviceSpec):
        from .torch.session import TorchSession
        return TorchSession(path, device)
    return ort.InferenceSession_with_device(path, device)
