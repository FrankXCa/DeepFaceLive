"""Runtime selection shared by the original model wrappers and control sheets."""

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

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
    if appargs.get_arg_bool('ORT_ONLY') or find_spec('torch') is None:
        return []
    devices = [DeviceSpec('torch', 'cpu')]
    if not appargs.get_arg_bool('NO_CUDA'):
        import torch
        # PyTorch on ROCm uses the same device API and logical indices as CUDA.
        if torch.cuda.is_available():
            devices.extend(DeviceSpec('torch', 'cuda', i) for i in range(torch.cuda.device_count()))
    return devices


def get_available_devices_info(include_cpu=True):
    cpu_only = appargs.get_arg_str('DFL_DEVICE') == 'CPU'
    return ort.get_available_devices_info(include_cpu=include_cpu, cpu_only=cpu_only) + torch_devices()


def device_family(device):
    """Match Torch, ONNX Runtime and OpenCL entries to the launcher's device list."""
    if device == 'CPU':
        return 'CPU'
    if isinstance(device, (DeviceSpec, ort.ORTDeviceInfo)):
        if device.is_cpu():
            return 'CPU'
        if isinstance(device, DeviceSpec):
            import torch
            return 'AMD' if torch.version.hip else 'NVIDIA'
        if device.get_execution_provider() == 'CUDAExecutionProvider':
            return 'NVIDIA'
    name = device.get_name().upper()
    if 'AMD' in name or 'RADEON' in name or 'ADVANCED MICRO DEVICES' in name:
        return 'AMD'
    if 'NVIDIA' in name or 'GEFORCE' in name:
        return 'NVIDIA'


def available_device_families(disable_torch):
    """Return the device choices supported by the selected inference engine."""
    devices = ort.get_available_devices_info() if disable_torch else torch_devices()
    return {'CPU'} | {family for d in devices if (family := device_family(d))}


def cache_dir(root=Path(__file__).resolve().parents[1]):
    # The portable Windows launcher lives above _internal/DeepFaceLive.
    if root.parent.name == '_internal' and root.name == 'DeepFaceLive':
        root = root.parent.parent
    return root / '.cache'


def configure_torch_cache(root):
    """Keep TorchInductor's per-user cache name out of the working directory."""
    appargs.set_arg_str('TORCHINDUCTOR_CACHE_DIR', str(cache_dir(root) / 'torchinductor'))


def configure_launch(device, disable_torch):
    """Resolve the requested engine and hardware before spawning any workers."""
    appargs.set_arg_bool('ORT_ONLY', disable_torch)
    appargs.set_arg_bool('TORCH_ONLY', not disable_torch)
    if device != 'CPU':
        appargs.set_arg_bool('NO_CUDA', False)
        if device not in available_device_families(disable_torch):
            device = 'CPU'
    appargs.set_arg_str('DFL_DEVICE', device)
    appargs.set_arg_bool('NO_CUDA', device == 'CPU')
    appargs.set_arg_bool('DFM_CUDA_GRAPH', device == 'NVIDIA' and not disable_torch)
    return device


def create_session(path, device):
    if isinstance(device, DeviceSpec):
        from .torch.session import TorchSession
        return TorchSession(path, device)
    return ort.InferenceSession_with_device(path, device)
