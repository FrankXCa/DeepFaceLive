"""Run native Torch modules behind the existing NumPy model interface."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import warnings

import numpy as np
import torch

from xlib import appargs
from xlib.file import SplittedFile
from .graph import build_module, capture_cuda_graph, select_outputs


NATIVE_DETECTORS = ('CenterFace.onnx', 'S3FD.onnx')
_REPLAY_SHAPES = {'YoloV5Face.onnx': (1, 3, 480, 480), 'FaceMesh.onnx': (1, 192, 192, 3)}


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
    cached = path.with_suffix(path.suffix.lower() + '.pt')
    if cached.is_file():
        checkpoint = load_checkpoint(cached)
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() == checkpoint['sha256']:
                return checkpoint
        warnings.warn('Torch checkpoint out of date, importing the current model', RuntimeWarning)
    from .importer import import_model
    return import_model(path)


def _to_uint8(value):
    return (value * 255).clamp_(0, 255).to(torch.uint8)


class TorchSession:
    def __init__(self, path, spec):
        path = Path(path)
        self.device = torch_device(spec)
        self._dfm_engine = self.dfm_digest = None
        if path.name in NATIVE_DETECTORS:
            net, names = _detector(path.stem)
            self.inputs = [TensorInfo('in', (0, 3, 0, 0))]
        else:
            data = load_checkpoint(path)
            if path.suffix.lower() == '.dfm':
                self.dfm_digest = data.get('sha256')
            self.inputs = [TensorInfo(*entry) for entry in data['inputs']]
            names = data['outputs']
            net = build_module(data)
            if 'identity_map' in data:
                self.identity_map = data['identity_map'].numpy()
        self.net = net.to(self.device).requires_grad_(False)
        self.outputs = [TensorInfo(n) for n in names]
        self._output_names = tuple(names)
        self._subgraphs = {}
        self._is_dfm = 'in_face' in self.inputs[0].name
        self._single_crop = self._is_dfm or path.name == 'FaceMesh.onnx'
        # The launcher opts in to replay for the default fixed-size detector and marker.
        # Preserve the DFM-only command line option and eager execution for other sizes.
        self._replay_shape = _REPLAY_SHAPES.get(path.name) if appargs.get_arg_str('DFL_DEVICE') == 'NVIDIA' else None
        nvidia = self.device.type == 'cuda' and not torch.version.hip
        self.dfm_byte_input = self._is_dfm and nvidia
        self.supports_tensorrt = (self.dfm_byte_input and self.dfm_digest is not None
                                 and torch.cuda.get_device_capability(self.device) >= (7, 5))
        use_graphs = (nvidia and appargs.get_arg_bool('DFM_CUDA_GRAPH')
                      and (self._is_dfm or self._replay_shape is not None))
        self._cuda_graphs = {} if use_graphs else None

    def has_tensorrt_plan(self, path):
        from modelhub import tensorrt_setup
        from modelhub.workspace import engine_dir
        if not self.supports_tensorrt or not engine_dir(Path(path).parent).is_dir() or not tensorrt_setup.installed():
            return False
        from .dfm_tensorrt import EngineCache
        return EngineCache(path, self.dfm_digest, self.device).matches()

    @torch.inference_mode()
    def enable_tensorrt(self, path, cancel=None, *, cache_only=False, rebuild=False, progress=None):
        if not self.supports_tensorrt:
            raise ValueError('TensorRT is unavailable for this session')
        if self._dfm_engine is None:
            from modelhub import tensorrt_setup
            if not tensorrt_setup.installed():
                raise ImportError('TensorRT bindings are missing')
            from .dfm_tensorrt import TensorRTDFM
            with torch.cuda.device(self.device):
                self._dfm_engine = TensorRTDFM(path, self.dfm_digest, self, cancel, cache_only=cache_only,
                                               rebuild=rebuild, progress=progress)
                # Release the Torch model only after the engine passes validation.
                self.net = self._cuda_graphs = None
                self._subgraphs.clear()
                torch.cuda.empty_cache()

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def _inputs(self, feed):
        return [torch.as_tensor(np.ascontiguousarray(feed[item.name]), device=self.device)
                for item in self.inputs]

    def _forward(self, requested, args):
        if self._dfm_engine is not None:
            return self._dfm_engine(requested, args)
        net = self.net
        if requested != self._output_names:
            if not isinstance(net, torch.fx.GraphModule):
                outputs = dict(zip(self._output_names, net(*args), strict=True))
                return [outputs[name] for name in requested]
            if requested not in self._subgraphs:
                indices = [self._output_names.index(name) for name in requested]
                self._subgraphs[requested] = select_outputs(net, indices)
            net = self._subgraphs[requested]

        if self._single_crop and len(args[0]) > 1:
            # These models reshape a single crop. Replay would also reuse output buffers.
            parts = [net(row, *args[1:]) for row in args[0].split(1)]
            return [torch.cat(group) for group in zip(*parts)]
        if self._cuda_graphs is not None and (self._is_dfm or args[0].shape == self._replay_shape):
            # A singleton batch may have a zero stride. It can change cuDNN's
            # convolution algorithm even when the pixel values are identical.
            key = (requested, args[0].stride())
            if key not in self._cuda_graphs:
                try:
                    with torch.cuda.device(self.device):
                        self._cuda_graphs[key] = capture_cuda_graph(net, args)
                except RuntimeError as error:
                    self._cuda_graphs = None
                    warnings.warn(f'CUDA graph unavailable, using eager Torch: {error}', RuntimeWarning)
                    return net(*args)
            net = self._cuda_graphs[key]
        return net(*args)

    @staticmethod
    def _arrays(values, byte_size=None):
        arrays = []
        for value in values:
            value = value.float()
            if byte_size is not None and value.shape[1:3] == byte_size:
                value = _to_uint8(value)
            arrays.append(value.contiguous().cpu().numpy())
        return arrays

    @torch.inference_mode()
    def run(self, names, feed):
        requested = tuple(names) if names else self._output_names
        return self._arrays(self._forward(requested, self._inputs(feed)))

    @torch.inference_mode()
    def run_yolov5_face(self, image):
        """Upload one HWC byte frame and read back just the box and score logits."""
        if self.device.type != 'cuda' or torch.version.hip:
            return None

        pixels = torch.from_numpy(image).to(self.device, non_blocking=True)
        frame = pixels.permute(2, 0, 1).unsqueeze(0)
        frame = frame.to(dtype=torch.float32, memory_format=torch.contiguous_format)
        # A device divisor preserves ImageProcessor's float32 division for all 256 levels.
        frame.div_(frame.new_full((), 255.))
        heads = self._forward(self._output_names, [frame])

        # Each of the three anchors has 16 channels. Combine the three scales
        # for a single transfer, keeping the original anchor and cell order.
        boxes = [head.reshape(3, 16, -1)[:, :5] for head in heads]
        packed = torch.cat(boxes, dim=2).float().cpu()
        parts = packed.split([box.shape[2] for box in boxes], dim=2)
        return [part.reshape(1, 3, 5, *head.shape[-2:]).numpy()
                for part, head in zip(parts, heads)]

    @torch.inference_mode()
    def run_dfm(self, feed, crop_size, dtype, prepare_second, *, on_device=None):
        """Run one or two DFM passes and transfer only the requested image data."""
        if self.dfm_byte_input and feed[self.inputs[0].name].dtype == np.uint8:
            args = [torch.from_numpy(np.ascontiguousarray(feed[item.name])).to(self.device, non_blocking=True)
                    for item in self.inputs]
            # The original float32 conversion gives the singleton batch a
            # contiguous stride. Preserve it for cuDNN and graph replay.
            face = args[0].float(memory_format=torch.contiguous_format)
            args[0] = face.div_(face.new_full((), 255.))
        else:
            args = self._inputs(feed)
        if prepare_second is None:
            values = self._forward(self._output_names, args)
        else:
            # Keep the first source mask and the last face and celebrity mask.
            source, first = self._forward(self._output_names[:2], args)
            first = first.float().contiguous()
            if first.shape != args[0].shape or first.shape[1:3] != crop_size:
                image = prepare_second(first.cpu().numpy())
                first = torch.as_tensor(np.ascontiguousarray(image), device=self.device)
            elif dtype == np.uint8:
                # Use float32 division to match ImageProcessor between passes.
                first = _to_uint8(first).float().div_(first.new_full((), 255.))
            args[0] = first
            face, celeb = self._forward(self._output_names[1:], args)
            values = source, face, celeb

        byte_size = crop_size if dtype == np.uint8 and self.device.type == 'cuda' else None
        if byte_size is not None and not torch.version.hip:
            from .cuda_kernels import restore_dfm
            crops = restore_dfm(values, crop_size, on_device)
            if crops is not None:
                return crops
        # The portable path needs the original floats for OpenCV resizing.
        return self._arrays(values, byte_size)
