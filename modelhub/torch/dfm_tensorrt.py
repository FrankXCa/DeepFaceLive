"""Optional FP32 DFM engine for a single NVIDIA Torch worker."""

import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import warnings

import tensorrt_bindings as trt
import torch

from modelhub.workspace import engine_dir
from .graph import capture_cuda_graph


class EngineCache:
    """Store the compatibility key and payload checksum in a named .rt file."""

    def __init__(self, model_path, digest, device):
        model_path = Path(model_path)
        key = ('dfm-fp32-v1', digest, sys.platform, trt.__version__, torch.version.cuda,
               torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device))
        fingerprint = hashlib.sha256(repr(key).encode()).digest()
        self.path = engine_dir(model_path.parent) / model_path.with_suffix('.rt').name
        self.header = b'DFLRT\x01' + fingerprint
        self.legacy = self.path.with_name(fingerprint.hex() + '.plan')

    def matches(self):
        if not self.path.is_file():
            return self.legacy.is_file()
        with self.path.open('rb') as f:
            return f.read(len(self.header)) == self.header

    def read(self):
        source = self.path if self.path.is_file() else self.legacy
        if source.is_file():
            with source.open('rb') as f:
                if source == self.path and f.read(len(self.header)) != self.header:
                    return None, False
                checksum = f.read(32)
                plan = f.read()
            if plan and hashlib.sha256(plan).digest() == checksum:
                return plan, source == self.legacy
        return None, False

    def save(self, plan, cancel, progress):
        def check_cancelled():
            if cancel is not None and cancel.is_set():
                raise InterruptedError('TensorRT conversion cancelled')

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.path.parent) as folder:
            temp = Path(folder) / 'engine.tmp'
            with temp.open('wb') as f:
                progress('saving', 90)
                check_cancelled()
                f.write(self.header)
                f.write(hashlib.sha256(plan).digest())
                data = memoryview(plan).cast('B')
                chunk = 16 * 1024**2
                for start in range(0, len(data), chunk):
                    check_cancelled()
                    f.write(data[start:start + chunk])
                    progress('saving', 90 + 9 * min(start + chunk, len(data)) // len(data))
            check_cancelled()
            temp.replace(self.path)


class _BuildMonitor(trt.IProgressMonitor):
    # TensorRT reports nested phases. Most DFM build work is in two timing
    # loops inside a single outer step. Weight their completed steps separately.
    _ranges = {'Timing graph nodes': (12, 64),
               'Timing tensor reformats': (64, 78),
               'Determining refit engines': (78, 82)}

    def __init__(self, cancel, progress):
        super().__init__()
        self.cancel = cancel
        self.progress = progress
        self._active = {}
        self._percent = 0
        self._lock = Lock()

    def phase_start(self, phase_name, parent_phase, num_steps):
        span = self._ranges.get(phase_name)
        if parent_phase is None:
            span = (3, 12)
        if span:
            with self._lock:
                self._active[phase_name] = (*span, num_steps)

    def phase_finish(self, phase_name):
        with self._lock:
            self._active.pop(phase_name, None)

    def step_complete(self, phase_name, step):
        if self.cancel is not None and self.cancel.is_set():
            return False
        with self._lock:
            phase = self._active.get(phase_name)
            if phase:
                start, end, total = phase
                percent = start + (end - start) * (step + 1) // total
                if percent > self._percent:
                    self._percent = percent
                    self.progress('converting', percent)
        return True


def _build(path, logger, inputs, cancel, progress):
    progress('converting', 0)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if sys.platform == 'win32' and not str(path).isascii():
        # The Windows parser can reject Unicode paths. Map the DFM without
        # allocating another model-sized copy in Python.
        import mmap
        with Path(path).open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as model:
            parsed = parser.parse(model)
    else:
        parsed = parser.parse_from_file(str(path))
    if not parsed:
        raise ValueError('TensorRT could not import this DFM')
    if network.num_inputs != len(inputs) or network.num_outputs != 3:
        raise ValueError('Unsupported TensorRT DFM signature')
    for i in range(network.num_inputs):
        item = network.get_input(i)
        item.shape = inputs[item.name]
    # TensorRT 11 is strongly typed. Reject reduced-precision model operations.
    allowed = (trt.float32, trt.int32, trt.int64, trt.bool)
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        for j in range(layer.num_outputs):
            value = layer.get_output(j)
            if value is not None and value.dtype not in allowed:
                raise ValueError('Expected FP32 DFM arithmetic')
    config = builder.create_builder_config()
    monitor = _BuildMonitor(cancel, progress)
    config.progress_monitor = monitor
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1536 * 1024**2)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError('TensorRT could not build this DFM')
    return plan


def _capture(engine, context, inputs, outputs, args):
    # Never bind a pointer before checking its direction, format and exact shape.
    if engine.num_io_tensors != len(inputs) + len(outputs):
        raise ValueError('Unexpected DFM tensor count')
    for name, shape in {**inputs, **outputs}.items():
        mode = trt.TensorIOMode.INPUT if name in inputs else trt.TensorIOMode.OUTPUT
        if (engine.get_tensor_mode(name) != mode or engine.get_tensor_dtype(name) != trt.float32
                or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
                or engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
                or tuple(engine.get_tensor_shape(name)) != tuple(shape)):
            raise ValueError('Incompatible TensorRT DFM tensor')
    buffers = {name: args[0].new_empty(shape) for name, shape in outputs.items()}

    def enqueue(*images):
        for name, tensor in zip((*inputs, *outputs), (*images, *buffers.values()), strict=True):
            if not context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError('Could not bind TensorRT DFM tensor')
        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT DFM execution failed')
        return buffers

    return capture_cuda_graph(enqueue, args)


class TensorRTDFM:
    def __init__(self, path, digest, session, cancel, *, cache_only=False, rebuild=False, progress=None):
        if trt.__version__.split('.')[0] != '11':
            raise ValueError('This DFM backend requires TensorRT 11')
        device = session.device
        height, width = session.inputs[0].shape[1:3]
        inputs = {session.inputs[0].name: (1, height, width, 3)}
        morph = len(session.inputs) == 2
        if morph:
            inputs[session.inputs[1].name] = (1,)
        self.names = tuple(item.name for item in session.outputs)
        self.shapes = tuple(inputs.values())

        if progress is None:
            progress = lambda stage, percent: None
        cache = EngineCache(path, digest, device)
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        plan, legacy = (None, False) if rebuild else cache.read()
        engine = self.runtime.deserialize_cuda_engine(plan) if plan is not None else None
        built = engine is None
        if built:
            if cache_only:
                raise ValueError('The cached TensorRT engine is missing or damaged')
            plan = _build(path, self.logger, inputs, cancel, progress)
            progress('verifying', 83)
            engine = self.runtime.deserialize_cuda_engine(plan)
        if engine is None:
            raise RuntimeError('TensorRT could not load the DFM engine')
        self.engine = engine
        self.context = engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('TensorRT could not create the DFM context')

        # Test the generated plan, including a changing AMP control, before publishing it.
        image = torch.linspace(0, 1, height * width * 3, device=device, dtype=torch.float32).reshape(self.shapes[0])
        factors = (0., .5, .75, 1.) if morph else (0., 1.)
        for i, factor in enumerate(factors):
            args = [image if i == 0 else image.flip(1)]
            if morph:
                args.append(image.new_tensor([factor]))
            reference = session.net(*args)
            if i == 0:
                outputs = {n: x.shape for n, x in zip(self.names, reference, strict=True)}
                self.replay = _capture(engine, self.context, inputs, outputs, args)
            results = self.replay(*args)
            for name, expected in zip(self.names, reference, strict=True):
                # Bound isolated differences to 1/16 of one byte level and
                # reject systematic shifts, including on either mask.
                error = (results[name] - expected).abs()
                if not (error.amax() <= 1 / (16 * 255) and error.mean() <= 1e-5):
                    raise ValueError('TensorRT DFM output differs from PyTorch')
            if built:
                progress('verifying', 84 + 5 * (i + 1) // len(factors))
        if built or legacy:
            cache.save(plan, cancel, progress)
            if legacy and not built:
                try:
                    cache.legacy.unlink(missing_ok=True)
                except OSError:
                    warnings.warn('The new .rt is ready but the previous .plan could not be removed.', RuntimeWarning)
            progress('saving', 100)

    def __call__(self, requested, args):
        if len(args[0]) > 1:
            # A replay overwrites all three outputs. Own each row until concatenation.
            parts = [[x.clone() for x in self(requested, (row, *args[1:]))]
                     for row in args[0].split(1)]
            return [torch.cat(rows) for rows in zip(*parts)]
        if any(x.shape != shape for x, shape in zip(args, self.shapes, strict=True)):
            raise ValueError('Unexpected DFM input shape')
        results = self.replay(*args)
        values = [results[name] for name in requested]
        if requested == self.names[:2]:
            # Two-pass conversion keeps the first source mask through the next replay.
            values[0] = values[0].clone()
        return values
