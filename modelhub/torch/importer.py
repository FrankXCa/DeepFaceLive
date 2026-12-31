"""Lower the ONNX operators used in the bundled exports to native Torch calls."""

import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import onnx
from onnx import numpy_helper
import torch

from .graph import OPS


def _tensor(proto):
    value = torch.from_numpy(numpy_helper.to_array(proto).copy())
    return value.float() if value.dtype == torch.float16 else value


def _attribute(attr):
    value = onnx.helper.get_attribute_value(attr)
    if isinstance(value, onnx.TensorProto):
        return _tensor(value)
    return value.decode() if isinstance(value, bytes) else value


class _ChannelSlice(NamedTuple):
    """Defer a variable-width AMP slice until its matching Concat."""

    data: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor
    channel_axis_index: int


class _Builder:
    """Fold shape arithmetic on CPU. Use meta tensors for model activations."""

    def __init__(self, inputs):
        self.layers = []
        self.weights = {}
        self.values = {}
        self.morph_dfm = len(inputs) == 2 and 'in_face' in inputs[0][0] and 'morph_value' in inputs[1][0]
        for key, (_, shape) in enumerate(inputs):
            # DFM and LIA use one image per call. The dynamic detector graphs
            # use spatially invariant layers and do not fold their image size.
            value = torch.empty([d or (1 if i == 0 else 256) for i, d in enumerate(shape)],
                                device='meta')
            self.values[value] = key

    def key(self, tensor):
        if tensor is None:
            return None
        if tensor not in self.values:
            key = self.values[tensor] = len(self.values)
            self.weights[key] = tensor
        return self.values[tensor]

    def emit(self, op, *args, **kwargs):
        fn = OPS[op]
        if not any(t is not None and t.is_meta for t in args):
            return fn(*args, **kwargs)
        args_meta = [t.to('meta') if t is not None else None for t in args]
        # Some no-op reshapes return their input object. Give each graph
        # result its own identity so later weights cannot reuse its slot.
        out = fn(*args_meta, **kwargs).detach()
        ids = tuple(self.key(t) for t in args)
        key = self.values[out] = len(self.values)
        self.layers.append((key, op, ids, kwargs))
        return out

    def _join_channels(self, parts, axis):
        # The original AMP export concatenates src[:, :k] and dst[:, k:].
        # Select the same channels without reading k on the host or changing
        # tensor shapes when the morph slider moves during CUDA graph replay.
        if axis != 1 or len(parts) != 2 or not all(isinstance(p, _ChannelSlice) for p in parts):
            raise ValueError('Expected a pair of AMP channel slices')
        left, right = parts
        if (left.data.shape != right.data.shape or left.start.is_meta or left.start.any()
                or not left.end.is_meta or not right.start.is_meta):
            raise ValueError('Expected complementary AMP channel slices')
        i = right.channel_axis_index
        cut = self.emit('slice', right.start, spans=((0, i, i + 1, 1),))
        channels = torch.arange(left.data.shape[1], dtype=right.start.dtype).view(1, -1, 1, 1)
        return self.emit('where', self.emit('less', channels, cut), left.data, right.data)

    def lower(self, op, args, attrs):
        emit = self.emit
        a = attrs.get
        if op == 'Constant':
            return attrs['value']
        x, *rest = args
        if op == 'Identity':
            return x
        if op in ('Add', 'Sub', 'Mul', 'Sqrt', 'Reciprocal', 'Pow', 'MatMul',
                  'Relu', 'Tanh', 'Sigmoid', 'Neg', 'Floor', 'Less', 'Equal', 'Where'):
            return emit(op.lower(), *args)
        if op == 'Div':
            return emit('div', *args, rounding_mode=None if x.is_floating_point() else 'trunc')
        if op == 'Max':
            for other in rest:
                x = emit('maximum', x, other)
            return x
        if op == 'LeakyRelu':
            return emit('leaky_relu', x, negative_slope=a('alpha', .01))
        if op == 'PRelu':
            return emit('prelu', x, rest[0].flatten())
        if op in ('Conv', 'ConvTranspose'):
            top, left, bottom, right = a('pads', [0]*4)
            asymmetric = (top, left) != (bottom, right)
            if asymmetric and op == 'Conv':
                x = emit('pad', x, pad=(left, right, top, bottom))
            params = dict(stride=tuple(a('strides', [1, 1])), padding=(0, 0) if asymmetric else (top, left),
                          dilation=tuple(a('dilations', [1, 1])), groups=a('group', 1))
            if op == 'ConvTranspose':
                result = emit('conv_transpose2d', x, *rest,
                              output_padding=tuple(a('output_padding', [0, 0])), **params)
                if asymmetric:
                    # A transposed convolution removes padding from the output.
                    h, w = result.shape[-2:]
                    result = emit('slice', result, spans=((2, top, h-bottom, 1), (3, left, w-right, 1)))
                return result
            return emit('conv2d', x, *rest, **params)
        if op == 'BatchNormalization':
            weight, bias, mean, var = rest
            return emit('batch_norm', x, mean, var, weight, bias, eps=a('epsilon', 1e-5))
        if op == 'GlobalAveragePool':
            return emit('mean', x, dim=tuple(range(2, x.ndim)), keepdim=True)
        if op == 'MaxPool':
            return emit('max_pool2d', x, kernel_size=tuple(attrs['kernel_shape']),
                        stride=tuple(a('strides', [1, 1])), padding=tuple(a('pads', [0]*4)[:2]),
                        ceil_mode=bool(a('ceil_mode', 0)))
        if op == 'Gemm':
            if a('transA', 0) or a('alpha', 1.) != 1. or a('beta', 1.) != 1.:
                raise ValueError('Unsupported Gemm attributes')
            weight = rest[0] if a('transB', 0) else rest[0].T
            return emit('linear', x, weight, *rest[1:])
        if op == 'Shape':
            return torch.tensor(x.shape, dtype=torch.int64)
        if op == 'Gather':
            return emit('gather', *args, axis=a('axis', 0))
        if op == 'ConstantOfShape':
            value = a('value', torch.zeros(1))
            return torch.full(x.tolist(), value.item(), dtype=value.dtype)
        if op == 'Range':
            return torch.arange(*(t.item() for t in args), dtype=x.dtype)
        if op == 'Cast':
            dtype = torch.from_numpy(np.empty((), onnx.helper.tensor_dtype_to_np_dtype(attrs['to']))).dtype
            if dtype == torch.float16:
                # Legacy AMP rounds the input image before the first transpose.
                # Preserve that rounding and keep the network arithmetic in FP32.
                if self.morph_dfm and self.values.get(x) == 0:
                    x = emit('cast', x, dtype=dtype)
                dtype = torch.float32
            return x if x.dtype == dtype else emit('cast', x, dtype=dtype)
        if op == 'Concat':
            if isinstance(x, _ChannelSlice):
                return self._join_channels(args, attrs['axis'])
            return emit('cat', *args, dim=attrs['axis'])
        if op == 'Transpose':
            return emit('permute', x, dims=tuple(a('perm', reversed(range(x.ndim)))))
        if op in ('Unsqueeze', 'Squeeze'):
            axes = rest[0].tolist() if rest else attrs['axes']
            for dim in sorted(axes, reverse=op == 'Squeeze'):
                x = emit(op.lower(), x, dim=dim)
            return x
        if op == 'Flatten' and a('axis', 1) == 1:
            return emit('flatten', x, start_dim=1)
        if op == 'Reshape':
            shape = tuple(d or x.shape[i] for i, d in enumerate(rest[0].tolist()))
            return emit('reshape', x, shape=shape)
        if op in ('ReduceMean', 'ReduceSum'):
            axes = rest[0].tolist() if rest else a('axes', range(x.ndim))
            return emit('mean' if op == 'ReduceMean' else 'sum', x,
                        dim=tuple(axes), keepdim=bool(a('keepdims', 1)))
        if op == 'Pad':
            pads = rest[0].tolist() if rest else attrs['pads']
            pairs = list(zip(pads[:x.ndim], pads[x.ndim:]))
            while pairs and pairs[0] == (0, 0):
                pairs.pop(0)
            if not pairs:
                return x
            mode = a('mode', 'constant')
            value = rest[1].item() if len(rest) > 1 and rest[1] is not None else a('value', 0.)
            return emit('pad', x, pad=sum(reversed(pairs), ()), mode=mode,
                        value=value if mode == 'constant' else None)
        if op == 'Slice':
            start, end = rest[:2]
            axes = rest[2].tolist() if len(rest) > 2 else range(len(start))
            steps = rest[3].tolist() if len(rest) > 3 else [1]*len(start)
            if self.morph_dfm and (start.is_meta or end.is_meta):
                if x.ndim != 4 or 1 not in axes or any(step != 1 for step in steps):
                    raise ValueError('Expected an AMP channel slice')
                return _ChannelSlice(x, start, end, axes.index(1))
            return emit('slice', x, spans=tuple(zip(axes, start.tolist(), end.tolist(), steps)))
        if op in ('Expand', 'Tile'):
            arg = 'sizes' if op == 'Expand' else 'dims'
            return emit(op.lower(), x, **{arg: tuple(rest[0].tolist())})
        if op == 'Clip':
            lo, hi = (t.item() if t is not None else None for t in rest)
            return emit('clip', x, min=lo, max=hi)
        if op == 'Resize':
            mode = {'nearest': 'nearest', 'linear': 'bilinear'}[attrs['mode']]
            shape = ({'size': tuple(rest[2].tolist()[2:])} if len(rest) == 3
                     else {'scale_factor': tuple(rest[1].tolist()[2:])})
            return emit('resize', x, mode=mode, align_corners=False if mode == 'bilinear' else None,
                        **shape)
        if op == 'DepthToSpace':
            if a('mode', 'DCR') == 'CRD':
                return emit('pixel_shuffle', x, upscale_factor=attrs['blocksize'])
            return emit('depth_to_space', x, block=attrs['blocksize'])
        raise ValueError(f'Unsupported operation: {op}')


def import_model(path):
    """Read a local, self-contained model and emit a portable weights-only checkpoint."""
    path = Path(path)
    graph = onnx.load(path, load_external_data=False).graph
    values = {v.name: _tensor(v) for v in graph.initializer}
    inputs = [(v.name, tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
              for v in graph.input if v.name not in values]
    builder = _Builder(inputs)
    values.update((name, t) for (name, _), t in zip(inputs, builder.values))
    values[''] = None
    for node in graph.node:
        attrs = {a.name: _attribute(a) for a in node.attribute}
        args = [values[name] for name in node.input]
        try:
            out = builder.lower(node.op_type, args, attrs)
        except Exception as exc:
            raise ValueError(f'{node.op_type} ({node.output[0]}): {exc}') from exc
        values[node.output[0]] = out
    names = [v.name for v in graph.output]
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    model = dict(format=1, sha256=digest, inputs=inputs, outputs=names,
                 results=[builder.key(values[name]) for name in names],
                 weights=builder.weights, layers=builder.layers)
    if path.name == 'inswapper_128.onnx':
        # The identity projection is an initializer outside the inference graph.
        model['identity_map'] = values[graph.initializer[-1].name]
    return model
