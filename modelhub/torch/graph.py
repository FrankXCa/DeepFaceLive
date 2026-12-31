"""Native FP32 inference graphs for the models distributed with DeepFaceLive.

A checkpoint consists of tensors, input/output metadata and calls to the
Torch operations below. Build the FX module once, outside the frame loop.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _cat(*xs, dim):
    return torch.cat(xs, dim=dim)


def _slice(x, *, spans):
    index = [slice(None)] * x.ndim
    for axis, start, end, step in spans:
        if step < 0:
            start, end, step = slice(start, end, step).indices(x.shape[axis])
            ix = torch.arange(start, end, step, device=x.device)
            x = x.index_select(axis, ix)
        else:
            index[axis] = slice(start, end, step)
    return x[tuple(index)]


def _gather(x, indices, *, axis):
    axis %= x.ndim
    shape = x.shape[:axis] + indices.shape + x.shape[axis + 1:]
    return x.index_select(axis, indices.reshape(-1) % x.shape[axis]).reshape(shape)


def _expand(x, *, sizes):
    return x.expand(torch.broadcast_shapes(x.shape, sizes))


def _cast(x, *, dtype):
    return x.to(dtype=dtype)


def _depth_to_space(x, *, block):
    n, c, h, w = x.shape
    return x.reshape(n, block, block, -1, h, w).permute(0, 3, 4, 1, 5, 2).reshape(
        n, c // (block ** 2), h * block, w * block)


OPS = {
    'add': torch.add, 'sub': torch.sub, 'mul': torch.mul, 'div': torch.div,
    'sqrt': torch.sqrt, 'reciprocal': torch.reciprocal, 'pow': torch.pow,
    'matmul': torch.matmul, 'neg': torch.neg,
    'floor': torch.floor, 'less': torch.lt, 'equal': torch.eq, 'where': torch.where,
    'maximum': torch.maximum,
    'relu': torch.relu, 'tanh': torch.tanh, 'sigmoid': torch.sigmoid,
    'leaky_relu': F.leaky_relu, 'prelu': F.prelu, 'linear': F.linear,
    'conv2d': F.conv2d, 'conv_transpose2d': F.conv_transpose2d,
    'batch_norm': F.batch_norm, 'max_pool2d': F.max_pool2d, 'pad': F.pad,
    'resize': F.interpolate, 'flatten': torch.flatten, 'reshape': torch.reshape,
    'permute': torch.permute, 'unsqueeze': torch.unsqueeze, 'squeeze': torch.squeeze,
    'sum': torch.sum, 'mean': torch.mean, 'cat': _cat, 'slice': _slice,
    'gather': _gather, 'clip': torch.clamp, 'expand': _expand, 'tile': torch.tile,
    'cast': _cast, 'depth_to_space': _depth_to_space, 'pixel_shuffle': F.pixel_shuffle,
}


def build_module(checkpoint):
    """Compile a weights-only checkpoint into an nn.Module with native Torch ops."""
    root = nn.Module()
    graph = torch.fx.Graph()
    values = {i: graph.placeholder(f'input_{i}') for i in range(len(checkpoint['inputs']))}
    for key, tensor in checkpoint['weights'].items():
        name = f'w{key}'
        root.register_buffer(name, tensor)
        values[key] = graph.get_attr(name)
    for key, op, args, kwargs in checkpoint['layers']:
        operands = tuple(values[i] if i is not None else None for i in args)
        values[key] = graph.call_function(OPS[op], operands, kwargs)
    graph.output(tuple(values[i] for i in checkpoint['results']))
    graph.eliminate_dead_code()
    return torch.fx.GraphModule(root, graph).eval()


def select_outputs(net, indices):
    """Share weights with net and omit branches that only feed unused outputs."""
    graph = torch.fx.Graph()
    outputs = graph.graph_copy(net.graph, {})
    graph.output(tuple(outputs[i] for i in indices))
    graph.eliminate_dead_code()
    return torch.fx.GraphModule(net, graph).eval()


def capture_cuda_graph(net, args, *, stream=None):
    """Prepare a single fixed-shape graph. The result buffers are reused."""
    args = tuple(x.clone() for x in args)
    if stream is None:
        stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            net(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        values = net(*args)

    def replay(*images):
        for buf, image in zip(args, images, strict=True):
            buf.copy_(image)
        graph.replay()
        return values
    return replay
