"""Optional NVIDIA image kernels compiled with the PyTorch runtime."""
import ctypes
from functools import lru_cache
import sys
import warnings

import torch

from xlib.torch import image as im

# cv2.INTER_LINEAR on float images uses half-pixel centers, double-precision
# coordinates and two successive float lerps. Quantize only after resampling.
_RESTORE = r"""
__device__ float bilinear(const float *p, int dx, int dy, float u, float v) {
    float a = fmaf(p[dx] - p[0], u, p[0]);
    float b = fmaf(p[dy + dx] - p[dy], u, p[dy]);
    return fmaf(b - a, v, a);
}

__device__ unsigned char as_byte(float a) {
    return (unsigned char)fminf(255.f, fmaxf(0.f, a * 255.f));
}

extern "C" __global__ void restore(const float *src, const float *face,
                                    const float *celeb, unsigned char *out,
                                    int iw, int ih, int ow, int oh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int size = ow * oh;
    if (i >= size) return;
    double x = fmax(0., (i % ow + .5) * ((double)iw / ow) - .5);
    double y = fmax(0., (i / ow + .5) * ((double)ih / oh) - .5);
    int ix = (int)x, iy = (int)y;
    int pos = iy * iw + ix;
    int dx = ix + 1 < iw, dy = iy + 1 < ih ? iw : 0;
    float u = (float)(x - ix), v = (float)(y - iy);
    out[i] = as_byte(bilinear(src + pos, dx, dy, u, v));
    out[4 * size + i] = as_byte(bilinear(celeb + pos, dx, dy, u, v));
    for (int c = 0; c != 3; ++c)
        out[size + 3 * i + c] = as_byte(bilinear(face + 3 * pos + c, 3 * dx, 3 * dy, u, v));
}
"""


def _bind_launch(kernel):
    # Torch 2.14 opens the driver for every launch. Bind it once to avoid
    # creating ctypes reference cycles in the frame loop.
    from torch.cuda._utils import _check_cuda, _get_gpu_runtime_library

    launch = _get_gpu_runtime_library().cuLaunchKernel

    def run(*, grid, block, args):
        # These two kernels take device pointers, int32 and double arguments.
        values = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                if not arg.is_cuda:
                    raise ValueError('Expected a CUDA tensor')
                values.append(ctypes.c_void_p(arg.data_ptr()))
            elif isinstance(arg, int):
                values.append(ctypes.c_int(arg))
            else:
                values.append(ctypes.c_double(arg))
        pointers = (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        _check_cuda(launch(kernel.func, *grid, *block, 0, stream, pointers, None))

    return run


def _compile(source, name, device):
    # torch.cuda._compile_kernel also looks for a system CUDA Toolkit.
    # These kernels use only NVRTC builtins, so the wheel is sufficient.
    from torch.cuda._utils import _get_nvrtc_library, _cuda_load_module

    nvrtc = _get_nvrtc_library()
    program = ctypes.c_void_p()
    major, minor = torch.cuda.get_device_capability(device)
    options = (ctypes.c_char_p * 2)(f'--gpu-architecture=sm_{major}{minor}'.encode(), b'--fmad=false')

    def check(status):
        if status:
            raise RuntimeError(f'NVRTC error {status}')

    check(nvrtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), None, 0, None, None))
    try:
        check(nvrtc.nvrtcCompileProgram(program, len(options), options))
        size = ctypes.c_size_t()
        check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        binary = ctypes.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetCUBIN(program, binary))
        kernel = _cuda_load_module(binary.raw, [name])[name]
        return _bind_launch(kernel) if isinstance(getattr(kernel, 'func', None), ctypes.c_void_p) else kernel
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


@lru_cache(None)
def compile_kernel(device, source, name):
    # A module belongs to its CUDA context. Cache an unavailable kernel too.
    try:
        with torch.cuda.device(device):
            return _compile(source, name, device)
    except (OSError, RuntimeError, ImportError, AttributeError, TypeError) as exc:
        warnings.warn(f'{name} unavailable, using regular Torch operations: {exc}', RuntimeWarning)
        return None


def restore_dfm(values, size, on_device=None):
    """Return the three byte crops in a single host allocation, or None for the regular path."""
    source, face, celeb = values
    device = source.device
    if (device.type != 'cuda' or torch.version.hip or source.ndim != 4 or
            source.shape[0] != 1 or source.shape[-1] != 1 or celeb.shape != source.shape or
            face.shape != (*source.shape[:3], 3) or
            any(t.device != device or t.dtype != torch.float32 for t in values)):
        return None
    ih, iw = source.shape[1:3]
    oh, ow = size
    # OpenCV uses different rounding at replicated RGB edges for large
    # upscales. Preserve that result and degenerate images on the host.
    if min(ih, iw, oh, ow) < 2 or oh >= 3*ih or ow >= 3*iw:
        return None
    kernel = compile_kernel(device, _RESTORE, 'restore')
    if kernel is None:
        return None
    n = oh * ow
    out = torch.empty(5*n, dtype=torch.uint8, device=device)
    with torch.cuda.device(device):
        kernel(grid=((n+255)//256, 1, 1), block=(256, 1, 1),
               args=[source.contiguous(), face.contiguous(), celeb.contiguous(), out, iw, ih, ow, oh])

    def views(pixels):
        return (pixels[:n].reshape(1, oh, ow, 1), pixels[n:4*n].reshape(1, oh, ow, 3),
                pixels[4*n:].reshape(1, oh, ow, 1))

    # Submit the merge before downloading the preview. No device references
    # cross a process boundary or survive the next DFM graph replay.
    if on_device is not None:
        on_device(*(crop[0] for crop in views(out)))
    return views(out.cpu().numpy())


_COMPOSE = r"""
// Preserve the normalized coordinates used by grid_sample with align_corners=False.
__device__ float project(float a, float b, float c, int x, int y, int size) {
    float pixel = x * a + y * b + c;
    float g = (2.f * pixel + 1.f) * (1.f / size) - 1.f;
    return fmaf(g + 1.f, (float) size, -1.f) * .5f;
}

__device__ float sample(const float *src, int w, int h, int x, int y,
                        float nw, float ne, float sw, float se) {
    float output = 0.f;
    if (y >= 0) {
        if (x >= 0)    output = fmaf(nw, src[y*w+x], output);
        if (x + 1 < w) output = fmaf(ne, src[y*w+x+1], output);
    }
    if (y + 1 < h) {
        if (x >= 0)    output = fmaf(sw, src[(y+1)*w+x], output);
        if (x + 1 < w) output = fmaf(se, src[(y+1)*w+x+1], output);
    }
    return output;
}

// Sample only inside the crop. Compression also applies to the background.
extern "C" __global__ void compose_frame(
        const unsigned char *frame, const float *crops, unsigned char *out,
        int width, int height, int w, int h,
        double a, double b, double c, double d, double e, double f,
        double opacity, double k, double step, double bias, int round_bytes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width*height) return;
    int x = i % width, y = i / width;
    float u = project(a,b,c,x,y,w);
    float v = project(d,e,f,x,y,h);
    float alpha = 0.f;
    int ix = 0, iy = 0;
    float nw = 0.f, ne = 0.f, sw = 0.f, se = 0.f;
    if (u > -1.f && v > -1.f && u < w && v < h) {
        ix = (int)floorf(u);
        iy = (int)floorf(v);
        float l = (ix + 1) - u, r = u - ix;
        float t = (iy + 1) - v, btm = v - iy;
        nw = l*t; ne = r*t; sw = l*btm; se = r*btm;
        alpha = sample(crops, w,h,ix,iy,nw,ne,sw,se);
        alpha = alpha <= 1.f/255.f ? 0.f : fminf(1.f,alpha);
    }
    for (int ch = 0; ch < 3; ++ch) {
        int j = 3*i + ch;
        float value = frame[j] * (1.f/255.f);
        if (alpha > 0.f) {
            float face = sample(crops + (ch+1)*w*h, w,h,ix,iy,nw,ne,sw,se);
            face = fminf(1.f, fmaxf(0.f, face));
            float bg = value * (1.f - alpha);
            if (opacity != 1.)
                bg += value * alpha * (float)(1. - opacity);
            value = bg + face * alpha * (float)opacity;
        }
        if (k)
            value = floorf(value * (float)k) * (float)step + (float)bias;
        float pixel = fminf(255.f, fmaxf(0.f, value * 255.f));
        out[j] = (unsigned char)(round_bytes ? __float2int_rn(pixel) : (int)pixel);
    }
}
"""


@lru_cache(None)
def _upload_stream(device):
    try:
        return torch.cuda.Stream(device=device)
    except RuntimeError:
        return None


def compose_frame(frame, crops, matrix, opacity, compression, rounded):
    """Warp one mask and three BGR channels straight into interleaved bytes."""
    device = crops.device
    kernel = compile_kernel(device, _COMPOSE, 'compose_frame')
    if kernel is None:
        return None
    height, width = frame.shape[:2]
    h, w = crops.shape[1:]
    # The CPU background is independent of the DFM and mask kernels already
    # queued on the current stream. Only the composite needs both inputs.
    transfer = _upload_stream(device)
    with torch.cuda.stream(transfer):
        background = im.upload(frame, device)
    current = torch.cuda.current_stream(device)
    if transfer is not None:
        current.wait_stream(transfer)
    output = torch.empty_like(background)
    k = max(4., 127. - compression) if compression else 0.
    # Match Torch's double-precision scalars before the kernel narrows to float.
    step, bias = (1. / k, 2. / k) if k else (0., 0.)
    with torch.cuda.device(device):
        kernel(grid=((width*height+255)//256, 1, 1), block=(256, 1, 1),
               args=[background, crops.contiguous(), output, width, height, w, h,
                     *im.inverse_affine(matrix), float(opacity), k, step, bias, int(rounded)])
    # Request pinned host storage for the full frame. Finish the copy on
    # the producing stream before exposing its pixels to NumPy.
    host = output.to('cpu', non_blocking=True)
    if sys.platform == 'win32':
        # Yield the worker CPU while the GPU finishes the frame.
        ready = torch.cuda.Event(blocking=True)
        ready.record(current)
        ready.synchronize()
    else:
        current.synchronize()
    return host.numpy()
