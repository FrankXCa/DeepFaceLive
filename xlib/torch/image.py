"""Single-frame image operations. Tensors use float32 CHW and BGR channel order."""

import numpy as np
import torch
from torch.nn import functional as F


def upload(image, device):
    # The final CPU read waits for the queued NVIDIA uploads.
    # Keep ROCm transfers synchronous.
    if torch.is_tensor(image):
        return image.to(device)
    return torch.from_numpy(np.ascontiguousarray(image)).to(device, non_blocking=not torch.version.hip)


def from_image(image, device):
    value = upload(image, device)
    if value.ndim == 2:
        value = value.unsqueeze(-1)
    value = value.permute(2, 0, 1)
    return value.float() / 255 if value.dtype == torch.uint8 else value.float()


def to_image(value, *, uint8=False, round_uint8=False):
    if uint8:
        value = (value * 255).clamp_(0, 255)
        if round_uint8:
            value.round_()
        value = value.to(torch.uint8)
    return value.permute(1, 2, 0).contiguous().cpu().numpy()


def _weights(delta, mode):
    distance = delta.abs()
    if mode == 'lanczos4':
        weights = torch.sinc(delta) * torch.sinc(delta / 4)
        return weights / weights.sum(-1, keepdim=True)
    # Catmull-Rom interpolation in the OpenCL kernel.
    return torch.where(distance < 1, 1 + distance.square() * (1.5 * distance - 2.5),
                       2 + distance * (-4 + distance * (2.5 - .5 * distance)))


def _sample(image, u, v, mode, *, replicate=False):
    c, h, w = image.shape
    if mode in ('bilinear', 'opencv_cubic'):
        grid = torch.stack(((2*u + 1) / w - 1, (2*v + 1) / h - 1), dim=-1)
        return F.grid_sample(image[None], grid[None], align_corners=False,
                             padding_mode='border' if replicate else 'zeros',
                             mode='bilinear' if mode == 'bilinear' else 'bicubic')[0]
    if mode not in ('bicubic', 'lanczos4'):
        raise ValueError(f'Unsupported interpolation {mode}')
    radius = 4 if mode == 'lanczos4' else 2
    offsets = torch.arange(1-radius, radius+1, device=image.device)
    rows = []
    # Tile the support of the wide filters to bound temporary memory at 4K.
    stripe = max(1, 65536 // u.shape[1])
    for x, y in zip(u.split(stripe), v.split(stripe)):
        ix = x.floor().long()[..., None] + offsets
        iy = y.floor().long()[..., None] + offsets
        wx = _weights(ix - x[..., None], mode)
        wy = _weights(iy - y[..., None], mode)
        if not replicate:
            wx *= (ix >= 0) & (ix < w)
            wy *= (iy >= 0) & (iy < h)
        ix = ix.clamp_(0, w-1)
        iy = iy.clamp_(0, h-1)
        out = image.new_zeros((c, *x.shape))
        for j in range(2*radius):
            pixels = image[:, iy[..., j, None], ix]
            out += (pixels * wx).sum(-1) * wy[..., j]
        rows.append(out)
    return torch.cat(rows, dim=1)


def resize(image, size, mode='bilinear'):
    """Resize to (height, width) with OpenCV pixel centers and replicated edges."""
    if mode != 'lanczos4':
        align = False if mode in ('bicubic', 'bilinear') else None
        return F.interpolate(image[None], size=size, mode=mode, align_corners=align)[0]
    h, w = size
    v, u = torch.meshgrid(torch.arange(h, device=image.device),
                          torch.arange(w, device=image.device), indexing='ij')
    return _sample(image, (u+.5)*image.shape[2]/w-.5, (v+.5)*image.shape[1]/h-.5,
                   mode, replicate=True)


def inverse_affine(matrix, *, opencv=False):
    (a,b,c), (d,e,f) = np.asarray(matrix, dtype=np.float64 if opencv else np.float32)
    det = a*e - b*d
    inv = 1./det if det != 0 else 0.
    return tuple(float(n*inv) for n in (e, -b, b*f-e*c, -d, a, d*c-a*f))


def warp(image, matrix, size, mode='bilinear', *, opencv=False):
    """Forward 2x3 pixel matrix, zero outside the source image."""
    h, w = size
    a,b,c,d,e,f = inverse_affine(matrix, opencv=opencv)
    dtype = torch.float64 if opencv else torch.float32
    x = torch.arange(w, device=image.device, dtype=dtype)
    y = torch.arange(h, device=image.device, dtype=dtype)[:, None]
    if opencv and mode == 'lanczos4':
        # The pinned OpenCV build uses continuous coordinates for linear
        # and cubic interpolation, and a 32-position table for Lanczos.
        def fixed(column, row):
            return ((column*1024).round() + (row*1024).round() + 16).div(
                32, rounding_mode='floor').float() / 32
        u, v = fixed(x*a, y*b+c), fixed(x*d, y*e+f)
    else:
        u, v = (x*a + y*b + c).float(), (x*d + y*e + f).float()
        if opencv and mode == 'bicubic':
            mode = 'opencv_cubic'
    return _sample(image, u, v, mode)


def combine_masks(masks, resolution, device, *, binary):
    if not masks:
        return torch.ones((1, resolution, resolution), device=device)
    product = masks[0]
    for mask in masks[1:]:
        product = product * mask
    return (product > .5).float() if binary else product[:1]


def soften(mask, erode, blur, *, opencv=False):
    """Radius-one circular morphology followed by border fade and Gaussian blur."""
    x = mask
    if erode:
        reduce = torch.minimum if erode > 0 else torch.maximum
        for _ in range(max(1, abs(int(erode)) // 2)):
            padded = F.pad(x, (1, 1, 1, 1))
            x = reduce(x, reduce(padded[:, :-2, 1:-1], padded[:, 2:, 1:-1]))
            x = reduce(x, reduce(padded[:, 1:-1, :-2], padded[:, 1:-1, 2:]))
    if not blur:
        return x
    border = int(blur) // 2
    if border:
        x = x.clone()
        x[:, :border] = x[:, -border:] = 0
        x[:, :, :border] = x[:, :, -border:] = 0
    sigma = blur * .25
    radius = round(4*sigma) if opencv else max(1, int(2*sigma))
    coords = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(coords.square() * (-.5 / (sigma*sigma)))
    kernel = kernel / kernel.sum()
    flat = x[:, None]
    flat = F.conv2d(flat, kernel[None, None, None, :], padding=(0, radius))
    return F.conv2d(flat, kernel[None, None, :, None], padding=(radius, 0))[:, 0]


def bgr_to_lab(image):
    rgb = torch.where(image > .04045, ((image+.055)/1.055).pow(2.4), image/12.92)
    b, g, r = rgb.unbind()
    xyz = torch.stack(((r*.412453+g*.357580+b*.180423)/.950456,
                       r*.212671+g*.715160+b*.072169,
                       (r*.019334+g*.119193+b*.950227)/1.088754))
    x, y, z = torch.where(xyz > (6/29)**3, xyz.pow(1/3), 7.787*xyz+4/29).unbind()
    return torch.stack((116*y-16, 500*(x-y), 200*(y-z)))


def lab_to_bgr(lab):
    light, a, b = lab.unbind()
    y = (light + 16) / 116
    xyz = torch.stack((y+a/500, y, y-b/200))
    x, y, z = torch.where(xyz > 6/29, xyz**3, (xyz-4/29)*3*(6/29)**2).unbind()
    x, z = x*.950456, z*1.088754
    bgr = torch.stack((x*.055648-y*.204043+z*1.057311,
                       -x*.969256+y*1.875991+z*.041556,
                       x*3.240479-y*1.53715-z*.498535)).clamp(0, 1)
    return torch.where(bgr > .0031308, 1.055*bgr.pow(1/2.4)-.055, bgr*12.92)


def transfer_color(target, source, mask, *, opencv=False, visibility=None):
    if opencv:
        # The CPU reference uses OpenCV's quantized Lab lookup tables.
        # Even a small color difference can cross the final compression bin.
        import cv2
        def convert(t, code):
            return torch.from_numpy(cv2.cvtColor(to_image(t), code)).permute(2, 0, 1)
        target = convert(target, cv2.COLOR_BGR2LAB)
        source = convert(source, cv2.COLOR_BGR2LAB)
    else:
        target, source = bgr_to_lab(target), bgr_to_lab(source)
    selected = mask >= .5
    # Both original paths include the zeroed pixels in the statistics.
    def stats(image, region):
        return torch.std_mean(image * region, dim=(-2, -1), correction=0, keepdim=True)
    std, mean = stats(target, selected)
    if visibility is None:
        other_std, other_mean = stats(source, selected)
    else:
        # Only the camera crop contains the obstruction. Estimate its colors
        # from visible pixels, retaining the original fraction of zero padding.
        visible = selected & (visibility > 0)
        other_std, other_mean = stats(source, visible)
        def area(region):
            return region.sum(dim=(-2, -1), dtype=source.dtype, keepdim=True)
        ratio = area(selected) / area(visible).clamp_min(1)
        # Both raw moments scale with the sampled area.
        variance = ratio * (other_std.square() + (1 - ratio) * other_mean.square())
        other_std, other_mean = variance.clamp_min(0).sqrt(), ratio * other_mean
    adjusted = (target - mean) * other_std / std.clamp_min(1e-8) + other_mean
    lab = torch.cat((adjusted[:1].clamp(0, 100), adjusted[1:].clamp(-127, 127)))
    return convert(lab, cv2.COLOR_LAB2BGR) if opencv else lab_to_bgr(lab)


def compose(frame, face, mask, opacity, compression):
    if opacity == 1:
        result = frame * (1-mask) + face * mask
    else:
        result = frame * (1-mask) + frame * mask * (1-opacity) + face * mask * opacity
    if compression:
        k = max(4., 127. - compression)
        result.mul_(k).floor_().div_(k).add_(2./k)
    return result
