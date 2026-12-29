"""FaceMerger's tensor implementation, using the worker settings for this frame."""

import torch

from xlib.torch import image as im
from .session import torch_device


def masks(state, resolution, source, celeb, landmarks, device, opencv):
    selected = [im.from_image(img, device) for enabled, img in (
        (state.face_mask_source, source), (state.face_mask_celeb, celeb),
        (state.face_mask_lmrks, landmarks)) if enabled]
    product = im.combine_masks(selected, resolution, device, binary=not opencv)
    return product, im.soften(product, state.face_mask_erode, state.face_mask_blur, opencv=opencv)


class TorchMerger:
    def __init__(self, spec):
        self.device = torch_device(spec)
        self.opencv = self.device.type == 'cpu'

    @torch.inference_mode()
    def merge(self, state, frame, resolution, aligned, source_mask, landmarks_mask,
              swapped, celeb_mask, matrix, width, height, do_color_compression, *,
              output_uint8=False, round_uint8=False):
        device, cpu = self.device, self.opencv
        _, mask = masks(state, resolution, source_mask, celeb_mask, landmarks_mask, device, cpu)
        face = im.from_image(swapped, device)
        if state.color_transfer == 'rct':
            face = im.transfer_color(face, im.from_image(aligned, device), mask, opencv=cpu)
        size = height, width
        if state.interpolation == 'bilinear':
            # The same grid works for DFM masks and the three-channel Insight masks.
            warped = im.warp(torch.cat((mask, face)), matrix, size, opencv=cpu)
            alpha, face = warped.split((mask.shape[0], face.shape[0]))
        else:
            alpha = im.warp(mask, matrix, size, opencv=cpu)
            face = im.warp(face, matrix, size, state.interpolation, opencv=cpu)
        cutoff = alpha < 1/255 if cpu else alpha <= 1/255
        alpha = alpha.masked_fill(cutoff, 0).clamp_max(1)
        if not cpu:
            face = face.clamp(0, 1)
        result = im.compose(im.from_image(frame, device), face, alpha, float(state.face_opacity),
                            float(state.color_compression) if do_color_compression else 0.)
        # Only the last face can be quantized. Preserve floats for subsequent merges.
        as_bytes = output_uint8 and do_color_compression and device.type == 'cuda' and not torch.version.hip
        return im.to_image(result, uint8=as_bytes, round_uint8=round_uint8)
