"""FaceMerger's tensor implementation, using the worker settings for this frame."""

import warnings
from functools import lru_cache

import numpy as np
import torch

from xlib import appargs
from xlib.math import Affine2DUniMat
from xlib.torch import image as im
from .graph import capture_cuda_graph
from .session import torch_device


@lru_cache(None)
def _merge_stream(device):
    # Repeated settings changes can cycle through the CUDA stream pool and
    # reuse a DFM capture stream while its graph is still live.
    return torch.cuda.Stream(device=device)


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
        self._can_replay = (not self.opencv and not torch.version.hip
                            and appargs.get_arg_str('DFL_DEVICE') == 'NVIDIA'
                            and appargs.get_arg_bool('DFM_CUDA_GRAPH'))
        self._previous = self._graph_key = self._graph = None
        self.occlusion = None
        self._visibility_stream = self._visibility_key = self._visibility_graph = None

    def set_occlusion(self, path):
        if path == (self.occlusion.path if self.occlusion is not None else None):
            return
        from .occlusion import OcclusionMask
        # Replay retains the chosen network and its weights.
        self._previous = self._graph_key = self._graph = None
        self._visibility_key = self._visibility_graph = None
        self.occlusion = OcclusionMask(path, self.device) if path else None

    @torch.inference_mode()
    def start_occlusion(self, aligned):
        """Run the current frame's occlusion model on a separate CUDA stream."""
        if self.occlusion is None or not self._can_replay or aligned is None:
            return aligned, None

        def infer(base):
            return base, self.occlusion(base)

        key = (aligned.shape, aligned.dtype)
        try:
            if self._visibility_stream is None:
                self._visibility_stream = torch.cuda.Stream(device=self.device)
            with torch.cuda.stream(self._visibility_stream):
                image = im.upload(aligned, self.device)
                if key != self._visibility_key:
                    self._visibility_graph = capture_cuda_graph(infer, (image,), stream=self._visibility_stream)
                    self._visibility_key = key
                return self._visibility_graph(image)
        except RuntimeError as error:
            self._can_replay = False
            warnings.warn(f'Occlusion replay unavailable, using inline Torch: {error}', RuntimeWarning)
            return aligned, None

    def _layers(self, state, resolution, aligned, source, landmarks, swapped, celeb, replay, visibility=None):
        device, cpu = self.device, self.opencv
        placement = (state.face_x_offset, state.face_y_offset, state.face_scale) if self.occlusion else None

        def prepare(target, base, src, dst, points=None):
            _, mask = masks(state, resolution, src, dst, points, device, cpu)
            face = im.from_image(target, device)
            visible = visibility
            if self.occlusion is not None and visible is None:
                base = im.upload(base, device)
                visible = self.occlusion(base)
            if state.color_transfer == 'rct':
                face = im.transfer_color(face, im.from_image(base, device), mask, opencv=cpu, visibility=visible)
            if visible is not None:
                if placement != (0., 0., 1.):
                    # Undo the user's face placement on the visibility map.
                    # The foreground object stays at its original position.
                    x, y, scale = placement
                    mat = Affine2DUniMat.identity().source_translated(-x, -y)
                    mat = mat.source_scaled_around_center(scale, scale).invert()
                    h, w = visible.shape[1:]
                    visible = im.warp(visible, mat.to_exact_mat(w, h, w, h), (h, w), opencv=cpu)
                # A narrow obstruction must survive the normal face-edge blur.
                mask = torch.minimum(mask, visible)
            return mask, face

        if visibility is not None:
            torch.cuda.current_stream(device).wait_stream(self._visibility_stream)
        if not (replay and self._can_replay) or aligned is None or source is None or celeb is None:
            return prepare(swapped, aligned, source, celeb, landmarks)

        images = [swapped, aligned, source, celeb]
        if state.face_mask_lmrks:
            images.append(landmarks)
        inputs = [im.upload(image, device) for image in images]
        # Captured visibility lives in a fixed output buffer of the mask graph.
        # Retain that graph and recapture if the buffer is replaced.
        mask_graph = self._visibility_graph if visibility is not None else None
        key = (mask_graph, resolution, state.face_mask_source, state.face_mask_celeb, state.face_mask_lmrks,
               state.face_mask_erode, state.face_mask_blur, state.color_transfer, placement,
               tuple((x.shape, x.stride(), x.dtype) for x in inputs))

        # Wait for stable crop settings and retain only the most recent graph.
        # Frame position, opacity and output rounding are applied after replay.
        repeat = key == self._previous
        self._previous = key
        if key == self._graph_key:
            return self._graph(*inputs)
        if not repeat:
            return prepare(*inputs)
        try:
            with torch.cuda.device(device):
                self._graph = capture_cuda_graph(prepare, inputs, stream=_merge_stream(device))
            self._graph_key = key
        except RuntimeError as error:
            self._can_replay = False
            warnings.warn(f'Merger graph unavailable, using eager Torch: {error}', RuntimeWarning)
            return prepare(*inputs)
        return self._graph(*inputs)

    @torch.inference_mode()
    def merge(self, state, frame, resolution, aligned, source_mask, landmarks_mask,
              swapped, celeb_mask, matrix, width, height, do_color_compression, *,
              output_uint8=False, round_uint8=False, visibility=None):
        device, cpu = self.device, self.opencv
        # Only the last face can be quantized. Intermediate merges need floats.
        as_bytes = output_uint8 and do_color_compression and device.type == 'cuda' and not torch.version.hip
        direct = (as_bytes and state.interpolation == 'bilinear' and frame.dtype == np.uint8
                  and frame.shape == (height, width, 3))
        mask, face = self._layers(state, resolution, aligned, source_mask, landmarks_mask,
                                  swapped, celeb_mask, direct, visibility)
        size = height, width
        if state.interpolation == 'bilinear':
            # The same grid works for DFM masks and the three-channel Insight masks.
            crops = torch.cat((mask, face))
            if direct and mask.shape[0] == 1 and face.shape[0] == 3 and crops.dtype == torch.float32:
                from .cuda_kernels import compose_frame
                result = compose_frame(frame, crops, matrix, state.face_opacity,
                                       float(state.color_compression), round_uint8)
                if result is not None:
                    return result
            warped = im.warp(crops, matrix, size, opencv=cpu)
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
        return im.to_image(result, uint8=as_bytes, round_uint8=round_uint8)
