import cv2
import numpy as np
import pytest
import torch

from xlib.image import ImageProcessor
from xlib.torch import image as im


def test_layout_and_bgr():
    pixels = np.arange(3*8*6, dtype=np.uint8).reshape(8, 6, 3)
    t = im.from_image(pixels, 'cpu')
    assert tuple(t.shape) == (3, 8, 6)
    np.testing.assert_array_equal(im.to_image(t, uint8=True), pixels)
    np.testing.assert_array_equal(im.to_image(t.flip(0), uint8=True), pixels[..., ::-1])
    torch.testing.assert_close(im.lab_to_bgr(im.bgr_to_lab(t)), t, atol=3e-5, rtol=0)


def test_nearest_resize_and_asymmetric_zero_padding():
    pixels = np.arange(3 * 7 * 9, dtype=np.uint8).reshape(7, 9, 3)
    expected = ImageProcessor(pixels).resize(
        (15, 12), interpolation=ImageProcessor.Interpolation.NEAREST).pad(1, 4, 2, 3)
    resized = im.resize(im.from_image(pixels, 'cpu'), (12, 15), 'nearest')
    padded = torch.nn.functional.pad(resized, (2, 3, 1, 4))
    np.testing.assert_array_equal(im.to_image(padded, uint8=True), expected.get_image('HWC'))


def test_mask_selection_cutoff_and_empty_mask():
    m = torch.tensor([[[.49, .5], [.51, 1.]]])
    torch.testing.assert_close(im.combine_masks([m], 2, 'cpu', binary=True), (m > .5).float())
    torch.testing.assert_close(im.combine_masks([m, m], 2, 'cpu', binary=False), m.square())
    torch.testing.assert_close(im.combine_masks([], 2, 'cpu', binary=True), torch.ones_like(m))


@pytest.mark.parametrize('erode,blur', [(0, 0), (5, 0), (-5, 3), (2, 12), (0, 25)])
def test_cpu_morphology_and_border_fade(erode, blur):
    mask = np.random.default_rng(8).random((48, 40, 1), np.float32)
    expected = ImageProcessor(mask).erode_blur(erode, blur, fade_to_border=True).get_image('HWC')
    actual = im.soften(im.from_image(mask, 'cpu'), erode, blur, opencv=True)
    np.testing.assert_allclose(im.to_image(actual), expected, atol=1e-6)


@pytest.mark.parametrize('mode,flag', [('bilinear', cv2.INTER_LINEAR), ('bicubic', cv2.INTER_CUBIC),
                                      ('lanczos4', cv2.INTER_LANCZOS4)])
def test_resize_and_affine(mode, flag):
    pixels = np.random.default_rng(43).random((27, 35, 3), np.float32)
    tensor = im.from_image(pixels, 'cpu')
    mat = cv2.getRotationMatrix2D((15, 8), -22, .8)
    expected = cv2.warpAffine(pixels, mat, (32, 31), flags=flag)
    result = im.warp(tensor, mat, (31, 32), mode=mode, opencv=True)
    np.testing.assert_allclose(im.to_image(result), expected, atol=1e-5)
    expected = cv2.resize(pixels, (34, 29), interpolation=flag)
    result = im.resize(tensor, (29, 34), mode)
    np.testing.assert_allclose(im.to_image(result), expected, atol=1e-5)


def test_opacity_before_unclipped_compression():
    frame = torch.tensor([.2, 1.])
    face = torch.tensor([.9, 1.])
    mask = torch.ones_like(frame)
    actual = im.compose(frame, face, mask, .5, 127)
    torch.testing.assert_close(actual, torch.tensor([1., 1.5]))


@pytest.mark.parametrize('channels', [1, 3])
def test_shared_sampling_grid_for_dfm_and_insight_masks(channels):
    from modelhub.runtime import DeviceSpec
    from modelhub.torch.merger import TorchMerger
    from tools.parity.pipeline import merge_settings

    device = DeviceSpec('torch', 'cpu')
    merger = TorchMerger(device)
    # Exercise the OpenCL-compatible mask rules on CPU-only test hosts too.
    merger.opencv = False
    state = merge_settings(device, face_mask_erode=0, face_mask_blur=0)
    face = np.random.default_rng(123).integers(0, 256, (16, 16, 3), np.uint8)
    mask = np.full((16, 16, channels), 255, np.uint8)
    mask[:4] = 0
    result = merger.merge(state, np.zeros_like(face), 16, face, mask, None, face, mask,
                          np.eye(2, 3), 16, 16, True)
    expected = face.astype(np.float32) / 255
    expected[:4] = 0
    np.testing.assert_allclose(result, expected, atol=1e-6)
