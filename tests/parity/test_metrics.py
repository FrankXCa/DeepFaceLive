"""Self-tests for the parity metrics (always runnable, no models needed)."""

import numpy as np
import pytest

from tools.parity import metrics as M


def test_identical_arrays_zero_err_infinite_psnr():
    a = np.arange(64, dtype=np.float32).reshape(8, 8)
    assert M.max_abs_err(a, a) == 0.0
    assert M.mean_abs_err(a, a) == 0.0
    assert M.rmse(a, a) == 0.0
    assert M.psnr(a, a) == float('inf')
    assert M.ssim(a, a) == pytest.approx(1.0, abs=1e-9)
    assert M.cosine_similarity(a, a) == pytest.approx(1.0)


def test_known_offsets():
    a = np.zeros(16, dtype=np.float32)
    b = np.full(16, 2.0, dtype=np.float32)
    assert M.max_abs_err(a, b) == 2.0
    assert M.mean_abs_err(a, b) == 2.0
    assert M.rmse(a, b) == 2.0
    # mse = 4 -> psnr = 10*log10(255^2/4)
    assert M.psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2 / 4.0))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        M.max_abs_err(np.zeros((2, 2)), np.zeros((3, 3)))


def test_mask_iou_identical_and_disjoint():
    m = np.array([[1, 1, 0, 0],
                  [1, 1, 0, 0],
                  [0, 0, 1, 1],
                  [0, 0, 1, 1]], dtype=np.float32)
    assert M.mask_iou(m, m) == pytest.approx(1.0)
    d = np.array([[0, 0, 1, 1],
                  [0, 0, 1, 1],
                  [1, 1, 0, 0],
                  [1, 1, 0, 0]], dtype=np.float32)
    assert M.mask_iou(m, d) == pytest.approx(0.0)
    # half-overlap
    h = np.array([[1, 1, 0, 0],
                  [1, 1, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=np.float32)
    # m has 8 on-pixels, h has 4 on-pixels, overlap 4 -> union 8 -> IoU 0.5
    assert M.mask_iou(m, h) == pytest.approx(4.0 / 8.0)


def test_box_iou_and_matching():
    a = (10.0, 10.0, 100.0, 100.0)
    b = (15.0, 10.0, 100.0, 100.0)
    # intersection 95*100, union 100*100*2 - 9500
    iou = M.box_iou(a, b)
    assert iou == pytest.approx(9500.0 / (20000.0 - 9500.0))
    assert M.box_iou(a, (200.0, 200.0, 50.0, 50.0)) == 0.0

    ref = [(0.0, 0.0, 10.0, 10.0), (100.0, 100.0, 10.0, 10.0)]
    cand = [(1.0, 0.0, 10.0, 10.0), (100.0, 100.0, 10.0, 10.0)]
    m = M.match_boxes(ref, cand, iou_threshold=0.5)
    assert m['n_matched'] == 2
    assert m['unmatched_ref'] == []
    assert m['unmatched_cand'] == []


def test_cosine_orthogonal():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert M.cosine_similarity(a, b) == pytest.approx(0.0)
