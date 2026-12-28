"""Parity metrics — single source of truth.

All functions are pure-numpy and deterministic. Tolerances are NOT defined here;
they live in the stage registry (harness.py) per the parity strategy document.
"""

from typing import Dict, List, Tuple

import numpy as np


def max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch: {a.shape} vs {b.shape}')
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def mean_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch: {a.shape} vs {b.shape}')
    if a.size == 0:
        return 0.0
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch: {a.shape} vs {b.shape}')
    if a.size == 0:
        return 0.0
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size or a.size == 0:
        raise ValueError(f'size mismatch: {a.size} vs {b.size}')
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(a, b) / (na * nb))


def mask_iou(a: np.ndarray, b: np.ndarray, threshold: float = 0.5, *, peak=1.) -> float:
    """Use the same absolute threshold for both masks, including dim masks."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch: {a.shape} vs {b.shape}')
    am, bm = a >= threshold * peak, b >= threshold * peak
    inter = np.logical_and(am, bm).sum()
    union = np.logical_or(am, bm).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    """PSNR in dB for 0..peak-scale images (peak=255 for uint8-scale, 1.0 for 0..1)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch: {a.shape} vs {b.shape}')
    if a.size == 0:
        return float('inf')
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float('inf')
    return float(10.0 * np.log10((peak * peak) / mse))


def ssim(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> float:
    """Pure-numpy global-window SSIM (mean over the whole image window).

    A pragmatic global-window variant (not the sliding 11×11 window) is sufficient
    for parity triage; it is deterministic and dependency-free. C1/C2 use the
    standard 0.01*peak / 0.03*peak constants.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch: {a.shape} vs {b.shape}')
    if a.size == 0:
        return 1.0
    c1 = (0.01 * peak) ** 2
    c2 = (0.03 * peak) ** 2
    ma = a.mean()
    mb = b.mean()
    va = a.var()
    vb = b.var()
    cov = ((a - ma) * (b - mb)).mean()
    return float(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2)))


# ---------------------------------------------------------------------------
# Box matching (T1 detector stage)
# ---------------------------------------------------------------------------

def box_iou(box_a: Tuple[float, float, float, float],
            box_b: Tuple[float, float, float, float]) -> float:
    """IoU for xywh (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax1, ay1 = ax, ay
    ax2, ay2 = ax + aw, ay + ah
    bx1, by1 = bx, by
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def match_boxes(ref_boxes: List[Tuple], cand_boxes: List[Tuple],
                iou_threshold: float = 0.5) -> Dict:
    """Greedy IoU matching of candidate boxes to reference boxes.

    Returns dict with:
        n_ref, n_cand, n_matched,
        unmatched_ref, unmatched_cand (indices),
        match_iou (list of IoU values for matched pairs, in ref order where matched)
    """
    used_cand = set()
    matches: List[int] = [None] * len(ref_boxes)
    # order by descending reference box area (bigger first)
    order = sorted(range(len(ref_boxes)), key=lambda i: -ref_boxes[i][2] * ref_boxes[i][3])
    for ri in order:
        best_ci = None
        best_iou = iou_threshold
        for ci in range(len(cand_boxes)):
            if ci in used_cand:
                continue
            iou = box_iou(ref_boxes[ri], cand_boxes[ci])
            if iou > best_iou or (best_ci is None and iou == best_iou):
                best_iou = iou
                best_ci = ci
        if best_ci is not None:
            matches[ri] = best_ci
            used_cand.add(best_ci)

    matched = [ri for ri in range(len(ref_boxes)) if matches[ri] is not None]
    return {
        'n_ref': len(ref_boxes),
        'n_cand': len(cand_boxes),
        'n_matched': len(matched),
        'matches': matches,
        'unmatched_ref': [ri for ri in range(len(ref_boxes)) if matches[ri] is None],
        'unmatched_cand': [ci for ci in range(len(cand_boxes)) if ci not in used_cand],
        'match_iou': [box_iou(ref_boxes[ri], cand_boxes[matches[ri]]) for ri in matched],
    }


def compute_all(a: np.ndarray, b: np.ndarray, peak: float = 255.0) -> Dict[str, float]:
    """Full scalar metric bundle for two same-shape arrays."""
    return {
        'max_abs_err': max_abs_err(a, b),
        'mean_abs_err': mean_abs_err(a, b),
        'rmse': rmse(a, b),
        'cosine': cosine_similarity(a, b),
        'psnr_db': psnr(a, b, peak=peak),
        'ssim': ssim(a, b, peak=peak),
    }
