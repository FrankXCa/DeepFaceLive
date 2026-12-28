"""Golden fixture handling for the parity harness.

A fixture is a directory containing:
    frames.npz      - named input arrays (uint8 BGR frames, named 'frame_<i>')
    masks.npz       - optional named mask arrays
    boxes.json      - optional pre-computed reference boxes (for detector-stage fixtures)
    manifest.json   - determinism flags + model SHA-256 hashes + creation metadata

Generation of the synthetic fixtures is scripted and deterministic (fixed seed).
See docs/modernization/PARITY_STRATEGY.md.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np


def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def make_synthetic_frames(width: int, height: int, n_frames: int,
                          seed: int = 20240101) -> np.ndarray:
    """Deterministic synthetic uint8 BGR frames: gradient + checkerboard + synthetic face region.

    Returns (n_frames, height, width, 3) uint8 array.
    """
    rng = np.random.default_rng(seed)
    ys = np.linspace(0, 1, height, dtype=np.float32)
    xs = np.linspace(0, 1, width, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    base = np.stack([gx * 255, gy * 255, (gx + gy) / 2 * 255], axis=-1)

    # 8x8 checkerboard overlay at low amplitude (exercises edge/masking paths)
    cy = np.arange(height)[:, None] // 8
    cx = np.arange(width)[None, :] // 8
    checker = ((cy + cx) % 2).astype(np.float32) * 16.0
    base += checker[..., None]

    frames = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for i in range(n_frames):
        f = base.copy().astype(np.float32)
        # synthetic 'face': ellipse + landmark ring, slowly translating
        t = i / max(1, n_frames - 1)
        cx_c = width * (0.35 + 0.30 * t)
        cy_c = height * 0.5
        rx = width * 0.15
        ry = height * 0.2
        ell = ((gx - cx_c) / rx) ** 2 + ((gy - cy_c) / ry) ** 2
        face = (ell <= 1.0).astype(np.float32)
        f += face[..., None] * np.array([40, 25, 15], dtype=np.float32)
        # landmark ring dots
        for k in range(8):
            ang = 2 * np.pi * k / 8
            lx = int(cx_c + rx * 0.8 * np.cos(ang))
            ly = int(cy_c + ry * 0.8 * np.sin(ang))
            f[ly - 2:ly + 3, lx - 2:lx + 3] = [200, 200, 200]
        noise = rng.integers(-2, 3, size=(height, width, 3)).astype(np.float32)
        frames[i] = np.clip(f + noise, 0, 255).astype(np.uint8)
    return frames


def save_fixture(fixture_dir: Path, frames: np.ndarray,
                 masks: Optional[Dict[str, np.ndarray]] = None,
                 boxes: Optional[list] = None,
                 notes: str = '') -> Path:
    fixture_dir.mkdir(parents=True, exist_ok=True)
    arrs = {f'frame_{i}': frames[i] for i in range(frames.shape[0])}
    np.savez_compressed(fixture_dir / 'frames.npz', **arrs)
    if masks:
        np.savez_compressed(fixture_dir / 'masks.npz', **masks)
    if boxes is not None:
        (fixture_dir / 'boxes.json').write_text(json.dumps(boxes, indent=1))
    manifest = {
        'frames': frames.shape[0],
        'width': frames.shape[2],
        'height': frames.shape[1],
        'dtype': str(frames.dtype),
        'notes': notes,
    }
    (fixture_dir / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    return fixture_dir


def load_fixture(fixture_dir: Path) -> Dict:
    manifest = json.loads((fixture_dir / 'manifest.json').read_text())
    out = {'manifest': manifest,
           'frames': {k: v for k, v in _npz(fixture_dir / 'frames.npz').items()}}
    mpath = fixture_dir / 'masks.npz'
    if mpath.exists():
        out['masks'] = _npz(mpath)
    bpath = fixture_dir / 'boxes.json'
    if bpath.exists():
        out['boxes'] = json.loads(bpath.read_text())
    return out


def record_model_hashes(model_paths: Dict[str, Path]) -> Dict[str, str]:
    """SHA-256 of each model file; a missing file is recorded as null (fixture SKIPS)."""
    return {name: (sha256_file(p) if Path(p).exists() else None) for name, p in model_paths.items()}


def _npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
