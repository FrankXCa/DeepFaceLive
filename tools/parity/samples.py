"""Recreate test inputs from the bundled videos and the synthetic recipe."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import cv2
import numpy as np

from .fixture import load_fixture, make_synthetic_frames, sha256_file

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / 'tests/parity/fixtures'
OUTPUT = ROOT / 'artifacts/parity'
SAMPLES = ROOT / 'build/samples'


def decode(recipe):
    """Sequential decoding avoids backend-dependent seeks to keyframes."""
    video = SAMPLES / recipe['video']
    if cv2.__version__ != recipe['opencv'] or sha256_file(video) != recipe['video_sha256']:
        raise ValueError('Reference video or OpenCV version differs from the recipe')
    frames = []
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        for i in range(max(recipe['indices']) + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode sample frame {i}')
            if i in recipe['indices']:
                frames.append(cv2.resize(frame, (recipe['width'], recipe['height']),
                                         interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return np.stack(frames)


def samples(fixtures=FIXTURES):
    for path in sorted(fixtures.glob('*/manifest.json')):
        recipe = json.loads(path.read_text(encoding='utf8'))
        if 'video' in recipe:
            images = decode(recipe)
        elif 'seed' in recipe:
            images = make_synthetic_frames(recipe['width'], recipe['height'], recipe['frames'], recipe['seed'])
        else:
            data = load_fixture(path.parent)
            data['sha256'] = sha256_file(path.parent / 'frames.npz')
            yield path.parent.name, data
            continue

        frames = {f'frame_{i}': frame for i, frame in enumerate(images)}
        archive = BytesIO()
        # Reproduce the original NPZ metadata on every OS, including Linux.
        with ZipFile(archive, 'w') as npz:
            for name, frame in frames.items():
                entry = ZipInfo(f'{name}.npy')
                entry.create_system = 0  # Windows, as in the recorded recipes
                entry.compress_type = ZIP_DEFLATED
                with npz.open(entry, 'w', force_zip64=True) as output:
                    np.save(output, frame, allow_pickle=False)
        digest = hashlib.sha256(archive.getbuffer()).hexdigest()
        if digest != recipe['frames_sha256']:
            raise ValueError(f'Recreated frames differ from the {path.parent.name} recipe')
        yield path.parent.name, dict(frames=frames, manifest=recipe, sha256=digest)


def local_models(directory):
    """Paths and hashes are for local reports only."""
    return [{'path': str(p.resolve()), 'bytes': p.stat().st_size,
             'sha256': sha256_file(p), 'source': 'local'}
            for p in sorted(directory.glob('*.dfm'))]
