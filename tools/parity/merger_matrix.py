"""Validate live FaceMerger settings against recorded faces and masks."""

import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from apps.DeepFaceLive.backend.FaceMerger import FaceMergerWorker, Sheet
from modelhub.runtime import DeviceSpec
from modelhub.torch.merger import TorchMerger
from xlib import avecl as cl

from .compare import compare_stage, read_manifest, read_stage
from .pipeline import mask_artifacts, merge_settings, warp_artifact
from .samples import FIXTURES, OUTPUT
from .run_reference import inputs_for_run


def settings(full=False):
    for flags, color, opacity in product(range(8), ('none', 'rct'), (1., .65)):
        ranges = [(-4, 0, 5), (0, 5, 16), (0, 1, 127), ('bilinear', 'bicubic', 'lanczos4')]
        variants = product(*ranges) if full else zip(*ranges)
        for erode, blur, amount, interp in variants:
            yield dict(face_mask_source=bool(flags & 1), face_mask_celeb=bool(flags & 2),
                       face_mask_lmrks=bool(flags & 4), color_transfer=color, face_opacity=opacity,
                       face_mask_erode=erode, face_mask_blur=blur, color_compression=amount,
                       interpolation=interp)


def payload(reference, name, frame, info, size):
    align = read_stage(reference, name, 'T7', info)
    masks = read_stage(reference, name, 'T3', info)
    faces = read_stage(reference, name, 'T5', info)
    def crop(array):
        return cv2.resize(array, (size, size)).reshape(size, size, -1)
    side = size + size // 2
    mat = cv2.getRotationMatrix2D((size/2, size/2), 11., 1.12)
    mat[:, 2] += (size * .21, size * .24)
    return (cv2.resize(frame, (side, side)), size, crop(align['0.aligned']),
            crop(faces['0.dfm0.source_mask']), crop(masks['0.landmarks_mask']),
            crop(faces['0.dfm0.face_u8']), crop(faces['0.dfm0.celeb_mask']),
            mat.astype(np.float32), side, side, True)


def check(reference, out, full=False, size=96):
    manifest = read_manifest(reference)
    if not manifest['dfms']:
        raise ValueError('Record the merger matrix inputs with at least one DFM model')
    gpu = manifest['merger'] == 'opencl'
    if gpu:
        cl.set_default_device(cl.get_best_device())
    spec = DeviceSpec('torch', 'cuda' if gpu else 'cpu')
    candidate = TorchMerger(spec)
    if candidate.device.type != spec.backend:
        raise RuntimeError('Requested Torch merger unavailable')
    worker = FaceMergerWorker(Sheet.Worker())
    merge = worker._merge_on_gpu if gpu else worker._merge_on_cpu
    samples = inputs_for_run(FIXTURES)
    results, isolated = [], []
    out.mkdir(parents=True, exist_ok=True)
    for name, info in manifest['fixtures'].items():
        if 'video' not in samples[name]['manifest']:
            continue
        args = payload(reference, name, samples[name]['frames']['frame_0'], info, size)
        seen_masks, seen_filters = set(), set()
        for i, params in enumerate(settings(full)):
            worker._state = state = merge_settings(spec, **params)
            # Opacity and color compression only affect T8. Check each distinct
            # T6 mask setting and T7 interpolation once for each source crop.
            mask_key = tuple(v for k, v in params.items() if k.startswith('face_mask_'))
            if mask_key not in seen_masks:
                seen_masks.add(mask_key)
                reference_masks = mask_artifacts(args[2:7], state, manifest['merger'])
                actual_masks = mask_artifacts(args[2:7], state, candidate)
                check_mask = compare_stage('T6', {}, reference_masks, actual_masks)
                isolated.append(dict(fixture=name, stage='T6', settings=params, **check_mask))
            if state.interpolation not in seen_filters:
                seen_filters.add(state.interpolation)
                warp_args = args[5], args[7], args[8], args[9], state.interpolation
                ref_warp = warp_artifact(*warp_args, manifest['merger'])
                actual_warp = warp_artifact(*warp_args, candidate)
                check_warp = compare_stage('T7', {}, {'warp': ref_warp}, {'warp': actual_warp})
                isolated.append(dict(fixture=name, stage='T7', settings=params, **check_warp))
            ref = merge(*args)
            actual = candidate.merge(state, *args)
            row = compare_stage('T8', {}, {'merged': ref}, {'merged': actual})
            results.append(dict(fixture=name, settings=params, **row))
            if i % 256 == 0:
                print(name, i, 'differences', sum(x['status'] != 'PASS' for x in results),
                      flush=True)
    failed = [r for r in results + isolated if r['status'] != 'PASS']
    summary = dict(cases=len(results), isolated=len(isolated), failures=len(failed), reference=manifest['merger'],
                   size=size, full=full)
    (out / 'matrix.json').write_text(json.dumps(dict(summary=summary, rows=results, isolated=isolated),
                                                 allow_nan=False), encoding='utf8')
    print(summary)
    return 2 if failed or not results else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--size', type=int, default=96)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return check(args.reference, args.out or OUTPUT / (args.reference.name + '-matrix'),
                 args.full, args.size)


if __name__ == '__main__':
    raise SystemExit(main())
