"""Compare stored fixture artifacts. Each row represents one fixture and stage."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import metrics as M
from .fixture import sha256_file
from .harness import STAGES, DeviceSpec, StageRegistry, StageRunner, load_npz
from .report import write_report
from .run_reference import environment, inputs_for_run, model_hashes
from .samples import FIXTURES, OUTPUT


def compare_stage(key, inputs, ref_arts, cand_arts):
    result = dict(status='PASS', failures=[], metrics={})
    if not ref_arts or not cand_arts:
        return dict(result, status='SKIPPED',
                    reason='REFERENCE_MISSING' if not ref_arts else 'CANDIDATE_MISSING')
    failures = result['failures']
    if ref_arts.keys() != cand_arts.keys():
        failures.append(f'Artifact mismatch: {sorted(ref_arts.keys() ^ cand_arts.keys())}')
    for name, a in ref_arts.items():
        if name not in cand_arts:
            continue
        b = cand_arts[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            failures.append(f'{name}: {a.shape} {a.dtype} vs {b.shape} {b.dtype}')
            continue
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            failures.append(f'{name}: non-finite value')
            continue
        field = name.split('.')[-1]
        if field == 'boxes':
            match = M.match_boxes(a, b, iou_threshold=.98)
            result['metrics'][name] = {'matched': match['n_matched'],
                                       'min_iou': min(match['match_iou'], default=1.)}
            if match['unmatched_ref'] or match['unmatched_cand']:
                failures.append(f'{name}: unmatched boxes')
            continue
        if field == 'scores':
            boxes = name[:-6] + 'boxes'
            if boxes in ref_arts and boxes in cand_arts:
                match = M.match_boxes(ref_arts[boxes], cand_arts[boxes], iou_threshold=.98)
                if match['unmatched_ref'] or match['unmatched_cand']:
                    continue
                b = b[match['matches']]
        if not a.size:
            if key != 'T1':
                failures.append(f'{name}: empty artifact')
            continue
        peak = 255. if a.dtype == np.uint8 and field != 'product_mask' else 1.
        metrics = M.compute_all(a, b, peak)
        result['metrics'][name] = metrics
        if math.isinf(metrics['psnr_db']):
            metrics['psnr_db'] = None  # exact equality, valid JSON
        elif (STAGES[key].psnr and metrics['psnr_db'] < STAGES[key].psnr
              and not (field == 'landmarks_mask'
                       or field in ('product_mask', 'eroded_mask') and np.all((a == 0) | (a == 1)))):
            failures.append(f"{name}: PSNR {metrics['psnr_db']:.3f} dB")
        if metrics['mean_abs_err'] / peak > 1 / 255:
            failures.append(f"{name}: normalized MAE {metrics['mean_abs_err'] / peak:.6g}")
        if 'mask' in field:
            metrics['mask_iou'] = M.mask_iou(a, b, peak=peak)
            if metrics['mask_iou'] < .98:
                failures.append(f"{name}: mask IoU {metrics['mask_iou']:.5f}")
    if failures:
        result['status'] = 'FAIL'
    return result


def read_stage(directory, name, key, info):
    stage = info['stages'][key]
    if stage['status'] == 'SKIPPED':
        return {}
    path = directory / name / f'reference_{key}.npz'
    if sha256_file(path) != stage['sha256']:
        raise ValueError(f'Artifact changed: {name} {key}')
    return load_npz(path)


def read_manifest(directory):
    return json.loads((directory / 'manifest.json').read_text(encoding='utf8'))


def compare(reference, fixtures, out, candidate, target=None, torch_merge=False):
    manifest = read_manifest(reference)
    current = environment()
    if manifest['environment'] != current or manifest['models'] != model_hashes():
        raise ValueError('Environment or weights changed. Record fresh references.')
    paths = []
    for entry in manifest['dfms']:
        path = Path(entry['path'])
        if sha256_file(path) != entry['sha256']:
            raise ValueError('Local DFM changed. Record fresh references.')
        paths.append(path)

    registry = StageRegistry()
    report = dict(environment=current, candidate=candidate, torch_merge=torch_merge, results=[])
    device = DeviceSpec('torch' if candidate.startswith('torch-') else candidate,
                        candidate.split('-', 1)[1] if candidate.startswith('torch-') else manifest['provider'])
    if candidate == 'recording':
        second = read_manifest(target)
        for key in ('environment', 'models', 'dfms'):
            if manifest[key] != second[key]:
                raise ValueError(f'Recordings differ in {key}')
        def recorded(key, inputs):
            return read_stage(target, inputs['name'], key, second['fixtures'][inputs['name']])
        registry.register(device, recorded, second['environment']['onnxruntime-gpu'])
    elif candidate == 'echo':
        registry.register(device, lambda key, inputs: inputs['reference'], '1')
    else:
        from .pipeline import Pipeline, ort_device
        inference = device if device.runtime == 'torch' else ort_device(device.backend)
        merger = manifest['merger']
        if torch_merge:
            merger = DeviceSpec('torch', 'cuda' if merger == 'opencl' else 'cpu')
        runner = Pipeline(inference, merger, paths)
        registry.register(device, StageRunner(runner), current['torch' if device.runtime == 'torch' else 'onnxruntime-gpu'])

    data = inputs_for_run(fixtures)
    if data.keys() != manifest['fixtures'].keys():
        raise ValueError('Reference fixture set changed')
    for name, inputs in data.items():
        print('Comparing', name, flush=True)
        inputs['name'] = name
        info = manifest['fixtures'][name]
        if inputs['sha256'] != info['sha256'] or inputs['source_sha256'] != info['source']:
            raise ValueError(f'{name}: input changed')
        if candidate == 'recording':
            other = second['fixtures'][name]
            if any(info[k] != other[k] for k in ('sha256', 'source')):
                raise ValueError(f'{name}: recorded inputs differ')
        for key in STAGES:
            ref = read_stage(reference, name, key, info)
            if not ref:
                row = dict(status='SKIPPED', reason=info['stages'][key]['reason'])
            else:
                inputs['reference'] = ref
                arrays, revision = registry.run(key, device, inputs)
                if not arrays:
                    raise ValueError(f'{name} {key}: candidate produced no output')
                dest = out / name
                dest.mkdir(parents=True, exist_ok=True)
                path = dest / f'candidate_{key}.npz'
                np.savez_compressed(path, **arrays)
                row = compare_stage(key, inputs, ref, load_npz(path))
                row.update(version=revision, sha256=sha256_file(path))
            report['results'].append(dict(row, fixture=name, stage=key))
    return write_report(report, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--fixtures', type=Path, default=FIXTURES)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--candidate', choices=['echo', 'repeat', 'recording', 'torch-cpu', 'torch-cuda'], required=True)
    parser.add_argument('--target', type=Path, help='Independent reference recording to compare')
    parser.add_argument('--torch-merge', action='store_true',
                        help='Use the Torch merger matching the recorded CPU or OpenCL path')
    args = parser.parse_args(argv)
    if args.candidate == 'recording' and not args.target:
        parser.error('--target is required for a recording')
    if args.torch_merge and args.candidate in ('recording', 'echo'):
        parser.error('--torch-merge requires an inference run')
    label = args.reference.name + '-' + args.candidate + ('-merge' if args.torch_merge else '')
    out = args.out or OUTPUT / label
    return compare(args.reference, args.fixtures, out, args.candidate, args.target, args.torch_merge)


if __name__ == '__main__':
    raise SystemExit(main())
