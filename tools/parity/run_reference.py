"""Record local per-stage outputs using the original backend workers."""

import argparse
import json
from pathlib import Path
import sys
from importlib.metadata import version

import numpy as np

from .fixture import sha256_file
from .harness import STAGES, DeviceSpec, StageRegistry, StageRunner
from .samples import FIXTURES, OUTPUT, ROOT, local_models, samples


def environment():
    return {'python': sys.version.split()[0], **{k: version(k) for k in
            ('numpy', 'opencv-contrib-python', 'onnx', 'onnxruntime-gpu', 'torch')}}


def inputs_for_run(fixtures):
    data = dict(samples(fixtures))
    # Identity is a face from another clip. All samples use the same saved pair.
    real = [name for name, inp in data.items() if 'video' in inp['manifest']]
    if not real:
        raise ValueError('At least one detector-positive source clip is required')
    for name, inp in data.items():
        source = next((n for n in real if n != name), real[0])
        inp['source'] = data[source]['frames']['frame_0']
        inp['source_sha256'] = data[source]['sha256']
    return data


def model_hashes():
    from modelhub.assets import MODEL_FILES
    return {name: sha256_file(path) for name, path in MODEL_FILES}


def record(directory, fixtures, models, provider, merger):
    from .pipeline import Pipeline, ort_device
    dfms = local_models(models)
    registry = StageRegistry()
    device = DeviceSpec('ort', provider)
    runner = Pipeline(ort_device(provider), merger, [Path(m['path']) for m in dfms])
    registry.register(device, StageRunner(runner), version('onnxruntime-gpu'))
    manifest = dict(environment=environment(), models=model_hashes(), dfms=dfms,
                    provider=provider, merger=merger, fixtures={})
    for name, inputs in inputs_for_run(fixtures).items():
        print(f'Recording {name} ({provider}, {merger})', flush=True)
        dest = directory / name
        dest.mkdir(parents=True, exist_ok=True)
        info = dict(sha256=inputs['sha256'], source=inputs['source_sha256'], stages={})
        for key in STAGES:
            arrays, _ = registry.run(key, device, inputs)
            if not arrays:
                if key not in ('T3', 'T4', 'T5') or dfms:
                    raise RuntimeError(f'Missing output for {name} {key}')
                info['stages'][key] = {'status': 'SKIPPED', 'reason': 'DFM_MISSING'}
                continue
            path = dest / f'reference_{key}.npz'
            np.savez_compressed(path, **arrays)
            info['stages'][key] = dict(status='RECORDED', sha256=sha256_file(path))
        manifest['fixtures'][name] = info
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, default=FIXTURES)
    parser.add_argument('--models', type=Path, default=ROOT / '.dfm_fixtures')
    parser.add_argument('--provider', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--merger', choices=['cpu', 'opencl'], default='cpu')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    out = args.out or OUTPUT / f'{args.provider}-{args.merger}'
    manifest = record(out, args.fixtures, args.models, args.provider, args.merger)
    if not manifest['dfms']:
        print('SKIPPED T3, T4, T5: DFM_MISSING')
    print('Saved', len(manifest['fixtures']), 'fixture sets to', out)


if __name__ == '__main__':
    main()
