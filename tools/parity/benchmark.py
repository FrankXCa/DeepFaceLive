"""Profile one DFM network on recorded, fixed-size inputs, outside the UI."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from modelhub.runtime import DeviceSpec
from modelhub.torch.session import TorchSession
from .compare import compare_stage, read_manifest, read_stage
from .fixture import sha256_file
from .samples import ROOT


def metadata():
    from tools.smoke_test import _gpu_driver_version
    return dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__),
                cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                driver=_gpu_driver_version()['driver_version'])


def prepare_inputs(directory, manifest, index):
    inputs = []
    for name, info in manifest['fixtures'].items():
        for stage, key in [('T3', 'input'), ('T4', 'second_input')]:
            data = read_stage(directory, name, stage, info)
            inputs.extend(x for k, x in data.items() if k.endswith(f'.dfm{index}.{key}'))
    return inputs


def capture(net, args):
    """Prepare a single fixed-shape graph. The result buffers are reused."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            net(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        values = net(*args)

    def replay(*images):
        for buf, image in zip(args, images, strict=True):
            buf.copy_(image)
        graph.replay()
        return values
    return replay


def stats(samples):
    return {'median_ms': float(np.median(samples)), 'p95_ms': float(np.percentile(samples, 95))}


@torch.inference_mode()
def run(directory, model_index, modes, repeats):
    manifest = read_manifest(directory)
    entry = manifest['dfms'][model_index]
    model = Path(entry['path'])
    if sha256_file(model) != entry['sha256']:
        raise ValueError('Local DFM no longer matches the recording')
    frames = prepare_inputs(directory, manifest, model_index)
    if not frames or not torch.cuda.is_available():
        raise RuntimeError('Benchmark requires recorded DFM crops and CUDA')
    start = time.perf_counter()
    session = TorchSession(model, DeviceSpec('torch', 'cuda'))
    net = session.net
    device = session.device
    extra = [torch.tensor([.75], device=device)] if len(session.inputs) == 2 else []
    torch.cuda.synchronize()
    results = dict(**metadata(), weights=entry['sha256'], input_shape=list(frames[0].shape),
                   samples=len(frames), repeats=repeats, warmup=5, faces=1,
                   load_seconds=time.perf_counter()-start, experiments={})
    baseline = []
    for mode in ['fp32', *modes]:
        print('Profiling', mode, flush=True)
        try:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            fn = net
            host = buf = None
            if mode == 'graph':
                fn = capture(net, [torch.from_numpy(frames[0]).to(device), *extra])
            elif mode in ('pinned', 'buffer'):
                buf = torch.empty_like(torch.from_numpy(frames[0]), device=device)
                if mode == 'pinned':
                    host = torch.empty_like(buf, device='cpu', pin_memory=True)
            elif mode == 'compile':
                fn = torch.compile(net, fullgraph=True)
            dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(mode)
            precision = torch.autocast('cuda', dtype=dtype) if dtype else nullcontext()

            def infer(array):
                src = torch.from_numpy(array)
                if host is not None:
                    src = host.copy_(src)
                image = (src.to(device) if buf is None else
                         buf.copy_(src, non_blocking=host is not None))
                values = fn(image, *extra)
                if mode == 'packed':
                    output = torch.cat(values, dim=-1).cpu().numpy()
                    return np.split(output, [1, 4], axis=-1)
                return [v.float().cpu().numpy() for v in values]

            with precision:
                infer(frames[0])
                torch.cuda.synchronize()
                cold = time.perf_counter()-start
                rows = []
                for i, frame in enumerate(frames):
                    values = infer(frame)
                    current = dict(zip(('source_mask', 'face', 'celeb_mask'), values))
                    if mode == 'fp32':
                        baseline.append(current)
                    comparison = compare_stage('T4', {}, baseline[i], current)
                    luma = lambda f: (f @ np.array([.114, .587, .299], np.float32)).ravel()
                    def histogram(f):
                        return np.histogram(luma(f['face']), bins=32, range=(0, 1))[0] / f['face'][..., 0].size
                    comparison['luma_histogram_l1'] = float(np.abs(
                        histogram(current) - histogram(baseline[i])).sum())
                    rows.append(comparison)
                # The timed region includes one H2D feed and all three D2H outputs.
                for i in range(results['warmup']):
                    infer(frames[i % len(frames)])
                times = []
                for i in range(repeats):
                    start = time.perf_counter()
                    infer(frames[i % len(frames)])
                    times.append((time.perf_counter() - start) * 1000)
            result = dict(cold_seconds=cold, peak_bytes=torch.cuda.max_memory_allocated(),
                          steady_bytes=torch.cuda.memory_allocated(), d2h=1 if mode == 'packed' else 3,
                          h2d=1, comparisons=rows, times_ms=times, **stats(times))
            result['parity'] = all(row['status'] == 'PASS' for row in rows)
            print(mode, result['parity'], stats(times), flush=True)
        except Exception as error:
            if mode == 'fp32':
                raise
            result = {'error': str(error), 'parity': False}
            print(mode, type(error).__name__, flush=True)
        results['experiments'][mode] = result
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('reference', type=Path)
    ap.add_argument('--model-index', type=int, default=0)
    ap.add_argument('--modes', nargs='+', choices=['packed', 'pinned', 'buffer', 'fp16', 'bf16', 'graph', 'compile'],
                    default=['packed', 'fp16', 'graph'])
    ap.add_argument('--runs', type=int, default=60)
    ap.add_argument('--out', type=Path, default=ROOT / 'artifacts/perf/dfm.json')
    args = ap.parse_args()
    if args.runs < 1:
        ap.error('--runs must be positive')
    results = run(args.reference, args.model_index, args.modes, args.runs)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
