"""Measure the original worker ticks in sequence, with one face and two DFM passes.

Use S6 separately to measure queueing and parallel execution across processes.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from apps.DeepFaceLive.backend.FaceSwapDFM import FaceSwapDFMWorker
from modelhub.runtime import DeviceSpec
from .benchmark import metadata, stats
from .pipeline import Pipeline, dfm_settings
from .samples import ROOT, samples


class Transfers(TorchDispatchMode):
    """Count actual tensor copies for one extra frame outside the timed loop."""

    def __init__(self):
        super().__init__()
        self.stage = 'input'
        self.counts = defaultdict(Counter)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten._to_copy.default, torch.ops.aten.to.device,
                    torch.ops.aten.to.dtype_layout):
            src = args[0]
            if src.device.type != result.device.type:
                kind = 'h2d' if result.is_cuda else 'd2h'
                self.counts[self.stage][kind] += 1
                self.counts[self.stage][kind + '_bytes'] += src.nbytes
        return result


class TimedPipeline(Pipeline):
    def __init__(self, model):
        spec = DeviceSpec('torch', 'cuda')
        super().__init__(spec, spec)
        self.model_path = model
        self.transfers = Transfers()
        self.durations = defaultdict(list)

    def tick(self, cls, *args, **kwargs):
        name = self.transfers.stage = cls.__name__.removesuffix('Worker')
        start = time.perf_counter()
        result = super().tick(cls, *args, **kwargs)
        self.durations[name].append(1000 * (time.perf_counter() - start))
        return result

    def process(self, image):
        start = time.perf_counter()
        frame = self.detect_frame(image)
        if len(frame.get_face_swap_info_list()) != 1:
            raise ValueError('Expected one selected face')
        aligned = self.align(frame)
        swapped = self.tick(FaceSwapDFMWorker, aligned, SimpleNamespace(model_state=dfm_settings()),
                            dfm_model=self.dfm(self.model_path), dfm_model_initializer=None)
        output = self.merge(swapped)
        self.durations['total'].append(1000 * (time.perf_counter() - start))
        if output.shape != image.shape or output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError('Invalid merged frame')


def profile(model, runs):
    frames = [f for _, data in samples() if 'video' in data['manifest'] for f in data['frames'].values()]
    pipeline = TimedPipeline(model)
    report = metadata()
    report.update(frames=[list(f.shape) for f in frames], faces=1, passes=2, dtype='float32',
                  warmup=5, runs=runs, stages={})
    pipeline.process(frames[0])
    for i in range(report['warmup']):
        pipeline.process(frames[i % len(frames)])
    torch.cuda.reset_peak_memory_stats()
    for i in range(runs):
        pipeline.process(frames[i % len(frames)])
    report.update(peak_bytes=torch.cuda.max_memory_allocated(), steady_bytes=torch.cuda.memory_allocated())
    for name, times in pipeline.durations.items():
        warm = times[-runs:]
        report['stages'][name] = dict(first_ms=times[0], times_ms=warm, **stats(warm))
    # Heap transfers include both original image reads and newly written payloads.
    transfers = pipeline.transfers
    heap = pipeline.heap
    add, get = heap.add_data, heap.get_data

    def write_image(data):
        transfers.counts[transfers.stage]['heap_write_bytes'] += memoryview(data).nbytes
        return add(data)

    def read_image(ref):
        data = get(ref)
        transfers.counts[transfers.stage]['heap_read_bytes'] += memoryview(data).nbytes
        return data

    heap.add_data, heap.get_data = write_image, read_image
    transfers.stage = 'input'
    with transfers:
        pipeline.process(frames[0])
    report['transfers'] = transfers.counts
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--runs', type=int, default=60)
    parser.add_argument('--out', type=Path, default=ROOT / 'artifacts/perf/pipeline.json')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    report = profile(args.model, args.runs)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    for name, stage in report['stages'].items():
        print(name, stats(stage['times_ms']))


if __name__ == '__main__':
    main()
