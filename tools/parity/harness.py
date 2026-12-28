"""One stage interface for recording and checking a single fixture."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from modelhub.runtime import DeviceSpec


@dataclass(frozen=True)
class Stage:
    name: str
    psnr: float | None = None


STAGES = {
    'T1': Stage('detector'),
    'T2': Stage('landmarks'),
    'T3': Stage('dfm_preprocess', 40),
    'T4': Stage('dfm_inference', 40),
    'T5': Stage('dfm_output', 40),
    'T6': Stage('masks', 40),
    'T7': Stage('affine_warp', 45),
    'T8': Stage('merger', 40),
    'T9': Stage('full_frame', 40),
}


class StageRegistry:
    """Share one pipeline run across stage queries for the same input object."""

    def __init__(self):
        self.runners = {}

    def register(self, device, runner, version, stages=STAGES):
        for key in stages:
            if key not in STAGES:
                raise KeyError(key)
            self.runners[key, device] = (partial(runner, key), version)

    def run(self, key, device, inputs):
        runner, version = self.runners[key, device]
        return runner(inputs), version


class StageRunner:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self._inputs = None

    def __call__(self, key, inputs):
        if inputs is not self._inputs:
            self.outputs = self.pipeline.run(inputs)
            self._inputs = inputs
        return self.outputs.get(key, {})


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
