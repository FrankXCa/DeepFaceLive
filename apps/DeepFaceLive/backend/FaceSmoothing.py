import numpy as np


class FaceSmoothing:
    """Rolling samples for one worker. Only new observations advance history."""

    def __init__(self):
        self._history = []
        self._last_frame = None

    def begin_frame(self, bcd, rects, window):
        self._window = window
        self._replay = bcd.get_is_frame_reemitted()
        number = bcd.get_frame_num()
        count = bcd.get_frame_count()
        previous = self._history
        if self._last_frame is not None:
            last_count, last_number = self._last_frame
            expected = last_number if self._replay else last_number + 1
            if count != last_count or number != expected:
                previous = []

        self._current = previous if len(previous) == len(rects) else [[] for _ in rects]
        if not self._replay:
            self._history = self._current
            self._last_frame = (count, number) if number is not None else None

    def average(self, index, sample):
        samples = self._current[index]
        if self._replay:
            samples = samples[-self._window:]
        else:
            samples.append(sample)
            del samples[:-self._window]
        return np.mean(samples, axis=0) if samples else sample
