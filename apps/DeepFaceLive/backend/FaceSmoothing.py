import numpy as np


def _region(rect):
    if rect is None:
        return (0, 0, 0, 0)
    points = rect.as_4pts()
    left, top = points[0]
    right, bottom = points[2]
    return ((left + right) / 2, (top + bottom) / 2, (right - left) / 2, (bottom - top) / 2)


def _match(rects, previous):
    """Keep a history only when both boxes have exactly one possible match."""
    regions = [_region(rect) for rect in rects]
    histories = [[] for _ in regions]
    if regions and previous:
        # Each box must contain the other's center in source coordinates.
        cur = np.asarray(regions)[:, None, :]
        old = np.asarray([region for region, _ in previous])
        delta = np.abs(cur[..., :2] - old[:, :2])
        match = (delta < np.minimum(cur[..., 2:], old[:, 2:])).all(axis=2)
        unique = (match.sum(axis=1)[:, None] == 1) & (match.sum(axis=0) == 1)
        for i, j in zip(*np.nonzero(match & unique)):
            histories[i] = previous[j][1]
    return list(zip(regions, histories))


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

        self._current = _match(rects, previous)
        if not self._replay:
            self._history = self._current
            self._last_frame = (count, number) if number is not None else None

    def average(self, index, sample):
        _, samples = self._current[index]
        if self._replay:
            samples = samples[-self._window:]
        else:
            samples.append(sample)
            del samples[:-self._window]
        return np.mean(samples, axis=0) if samples else sample
