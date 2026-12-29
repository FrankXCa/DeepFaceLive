from collections import deque
from datetime import datetime


class DelayedBuffers:
    """Release the newest frame due at the requested delay from capture."""

    class ProcessResult:
        __slots__ = ['new_data']

        def __init__(self):
            self.new_data = None

    def __init__(self):
        self._buffers = deque()
        self._target_delay = 0

    def clear(self):
        self._buffers.clear()

    def get_avg_delay(self):
        buffers = self._buffers
        if len(buffers) < 2:
            return 1.0
        return min(1.0, (buffers[-1][0] - buffers[0][0]) / (len(buffers) - 1))

    def add_buffer(self, timestamp: float, data):
        buffers = self._buffers
        if not buffers or timestamp >= buffers[-1][0]:
            buffers.append((timestamp, data))
        else:
            for i, (ts, _) in enumerate(buffers):
                if ts > timestamp:
                    buffers.insert(i, (timestamp, data))
                    break

    def set_target_delay(self, target_delay_sec: float):
        self._target_delay = target_delay_sec

    def process(self) -> 'DelayedBuffers.ProcessResult':
        result = DelayedBuffers.ProcessResult()
        buffers = self._buffers
        if buffers and self._target_delay == 0:
            result.new_data = buffers[-1][1]
            buffers.clear()
        elif buffers:
            due = datetime.now().timestamp() - self._target_delay
            while buffers and buffers[0][0] <= due:
                _, result.new_data = buffers.popleft()
        return result
