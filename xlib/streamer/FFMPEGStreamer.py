import sys

import numpy as np

from .. import ffmpeg as lib_ffmpeg


class FFMPEGStreamer:
    def __init__(self):
        self._ffmpeg_proc = None
        self._addr = '127.0.0.1'
        self._port = 1234
        self._width = 320
        self._height = 240
        self._fps = 30

    def set_addr_port(self, addr : str, port : int):
        if self._addr != addr or self._port != port:
            self._addr = addr
            self._port = port
            self.stop()
    
    def stop(self):
        if self._ffmpeg_proc is not None:
            self._ffmpeg_proc.kill()
            self._ffmpeg_proc = None
        
    def _restart(self):
        self.stop()
        # The source already paces the stream. Raw video otherwise defaults to 25 fps.
        args = ['-y',
                '-f', 'rawvideo',
                '-vcodec','rawvideo',
                '-pix_fmt', 'bgr24',
                '-s', f'{self._width}:{self._height}',
                '-framerate', str(self._fps),
                '-i', '-',
                '-f', 'mpegts',
                '-q:v', '2',
                f'udp://{self._addr}:{self._port}'
        ]
        self._ffmpeg_proc = lib_ffmpeg.run(args, pipe_stdin=True, quiet_stderr=True)
        if (sys.platform == 'linux' and self._ffmpeg_proc is not None
                and self._width * self._height >= 1280 * 720):
            # Reduce wakeups on large raw frames without queuing a whole frame.
            import fcntl
            try:
                fcntl.fcntl(self._ffmpeg_proc.stdin, fcntl.F_SETPIPE_SZ, 1024 * 1024)
            except OSError:
                pass  # Retain the default pipe size on systems with a lower limit.

    def push_frame(self, img : np.ndarray, fps=None):
        height, width = img.shape[:2]
        rate = float(fps) if fps is not None and 0 < fps <= 240 else 30
        if (self._width, self._height, self._fps) != (width, height, rate):
            self._width, self._height, self._fps = width, height, rate
            self.stop()
            
        if self._ffmpeg_proc is None:
            self._restart()
        
        try:
            self._ffmpeg_proc.stdin.write(img)
        except:
            self.stop()
