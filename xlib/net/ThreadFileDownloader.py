import atexit
import hashlib
import io
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Union


class ThreadFileDownloader:
    """Download in the background and optionally verify SHA-256 before publishing."""

    def __init__(self, url, savepath: Union[str, Path] = None, *, sha256=None):
        self._savepath = Path(savepath) if savepath is not None else None
        self._url = url
        self._sha256 = sha256
        self._error = None
        self._progress = 0.0
        self._cancelled = False
        self._bytes = None

        threading.Thread(target=self._thread, daemon=True).start()

    def cancel(self):
        self._cancelled = True

    def get_progress(self) -> float:
        """100 means the file has been checked and is ready for use."""
        return self._progress

    def get_bytes(self) -> bytes:
        """Return the completed download when no save path was supplied."""
        return self._bytes

    def get_error(self) -> Union[str, None]:
        return self._error

    def _download(self, f):
        digest = hashlib.sha256() if self._sha256 else None
        with urllib.request.urlopen(self._url, timeout=30) as response:
            size = int(response.headers.get('Content-Length') or 0)
            received = 0
            while not self._cancelled:
                buffer = response.read(128 * 1024)
                if self._cancelled or not buffer:
                    break
                received += len(buffer)
                if size and received > size:
                    raise IOError('Unexpected download size')
                f.write(buffer)
                if digest is not None:
                    digest.update(buffer)
                if size:
                    self._progress = min(99.0, received * 100.0 / size)

        if self._cancelled:
            return
        if not received or (size and received != size):
            raise IOError('Incomplete download')
        if digest is not None and digest.hexdigest() != self._sha256:
            raise IOError('Download checksum mismatch')

    def _thread(self):
        try:
            path = self._savepath
            if path is None:
                with io.BytesIO() as f:
                    self._download(f)
                    if self._cancelled:
                        return
                    self._bytes = f.getvalue()
            else:
                # A cancelled selection and its retry can overlap. Give each
                # transfer its own staging area on the destination filesystem.
                with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                    part = Path(folder) / path.name
                    with part.open('wb') as f:
                        # At shutdown a daemon may still be waiting for the network.
                        # On Windows the file must close before folder cleanup.
                        atexit.register(f.close)
                        try:
                            self._download(f)
                        finally:
                            atexit.unregister(f.close)
                    if self._cancelled:
                        return
                    if not path.exists():
                        part.replace(path)
            self._progress = 100.0
        except Exception as e:
            self._error = str(e)
