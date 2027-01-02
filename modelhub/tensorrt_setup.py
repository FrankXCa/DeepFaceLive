"""Install the optional DFM runtime without modifying the running Python environment."""

from importlib import invalidate_caches
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory


_ROOT = Path(__file__).resolve().parents[1]
_REQUIREMENTS = _ROOT / 'requirements-tensorrt.txt'
_PACKAGES = _ROOT / '.runtime' / 'tensorrt' / sys.platform


def installed():
    """Expose the project wheels to this process, or reuse an existing installation."""
    if _PACKAGES.is_dir() and str(_PACKAGES) not in sys.path:
        sys.path.insert(0, str(_PACKAGES))
    return find_spec('tensorrt_bindings') is not None


def can_install():
    import torch
    return (_REQUIREMENTS.is_file() and sys.platform in ('win32', 'linux')
            and sys.implementation.name == 'cpython' and sys.version_info[:2] == (3, 13)
            and platform.machine().lower() in ('amd64', 'x86_64')
            and not torch.version.hip and (torch.version.cuda or '').startswith('13.')
            and find_spec('pip') is not None)


def _run_pip(args, work, cancel, progress):
    env = dict(os.environ, TMPDIR=work, TMP=work, TEMP=work)
    if cancel is None:
        return subprocess.call(args, env=env)

    # The panel needs both progress and cancellation, even during a network
    # stall. Read pip's machine-readable progress without blocking on a pipe.
    from importlib.metadata import version
    if tuple(map(int, version('pip').split('.')[:2])) >= (25, 2):
        args.extend(['--progress-bar', 'raw'])
    log = Path(work) / 'pip.log'
    with (log.open('wb') as output, log.open('rb') as lines,
          subprocess.Popen(args, env=env, stdout=output,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc):
        while proc.poll() is None:
            if cancel.wait(.2):
                proc.terminate()
                raise InterruptedError('TensorRT installation cancelled')
            for line in lines:
                # Skip the small bindings wheel so the bar advances just once.
                match line.split():
                    case [b'Progress', count, b'of', total] if progress and int(total) > 100 * 1024**2:
                        progress(int(count) * 100 // int(total))
        return proc.returncode


def install(cancel=None, progress=None):
    if installed():
        return
    if not can_install():
        raise ImportError('TensorRT setup requires the CUDA 13 source runtime')

    cache = _ROOT / '.cache'
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='tensorrt-', dir=cache) as work:
        # Publish both hash-checked wheels together. A stopped download never
        # becomes importable, and pip cannot upgrade Torch or system packages.
        target = Path(work) / 'packages'
        args = [sys.executable, '-I', '-B', '-X', 'utf8', '-m', 'pip', '--isolated',
                'install', '--disable-pip-version-check', '--no-cache-dir', '--no-compile',
                '--no-deps', '--target', str(target), '-r', str(_REQUIREMENTS)]
        if _run_pip(args, work, cancel, progress):
            raise ImportError('Could not install TensorRT')
        _PACKAGES.parent.mkdir(parents=True, exist_ok=True)
        if not _PACKAGES.exists():
            target.rename(_PACKAGES)
    invalidate_caches()
    if not installed():
        raise ImportError('TensorRT bindings are missing')


if __name__ == '__main__':
    import torch
    if not can_install() or not any(torch.cuda.get_device_capability(i) >= (7, 5)
                                    for i in range(torch.cuda.device_count())):
        sys.exit('TensorRT needs a compatible NVIDIA GPU and the CUDA 13 runtime.')
    print('Preparing TensorRT for DFM models...', flush=True)
    try:
        install()
        import tensorrt_bindings
    except (ImportError, OSError) as error:
        sys.exit(str(error))
    print('TensorRT', tensorrt_bindings.__version__, 'ready.')
