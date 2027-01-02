"""Build the Windows Torch folder from the project's installed environment."""

import argparse
from importlib import metadata
from pathlib import Path
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modelhub.assets import MODEL_FILES
from xlib.file import SplittedFile


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def copy_runtime(target):
    """Copy CPython itself, not the venv redirector and its absolute pyvenv.cfg."""
    base = Path(sys.base_prefix)
    version = f'python{sys.version_info.major}{sys.version_info.minor}'
    for name in ['python.exe', 'pythonw.exe', 'python3.dll', version + '.dll', 'LICENSE.txt']:
        copy_file(base / name, target / name)
    for dll in base.glob('vcruntime*.dll'):
        copy_file(dll, target / dll.name)
    shutil.copytree(base / 'DLLs', target / 'DLLs')
    shutil.copytree(base / 'Lib', target / 'Lib', ignore=shutil.ignore_patterns(
        'site-packages', '__pycache__', '*.pyc', 'sitecustomize.py', 'usercustomize.py',
        'test', 'idlelib', 'ensurepip', 'venv', 'tkinter'))
    (target / (version + '._pth')).write_text(
        '.\nDLLs\nLib\nLib\\site-packages\n..\\DeepFaceLive\nimport site\n', encoding='ascii')

    # Use wheel inventories to avoid copying the build machine's scripts and caches.
    requirements = '\n'.join((ROOT / name).read_text(encoding='utf8')
                             for name in ('requirements-torch.txt', 'requirements-modernization.txt'))
    packages = ['torch']
    for line in requirements.split('# dev/test only')[0].splitlines():
        name, sep, pin = line.strip().partition('==')
        if not sep or name.startswith('#') or name == 'pip':
            continue
        if metadata.version(name) != pin:
            raise ValueError(f'Install the pinned version of {name} before building')
        packages.append(name)

    site = target / 'Lib' / 'site-packages'
    for name in packages:
        package = metadata.distribution(name)
        print('Bundling', name, package.version, flush=True)
        for entry in package.files:
            if (entry.is_absolute() or '..' in entry.parts or '__pycache__' in entry.parts
                    or entry.name == 'direct_url.json' or entry.suffix in ('.pyc', '.pyo')):
                continue
            copy_file(package.locate_file(entry), site / entry)


def copy_application(folder):
    """Copy only application modules, bundled weights and the project examples."""
    app = folder / '_internal' / 'DeepFaceLive'
    userdata = folder / 'userdata'
    for kind in ('dfm', 'occlusion'):
        (userdata / 'models' / kind).mkdir(parents=True)
    for name in ['DeepFaceLive.bat', 'LICENSE']:
        copy_file(ROOT / name, folder / name)
    copy_file(ROOT / 'main.py', app / 'main.py')

    for subdir in ('apps', 'localization', 'modelhub', 'resources', 'scripts', 'xlib'):
        for source in (ROOT / subdir).rglob('*'):
            if source.suffix == '.py' or (subdir == 'resources' and source.suffix in ('.png', '.ttf', '.otf')):
                copy_file(source, app / source.relative_to(ROOT))

    for _, model in MODEL_FILES:
        SplittedFile.merge(model, delete_parts=False)
        copy_file(model, app / model.relative_to(ROOT))

    for name in ('animatables', 'samples'):
        for source in (ROOT / 'build' / name).rglob('*'):
            if source.suffix.lower() in ('.jpg', '.jpeg', '.png', '.mp4'):
                copy_file(source, userdata / source.relative_to(ROOT / 'build'))


def make_archive(folder):
    archive = folder.with_name(folder.name + '.zip')
    with ZipFile(archive, 'x', compression=ZIP_DEFLATED, compresslevel=1) as stream:
        for item in sorted(folder.rglob('*')):
            stream.write(item, item.relative_to(folder.parent))
    print('Created', archive.name, flush=True)


def build(folder, ffmpeg_dir):
    if sys.platform != 'win32' or sys.version_info[:2] != (3, 13) or sys.prefix == sys.base_prefix:
        raise RuntimeError('Run this builder with the Python 3.13 project venv on Windows')
    binaries = []
    for name in ('ffmpeg.exe', 'ffprobe.exe'):
        path = ffmpeg_dir / name if ffmpeg_dir else shutil.which(name)
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f'{name} not found. Supply --ffmpeg-dir.')
        binaries.append(Path(path))

    # Build into a fresh folder so a rebuild cannot overwrite settings or models.
    folder.mkdir(parents=True, exist_ok=False)
    internal = folder / '_internal'
    copy_application(folder)
    for binary in binaries:
        copy_file(binary, internal / 'ffmpeg' / binary.name)
    copy_runtime(internal / 'python')
    print('Built', folder.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist' / 'DeepFaceLive_Torch',
                        help='New output directory (default: dist/DeepFaceLive_Torch)')
    parser.add_argument('--zip', action='store_true', help='Also create a ZIP beside the folder')
    parser.add_argument('--ffmpeg-dir', type=Path,
                        help='Directory containing standalone ffmpeg.exe and ffprobe.exe')
    args = parser.parse_args()
    if args.output.exists() or (args.zip and args.output.with_name(args.output.name + '.zip').exists()):
        parser.error('Output already exists. Choose a new directory with --output.')
    build(args.output, args.ffmpeg_dir)
    if args.zip:
        make_archive(args.output)


if __name__ == '__main__':
    main()
