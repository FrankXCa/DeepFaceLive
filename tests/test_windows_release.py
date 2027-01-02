"""The checkout and the portable folder use the same application entry point."""

import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

import main
from build.windows import build_torch


def test_first_launch_seeds_only_missing_example_directories(tmp_path, monkeypatch):
    launched = []
    module = SimpleNamespace(DeepFaceLiveApp=lambda userdata_path:
                             SimpleNamespace(run=lambda: launched.append(userdata_path)))
    monkeypatch.setitem(sys.modules, 'apps.DeepFaceLive.DeepFaceLiveApp', module)
    monkeypatch.setattr(main, '__file__', str(tmp_path / 'main.py'))
    monkeypatch.setattr(sys, 'argv', ['main.py', 'run', 'DeepFaceLive'])
    monkeypatch.setattr(main.lib_appargs, 'set_arg_bool', lambda *args: None)
    example = tmp_path / 'build/samples/clip.mp4'
    example.parent.mkdir(parents=True)
    example.write_bytes(b'example')
    main.main()
    data = tmp_path / 'userdata'
    assert launched == [data]
    target = data / 'samples/clip.mp4'
    assert target.read_bytes() == b'example'
    target.write_bytes(b'user edit')
    main.main()
    assert target.read_bytes() == b'user edit'


def test_portable_folder_uses_only_bundled_models(tmp_path, monkeypatch):
    root = tmp_path / 'source'
    folder = tmp_path / 'Release folder'
    for name in ('main.py', 'LICENSE', 'DeepFaceLive.bat', 'apps/app.py',
                 'modelhub/net.onnx.part0', 'modelhub/net.onnx.part1',
                 'modelhub/unlisted.onnx', 'userdata/dfm_models/private.dfm',
                 'userdata/settings/states.dat', '.local/scratch.py',
                 'build/animatables/face.png', 'build/samples/test.mp4'):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    monkeypatch.setattr(build_torch, 'ROOT', root)
    monkeypatch.setattr(build_torch, 'MODEL_FILES', [('net', root / 'modelhub/net.onnx')])
    build_torch.copy_application(folder)
    build_torch.make_archive(folder)
    with ZipFile(tmp_path / 'Release folder.zip') as archive:
        files = {p.removeprefix('Release folder/') for p in archive.namelist() if not p.endswith('/')}
        assert files == {'DeepFaceLive.bat', 'LICENSE', '_internal/DeepFaceLive/main.py',
                         '_internal/DeepFaceLive/apps/app.py', '_internal/DeepFaceLive/modelhub/net.onnx',
                         'userdata/samples/test.mp4', 'userdata/animatables/face.png'}
        assert 'Release folder/userdata/models/dfm/' in archive.namelist()
        assert 'Release folder/userdata/models/occlusion/' in archive.namelist()
        assert 'Release folder/userdata/models/rt/' not in archive.namelist()
        assert archive.read('Release folder/_internal/DeepFaceLive/modelhub/net.onnx') == (
            b'modelhub/net.onnx.part0modelhub/net.onnx.part1')
    with pytest.raises(FileExistsError):
        build_torch.make_archive(folder)
