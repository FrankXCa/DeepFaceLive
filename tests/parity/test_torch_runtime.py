"""Small self-contained models for machines without private DFM files."""

from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest
import torch

from modelhub.DFLive.DFMModel import DFMModelInfo, DFMModel_from_info, DFMModel_from_path
from modelhub.runtime import DeviceSpec, get_available_devices_info
from modelhub.torch.session import TorchSession, torch_device
from tools.convert_dfm import convert


def tiny_dfm(path, morph, suffix=":0"):
    """Generate an untrained DFM-shaped affine transform and distinct masks."""
    shape = [1, 16, 16, 3]
    def value(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)
    face, strength = 'in_face' + suffix, 'morph_value' + suffix
    inputs = [value(face, shape)]
    if morph:
        inputs.append(value(strength, [1]))
    nodes = [
        helper.make_node('ReduceMean', [face], ['face_mask'], axes=[3], keepdims=1),
        helper.make_node('Mul', [face, strength if morph else 'factor'], ['celeb']),
        helper.make_node('Sub', ['one', 'face_mask'], ['celeb_mask']),
    ]
    masks = [*shape[:3], 1]
    outputs = [value('face_mask', masks), value('celeb', shape), value('celeb_mask', masks)]
    weights = [numpy_helper.from_array(np.array([1.], np.float32), name='one')]
    if not morph:
        weights.append(numpy_helper.from_array(np.array([.5], np.float32), name='factor'))
    graph = helper.make_graph(nodes, 'fixture', inputs, outputs, weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 12)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, path)


@pytest.mark.parametrize('morph', [True, False])
def test_dfm_import_and_portable_roundtrip(tmp_path, morph):
    path = tmp_path / 'tiny.dfm'
    tiny_dfm(path, morph)
    dev = DeviceSpec('torch', 'cpu')
    reference = DFMModel_from_path(path)
    imported = DFMModel_from_path(path, dev)
    output = path.with_suffix('.dfm.pt')
    convert(path, output)
    cached = DFMModel_from_path(path, dev)
    exported = DFMModel_from_path(output, dev)
    assert all(isinstance(m._sess, TorchSession) for m in (imported, cached, exported))
    assert exported.has_morph_value() == morph
    assert exported.get_input_res() == (16, 16)
    image = np.random.default_rng(8).integers(0, 256, (20, 18, 3), dtype='uint8')
    for strength in (0., .75, 1.):
        for candidate in (imported, cached, exported):
            a, b = image, image
            for _ in range(2):
                expected = reference.convert(a, strength)
                actual = candidate.convert(b, strength)
                for x, y in zip(expected, actual):
                    np.testing.assert_array_equal(x, y)
                a, b = expected[0][0], actual[0][0]
    with pytest.raises(FileExistsError):
        convert(path, output)


@pytest.mark.parametrize('two_pass', [False, True])
@pytest.mark.parametrize('morph', [False, True])
def test_worker_gamma_sharpen_and_mask_order(tmp_path, two_pass, morph):
    from apps.DeepFaceLive.backend.BackendBase import BackendConnectionData, BackendFaceSwapInfo
    from apps.DeepFaceLive.backend.FaceSwapDFM import FaceSwapDFMWorker
    from tools.parity.pipeline import Pipeline, dfm_settings
    from xlib.image import ImageProcessor

    path = tmp_path / 'model.dfm'
    tiny_dfm(path, morph, suffix='')
    dev = DeviceSpec('torch', 'cpu')
    pipeline = Pipeline(dev)
    frame = BackendConnectionData(7)
    frame.assign_weak_heap(pipeline.heap)
    info = BackendFaceSwapInfo()
    info.face_align_image_name = 'crop'
    frame.add_face_swap_info(info)
    image = np.random.default_rng(19).integers(0, 256, (16, 16, 3), dtype='uint8')
    frame.set_image('crop', image)
    cfg = dfm_settings(two_pass)
    state = SimpleNamespace(model_state=cfg)
    unchanged = pipeline.tick(FaceSwapDFMWorker, frame, state, dfm_model=None, dfm_model_initializer=None)
    assert unchanged.get_uid() == 7
    assert unchanged.get_face_swap_info_list()[0].face_swap_image_name is None
    actual = pipeline.tick(FaceSwapDFMWorker, frame, state, dfm_model=DFMModel_from_path(path, dev))
    item = actual.get_face_swap_info_list()[0]

    reference = DFMModel_from_path(path)
    crop = ImageProcessor(image).gaussian_sharpen(sigma=1., power=cfg.presharpen_amount)
    crop = crop.gamma(cfg.pre_gamma_red, cfg.pre_gamma_green, cfg.pre_gamma_blue).get_image('HWC')
    face, celeb, source = reference.convert(crop, cfg.morph_factor)
    if two_pass:
        face, celeb, _ = reference.convert(face[0], cfg.morph_factor)
    # The original worker passes the post-gamma sliders in red, blue, green order.
    expected = ImageProcessor(face[0]).gamma(
        cfg.post_gamma_red, cfg.post_gamma_blue, cfg.post_gamma_green).get_image('HWC')
    np.testing.assert_array_equal(actual.get_image(item.face_swap_image_name), expected)
    np.testing.assert_array_equal(actual.get_image(item.face_swap_mask_name), celeb[0])
    np.testing.assert_array_equal(actual.get_image(item.face_align_mask_name), source[0])


def test_no_cuda_and_device_identity(monkeypatch):
    monkeypatch.setenv('NO_CUDA', '1')
    cpu = DeviceSpec('torch', 'cpu')
    cuda = DeviceSpec('torch', 'cuda')
    devices = get_available_devices_info()
    assert cpu in devices and cuda not in devices
    assert cpu != next(d for d in devices if not isinstance(d, DeviceSpec) and d.is_cpu())
    with pytest.warns(RuntimeWarning, match='using Torch CPU'):
        assert torch_device(cuda) == torch.device('cpu')
    with pytest.raises(ValueError):
        torch_device(DeviceSpec('torch', 'unknown'))


def test_import_keeps_torch_graph_values_distinct(tmp_path):
    # Flatten on a 2-D tensor may return the original object.
    path = tmp_path / 'flatten.onnx'
    nodes = [helper.make_node('Flatten', ['x'], ['flattened']),
             helper.make_node('Gemm', ['flattened', 'matrix'], ['y'], transB=1)]
    graph = helper.make_graph(nodes, 'fixture',
                              [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2])],
                              [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1])],
                              [numpy_helper.from_array(np.array([[2, 3]], np.float32), 'matrix')])
    onnx.save(helper.make_model(graph), path)
    actual = TorchSession(path, DeviceSpec('torch', 'cpu')).run(None, {'x': np.ones((1, 2), 'f')})
    np.testing.assert_array_equal(actual[0], [[5]])


def test_stale_checkpoint_reads_updated_dfm(tmp_path):
    path = tmp_path / 'fixture.dfm'
    tiny_dfm(path, False)
    convert(path, path.with_suffix('.dfm.pt'))
    tiny_dfm(path, True)
    with pytest.warns(RuntimeWarning, match='out of date'):
        model = DFMModel_from_path(path, DeviceSpec('torch', 'cpu'))
    assert model.has_morph_value()
    crop = np.ones((16, 16, 3), np.float32)
    np.testing.assert_array_equal(model.convert(crop, .25)[0], .25)


@pytest.mark.parametrize('missing', [True, False])
def test_model_error_reaches_initializer(tmp_path, missing):
    path = tmp_path / 'fixture.dfm'
    if not missing:
        tiny_dfm(path, False)
        model = onnx.load(path)
        model.graph.node[1].op_type = 'UnsupportedOperator'
        onnx.save(model, path)
    loader = DFMModel_from_info(DFMModelInfo('fixture', path), DeviceSpec('torch', 'cpu'))
    assert loader.process_events().new_status_initializing
    event = loader.process_events()
    assert event.new_status_error and event.dfm_model is None
    assert ('not found' if missing else 'UnsupportedOperator') in event.error
