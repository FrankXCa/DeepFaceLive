import json

import numpy as np
import pytest

from tools.parity.compare import compare_stage, read_stage
from tools.parity.harness import DeviceSpec, STAGES, StageRegistry, StageRunner
from tools.parity.report import write_report
from tools.parity.samples import FIXTURES, samples
from tools.parity.fixture import sha256_file


@pytest.mark.parametrize('stage', STAGES)
def test_echo_registration(stage):
    device = DeviceSpec('echo', 'cpu')
    registry = StageRegistry()
    registry.register(device, lambda key, sample: sample[key], 'test', [stage])
    a = {'value': np.ones((2, 3), np.float32)}
    b, version = registry.run(stage, device, {stage: a})
    assert version == 'test'
    assert compare_stage(stage, {}, a, b)['status'] == 'PASS'
    with pytest.raises(KeyError):
        registry.run(stage, DeviceSpec('echo', 'cuda'), {})


def test_pipeline_runs_once_per_fixture():
    class Counter:
        calls = 0

        def run(self, inputs):
            self.calls += 1
            return {'T1': 1, 'T2': 2}

    pipeline = Counter()
    run = StageRunner(pipeline)
    sample = {}
    assert run('T1', sample) == 1
    assert run('T2', sample) == 2
    assert pipeline.calls == 1
    assert run('T2', {}) == 2
    assert pipeline.calls == 2


def test_mismatches_and_missing_results():
    a = np.ones((2, 3), np.float32)
    ref = {'face': a}
    for bad in (a.ravel(), a.astype('uint8'), a * np.nan, a * .98):
        assert compare_stage('T5', {}, ref, {'face': bad})['status'] == 'FAIL'
    for bad in ({'extra': a}, {'face': a, 'extra': a}):
        assert compare_stage('T5', {}, ref, bad)['status'] == 'FAIL'
    for missing in ((ref, {}), ({}, ref)):
        result = compare_stage('T5', {}, *missing)
        assert result['status'] == 'SKIPPED' and result['reason']


def test_correct_units_for_psnr_and_masks():
    for peak, dtype in ((1., np.float32), (255., np.uint8)):
        a = np.zeros((32, 32), dtype)
        b = a.copy()
        b[:1] = peak
        result = compare_stage('T6', {}, {'blur_mask': a}, {'blur_mask': b})
        assert result['status'] == 'FAIL'
        assert result['metrics']['blur_mask']['psnr_db'] == pytest.approx(15.0515)
        assert result['metrics']['blur_mask']['mask_iou'] == 0


def test_box_matching_pairs_scores_and_rejects_extra_faces():
    a = np.array([[0, 0, 10, 10], [15, 10, 10, 10]], dtype=np.float32)
    ref = {'boxes': a, 'scores': np.array([.7, .9])}
    cand = {k: v[::-1] for k, v in ref.items()}
    assert compare_stage('T1', {}, ref, cand)['status'] == 'PASS'
    cand['scores'] = ref['scores']
    assert compare_stage('T1', {}, ref, cand)['status'] == 'FAIL'
    empty = {k: v[:0] for k, v in ref.items()}
    assert compare_stage('T1', {}, empty, empty)['status'] == 'PASS'
    assert compare_stage('T1', {}, empty, ref)['status'] == 'FAIL'


def test_integrity_and_report(tmp_path):
    fixture = tmp_path / 'clip'
    fixture.mkdir()
    file = fixture / 'reference_T3.npz'
    np.savez(file, crop=np.zeros((4, 4)))
    info = {'stages': {'T3': {'status': 'RECORDED', 'sha256': sha256_file(file)}}}
    arrays = read_stage(tmp_path, 'clip', 'T3', info)
    row = compare_stage('T3', {}, arrays, arrays)
    report = {'results': [dict(row, fixture='clip', stage='T3'),
                          dict(fixture='second', stage='T3', status='ERROR')]}
    assert write_report(report, tmp_path) == 2
    data = json.loads((tmp_path / 'parity_report.json').read_text())
    assert data['summary']['PASS'] == data['summary']['ERROR'] == 1
    file.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='changed'):
        read_stage(tmp_path, 'clip', 'T3', info)


@pytest.mark.parametrize('nested', [True, False])
def test_lbf_opencv_layouts(nested):
    from modelhub.cv import FaceMarkerLBF
    model = FaceMarkerLBF.__new__(FaceMarkerLBF)
    points = np.arange(136, dtype='float32').reshape(68, 2)
    class Marker:
        def fit(self, img, rect):
            return True, [points[None]] if nested else [points]
    model.marker = Marker()
    coordinates = model.extract(np.zeros((64, 64, 3), np.uint8))
    np.testing.assert_array_equal(coordinates, points[None])


def test_sample_recipes(tmp_path):
    for name in ('face_a', 'face_b', 'synthetic_320x320x3'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'manifest.json').write_bytes((FIXTURES / name / 'manifest.json').read_bytes())
    inputs = dict(samples(tmp_path))
    assert len(inputs) == 3
    for sample in inputs.values():
        recipe = sample['manifest']
        count = len(recipe['indices']) if 'video' in recipe else recipe['frames']
        frames = np.stack(list(sample['frames'].values()))
        assert frames.shape == (count, recipe['height'], recipe['width'], 3)
        assert frames.dtype == np.uint8
    assert not list(tmp_path.rglob('*.npz'))


def test_mask_iou_does_not_rescale_dim_masks():
    a = np.full((32, 32, 1), 127, np.uint8)
    b = a + 1
    row = compare_stage('T6', {}, {'blur_mask': a}, {'blur_mask': b})
    assert row['metrics']['blur_mask']['mask_iou'] == 0
    assert row['status'] == 'FAIL'
