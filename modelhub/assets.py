"""Bundled weights shared by the Windows builder, smoke and parity tests."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_FILES = [
    ('detector_yolov5', REPO_ROOT / 'modelhub/onnx/YoloV5Face/YoloV5Face.onnx'),
    ('detector_s3fd_onnx', REPO_ROOT / 'modelhub/onnx/S3FD/S3FD.onnx'),
    ('marker_lbf_yaml', REPO_ROOT / 'modelhub/cv/FaceMarkerLBF/lbfmodel.yaml'),
    ('marker_insightface', REPO_ROOT / 'modelhub/onnx/InsightFace2d106/InsightFace2D106.onnx'),
    ('marker_facemesh', REPO_ROOT / 'modelhub/onnx/FaceMesh/FaceMesh.onnx'),
    ('marker_centerface', REPO_ROOT / 'modelhub/onnx/CenterFace/CenterFace.onnx'),
    ('aligner_lia_generator', REPO_ROOT / 'modelhub/onnx/LIA/generator.onnx'),
    ('swapper_inswapper', REPO_ROOT / 'modelhub/onnx/InsightFaceSwap/inswapper_128.onnx'),
    ('swapper_w600k', REPO_ROOT / 'modelhub/onnx/InsightFaceSwap/w600k_r50.onnx'),
    ('trainer_s3fd_pth', REPO_ROOT / 'modelhub/torch/S3FD/S3FD.pth'),
    ('trainer_centerface_pth', REPO_ROOT / 'modelhub/torch/CenterFace/CenterFace.pth'),
]
