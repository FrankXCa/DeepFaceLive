"""Run the live workers synchronously on a fixed frame, without a camera or GUI."""

from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from apps.DeepFaceLive.backend.BackendBase import (BackendConnection, BackendConnectionData,
                                                   BackendFaceSwapInfo, BackendWeakHeap)
from apps.DeepFaceLive.backend.FaceAligner import AlignMode, FaceAlignerWorker
from apps.DeepFaceLive.backend.FaceAnimator import FaceAnimatorWorker
from apps.DeepFaceLive.backend.FaceDetector import DetectorType, FaceDetectorWorker, FaceSortBy
from apps.DeepFaceLive.backend.FaceMarker import FaceMarkerWorker, MarkerType
from apps.DeepFaceLive.backend.FaceMerger import FaceMergerWorker
from apps.DeepFaceLive.backend.FaceSwapDFM import FaceSwapDFMWorker
from apps.DeepFaceLive.backend.FaceSwapInsight import FaceSwapInsightWorker
from apps.DeepFaceLive.backend.FrameAdjuster import FrameAdjusterWorker
from modelhub import onnx as models
from modelhub.cv import FaceMarkerLBF
from modelhub.DFLive.DFMModel import DFMModel
from modelhub.runtime import DeviceSpec
from xlib import avecl as cl
from xlib import onnxruntime as ort
from xlib.face import FRect
from xlib.image import ImageProcessor


def ort_device(kind):
    if kind == 'cpu':
        return ort.get_cpu_device_info()
    if kind == 'cuda':
        import torch  # DLLs must be available before creating a CUDA session.
        if torch.cuda.is_available():
            for device in ort.get_available_devices_info():
                if device.get_execution_provider() == 'CUDAExecutionProvider':
                    return device
    raise RuntimeError(f'Unavailable ORT device: {kind}')


def merge_settings(device, **changes):
    settings = dict(device=device, face_x_offset=0., face_y_offset=0., face_scale=1.,
                    face_mask_source=True, face_mask_celeb=True, face_mask_lmrks=False,
                    face_mask_erode=5, face_mask_blur=25, color_transfer='none',
                    interpolation='bilinear', color_compression=0, face_opacity=1.)
    settings.update(changes)
    return SimpleNamespace(**settings)


def dfm_settings(two_pass=True):
    return SimpleNamespace(swap_all_faces=False, face_id=0, morph_factor=.75,
                           presharpen_amount=.35, two_pass=two_pass,
                           pre_gamma_red=1.04, pre_gamma_green=.97, pre_gamma_blue=1.02,
                           post_gamma_red=.99, post_gamma_green=1.03, post_gamma_blue=.96)


class InferenceTrace:
    """Capture the exact DFM feed and native outputs on each pass."""

    def __init__(self, session):
        self.session = session
        self.calls = []

    def run(self, names, feed):
        outputs = self.session.run(names, feed)
        self.calls.append((feed[self.session.get_inputs()[0].name].copy(), [v.copy() for v in outputs]))
        return outputs


class SwapTrace:
    """Keep pre-conversion swap output before ImageProcessor changes its dtype."""

    def __init__(self, session):
        self.session = session

    def run(self, names, feed):
        results = self.session.run(names, feed)
        self.output = results[0].copy()
        return results


class Pipeline:
    def __init__(self, device, merger='cpu', dfms=()):
        self.device = device
        self.merger = merger
        self.dfms = dfms
        self.torch_merger = None
        if isinstance(merger, DeviceSpec):
            from modelhub.torch.merger import TorchMerger
            self.torch_merger = TorchMerger(merger)
            if self.torch_merger.device.type != merger.backend:
                raise RuntimeError('Torch merger fell back to another device')
        if merger == 'opencl':
            dev = cl.get_best_device()
            if dev is None:
                raise RuntimeError('OpenCL device unavailable')
            dev.set_target_memory_usage(mb=512)
            cl.set_default_device(dev)
        self.heap = BackendWeakHeap(size_mb=64)
        self.source, self.sink = BackendConnection(), BackendConnection()
        self.workers = {}
        self.models = {}
        self.dfm = lru_cache(maxsize=1)(lambda path: self._check(DFMModel(path, device)))

    def _check(self, model):
        # ORT can silently fall back during session creation.
        for session in vars(model).values():
            if hasattr(session, 'net') and session.device.type != self.device.backend:
                raise RuntimeError('Torch fallback cannot be used for a device comparison')
            if hasattr(session, 'get_providers'):
                provider = self.device.get_execution_provider()
                if provider not in session.get_providers():
                    raise RuntimeError(f'{provider} unavailable for {type(model).__name__}')
                session.disable_fallback()
        return model

    def model(self, cls):
        if cls not in self.models:
            self.models[cls] = self._check(cls() if cls is FaceMarkerLBF else cls(self.device))
        return self.models[cls]

    def tick(self, cls, frame, state, **fields):
        if cls not in self.workers:
            module = __import__(cls.__module__, fromlist=['Sheet'])
            worker = cls(module.Sheet.Worker())
            worker.weak_heap = self.heap
            worker.bc_in, worker.bc_out = self.source, self.sink
            worker.pending_bcd = None
            self.workers[cls] = worker
        worker = self.workers[cls]
        worker._state = state
        vars(worker).update(fields)
        self.source.write(frame)
        worker.on_tick()
        result = self.sink.read(timeout=1)
        if result is None:
            raise RuntimeError(f'{cls.__name__} failed to emit a frame')
        result.assign_weak_heap(self.heap)
        return result

    def detect(self, image, record):
        for cls in (models.YoloV5Face, models.CenterFace, models.S3FD):
            detections = self.model(cls).extract(image, threshold=.5, with_scores=True)[0]
            boxes = np.asarray(detections, dtype=np.float32).reshape(-1, 5)
            boxes[:, 2:4] -= boxes[:, :2]
            record('T1', cls.__name__ + '.boxes', boxes[:, :4])
            record('T1', cls.__name__ + '.scores', boxes[:, 4])
        return self.detect_frame(image)

    def detect_frame(self, image):
        frame = BackendConnectionData(uid=0)
        frame.assign_weak_heap(self.heap)
        frame.set_frame_image_name('frame')
        frame.set_image('frame', np.ascontiguousarray(image))
        cfg = SimpleNamespace(threshold=.5, fixed_window_size=0, sort_by=FaceSortBy.LARGEST,
                              max_faces=1, temporal_smoothing=1)
        state = SimpleNamespace(detector_type=DetectorType.YOLOV5, get_detector_state=lambda: cfg)
        return self.tick(FaceDetectorWorker, frame, state, YoloV5Face=self.model(models.YoloV5Face))

    def align(self, frame, record=None, detected=True):
        cfg = SimpleNamespace(marker_coverage=1.6, temporal_smoothing=1)
        for kind, cls, field in [(MarkerType.OPENCV_LBF, FaceMarkerLBF, 'opencv_lbf'),
                                 (MarkerType.GOOGLE_FACEMESH, models.FaceMesh, 'google_facemesh'),
                                 (MarkerType.INSIGHT_2D106, models.InsightFace2D106, 'insightface_2d106')]:
            if record is None and kind != MarkerType.INSIGHT_2D106:
                continue
            state = SimpleNamespace(marker_type=kind, get_marker_state=lambda: cfg)
            marked = self.tick(FaceMarkerWorker, frame, state, **{field: self.model(cls)})
            if record is not None:
                points = marked.get_face_swap_info_list()[0].face_ulmrks.as_numpy()
                record('T2', cls.__name__ + '.landmarks', points)
        # On synthetic noise there is no anatomical landmark alignment.
        # Exercise the real rectangle mode so T3–T8 see the fixed test ROI.
        mode = AlignMode.FROM_POINTS if detected else AlignMode.FROM_RECT
        state = SimpleNamespace(align_mode=mode, face_coverage=2.2 if detected else 1.6,
                                resolution=256, head_mode=False, freeze_z_rotation=False,
                                exclude_moving_parts=True, x_offset=0., y_offset=0.)
        return self.tick(FaceAlignerWorker, marked, state)

    def merge(self, frame):
        adjusted = self.tick(FrameAdjusterWorker, frame, SimpleNamespace(
            median_blur_per=0, degrade_bicubic_per=0))
        state = merge_settings('CPU' if self.merger == 'cpu' else self.merger)
        merged = self.tick(FaceMergerWorker, adjusted, state, torch_merger=self.torch_merger)
        result = merged.get_image(merged.get_merged_image_name())
        if result is None:
            raise RuntimeError('Missing merged image')
        return result

    def run_dfm(self, frame, path, tag, record):
        model = self.dfm(path)
        single = self.tick(FaceSwapDFMWorker, frame, SimpleNamespace(model_state=dfm_settings(False)),
                           dfm_model=model, dfm_model_initializer=None)
        face = single.get_face_swap_info_list()[0]
        record('T5', tag + '.single.face_u8', single.get_image(face.face_swap_image_name))
        record('T5', tag + '.single.source_mask', single.get_image(face.face_align_mask_name))
        record('T5', tag + '.single.celeb_mask', single.get_image(face.face_swap_mask_name))
        trace = InferenceTrace(model._sess)
        model._sess = trace
        try:
            swapped = self.tick(FaceSwapDFMWorker, frame, SimpleNamespace(model_state=dfm_settings()),
                                dfm_model=model, dfm_model_initializer=None)
        finally:
            model._sess = trace.session
        first, second = trace.calls
        record('T3', tag + '.input', first[0])
        record('T4', tag + '.second_input', second[0])
        for i, (_, outputs) in enumerate(trace.calls, 1):
            for name, value in zip(('source_mask', 'face', 'celeb_mask'), outputs):
                record('T4', f'{tag}.pass{i}.{name}', value)
        if hasattr(model._sess, 'run_dfm'):
            # T4 needs both masks on both passes. Use the optimized worker
            # without the trace for T5 onward, including its on-device conversion.
            swapped = self.tick(FaceSwapDFMWorker, frame, SimpleNamespace(model_state=dfm_settings()),
                                dfm_model=model, dfm_model_initializer=None)
        face = swapped.get_face_swap_info_list()[0]
        crop = swapped.get_image(face.face_swap_image_name)
        record('T5', tag + '.face_u8', crop)
        record('T5', tag + '.face_f32', ImageProcessor(crop).to_ufloat32().get_image('HWC'))
        record('T5', tag + '.source_mask', swapped.get_image(face.face_align_mask_name))
        record('T5', tag + '.celeb_mask', swapped.get_image(face.face_swap_mask_name))
        self.finish(swapped, tag, record)

    def finish(self, frame, tag, record):
        face = frame.get_face_swap_info_list()[0]
        image = frame.get_image('frame')
        h, w = image.shape[:2]
        mat = face.image_to_align_uni_mat.invert().to_exact_mat(256, 256, w, h)
        inputs = [frame.get_image(k) for k in (face.face_align_image_name, face.face_align_mask_name,
                  face.face_align_lmrks_mask_name, face.face_swap_image_name, face.face_swap_mask_name)]
        intermediates(inputs, mat, w, h, tag, record, self.torch_merger or self.merger)
        merged = self.merge(frame)
        record('T8', tag + '.merged', merged)
        record('T9', tag + '.frame', merged)

    def run(self, inputs):
        outputs = defaultdict(dict)
        for i, image in enumerate(inputs['frames'].values()):
            def record(stage, key, array):
                outputs[stage][f'{i}.{key}'] = np.array(array, copy=True)
            frame = self.detect(image, record)
            detected = bool(frame.get_face_swap_info_list())
            if not detected:
                if 'video' in inputs['manifest']:
                    raise ValueError('No face in required video sample')
                # Fixed ROI for isolated stages, with a separate unmodified no-face verdict.
                record('T9', 'no_face.frame', image)
                face = BackendFaceSwapInfo()
                face.face_urect = FRect.from_ltrb((.25, .2, .75, .8))
                frame.add_face_swap_info(face)
            frame = self.align(frame, record, detected)
            face = frame.get_face_swap_info_list()[0]
            aligned = frame.get_image(face.face_align_image_name)
            record('T7', 'aligned', aligned)
            if self.dfms:
                record('T3', 'landmarks_mask', frame.get_image(face.face_align_lmrks_mask_name))
            for j, path in enumerate(self.dfms):
                self.run_dfm(frame, path, f'dfm{j}', record)

            # Use a second saved image for identity and the first frame for initial motion.
            source = inputs.get('source', image)
            swapper = self.model(models.InsightFaceSwap)
            if not isinstance(swapper._sess_swap, SwapTrace):
                swapper._sess_swap = SwapTrace(swapper._sess_swap)
            state = SimpleNamespace(adjust_c=1.55, adjust_x=0., adjust_y=-.15, animator_face_id=0)
            insight = self.tick(FaceSwapInsightWorker, frame, state, face_vector=None,
                                target_face_img=source, swap_model=swapper,
                                face_detector=self.model(models.YoloV5Face),
                                face_marker=self.model(models.InsightFace2D106))
            identity = self.workers[FaceSwapInsightWorker].face_vector
            if identity is None:
                raise ValueError('No face for the InsightFace identity input')
            record('T9', 'insight.embedding', identity)
            record('T9', 'insight.inswapper', swapper._sess_swap.output)
            swapped = insight.get_face_swap_info_list()[0]
            record('T9', 'insight.swap', insight.get_image(swapped.face_swap_image_name))
            record('T9', 'insight.source_mask', insight.get_image(swapped.face_align_mask_name))
            record('T9', 'insight.celeb_mask', insight.get_image(swapped.face_swap_mask_name))
            self.finish(insight, 'insight', record)

            if i == 0:
                motion = None
            animator = self.model(models.LIA)
            animated = self.tick(FaceAnimatorWorker, frame,
                                 SimpleNamespace(animator_face_id=0, relative_power=1.),
                                 lia_model=animator, animatable_img=source,
                                 driving_ref_motion=motion)
            motion = self.workers[FaceAnimatorWorker].driving_ref_motion
            record('T9', 'lia.motion', motion)
            anim_face = animated.get_face_swap_info_list()[0]
            record('T9', 'lia.frame', animated.get_image(anim_face.face_swap_image_name))
        return dict(outputs)


def mask_artifacts(inputs, state, merger):
    """Evaluate the mask stages independently of interpolation and compositing."""
    _, source, landmarks, _, celeb = inputs
    resolution = source.shape[0]
    erode, blur = state.face_mask_erode, state.face_mask_blur
    if not isinstance(merger, str):
        from modelhub.torch.merger import masks
        from xlib.torch import image as im
        device, cpu = merger.device, merger.opencv
        product, mask = masks(state, resolution, source, celeb, landmarks, device, cpu)
        return dict(product_mask=im.to_image(product)[:, :, 0] if cpu
                    else im.to_image(product).astype(np.uint8),
                    eroded_mask=im.to_image(im.soften(product, erode, 0, opencv=cpu)),
                    blur_mask=im.to_image(mask))

    selected = [img for enabled, img in ((state.face_mask_source, source),
                (state.face_mask_celeb, celeb), (state.face_mask_lmrks, landmarks)) if enabled]
    if merger == 'opencl':
        if selected:
            product = cl.any_wise(FaceMergerWorker._n_mask_multiply_op_text[len(selected)],
                                  *(cl.Tensor.from_value(img) for img in selected),
                                  dtype=np.uint8).transpose((2, 0, 1))
        else:
            product = cl.Tensor.from_value(np.ones((1, resolution, resolution), np.uint8))
        def morph(amount):
            return cl.binary_morph(product, erode, amount, fade_to_border=True,
                                   dtype=np.float32).np().transpose(1, 2, 0)
        return dict(product_mask=product.np().transpose(1, 2, 0),
                    eroded_mask=morph(0), blur_mask=morph(blur))

    product = np.ones((resolution, resolution), np.float32)
    for image in selected:
        product *= ImageProcessor(image).to_ufloat32().get_image('HW')
    def morph(amount):
        return ImageProcessor(product).erode_blur(erode, amount, fade_to_border=True).get_image('HWC')
    return dict(product_mask=product, eroded_mask=morph(0), blur_mask=morph(blur))


def warp_artifact(swap, mat, w, h, interpolation, merger):
    """Check the face sampler on a fixed input, before any color adjustment."""
    if not isinstance(merger, str):
        from xlib.torch import image as im
        return im.to_image(im.warp(im.from_image(swap, merger.device), mat, (h, w),
                                   interpolation, opencv=merger.opencv))
    if merger == 'opencl':
        img = cl.Tensor.from_value(swap).transpose((2, 0, 1), op_text='O = ((float)I)/255.0',
                                                   dtype=np.float32)
        interp = FaceMergerWorker._gpu_interp[interpolation]
        warp = cl.remap_np_affine(img, mat, interpolation=interp, output_size=(h, w),
                                  post_op_text='O = clamp(O, 0.0, 1.0);')
        return warp.np().transpose(1, 2, 0)
    interp = FaceMergerWorker._cpu_interp[interpolation]
    return ImageProcessor(swap).to_ufloat32().warp_affine(mat, w, h, interpolation=interp).get_image('HWC')


def intermediates(inputs, mat, w, h, tag, record, merger):
    state = merge_settings(merger)
    for key, array in mask_artifacts(inputs, state, merger).items():
        record('T6', f'{tag}.{key}', array)
    record('T7', tag + '.warp', warp_artifact(inputs[3], mat, w, h, state.interpolation, merger))
