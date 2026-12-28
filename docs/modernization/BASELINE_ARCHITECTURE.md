# Original DeepFaceLive architecture

The original application with its Python, NumPy and Qt compatibility fixes is
the behavioral reference for model and image processing tests.

## 1. Entry points

| Command | Purpose |
|---|---|
| `python main.py run DeepFaceLive --userdata-dir <dir> [--no-cuda]` | Launch the live-swap GUI application |
| `python main.py dev merge_large_files [--delete-parts]` | Reassemble split model files (`<name>.partN` → `<name>`); required on a fresh checkout that only contains the split parts, **before** first run |

- `--no-cuda` sets the `NO_CUDA` app argument, which suppresses CUDA device
  registration in `xlib/onnxruntime/device.py` (CUDA EP is otherwise auto-detected
  through the CUDA driver API via `ctypes`, no CUDA toolkit required).
- `main.py` is a thin dispatcher: `run <app>` boots the Qt app under `apps/`,
  `dev <cmd>` calls the helper in `scripts/dev.py`.

## 2. Process topology

The main process hosts the Qt UI (`DeepFaceLiveApp.QLiveSwap`) plus one **BackendHost**
per backend (11 total). Every BackendHost spawns exactly one **BackendWorker**
process (multiprocessing `spawn`). Inter-process plumbing:

| Component | Role |
|---|---|
| `BackendConnection` (7 instances) | Shared-memory frame pipeline links between workers; `multi_sources_bc_out` is `multi_producer=True` (FileSource + CameraSource) |
| `BackendWeakHeap` (2048 MB) | Shared-memory weak-reference heap for zero-copy image sharing across workers |
| `BackendSignal` (`reemit_frame_signal`) | Cross-process frame-arrival notification |
| `BackendDB` (`states.dat`) | Persistent state / control-sync database (per-backend state) |
| `xlib.mp.csw` (ControlSheet) | Host↔worker settings sync: Number/SingleSwitch/Paths CSW pairs, mirrored into the UI via `QCSWControl` widgets |

## 3. Pipeline wiring (original `QLiveSwap.__init__`, lines 48–68)

```
FileSource ──┐
             ├──► FaceDetector ──► FaceMarker ──► FaceAligner
CameraSource─┘                                          │
                                                        ├──► FaceAnimator ───────────────────────┐
                                                        ├──► FaceSwapInsight ─┐                   │
                                                        └──► FaceSwapDFM ─────┴──► FrameAdjuster  │
                                                                                      │           │
                                                                                      ▼           │
                                                                                  FaceMerger      │
                                                                                      │           │
                                                                                      ├───────────┘
                                                                                      ▼
                                                                             face_merger_bc_out
                                                                                      │
                                                                                      ▼
                                                                                StreamOutput
```

Notes:
- `FaceAnimator` writes directly into `face_merger_bc_out`; the animation path
  bypasses the swapper, `FrameAdjuster`, and `FaceMerger` workers.
- `FaceSwapInsight` and `FaceSwapDFM` **both** write into the shared `face_swapper_bc_out`
  connection; a backend disabled at runtime simply stops producing frames.
- Every backend starts `default_state=True` **except** `CameraSource`, `FaceAnimator`,
  `FaceSwapInsight` (started OFF; enabled by the user). `FaceSwapDFM` requires a user-supplied
  `.dfm` model in `<userdata>/dfm_models/` to be usable.
- UI: one `Q*` settings panel per backend (4-column grid) + 4 live preview viewers
  (frame, face-align, face-swap, merged-frame) reading from the shared weak heap at 256 px preview width.

## 4. Per-backend computation stack (reference behavior)

| Backend | Inference / core computation | Models (in-repo) | Runtime |
|---|---|---|---|
| `FileSource` / `CameraSource` | File decode / OpenCV camera grab, resize to target size | — | OpenCV (CPU) |
| `FaceDetector` | Face detection | `CenterFace.onnx`, `S3FD.onnx` (split parts), or `YoloV5Face.onnx` (default, full file in repo) | onnxruntime (ORT), EP per `xlib/onnxruntime` device selection |
| `FaceMarker` | Landmark fitting: OpenCV LBF, ONNX FaceMesh (default), or ONNX InsightFace2D106 | `lbfmodel.yaml` (split parts), `FaceMesh.onnx`, `InsightFace2D106.onnx` | OpenCV LBF (CPU) / ORT |
| `FaceAligner` | Landmark-derived crop/affine alignment (default resolution 224; configurable) plus landmark-mask generation | — | NumPy / `xlib.face` image geometry (CPU); no neural model or ORT session |
| `FaceAnimator` | LIA motion extraction/generation from an aligned driving face and a user-supplied animatable | `LIA/generator.onnx` (split parts) + user `.jpg`, `.jpeg`, or `.png` animatable image | ORT + CPU image processing |
| `FaceSwapInsight` | InsightFace inswapper 128 + ArcFace w600k embedding (face replacement on canonical 128 crops, re-affined back) | `inswapper_128.onnx`, `w600k_r50.onnx` (split parts) | ORT |
| `FaceSwapDFM` | DeepFaceLive `.dfm` model: two-pass ONNX inference with per-channel gamma pre/post-processing chain | user asset (`.dfm` + onnx), **not in repo** | ORT |
| `FrameAdjuster` | Frame-level median blur / bicubic degrade percentages (per-frame quality simulation) | — | OpenCV (CPU) |
| `FaceMerger` | Per-face composite: mask erode/blur, affine warp of swapped face onto source, opacity blend, then color compression | — | OpenCV/NumPy CPU path (fresh-state default) or selectable **avecl** custom OpenCL GPU path |
| `StreamOutput` | RGA/ffmpeg-based stream output, target delay, optional file save | — | CPU |

## 5. Key data conventions (reference for parity metrics)

- Source frames normally enter the pipeline as `np.uint8` BGR arrays in
  `[0,255]`. `ImageProcessor.to_ufloat32()` converts uint8 inputs to
  `float32 [0,1]`; an already-floating input keeps its existing numeric range,
  so every parity artifact records its stage-specific dtype and range.
- Per-face aligned resolution is configurable (224 by default in
  `FaceAligner`); InsightFace swapper crops are `128×128`.
- Mask payloads may arrive at `FaceMerger` as uint8 `[0,255]` (for example the
  landmark mask and uint8 DFM/Insight paths). The CPU path converts each
  selected mask to floating `[0,1]`, multiplies the masks continuously, then
  applies OpenCV morphology/blur before the mask warp and cutoff. The
  avecl/OpenCL path divides each selected mask by 255 inside the product,
  hard-thresholds that product to binary (`> 0.5` becomes 1), and then applies
  its binary morphology/blur before remapping. These are distinct reference
  contracts and must not be collapsed into one universal mask chain.
- Both the avecl/OpenCL and OpenCV/NumPy merger paths publish a merged frame as
  `float32`. With color compression off, normalized inputs remain nominally in
  `[0,1]`; with it on, the original `floor(t*K)/K + 2/K` formula is not clipped
  before publication and may produce nominal values above `1.0`. At the
  strongest setting, `K=4`, nominal `t=1` produces `1.5`. This merged-frame
  contract does not assign that range to every intermediate image or mask
  (SD-5 in `IMPLEMENTATION_PLAN.md`).
- BCD (BackendConnectionData) carries a `face_swap_info_list`: per-face rectangles,
  landmark sets, affine matrices, and weak-heap image references (`{frame}_{id}_...` naming).
- Landmarks use the model-specific `FLandmarks2D` type: L68 for OpenCV LBF,
  L468 for FaceMesh, and L106 for InsightFace2D106; coordinates are stored
  normalized to the source image and converted via `FRect`.

## 6. Runtime provider selection (verified in `xlib/onnxruntime/`)

- `device.py:get_available_devices()` queries `ort.get_available_providers()`:
  - CUDA: probed via CUDA driver API through `ctypes` (`nvcuda.dll`); each GPU registered
    with `execution_provider='CUDAExecutionProvider'`; `CUDA_CACHE_MAXSIZE` env set.
    Skipped entirely when the `NO_CUDA` argument is set.
  - DirectML: each adapter registered with `DmlExecutionProvider` when the ORT build exposes it.
  - CPU: always present.
  - Per-device selection is propagated through `ORT_DEVICE_{i}_EP` env vars.
- `InferenceSession.py` rejects a provider missing from the installed build.
  A listed provider can still fail to load its runtime and fall back to CPU.
  Confirm actual CUDA execution with the S3 probe.

## 7. avecl (OpenCL) bindings

- `xlib/avecl/` is a **pure-ctypes OpenCL** binding (`xlib/avecl/_internal/backend/OpenCL/OpenCL.py`
  resolves the ICD with `ctypes.util.find_library`). There is **no** `pyopencl` dependency.
- Requires a system OpenCL ICD at runtime (e.g. the NVIDIA ICD shipped with the driver).
  If no ICD is present, avecl device discovery finds zero devices and the affected paths
  (FaceMerger GPU merge) degrade to their CPU fallback; this is reported as SKIPPED in smoke
  tests, not as a failure.
- Python 3.13 / modern-toolchain fixes applied in Phase 0 to this package are limited to
  `collections.abc.Iterable` imports (AAxes.py, AShape.py, Conv2DInfo.py) — no behavioral change.

## 8. What Phase 0 changed (compatibility only)

Thirteen verified patches (P1–P13) make the **original** code run on Python 3.13 / NumPy 2.x /
PyQt6:

| # | File(s) | Change |
|---|---|---|
| P1–P3, P5, P6, P7, P8, P9, P11 (9 files) | `xlib/avecl/_internal/{AAxes,AShape}.py`, `xlib/avecl/_internal/info/Conv2DInfo.py`, `xlib/mp/csw/{Paths,DynamicSingleSwitch}.py`, `xlib/python/EventListener.py`, `xlib/face/FRect.py`, `xlib/qt/core/widget.py`, `apps/DeepFaceLive/ui/widgets/QCSWControl.py` | `from collections import Iterable` → `from collections.abc import Iterable` (removed in Python 3.10) |
| P4 | `xlib/mp/csw/Number.py` | `np.int*/np.float*` isinstance aliases → `numbers.Integral` / `numbers.Real` (aliases removed in NumPy 1.24/2.0); `import numpy` → `import numbers` |
| P10 | `xlib/qt/widgets/QXFixedLayeredImages.py` | `QRect(...)` with float arguments → `QRectF(...)` (PyQt6 `QRect` rejects floats; `QPainter.drawImage/drawPixmap` accept `QRectF`) |
| P12 | `apps/DeepFaceLive/ui/widgets/QSliderCSWNumber.py` | slider value conversion passes `int(round(...))` with min/max clamping; `step`/`min` guarded against `None`/`0`. The ten original slider configurations have integral step counts. |
| P13 | `apps/DeepFaceLive/ui/QFaceDetector.py` | `.astype(np.int)` → `.astype(np.int32)` (line 103; NumPy 2 removed `np.int`) |

See the [setup guide](PHASE0_ENVIRONMENT.md) for the current runtime.
