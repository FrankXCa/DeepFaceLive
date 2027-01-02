# Validation results

These results describe the configurations tested for the PyTorch port.
For setup instructions, see [installation](INSTALLATION.md). To reproduce
the checks, follow the [testing guide](development/TESTING.md).

**AMD ROCm has not been tested on AMD hardware.** The Linux results cover
WSL 2. A native Linux desktop and camera input under WSL remain unverified.
The AMP comparisons measure numerical agreement with PyTorch. They do
not assess the visual quality of a particular training run.

The application retains its original workers, shared memory, control sheets
and the original OpenCV and OpenCL choices. ONNX Runtime is optional.
The [launcher](INSTALLATION.md#startup-settings) applies the selected
device to the detector, marker, DFM, InsightFace, animator and merger.
Device choices can still be changed in individual panels. OpenCV LBF
stays on CPU. The face swap networks use FP32, including IEEE convolution
and matrix multiplication on CUDA. The optional [occlusion masks](#occlusion-masks)
use separate precision settings.

## Windows

The first-run installer passed on Windows x64 with both the CPU and
NVIDIA builds. Both installations loaded PyTorch and ONNX Runtime and
assembled all 11 bundled model files. The NVIDIA build detected CUDA.

In a separate Windows 11 VM, the CPU test started from a clean source
directory with no Python or FFmpeg on PATH. The batch file downloaded the
runtime and video tools, then opened the 15-second countdown and started
eight workers. After a reboot with the network adapter removed, the same
launcher skipped setup and ran InsightFace on `Woman1.mp4` with a bundled
portrait. The offscreen test observed all four previews, checked that the
swapped face differed from the aligned input, and verified that the app
saved its settings and exited normally.

| Area | Result on the pinned Windows build |
|---|---|
| AMD ROCm | **Not tested on AMD hardware.** Simulations cover device discovery, indexing and CPU fallback. Model inference, numerical accuracy and performance on AMD GPUs remain unverified. |
| Setup | Rebuilt a separate venv from the pinned requirements and local CUDA wheel. All 29 package versions matched. Reconstructed the split assets in a separate source copy. |
| Automated tests | 51 passed, including worker behavior, both DFM input types, both mask layouts, initial setup and portable package contents. |
| Startup | Verified English defaults, saved language, 15-second countdown, editing, cancellation and command-line overrides. Automatic device selection completed 6/6 DFM frames per combination of CPU or NVIDIA with Torch or ONNX Runtime. With both engines, unavailable AMD was grayed out and CPU stayed selectable. Starting on CPU retained the saved AMD choice. |
| Earlier portable ZIP | Extracted under a path with spaces and non-ASCII characters. The launcher created its own settings in an offscreen Qt session. Bundled FFmpeg decoded a sample. Torch CPU and CUDA ran DFM inference. The CUDA worker pipeline processed 12/12 frames through composition. Tested on the build machine. |
| Smoke | S1–S7 passed in plain and Torch-preloaded modes. Preloaded ORT ran the Add probe on CUDA in both the parent and the spawned child. |
| Recorded stages | 27/27 each for Torch CPU, Torch CUDA, Torch inference with the original merger, original inference with the Torch merger, repeated reference and echo. |
| Composition | Each of the two reference paths passed 5,184 complete settings and 150 isolated mask and warp checks on two sample crops. |
| Live controls | S6 checked ordered packets, detection, alignment, swap and settings. DFM passed 30 Torch CUDA frames, 12 Torch CPU frames and 6 frames after switching back to the original runtime. InsightFace and the separate LIA output route passed 9 CUDA frames each. |

The [stage tests](development/TESTING.md) cover two repository clips, one
synthetic sequence and two local trained DFMs tested separately. When no DFM is present the
three fixtures produce 18 passes and 9 explicit skips in the echo test.
DirectML hardware remains unverified.
Keep the original runtime for other model graphs and device classes.
A standalone ORT process can list CUDA but fall back to CPU when the
runtime libraries are missing. The Windows launcher adds the installed Torch
DLL directory to PATH for its processes. This also passed strict ORT CUDA
probes in the parent and child without importing Torch first.

The original backends differ even on identical inputs. Switching the ORT
provider changed the synthetic DFM outputs at T4 and T5 (25/27 matched).
Switching the merger changed T6 on all three fixtures (24/27 matched).
The latter is expected from binary versus continuous mask processing.
The primary GPU target uses ORT CPU inference and OpenCL composition.
CPU comparisons use ORT CPU inference and OpenCV composition.

## Linux under WSL 2

The [Linux launcher](../build/linux/README.md) ran the Qt application
offscreen with CPU and NVIDIA CUDA builds of PyTorch 2.14. Both sessions
started eight default workers and saved settings on normal close. The XCB
platform also connected to the WSL display. A clean checkout
reassembled the split models, matched all 11 asset checksums and populated
the default workspace. With the CPU-only wheel, the application decoded
video with FFmpeg and ran a trained DFM without NVIDIA runtime packages.

The 51 repository tests passed. The Linux CPU and CUDA pipelines each
matched 27/27 recorded Windows stages. The original input hashes and
comparison thresholds were used. DFM passed 12/12 frames on each device,
including detection, landmarks, alignment, two-pass swap and composition.
InsightFace and the separate LIA route each passed 9/9 frames on CUDA.

ONNX Runtime executed the CUDA probe in both the main process and a
spawned worker after Torch preload. OpenCL was absent, so its device check
was skipped. The Torch merger worked without it.

## Torch inference and model loading

The full installation supports switching back to ONNX Runtime. The smaller
[requirements file](../requirements-torch.txt) omits that runtime.
Both installations can read original DFM and ONNX weights. A Torch-only
launch skips provider discovery. In a mixed launch the parent discovers
providers once and passes the device list to its workers.

On Windows, two trained single-input DFMs each passed all 27 recorded
stages on both CPU and CUDA. The importer handles the `Reciprocal` operator
in one of these models. The two-pass tests compare the second input, both
retained masks and the final face against two separate FP32 calls. They
cover both byte and float input, resized crops and multiple faces.

Windows [AMP tests](MODEL_COMPATIBILITY.md#amp-morph-control) used the original
TensorFlow and Torch DeepFaceLab exporters. Both FP32 and FP16 exports
ran on Torch CPU, CUDA and CUDA graph replay. The six-model suite passed
all 27 recorded stages on each path. Separate tests covered the default
224×224 network with 1,024 intermediate channels and a shared set of weights
after eight training steps on synthetic data. The two exporters produced
identical faces and masks with those shared weights on CUDA. As the Morph
slider changed across ten worker runs, the face and both masks matched
direct two-pass inference on all 180 frames.

The [checkpoint converter](MODEL_COMPATIBILITY.md#checkpoints) can prepare the
bundled models as well as a DFM. Torch reuses the InsightFace identity
projection from the imported weights. This saves a second read of the
swap model. A Windows environment without ONNX Runtime passed the DFM,
InsightFace and animator worker routes with original model files.
With all checkpoints prepared, a Windows installation without either
ONNX package passed 27/27 stages on CPU and 27/27 on CUDA. It also ran
the DFM, InsightFace and animator routes in the worker processes.

On WSL 2, a fresh Torch installation without ONNX Runtime launched all
eight workers and shut down cleanly. The original DFM on CUDA and its
checkpoint on CPU and CUDA Graph each passed 27/27 stages. The checkpoint
runs did not import the ONNX parser. DFM processed 12/12 frames each on
CPU and CUDA. InsightFace and the separate LIA route each processed
12/12 frames on CUDA.

## Optional TensorRT FP32

A clean Windows source installation prepared TensorRT with the NVIDIA
runtime. Windows and Linux on WSL 2 both exercised the
[DFM engine selection](INSTALLATION.md#optional-tensorrt-for-nvidia)
with the packages missing, offline reuse and switching in both directions
without restarting the DFM worker. The Windows checks also covered an
interrupted installation, a cancelled build and replacing the original
DFM while TensorRT was running. The engine menu tests checked conversion
progress, same-name `.rt` files and reuse of verified engines. Windows
also exercised migration from the previous hash-named `.plan` format.

Windows and Linux under WSL 2 ran two trained single-input DFMs and two
AMP exports from trained weights. Checks covered first builds, cached
engines, changing Morph values, reordered outputs, multiple crops and
both pass counts. The two-pass path retained the first source mask.

The comparison used the same input frames and [occlusion models](#occlusion-masks)
with both engines. Each admitted frame reached the detector. External
visibility maps matched, including on moving obstructions. FP32 arithmetic
can still change individual face, mask and merged pixel values.

A synthetic AMP graph with variable-width slices exercised the PyTorch
fallback. Tests also covered missing packages and damaged local cache files.
The ROCm package was exercised without an AMD device, including CPU fallback.

## Occlusion masks

With [Occlusion](guides/STREAMING.md#keep-hands-and-objects-visible) **Off**,
the DFM outputs and merged frames matched the previous merger on Torch CPU
and CUDA on Windows and Linux under WSL 2. The checks covered a trained
single-input DFM and synthetic single-input and morph graphs, with one
and two passes. Both occlusion masks also ran with Insight.

In 1080p camera replays at a target of 60 FPS, every frame admitted to
the pipeline ran through the detector once. The checks covered normal
and low-latency input, window output and local FFmpeg encoding. Both masks
added processing time. Under load, the source could miss frames before
admission, so these checks do not establish sustained 60 FPS.

Occluder left less swap weight on simulated props and glasses frames in
the held-out clips. XSeg 2 left less of the hand exposed to swapping in
a separate check against hand annotations. These tests used different
inputs and metrics. Neither model protected every object. Replaying the
same aligned crops in reverse order reproduced the same masks on CUDA.

Both mask networks use FP32 on CPU and on the HIP path.
On NVIDIA, Occluder uses FP16 and XSeg 2 uses mixed precision. Accumulating
the XSeg normalization in FP32 avoids overflow when squaring activations.
Against the FP32 reference, fewer than 0.02% of XSeg 2 pixels changed
sides of the 0.5 threshold across 1,715 crops. The
[merger](development/MERGER_SEMANTICS.md#occlusion-protection) uses the
continuous score. No physical AMD GPU was available for testing.

## Performance decisions

The profiler times the workers sequentially and measures tensor copies and
shared-memory traffic on a separate frame. S6 measures elapsed time between
the source and output rings, including queueing. Neither measures display
FPS. The worker layout is unchanged. Bilinear face and mask sampling share
a grid.

- Two-pass PyTorch DFM skips the unused network outputs. For an 8-bit crop matching
  the model dimensions, the first face stays on the device and goes through
  the same byte truncation and normalization. In the single-input test this
  reduced host-to-device transfers from two to one and device-to-host
  transfers from six to three. When resizing is necessary, OpenCV still
  handles the intermediate image.
- An 8-bit output matching the crop size takes one byte per component
  across the GPU-to-host boundary, down from four. This also applies to
  single-pass inference.
- Unmasked 8-bit BGR gamma correction uses a per-channel lookup table.
  All 400 slider positions matched the previous calculation.
- Choosing **NVIDIA** with PyTorch in the launcher enables CUDA graph
  replay for single-crop DFM inference. To request it when bypassing the
  launcher settings, use [`--torch-only --dfm-cuda-graph`](INSTALLATION.md#command-line-options).
  PyTorch uses fixed-size inputs and separate captures for each pass. An
  unsupported capture warns once and returns to regular Torch execution.
  Capture takes time and retains buffers, so test it with the intended model.
- Reusing input buffers, pinned input, packed outputs and batching did not
  show a consistent advantage. Running DFM inference in FP16 produced non-finite
  values. [FP16 exports](MODEL_COMPATIBILITY.md#amp-morph-control) still
  work because the application runs them in FP32. BF16 and some
  mixed-precision variants failed the two-pass mask checks.
  `torch.compile` ran in a separate environment with Triton, but startup
  was slow and automatic layout changes greatly increased memory use on
  one model. These experiments remain outside the application.

See [architecture](development/ARCHITECTURE.md), [DFM inference](MODEL_COMPATIBILITY.md#dfm-inputs-and-outputs)
and [merger behavior](development/MERGER_SEMANTICS.md).
Generated tensors, timings, model digests and device details stay local.
