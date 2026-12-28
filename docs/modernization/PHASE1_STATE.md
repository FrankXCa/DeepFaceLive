# Modernization status

The application retains its original workers, shared memory, control sheets
and ONNX Runtime, OpenCV and OpenCL choices. Select **Torch CPU** or
**Torch CUDA** separately in the detector, marker, DFM, InsightFace,
animator and merger panels. OpenCV LBF stays on CPU. Torch uses FP32,
including IEEE convolution and matrix multiplication on CUDA.

## Validation

| Area | Result on the pinned Windows build |
|---|---|
| AMD ROCm | **Not tested on AMD hardware.** Simulations cover device discovery, indexing and CPU fallback. Model inference, numerical accuracy and performance on AMD GPUs remain unverified. |
| Setup | Rebuilt a separate venv from the pinned requirements and local CUDA wheel. All 29 package versions matched. Reconstructed the split assets in a separate source copy. |
| Automated tests | 51 passed, including worker behavior, both DFM input types, both mask layouts, initial setup and portable package contents. |
| Portable ZIP | Extracted under a path with spaces and non-ASCII characters. The launcher created its own settings in an offscreen Qt session. Bundled FFmpeg decoded a sample. Torch CPU and CUDA ran DFM inference. The CUDA worker pipeline processed 12/12 frames through composition. Tested on the build machine. |
| Smoke | S1–S7 passed in plain and Torch-preloaded modes. Preloaded ORT ran the Add probe on CUDA in both the parent and the spawned child. |
| Recorded stages | 27/27 each for Torch CPU, Torch CUDA, Torch inference with the original merger, original inference with the Torch merger, repeated reference and echo. |
| Composition | Each of the two reference paths passed 5,184 complete settings and 150 isolated mask and warp checks on two sample crops. |
| Live controls | S6 checked ordered packets, detection, alignment, swap and settings. DFM passed 30 Torch CUDA frames, 12 Torch CPU frames and 6 frames after switching back to the original runtime. InsightFace and the separate LIA output route passed 9 CUDA frames each. |

The [stage tests](PARITY_STRATEGY.md) cover two repository clips, one
synthetic sequence and a local trained DFM. When no DFM is present the
three fixtures produce 18 passes and 9 explicit skips in the echo test.
A trained morph DFM and DirectML hardware have not been validated.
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

### Linux under WSL 2

The [Linux launcher](../../build/linux/README.md) ran the Qt application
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
was skipped. The Torch merger worked without it. Physical camera input
and a native Linux desktop outside WSL remain unverified.
**AMD ROCm has not been tested on AMD hardware.**

## Performance decisions

The profiler records synchronous worker times and a separate frame's tensor
copies and shared-memory traffic. S6 records elapsed time from the source
ring to the final ring, including queueing. Neither measures display FPS.

Bilinear face and mask sampling now share a grid. The isolated test reduced
median merger latency across three paired runs while preserving the pixels.
End-to-end timing varied, so the process layout is unchanged. DFM remains
the largest measured stage in the two-pass test.

Buffer reuse, pinned input and packed outputs did not provide a consistent
enough improvement to change the application. Pairing two DFM crops was
slower than running them separately. Keeping the intermediate two-pass crop
on the GPU changed the synthetic masks, so the original conversion remains.
CUDA graph replay preserved
the fixed-shape outputs but had variable tail latency. FP16 produced
non-finite values and BF16 failed mask checks. Compilation could not run
without Triton in this environment. The application keeps these experiments
out of the live path.

See [setup](PHASE0_ENVIRONMENT.md), [DFM](DFM_CONTRACT.md),
[merger semantics](MERGER_SEMANTICS.md) and [the plan](IMPLEMENTATION_PLAN.md).
Generated tensors, timings, model digests and device details stay local.
