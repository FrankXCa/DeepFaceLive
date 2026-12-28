# DeepFaceLive modernization

See [validation results and remaining limitations](PHASE1_STATE.md) and
the [development setup](PHASE0_ENVIRONMENT.md).

Use the [original application](BASELINE_ARCHITECTURE.md) as the behavior
specification. Keep its multiprocess workers, shared memory, control sheets,
device selection, slider behavior and output formats. The reference remains
available throughout migration. Verify each change on identical inputs in
FP32 before evaluating performance changes.

## Phase 0 — Reference application

Restore compatibility with Python 3.13, NumPy 2 and PyQt6. Check startup,
model assembly, execution providers and frame flow with S1–S7. Keep the
synthetic fixture to cover empty detections and image operations.

## Phase 1 — Runtime and parity

1. Install the [pinned environment](PHASE0_ENVIRONMENT.md). Verify Torch
   CPU and CUDA ops, ORT CPU, ORT CUDA after loading Torch, and OpenCL.
   Check both the parent process and a spawned worker.
2. Record [T1–T9](PARITY_STRATEGY.md) on deterministic samples, including
   detector-positive frames from the repository videos and local DFM files.
   Record input and weight hashes and repeat runs to measure variability.
   Keep CPU and CUDA inference and OpenCL and CPU merge results separate.
   Calibrate stage thresholds from the measured variations. Unmeasured
   limits stay provisional. Report missing optional assets as skips.
3. Register candidates by stage and device with version metadata. Run an
   echo candidate through comparison and reporting to test the interface.
   Keep runtime, device identity and execution provider distinct. Report
   device fallback explicitly and respect `--no-cuda`.

## Compatibility decisions

- **SD-1** Use CIE-Lab D65 for the OpenCL color transfer target. The
  CPU OpenCV Lab path has a distinct shifted clipping convention.
- **SD-2** Identify any substituted kernel and check it against its
  reference in each supported precision.
- **SD-3** Use avecl as the primary merger comparison and OpenCV as the
  secondary one. The CPU path uses continuous mask products. OpenCL
  thresholds the normalized product at `> 0.5` before circular morphology,
  border fade and Gaussian blur. Preserve alignment, remapping and cutoff.
- **SD-4** Pass two consumes the raw output of DFM pass one. Preserve
  sharpen, gamma, morph, mask and output conversion order.
- **SD-5** Publish float32 merged frames. Apply opacity before optional
  color compression `floor(t*K)/K + 2/K`, with `K = max(4, 127 - amount)`.
  Leave values above one intact.

The [DFM contract](DFM_CONTRACT.md) and [merger semantics](MERGER_SEMANTICS.md)
describe the exact conversion and processing order.

Use repository checkpoints for CenterFace and S3FD after verifying them.
Import other weights from local ONNX initializers. DFM needs a portable
Torch checkpoint round trip. Keep private weights, generated tensors,
environment details and timing reports local.

## Phase 2 — Image processing

Test normalization, layout, channels, resize, padding, affine warps, mask
selection, morphology, blur, fade, RCT, opacity and compression. Compare
the complete slider matrix with both reference paths, including all mask
combinations, RCT on/off, fractional opacity and multiple levels of erosion,
blur and compression.

## Phases 3–6 — Torch components

| Phase | Scope | Acceptance |
|---|---|---|
| 3 | DFM | T3–T5, local model round trip, single and double pass, morph and non-morph, sharpen and gamma |
| 4 | CenterFace, S3FD, YoloV5Face, FaceMesh, InsightFace2D106 | T1–T2, decoding, coordinates and NMS, keep LBF on CPU |
| 5 | Identity network, InsightFace swap and LIA animator | T9 embedding, swap, motion, animation and full frame |
| 6 | FaceMerger | T6–T8 for both paths, settings propagation, error handling and slider matrix |

## Phase 7 — Application integration

Run the full FP32 pipeline and mixed configurations (Torch swap only and
Torch merge only). Check T9 on face samples, including the independent
animator route. Verify control changes in the receiving workers, error
handling and frame flow in both runtime modes.

## Phases 8–10 — Performance and release

8. Profile transfers, copies, latency, memory and process boundaries.
   Measure buffer reuse, residency and batching individually. Keep the
   existing worker layout unless measurements justify a change.
9. Evaluate autocast, lower precision, compilation and CUDA graphs
   separately. Check accuracy, tone, precision stability, warmup, steady
   latency and memory against FP32. Keep experiments opt-in.
10. Retire a reference implementation only when its replacement covers
    the feature and device matrix. Check clean installation, smoke and
    parity before release. Record limitations alongside results.
