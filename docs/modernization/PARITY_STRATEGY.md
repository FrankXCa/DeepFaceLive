# Comparing the original and Torch pipelines

Run the commands at the repository root after [setup](PHASE0_ENVIRONMENT.md).
The scripts use the original workers and shared-memory packets. Stage tests
run one worker tick at a time. S6 separately exercises the actual processes.

## Inputs

`tests/parity/fixtures` contains three recipes. Two decode a total of three
detector-positive frames from the bundled videos. The other clip supplies
a source identity. The third recipe recreates a synthetic sequence from
a fixed seed for empty detections and isolated face tests. The runner checks
the frame digests in memory. No generated frames are needed in the checkout.

Put local `.dfm` files under `.dfm_fixtures/` or pass `--models <directory>`.
No downloads are needed. With no DFM weights, T3–T5 report `DFM_MISSING`.
T6–T9 can still exercise the InsightFace and animator paths. The full merger
matrix requires a DFM recording. The [DFM contract](DFM_CONTRACT.md) describes
the model format and the small generated models used by pytest.

## Commands

```powershell
$python = '.\.venv-modernization\Scripts\python.exe'
$gpu = 'artifacts/parity/cpu-opencl'
$cpu = 'artifacts/parity/cpu-cpu'
& $python -m tools.parity.run_reference --provider cpu --merger opencl
& $python -m tools.parity.run_reference --provider cpu --merger cpu
& $python -m tools.parity.compare $gpu --candidate echo
& $python -m tools.parity.compare $gpu --candidate repeat
& $python -m tools.parity.compare $gpu --candidate torch-cuda --torch-merge
& $python -m tools.parity.compare $cpu --candidate torch-cpu --torch-merge
& $python -m tools.parity.compare $gpu --candidate torch-cuda
& $python -m tools.parity.compare $gpu --candidate repeat --torch-merge
& $python -m tools.parity.merger_matrix $gpu --full
& $python -m tools.parity.merger_matrix $cpu --full
```

The last two comparisons isolate Torch inference and Torch merging.
For secondary recordings use `--provider cuda` with each merger. Compare
two recordings using `--candidate recording --target <other-recording>`.
Use a distinct `--out` when keeping several reports. Reference manifests
record versions and file digests. Keep all generated files in ignored
directories, including reports containing local paths and model hashes.

## What a stage checks

| Stage | Artifacts |
|---|---|
| T1 | Three detectors, post-NMS boxes and matched confidence scores |
| T2 | Normalized landmarks from LBF, FaceMesh and InsightFace2D106 |
| T3 | DFM input after sharpening, gamma and resize, plus landmark mask |
| T4 | Both sets of native DFM outputs and the exact second feed |
| T5 | Single and double pass crops, converted values and both masks |
| T6 | Selected mask product, eroded mask and blurred mask |
| T7 | Aligned image and inverse-warped swap |
| T8 | Full float32 composition from the merger worker |
| T9 | DFM and InsightFace outputs, identity vector, raw swap, white masks, LIA motion and animated crop |

A row represents one fixture and stage. All arrays must have matching names,
shapes and dtypes, and finite values. The normalized mean absolute error
limit is 1/255. Boxes must pair one-to-one at IoU ≥ 0.98. Masks must reach
IoU ≥ 0.98 at half the declared scale. PSNR uses a peak of 1 for normalized
values and binary masks, or 255 for byte images. T3–T9 require 40 dB, with
45 dB for T7. For hard masks (landmark, binary product and binary erosion)
a shifted boundary pixel produces a full-scale error. Use IoU and MAE there
and report PSNR for diagnosis. Identical arrays have infinite PSNR, stored
as JSON null. Global SSIM and cosine similarity are diagnostic.

Repeat a recording on the same backend before comparing implementations.
OpenCL uses hard selection and CPU uses a continuous product. Keep those
baselines separate. CUDA provider rounding can also change a mask after the
first DFM output is converted to bytes. The [verification notes](PHASE1_STATE.md)
record the tested scope. These tolerances cover these fixtures only.

## Profiling

After validating FP32, run the following with a local test DFM, a CUDA
device and a matching reference recording.

```powershell
& $python -m tools.parity.profile_pipeline .dfm_fixtures/example.dfm --runs 90
& $python -m tools.parity.benchmark $gpu --runs 120 --modes buffer pinned packed fp16 bf16 graph compile
```

The first command measures sequential worker ticks, including shared-memory
access. The second times individual DFM calls, including host transfers.
Use `--model-index` if the recording contains several models. The default
output directory is `artifacts/perf/`. Review the per-mode parity, luma,
latency and memory data together. A benchmark can complete with individual
experiments marked as failed or unavailable.
