# Testing DeepFaceLive

Use the [full installation](../INSTALLATION.md) for pytest and comparisons
against the original backends. Run commands from the repository root.
Examples use PowerShell. On Linux, activate the environment described in
[Linux setup](../../build/linux/README.md), skip the `$python` assignment
and use `python` in place of `& $python`.

## Unit and smoke tests

Run pytest first. The final two commands exercise NVIDIA CUDA. For CPU,
replace `--torch-pipeline cuda` with `--torch-pipeline cpu --no-cuda`.

```powershell
$python = '.\.venv-modernization\Scripts\python.exe'
& $python -m pytest -q tests
& $python tools/smoke_test.py --out .smoke_out/plain
& $python tools/smoke_test.py --torch-preload --out .smoke_out/preload
& $python tools/smoke_test.py --stage S6 --torch-pipeline cuda --route insight --out .smoke_out/insight
& $python tools/smoke_test.py --stage S6 --torch-pipeline cuda --route animator --out .smoke_out/animator
```

For the DFM route, place a test model in `.smoke_userdata/dfm_models/` and
use `--route dfm` with a separate output directory. Keep the test workspace
separate from live application settings.

S3 verifies actual provider execution. Torch preload makes the wheel's
CUDA and cuDNN libraries available to the probe. A standalone ORT process
can select CPU even when it lists CUDA. DirectML depends on the ORT build.
The original GPU merger requires OpenCL. See the [stage checks](#what-a-stage-checks) and
[verified configurations](../VALIDATION.md).

S4 checks the six groups of split model parts against
[`REPO_SPLIT_LAYOUT`](../../tools/smoke_test.py). Keep the parts when
assembling the weights. User-provided DFM files are separate from these
bundled assets.

## Stage comparisons

The scripts exercise the [processing pipeline](ARCHITECTURE.md#frame-flow)
one worker tick at a time using shared-memory packets. S6 separately runs
the actual worker processes. When changing a kernel or numeric precision,
compare its outputs with the corresponding reference before timing it.

### Inputs

[`tests/parity/fixtures`](../../tests/parity/fixtures/) contains three recipes.
Two use the bundled videos to produce three frames with detectable faces.
The third recreates a synthetic sequence from a fixed seed for empty
detections and isolated face tests. The runner checks the frame digests
in memory. No generated frames are needed in the checkout.

Put local `.dfm` files under `.dfm_fixtures/` or pass `--models <directory>`.
No downloads are needed. With no DFM weights, T3–T5 report `DFM_MISSING`.
T6–T9 can still exercise the InsightFace and animator paths. The full merger
matrix requires a DFM recording. See [DFM inputs and outputs](../MODEL_COMPATIBILITY.md#dfm-inputs-and-outputs)
and [merger behavior](MERGER_SEMANTICS.md) for the expected values.

### Commands

On Linux, replace the two PowerShell path assignments with
`gpu=artifacts/parity/cpu-opencl` and `cpu=artifacts/parity/cpu-cpu`.
For a CPU-only comparison, use the CPU recording and the commands that
reference `$cpu`. The GPU comparison needs both OpenCL and NVIDIA CUDA.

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

The two mixed `compare` commands isolate Torch inference and Torch merging.
The `merger_matrix` commands exercise the full set of slider combinations.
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
first DFM output is converted to bytes. The [verification notes](../VALIDATION.md)
record the tested scope. These tolerances cover these fixtures only.

## Profiling

After validating FP32, run the following with a local test DFM, a CUDA
device and a matching reference recording. Use the same shell variables
as in the [comparison commands](#commands).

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
