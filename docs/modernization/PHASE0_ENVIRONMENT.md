# Running DeepFaceLive

For Linux and WSL 2, follow the [Linux setup](../../build/linux/README.md).

## Windows

Double-click `DeepFaceLive.bat` in a configured checkout or in the extracted
portable folder. Each launcher keeps its own `userdata/` beside the batch
file. Use the checkout during development. Restart it to pick up code changes.

To try the DFM workflow, put a local `.dfm` file in
`userdata/dfm_models/` before starting. In File Source, select video mode
and open `userdata/samples/Woman1.mp4`. Choose **Torch CUDA**,
**Torch ROCm** or **Torch CPU** in the detector, marker, DFM swapper and merger panels,
then select the model in the DFM panel. The full installation also offers
the original inference devices.

Use `.\DeepFaceLive.bat --no-cuda` to hide both CUDA and ROCm devices. To keep using an existing
workspace, pass `--userdata-dir` with that directory. The launcher adds
Torch's DLLs and FFmpeg to the child process search path for this session.

### Torch options

- Run `.\DeepFaceLive.bat --torch-only` to skip ONNX Runtime discovery and
  show only Torch neural inference devices. Select a Torch device in each
  panel if you previously used an original provider. OpenCV LBF and the
  existing merger options remain available.
- For a single DFM crop on NVIDIA, try
  `.\DeepFaceLive.bat --torch-only --dfm-cuda-graph`. The first call for a
  new pass configuration captures the graph and reserves GPU memory.
  Compare steady performance after warmup. Omit `--dfm-cuda-graph` to return
  to regular FP32 execution. This option has no effect on CPU, ROCm or ORT.
- A configured checkout needs no ZIP. A fresh source download still requires
  Python packages, the assembled models and FFmpeg for video.

## AMD GPUs

**Experimental. This path has not been tested on AMD hardware.**

The device list uses PyTorch's GPU discovery independently of ONNX Runtime.
On a [supported AMD configuration](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html),
use a separate environment with [PyTorch for ROCm](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html).
Check that `torch.version.hip` is set and `torch.cuda.is_available()` is true.
PyTorch uses the same [device API for HIP and CUDA](https://docs.pytorch.org/docs/2.14/notes/hip.html).
The launcher shows AMD devices as **Torch ROCm** with a device index.
The CUDA installer and existing CUDA ZIP do not install ROCm.

## NVIDIA setup on Windows

Use CPython 3.13 x64 on Windows. Download the official CUDA wheel linked
in [requirements-modernization.txt](../../requirements-modernization.txt)
and supply its path at install time. Keep the file outside Git.

```powershell
python -m venv .venv-modernization
$wheel = Read-Host 'Path to the Torch wheel'
.\tools\venv_install.ps1 -TorchWheel $wheel
$python = '.\.venv-modernization\Scripts\python.exe'
& $python main.py dev merge_large_files
.\DeepFaceLive.bat
```

To omit ONNX Runtime from a fresh Windows environment, replace the
installer line above with the following command. The smaller requirements
file includes the ONNX parser for original model files. Use the full
requirements for the original backends, reference tests or portable builder.

```powershell
.\tools\venv_install.ps1 -TorchWheel $wheel -Requirements .\requirements-torch.txt
```

For video input, put standalone `ffmpeg.exe` and `ffprobe.exe` in
`.local/ffmpeg/` or make them available on PATH. The first launch creates
missing sample and animation directories. Existing directories are preserved.
[DFM checkpoint conversion](DFM_CONTRACT.md) is optional.

Keep the split files for verification. To rebuild in another venv, pass
its Python executable via `-VenvPy`. When that environment already has
the pinned Torch version the installer can run without `-TorchWheel`.
Recreate a moved venv because it contains absolute interpreter paths.

## Build a portable Windows copy

Run the builder in the same checkout. It uses the installed environment.

```powershell
& .\.venv-modernization\Scripts\python.exe build/windows/build_torch.py --ffmpeg-dir .local/ffmpeg --zip
```

This creates `dist/DeepFaceLive_Torch/` and the adjacent ZIP. Omit
`--ffmpeg-dir` to use standalone binaries on PATH. For another build, append
`--output dist/DeepFaceLive_Torch_next` or choose any new output name.
An existing output is never cleared.

The portable folder includes CPython, the runtime packages, the application,
its bundled models and FFmpeg under `_internal/`. Extract the entire ZIP
to a writable location before starting. Personal DFM models, live settings
and test reports are excluded. Rebuild to pick up later source changes.

## Windows tests

```powershell
& $python -m pytest -q tests
& $python tools/smoke_test.py --out .smoke_out/plain
& $python tools/smoke_test.py --torch-preload --out .smoke_out/preload
& $python tools/smoke_test.py --stage S6 --torch-pipeline cuda --route insight --out .smoke_out/insight
& $python tools/smoke_test.py --stage S6 --torch-pipeline cuda --route animator --out .smoke_out/animator
```

For the DFM route place a test model in `.smoke_userdata/dfm_models/` and
use `--stage S6 --torch-pipeline cuda --route dfm`. Use `--torch-pipeline
cpu --no-cuda` to check CPU processing. Tests read the project videos.
Keep the test user directory separate from live application settings.

S3 verifies actual provider execution. Torch preload makes the wheel's
CUDA and cuDNN libraries available to the probe. A standalone ORT process
can select CPU even when it lists CUDA. DirectML depends on the ORT build.
The original GPU merger requires OpenCL. See the [numerical
checks](PARITY_STRATEGY.md) and [verified configurations](PHASE1_STATE.md).
