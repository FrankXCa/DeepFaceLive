# Installation and startup

| Environment | First launch |
| --- | --- |
| Windows source checkout | Double-click `DeepFaceLive.bat` and [choose a runtime](#windows-first-run). |
| Portable Windows build | Extract the entire archive to a writable location and double-click `DeepFaceLive.bat`. |
| Linux desktop or WSL 2 | Follow the [Linux setup guide](../build/linux/README.md), then run `./DeepFaceLive.sh`. |
| AMD ROCm | Check the [experimental AMD instructions](#amd-gpus) before installing PyTorch. |

Each launcher uses the `userdata/` folder next to it by default. Run from
source to pick up code changes on restart. Building a ZIP is optional.

On Windows and Linux, the app and the DFM benchmark store TorchInductor
cache files in `.cache/torchinductor/` under the project or portable
folder. PyTorch creates this directory only when needed. Changing
`--userdata-dir` leaves the TorchInductor cache in the same place.

## Model folders

New workspaces use `userdata/models/`. The main window creates `dfm/` for
your original models and `occlusion/` for optional masks. The first successful
[TensorRT build](#optional-tensorrt-for-nvidia) adds `rt/` for compiled engines.
With [a custom workspace](#command-line-options), all three follow that workspace.

Existing installations can keep `dfm_models/` and `occlusion_models/`.
For each type, the folder button and downloads use the old folder until
the corresponding new folder exists. When both exist, the app reads both
and prefers the new copy if filenames match. No files are moved or deleted.

## Windows first run

Use a writable folder on Windows 10 or 11 x64. Keep the whole source tree
together. On first launch, `DeepFaceLive.bat` offers three choices.

| Key | Action |
| --- | --- |
| **1** | Install PyTorch with CUDA 13.0 and prepare [TensorRT](#optional-tensorrt-for-nvidia) on compatible NVIDIA GPUs. This build also runs on CPU. |
| **2** | Install the smaller CPU build. Choose this for a VM without a GPU. |
| **0** | Quit before downloading anything. |

The first install needs internet access and the Windows tools PowerShell,
`curl.exe` and `tar.exe`. Setup puts Python 3.13 and its packages under
`.runtime/python/`, installs FFmpeg and FFprobe in `.cache/ffmpeg/` and merges
the bundled model parts. Keep those parts. No system Python is required.
The launchers leave the project's `.local/` directory for development work.

Setup removes temporary downloads from `.cache/setup-*/` and
`.cache/tensorrt-*/` when each installation finishes. If you close
the console during installation, a temporary folder may remain. You can
remove it once setup has stopped.

Keep `.cache/ffmpeg/` for offline use. If you clear the cache, the Windows
launcher downloads the missing video tools on the next start and reuses
the installed Python and PyTorch.

The [15-second startup dialog](#startup-settings) opens after setup. Later
launches reuse this environment offline. The device menu selects among the
devices supported by the installed build. Optional
[occlusion models](guides/STREAMING.md#keep-hands-and-objects-visible)
download on first use unless you supply the files yourself.

If a required download fails, check your connection and double-click the
launcher again. If only TensorRT fails, PyTorch is ready and you can retry
from the DFM panel. To switch builds, close the app, remove only the automatically
installed `.runtime/python/` folder and relaunch. Keep `userdata/` for your
settings, portraits and models.

Existing `.venv-modernization` environments take precedence. Portable builds
use their included `_internal/` runtime and skip setup.

### Reuse an earlier Windows installation

If the previous launcher installed Python under `.local/`, close the app
before upgrading. To reuse that installation offline, move only the
following folders, and only if the destination does not already exist.
Create the parent directories as needed.

| Previous location | New location |
| --- | --- |
| `.local/python/` with a `setup-complete` file | `.runtime/python/` |
| `.local/ffmpeg/` with both executables and the license | `.cache/ffmpeg/` |

Leave the rest of `.local/` and all of `userdata/` in place. If you skip
this step, the launcher offers a fresh installation. It never moves or
deletes your old files.

## NVIDIA setup on Windows

This manual setup is for development, running the tests or building a
portable copy. For normal use, follow [Windows first run](#windows-first-run).

Use CPython 3.13 x64 on Windows. Download the official CUDA wheel linked
in [requirements-modernization.txt](../requirements-modernization.txt)
and supply its path at install time. Run these commands from the project root.
For video input, first put standalone `ffmpeg.exe` and `ffprobe.exe` in
`.cache/ffmpeg/` or make them available on PATH.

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

The first launch copies the bundled samples and portraits into the default
workspace if their directories are missing. Existing directories are preserved.
[DFM checkpoint conversion](MODEL_COMPATIBILITY.md#checkpoints) is optional.

Keep the split files for verification. To rebuild in another venv, pass
its Python executable via `-VenvPy`. When that environment already has
the pinned Torch version the installer can run without `-TorchWheel`.
Recreate a moved venv because it contains absolute interpreter paths.

## Optional TensorRT for NVIDIA

A [compatible DFM](MODEL_COMPATIBILITY.md#tensorrt-fp32) starts in PyTorch
until you convert it. Choose **NVIDIA** at startup and leave **Disable Torch**
unchecked. Use a supported NVIDIA GPU with the CUDA 13 build of PyTorch,
CPython 3.13 and pip on Windows or Linux x86-64. Check
[NVIDIA's support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)
for GPU requirements.

1. In **Face swap (DFM)**, select **Torch CUDA** and your original `.dfm`.
2. Open **Engine**. The first entry shows the current engine. Select
   **Change to TensorRT**. Windows prepares TensorRT during the first
   NVIDIA setup. For an existing checkout or
   [Linux environment](../build/linux/README.md#set-up-the-environment),
   the app installs missing packages and shows download progress.
   The pinned libraries download about 2 GB on Windows or 3.8 GB on Linux.
   Allow additional space for extraction and the engine cache. PyTorch
   continues swapping during the download.
3. If the engine needs to be built, the progress bar starts over to track
   conversion, verification and saving. Progress follows completed work
   and can pause during a long step. Conversion pauses swapping and can
   take several minutes. Do this before going live. Wait for **Engine**
   to show **TensorRT FP32**. If setup fails, PyTorch stays active.

For example, `userdata/models/dfm/example.dfm` stays in place and its
engine is saved as `userdata/models/rt/example.rt`. A matching older
hash-named `.plan` is migrated after verification. You do not need to rename
files or select the `.rt` file yourself.

Select the original DFM on later starts. DeepFaceLive checks compatibility
and compares the face and both masks against PyTorch before automatically
using the engine. If the engine is missing, damaged or incompatible with
the model, GPU, platform or runtime, choose **Change to TensorRT** to
build a new one.

Choose **Change to PyTorch** to use the original DFM without restarting.
The app remembers this choice per model. If the original DFM is missing
or has changed, the active engine keeps running. Restore the original file
before switching back. DeepFaceLive cannot reconstruct a DFM from an `.rt` file.

To free space, stop the DFM worker and delete the unwanted `.rt` files
from `models/rt/`. You can build them again from the panel.

The [installer](../modelhub/tensorrt_setup.py) checks the
[pinned packages](../requirements-tensorrt.txt) and installs them under
`.runtime/tensorrt/win32/` or `.runtime/tensorrt/linux/` without changing
PyTorch. To prepare the packages ahead of time, Windows users can still run
[tools/install_tensorrt.bat](../tools/install_tensorrt.bat). The portable
Windows build omits this installer. Use a source checkout for conversion.

Treat the cache as private executable content. Keep it writable only by
trusted users. Never copy downloaded plans into it or distribute it with
your project. See [NVIDIA's engine safety guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/quick-start-runtime-tutorial.html).

## AMD GPUs

**Experimental. This path has not been tested on AMD hardware.**

The device list uses PyTorch's GPU discovery independently of ONNX Runtime.
On a [supported AMD configuration](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html),
use a separate environment with [PyTorch for ROCm](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html).
Check that `torch.version.hip` is set and `torch.cuda.is_available()` is true.
PyTorch uses the same [device API for HIP and CUDA](https://docs.pytorch.org/docs/2.14/notes/hip.html).
Choose **AMD** at startup. The panels show **Torch ROCm** with a device index.
The CUDA installer and existing CUDA ZIP do not install ROCm.

## Startup settings

The first launch uses English. Changing the language in DeepFaceLive
also changes the next startup dialog. After 15 seconds the application
starts with the saved options for this workspace. Click **Start now** or
press Enter to skip the wait.

- **Device** shows the selection for this launch. Choose **NVIDIA**,
  **AMD** (experimental) or **CPU**. The first launch prefers NVIDIA.
  The launcher selects the matching devices in the processing panels.
  GPUs unavailable to the current engine appear in gray and cannot be
  selected. CPU is always selectable. If your saved GPU is unavailable,
  the dialog shows CPU and the main window title identifies the missing
  GPU. Starting without edits keeps your saved preference.
- **Disable Torch** uses the original ONNX Runtime engine and the original
  merger options. Leave it unchecked for Torch. Changing this checkbox
  refreshes the device list. If only one engine is installed, the checkbox
  shows the available choice and cannot be changed.

Open the device list, click the checkbox or choose **Change settings** to
pause the countdown. **Save and start** remembers the choices. **Back**
discards edits and restarts the countdown. **Restore defaults** resets
both options in the dialog. Esc or closing the dialog cancels startup.

To try the DFM workflow, put a local `.dfm` file in
`userdata/models/dfm/` before starting. In **File source**, choose **Video file** and open
`userdata/samples/Woman1.mp4`. Select the model in **Face swap (DFM)**.
Each panel remembers manual device changes separately for each startup
device and engine.

## Command-line options

Use `--userdata-dir` to select another workspace. On Linux, replace
`.\DeepFaceLive.bat` with `./DeepFaceLive.sh` in the examples. The Windows
launcher adds the Torch DLL and FFmpeg directories to the process search path.

Passing any of the following inference options bypasses the countdown
and the saved startup options for one run. The original per-panel device
selectors remain available.

- `.\DeepFaceLive.bat --no-cuda` hides CUDA and ROCm devices.
- `.\DeepFaceLive.bat --torch-only` skips ONNX Runtime. Select a Torch
  device in each neural inference panel. The DFM panel still remembers
  its **Engine** setting. Choose **PyTorch** there for native inference.
- `.\DeepFaceLive.bat --torch-only --dfm-cuda-graph` also enables CUDA
  graph replay for single-crop DFM inference. The **NVIDIA** startup option
  enables this automatically with Torch and also replays YOLOv5Face at a
  480-pixel window and FaceMesh at its fixed input size. The first call
  captures each graph and reserves additional GPU memory.
  CPU, ROCm and ONNX Runtime do not use CUDA graphs.
  The optional TensorRT engine manages its own graph on NVIDIA.

Run `python main.py run DeepFaceLive` in the configured environment to
select Torch and original engines independently without the launcher.

## Build a portable Windows copy

Run the builder in the same checkout. It uses the installed environment.

```powershell
& .\.venv-modernization\Scripts\python.exe build/windows/build_torch.py --ffmpeg-dir .cache/ffmpeg --zip
```

This creates `dist/DeepFaceLive_Torch/` and the adjacent ZIP. Omit
`--ffmpeg-dir` to use standalone binaries on PATH. For another build, append
`--output dist/DeepFaceLive_Torch_next` or choose any new output name.
An existing output is never cleared.

The portable folder includes CPython, the runtime packages, the application,
its bundled models and FFmpeg under `_internal/`. Extract the entire ZIP
to a writable location before starting. Personal DFM models, live settings
and test reports are excluded. Rebuild to pick up later source changes.

## Next steps

Try the [sample video](../README.md#try-a-swap-with-the-sample-video) or
[load your own model](MODEL_COMPATIBILITY.md). See the [FAQ](FAQ.md)
for device selection, preview quality and audio sync. For development, see the
[testing guide](development/TESTING.md) and [validation results](VALIDATION.md).
