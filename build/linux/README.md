# DeepFaceLive on Linux and WSL 2

Run this checkout with [DeepFaceLive.sh](../../DeepFaceLive.sh).
This uses the same application, models and worker processes as the Windows
launcher. The older Dockerfile in this directory clones the original upstream
repository. Its `start.sh` does not run this checkout.

## Set up the environment

Use Linux x86-64 with CPython 3.13, a graphical desktop or WSLg,
and Linux builds of `ffmpeg` and `ffprobe`. The launcher checks
`.cache/ffmpeg/` first, then PATH. If you previously kept Linux tools in
the project's `.local/ffmpeg/`, move them to `.cache/ffmpeg/` or add them
to PATH. When sharing a checkout with Windows, use a separate Linux
environment. The Linux launcher leaves the Windows Python installation intact.

For a Debian desktop with Python 3.13, install the video and
[Qt dependencies](https://doc.qt.io/qt-6/linux-requirements.html) if missing.

```sh
sudo apt install python3-venv ffmpeg libgl1 libegl1 libxkbcommon-x11-0 \
    libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0
```

From the repository root, create a Linux virtual environment.

```sh
python3.13 -m venv .venv-linux
. .venv-linux/bin/activate
python -m pip install -r requirements-modernization.txt
```

For a smaller runtime without ONNX Runtime or development dependencies,
use `python -m pip install -r requirements-torch.txt` in place of the
requirements command above. It includes the ONNX parser for original model files.

Install **one** PyTorch build. For NVIDIA with a compatible driver, first
check that `nvidia-smi` works in Linux. On WSL 2, follow the
[NVIDIA WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

```sh
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
```

To try [TensorRT FP32](../../docs/INSTALLATION.md#optional-tensorrt-for-nvidia),
select a DFM on **Torch CUDA** and choose **Engine → Change to TensorRT**.
The first conversion installs missing packages into `.runtime/tensorrt/linux/`
and reuses them offline. The Windows runtime has its own directory.

For CPU-only operation, use the CPU wheel.

```sh
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
```

**AMD ROCm is experimental and has not been tested on AMD hardware.**
For a supported AMD configuration, follow the
[ROCm instructions](../../docs/INSTALLATION.md#amd-gpus)
in a separate environment. Neither wheel above includes ROCm.

## Start the application

Assemble the bundled models once after cloning. Keep the split files.

```sh
python main.py dev merge_large_files
./DeepFaceLive.sh
```

For later launches, run `./DeepFaceLive.sh`. It uses the active environment,
then `.venv-linux` if present, and otherwise `python3` on PATH. To select a
specific interpreter, set `DFL_PYTHON` to its executable path. Use
`./DeepFaceLive.sh --no-cuda` to hide both CUDA and ROCm devices.

On a Linux desktop or WSLg, `./DeepFaceLive.sh` opens the same startup
dialog as the Windows launcher. The first launch uses English and prefers
**NVIDIA** with Torch. Wait 15 seconds to reuse the current settings, or
select **NVIDIA**, **AMD** or **CPU** to pause the countdown.
**Disable Torch** selects the original ONNX Runtime engine when installed.
The launcher grays out GPUs the selected engine cannot use. CPU stays
selectable. If a saved GPU is unavailable, the dialog shows CPU for the
session. Choose **Save and start** to remember a new selection. The
launcher follows the language saved in the application.

The default workspace is `userdata/`. Put a local `.dfm` in
`userdata/models/dfm/`, open `userdata/samples/Woman1.mp4` in File Source
and select the local model in the DFM panel. The launcher selects the
devices for you. Torch merging works without OpenCL.

The [inference options](../../docs/INSTALLATION.md#command-line-options)
skip the countdown for one run. Use `./DeepFaceLive.sh --torch-only`
to select Torch devices manually. Add
`--dfm-cuda-graph` for PyTorch DFM graph replay, which the **NVIDIA**
startup option enables automatically with Torch. This uses additional GPU
memory. CPU and ROCm keep their regular Torch execution.

After assembling the models, `python -m tools.convert_dfm --bundled` can
[prepare Torch checkpoints](../../docs/MODEL_COMPATIBILITY.md#checkpoints)
for faster loading.

When sharing a checkout with Windows, use a separate workspace to keep
saved paths and settings independent.

```sh
./DeepFaceLive.sh --userdata-dir "$HOME/.local/share/DeepFaceLive"
```

Place your DFM files in that workspace's `models/dfm/`. DeepFaceLive saves
optional masks in `models/occlusion/` and TensorRT engines in `models/rt/`.
[Older model folders](../../docs/INSTALLATION.md#model-folders) still work.
Open sample videos from `build/samples/` in the checkout. See the
[validation results](../../docs/VALIDATION.md) for the
tested configurations.
