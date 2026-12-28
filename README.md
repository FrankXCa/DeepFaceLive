# DeepFaceLive (PyTorch fork)

[About](#about) · [Getting Started](#getting-started) · [Usage](#usage) · [Model Gallery](docs/examples/README.md) · [Compatibility](#compatibility) · [FAQ](docs/FAQ.md) · [Repository Layout](#repository-layout) · [Contact](#contact-and-support) · [Disclaimer](#disclaimer)

## About

DeepFaceLive swaps faces and animates portraits in real time from a webcam,
video file or image folder. Preview the result or capture it in OBS for
streaming and video calls.

![DeepFaceLive running Face swap (Insight) on Torch CPU with the source, aligned face, swapped face and merged frame visible](docs/images/main-window.png)

*Face swap (Insight) on Torch CPU, using `Woman1.mp4` and a portrait from
another bundled clip. From left to right, the previews show the original
frame, the aligned face with landmarks, the swapped face and the final blend.*

### Why this fork?

If you’ve used [iperov’s DeepFaceLive](https://github.com/iperov/DeepFaceLive),
the four-column layout and controls will look familiar. You can still adjust
face alignment, masks and color transfer while watching the merged frame.

This fork brings detection, landmarks, swapping, animation and blending
into PyTorch on Windows and Linux. Choose a device once at startup and
run [supported models](docs/MODEL_COMPATIBILITY.md) without ONNX Runtime or OpenCL.

## Getting Started

Already have a [portable Windows build](docs/INSTALLATION.md#build-a-portable-windows-copy)?
Extract the entire archive and double-click `DeepFaceLive.bat` to
[choose a device](#choose-a-device-at-startup).

### Prerequisites

To run from source, you’ll need the following.

- **Windows or Linux** on x86-64. On Linux, use a graphical desktop or WSLg.
- **Python 3.13** and a **PyTorch** build for your [device](#compatibility).
- **FFmpeg** and **ffprobe** for video files.

### Installation

Follow the guide for your platform to install dependencies and assemble
the bundled models once. Then use the launcher in the project root.

| Platform | First-time setup | Launch after setup |
| --- | --- | --- |
| Windows | [NVIDIA setup](docs/INSTALLATION.md#nvidia-setup-on-windows) | Double-click `DeepFaceLive.bat` |
| Linux or WSL 2 | [Linux setup](build/linux/README.md) | Run `./DeepFaceLive.sh` |

### Choose a device at startup

The [launcher](docs/INSTALLATION.md#startup-settings)
starts in English and initially prefers NVIDIA with PyTorch. On later
launches, wait 15 seconds to reuse your settings or click **Start now**.

| Start with saved settings | Change the device |
| --- | --- |
| ![Launcher counting down with NVIDIA selected and PyTorch enabled](docs/images/launcher.png) | ![Device menu with NVIDIA and CPU available and AMD grayed out](docs/images/devices.png) |

Open the **Device** list to pause the countdown. In this example, AMD is
unavailable, so you can choose NVIDIA or CPU. **Save and start** remembers
your choice. If a saved GPU becomes unavailable, the launcher offers CPU
for that session and keeps your GPU preference.

<p align="right"><a href="#deepfacelive-pytorch-fork">Back to top</a></p>

## Usage

### Choose a mode

| Mode | What it does | What you need |
| --- | --- | --- |
| [Face swap (Insight)](docs/examples/README.md#single-photo-swap) | Swap faces from one photo without training. | JPG or PNG in `userdata/animatables/` |
| [Face swap (DFM)](docs/examples/README.md#dfm-models) | Use a trained [DeepFaceLab](https://github.com/iperov/DeepFaceLab) model. | `.dfm` in `userdata/dfm_models/` |
| [Face animator](docs/examples/README.md#face-animator) | Animate a portrait with your expressions and head movements. | JPG or PNG in `userdata/animatables/` |

Browse the [original model gallery](docs/examples/README.md) for 30 portraits
and 57 example clips from iperov’s DeepFaceLive.

### Try a swap with the sample video

1. In **File source**, select **Video file** and open `userdata/samples/Woman1.mp4`.
2. Choose one swap mode.
   - **Single photo** — Turn off **Face swap (DFM)**, enable **Face swap (Insight)**
     and select a bundled portrait under **Face**.
   - **Trained model** — Leave **Face swap (DFM)** on and select your model.
3. Play the video and check **Merged frame**.

### Animate a portrait

Turn off both face swap modules, enable **Face animator** and choose a
portrait under **Animatable**. Play the video and watch the portrait
follow the source face in the **Swapped face** preview.

### Use a webcam or stream to OBS

To switch to a webcam, turn off **File source**, enable **Camera source**
and select the camera under **Device index**. Check **Source frame**
before adjusting the swap. You can also [use an Android phone as a webcam](docs/guides/ANDROID_CAMERA.md).

In **Stream output**, choose **Merged frame** for a face swap or **Swapped face**
for an animated portrait. Click **window**. In OBS, add a **Window Capture**
source and choose **DeepFaceLive output**. For audio setup, see the Windows guides for
[streaming](docs/guides/STREAMING.md) and [video calls](docs/guides/VIDEO_CALLS.md).

<p align="right"><a href="#deepfacelive-pytorch-fork">Back to top</a></p>

## Compatibility

- **CPU and NVIDIA CUDA** have been [tested](docs/VALIDATION.md)
  on Windows and Linux under WSL 2. Native Linux desktops and webcam input
  under WSL remain unverified.
- **[AMD ROCm](docs/INSTALLATION.md#amd-gpus) is experimental
  and untested on AMD hardware.** Tests simulate device selection and fallback.
- **SAEHD and AMP** exports can load directly in PyTorch.
  [AMP morph controls](docs/MODEL_COMPATIBILITY.md#amp-morph-control)
  work with both DeepFaceLab exporters (TensorFlow and PyTorch). Visual
  quality with an AMP model trained on real faces remains unverified.
- **ONNX Runtime** is optional. PyTorch reads original files using the ONNX
  parser. [Checkpoints](docs/MODEL_COMPATIBILITY.md#checkpoints) can
  speed up loading. For unsupported models, select **Disable Torch** to try
  the original engine with ONNX Runtime installed.

## Repository Layout

```text
DeepFaceLive/
├── DeepFaceLive.bat        Windows launcher
├── DeepFaceLive.sh         Linux and WSL 2 launcher
├── main.py                 Application entry point and model assembly
├── apps/DeepFaceLive/
│   ├── ui/                 Qt panels, previews and startup dialog
│   └── backend/            Video processing workers
├── modelhub/
│   ├── DFLive/             DFM model loading and inference
│   └── torch/              PyTorch model importer, inference and blending
├── xlib/                   Shared image, Qt and multiprocessing code
├── build/                  Platform setup, sample videos and portraits
├── docs/                   Installation, compatibility, validation and FAQ
│   ├── examples/           Original model gallery and video clips
│   ├── guides/             Streaming, video calls and Android cameras
│   ├── images/             Screenshots and diagrams
│   └── development/        Architecture, blending and testing
├── tools/                  Model conversion and diagnostic tools
├── tests/                  Automated tests and comparison fixtures
└── userdata/               Local workspace created on first launch
```

For development, see the [architecture](docs/development/ARCHITECTURE.md),
[merger behavior](docs/development/MERGER_SEMANTICS.md) and
[testing guide](docs/development/TESTING.md).

Git ignores `userdata/`, which holds your models, portraits, samples and
settings. Use `--userdata-dir` to [choose another workspace](docs/INSTALLATION.md#command-line-options).

<p align="right"><a href="#deepfacelive-pytorch-fork">Back to top</a></p>

## Acknowledgments

Thanks to [iperov](https://github.com/iperov/DeepFaceLive) and the original
DeepFaceLive and DeepFaceLab contributors for the application, model formats
and examples. This fork also relies on PyTorch, OpenCV, PyQt6 and FFmpeg.

## Contact and Support

### Communication groups

The [original project](https://github.com/iperov/DeepFaceLive#communication-groups)
lists [Discord](https://discord.gg/rxa7h9M6rH) (English and Russian) and
QQ group **124500433** (Chinese).

### How can I help the project?

- **Help this fork** by reporting bugs with reproduction steps, platform
  and engine. Omit personal paths and private media.
- **Support the original author** by starring [iperov’s repository](https://github.com/iperov/DeepFaceLive)
  or visiting the [original donation section](https://github.com/iperov/DeepFaceLive#how-can-i-help-the-project)
  for YooMoney and Bitcoin details.

## Disclaimer

Get consent from the people whose likenesses you use and permission to use
the footage and models. Disclose face swaps to viewers and call participants.
Do not use DeepFaceLive to impersonate others deceptively, commit fraud
or create non-consensual intimate content.

You are responsible for following applicable laws and platform rules.
See sections 15 and 16 of the [license](LICENSE) for the warranty disclaimer
and limits on liability.

## License

[GNU General Public License v3.0](LICENSE)

<p align="right"><a href="#deepfacelive-pytorch-fork">Back to top</a></p>
