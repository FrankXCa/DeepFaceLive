# DeepFaceLive (PyTorch fork)

DeepFaceLive swaps faces and animates portraits in real time from a webcam,
video file or image folder. Preview the result or capture it in OBS for
streaming and video calls.

[Getting started](#getting-started) · [Try a sample video](#try-a-swap-with-the-sample-video) · [Compatibility](#compatibility)

![DeepFaceLive running Face swap (Insight) on Torch CPU with the source, aligned face, swapped face and merged frame visible](doc/torch/main-window.png)

*Face swap (Insight) on Torch CPU, using `Woman1.mp4` and a portrait from
another bundled clip. From left to right, the previews show the original
frame, the aligned face with landmarks, the swapped face and the final blend.*

## Why this fork?

If you’ve used [iperov’s DeepFaceLive](https://github.com/iperov/DeepFaceLive),
the four-column layout and controls will look familiar. You can still adjust
face alignment, masks and color transfer while watching the merged frame.

This fork brings detection, landmarks, swapping, animation and blending
into PyTorch on Windows and Linux. Choose a device once at startup and
run [supported models](#compatibility) without ONNX Runtime or OpenCL.

## Choose a mode

| Mode | What it does | What you need |
| --- | --- | --- |
| [Face swap (Insight)](doc/insight_faceswap_example.gif) | Swap faces from one photo without training. | JPG or PNG in `userdata/animatables/` |
| [Face swap (DFM)](doc/deepfacelive_intro.png) | Use a trained [DeepFaceLab](https://github.com/iperov/DeepFaceLab) model. | `.dfm` in `userdata/dfm_models/` |
| [Face animator](doc/face_animator_example.gif) | Animate a portrait with your expressions and head movements. | JPG or PNG in `userdata/animatables/` |

Get permission to use the images and models, and disclose edits when sharing footage.

## Getting started

Follow the setup guide to install dependencies and assemble the bundled
models once. You’ll need Python 3.13 and PyTorch, plus `ffmpeg` and
`ffprobe` for video files.

| Platform | First-time setup | Launch after setup |
| --- | --- | --- |
| Windows | [NVIDIA setup](docs/modernization/PHASE0_ENVIRONMENT.md#nvidia-setup-on-windows) | Double-click `DeepFaceLive.bat` |
| Linux or WSL 2 | [Linux setup](build/linux/README.md) | Run `./DeepFaceLive.sh` |

### Choose a device at startup

The [launcher](docs/modernization/PHASE0_ENVIRONMENT.md#startup-settings)
starts in English and initially prefers NVIDIA with PyTorch. On later
launches, wait 15 seconds to reuse your settings or click **Start now**.

| Start with saved settings | Change the device |
| --- | --- |
| ![Launcher counting down with NVIDIA selected and PyTorch enabled](doc/torch/launcher.png) | ![Device menu with NVIDIA and CPU available and AMD grayed out](doc/torch/devices.png) |

Open the **Device** list to pause the countdown. In this example, AMD is
unavailable, so you can choose NVIDIA or CPU. **Save and start** remembers
your choice. If a saved GPU becomes unavailable, the launcher offers CPU
for that session and keeps your GPU preference.

### Try a swap with the sample video

1. In **File source**, select **Video file** and open `userdata/samples/Woman1.mp4`.
2. Choose one swap mode.
   - **Single photo** — Turn off **Face swap (DFM)**, enable **Face swap (Insight)**
     and select a bundled portrait under **Face**.
   - **Trained model** — Leave **Face swap (DFM)** on and select your model.
3. Play the video and check **Merged frame**.
4. In **Stream output**, select **Merged frame** and click **window**.
   Capture the **DeepFaceLive output** window in OBS.

For OBS and audio setup, see the original Windows guides for
[streaming](doc/windows/for_streaming.md) and [video calls](doc/windows/for_video_calls.md).

## Compatibility

- **CPU and NVIDIA CUDA** have been [tested](docs/modernization/PHASE1_STATE.md)
  on Windows and Linux under WSL 2. Native Linux desktops and webcam input
  under WSL remain unverified.
- **[AMD ROCm](docs/modernization/PHASE0_ENVIRONMENT.md#amd-gpus) is experimental
  and untested on AMD hardware.** Tests simulate device selection and fallback.
- **SAEHD and AMP** exports can load directly in PyTorch.
  [AMP morph controls](docs/modernization/DFM_CONTRACT.md#amp-morph-control)
  work with both DeepFaceLab exporters (TensorFlow and PyTorch). Visual
  quality with an AMP model trained on real faces remains unverified.
- **ONNX Runtime** is optional. PyTorch reads original files using the ONNX
  parser. [Checkpoints](docs/modernization/DFM_CONTRACT.md#checkpoints) can
  speed up loading. For unsupported models, select **Disable Torch** to try
  the original engine with ONNX Runtime installed.

## Communication groups

The [original project](https://github.com/iperov/DeepFaceLive#communication-groups)
lists [Discord](https://discord.gg/rxa7h9M6rH) (English and Russian) and
QQ group **124500433** (Chinese).

## How can I help the project?

- **Help this fork** by reporting bugs with reproduction steps, platform
  and engine. Omit personal paths and private media.
- **Support the original author** by starring [iperov’s repository](https://github.com/iperov/DeepFaceLive)
  or visiting the [original donation section](https://github.com/iperov/DeepFaceLive#how-can-i-help-the-project)
  for YooMoney and Bitcoin details.

## License

[GNU General Public License v3.0](LICENSE)
