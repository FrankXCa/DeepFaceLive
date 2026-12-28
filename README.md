# DeepFaceLive (PyTorch fork)

DeepFaceLive swaps faces and animates portraits in real time from a webcam,
video file or image folder. Preview the result or capture it in OBS for
streaming and video calls.

## Why this fork?

This fork brings [iperov’s DeepFaceLive](https://github.com/iperov/DeepFaceLive)
to PyTorch so one engine handles detection, landmarks, swapping, animation
and blending on Windows and Linux. You can keep your existing models and
familiar controls, choose a device once at startup and run without ONNX
Runtime or OpenCL.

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

The [launcher](docs/modernization/PHASE0_ENVIRONMENT.md#startup-settings)
starts in English and initially prefers NVIDIA with PyTorch. Open the device list to pause the
15-second countdown. Unavailable GPUs are grayed out. CPU remains available.
**Save and start** remembers your choices.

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
