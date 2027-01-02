# Frequently asked questions

[Setup](#setup) · [Models and image quality](#models-and-image-quality) · [Streaming](#streaming) · [Development](#development)

## Setup

### Can I run DeepFaceLive without a GPU?

Yes. Choose **CPU** in the launcher. Try the [sample video](../README.md#try-a-swap-with-the-sample-video)
before connecting a camera. Frame rate depends on the models, frame size
and other work sharing the processor.

### Why is a GPU grayed out?

The selected engine cannot use that device in the current environment.
Check your [installation](INSTALLATION.md) and the engine selected by
**Disable Torch**. The NVIDIA build does not include ROCm.
**AMD ROCm is experimental and untested on AMD hardware.**
If your saved GPU is unavailable, starting without changes keeps that
preference for the next launch.

### Do I need Python or an internet connection every time?

On Windows, the [first launch](INSTALLATION.md#windows-first-run) downloads
a project-local Python and the selected runtime. Once setup completes,
you can run offline. If setup is interrupted, run the launcher again.
For a portable build, extract the entire archive and keep the launcher
beside its `_internal/` directory.

## Models and image quality

### Do I need to train a model?

No. Start with **Face swap (Insight)** and a single portrait. For **Face swap (DFM)**,
use a trained model exported from [DeepFaceLab](https://github.com/iperov/DeepFaceLab).
The [gallery](examples/README.md) contains previews. Selecting a listed
model in the app can download its weights from the original project if
they are available. You can also supply a trusted local file.

### Where do I put my files?

| File | Default folder |
| --- | --- |
| DFM model | `userdata/models/dfm/` |
| Optional [occlusion model](guides/STREAMING.md#keep-hands-and-objects-visible) | `userdata/models/occlusion/` |
| JPG or PNG for Insight or Face animator | `userdata/animatables/` |
| Bundled sample videos | `userdata/samples/` |

If you use [another workspace](INSTALLATION.md#command-line-options),
put the files in its corresponding folders. Restart after adding a DFM.
Earlier [model folders](INSTALLATION.md#model-folders) still work.
For unsupported model operations, see [model compatibility](MODEL_COMPATIBILITY.md).

### Do I need to switch engines after converting a DFM?

Select the original `.dfm` as usual. On a compatible NVIDIA GPU,
DeepFaceLive automatically checks and uses a matching TensorRT engine.
The first entry in **Engine** shows the active backend. Choose
**Change to PyTorch** to keep using PyTorch for this model or
**Change to TensorRT** to switch back. Neither action requires an app restart.

### Can I recover my DFM from an `.rt` file?

No. DeepFaceLive needs the original `.dfm` to verify the
[TensorRT engine](INSTALLATION.md#optional-tensorrt-for-nvidia) and to
switch back to PyTorch. Back up `userdata/models/dfm/`. You can rebuild
the `.rt` files in `userdata/models/rt/` on each machine. If you lose a
DFM, restore a backup or export it again from the trained model.

### Why is the face blurry or poorly aligned?

Compare the previews from left to right. If **Source frame** is unclear,
improve the lighting and camera angle. If the landmarks drift in **Aligned face**,
check detection and alignment before changing the mask. Match the alignment
resolution to the model. If **Swapped face** looks sharp but the blend is
visible in **Merged frame**, adjust mask erosion, blur and color transfer
one at a time.

### Why does the swap cover my hand or microphone?

If the object is visible in **Aligned face** but the swap covers it in
**Merged frame**, try [Face merger → Occlusion](guides/STREAMING.md#keep-hands-and-objects-visible).
Compare the result with **Off** as the object moves in and out of view.
If **Face detector** loses the face, the merger has no new crop to mask.

### Why is the Morph factor slider unavailable?

Only models with a morph input expose that slider. See
[AMP morph control](MODEL_COMPATIBILITY.md#amp-morph-control) for export
and precision details.

## Streaming

### Can I play a game while streaming?

Yes, if the computer can handle both workloads. Compare **Average FPS** in
**Stream output** with and without the game. If output slows down, try a
smaller input resolution and check the selected processing devices.

### How do I use my phone or fix delayed video?

Use the [Android camera guide](guides/ANDROID_CAMERA.md) to select a phone
as the input. For lip sync, record a short test and adjust the
[OBS microphone offset](guides/STREAMING.md#sync-the-microphone) or the
[video call audio delay](guides/VIDEO_CALLS.md#optional-microphone-delay).

## Development

### How do I test a change?

Run from a source checkout and restart the app after editing. The
[architecture guide](development/ARCHITECTURE.md) explains how workers share
frames. The [testing guide](development/TESTING.md) covers automated tests,
sample inputs and comparisons with the original engine. Keep personal models,
settings and diagnostic reports out of commits and bug reports.

[Back to DeepFaceLive](../README.md) · [Validation results](VALIDATION.md)
