# Model compatibility

For a trained face swap, put a trusted `.dfm` file in [`userdata/models/dfm/`](INSTALLATION.md#model-folders)
before starting DeepFaceLive. Select the file in **Face swap (DFM)**.
The [original model gallery](examples/README.md#dfm-models) shows example
results. Model weights are separate from the gallery files.

For a photo-based swap or portrait animation, put a JPG or PNG in
`userdata/animatables/` and [choose the corresponding mode](../README.md#choose-a-mode).

| Model | PyTorch support |
| --- | --- |
| SAEHD | Open supported single-input DFM exports directly. |
| AMP | Use the [Morph factor slider](#amp-morph-control) with exports from the original TensorFlow or PyTorch version of DeepFaceLab. |
| Bundled networks | Assemble the split files during [installation](INSTALLATION.md). PyTorch uses the existing CenterFace and S3FD weights and imports the other neural networks from ONNX. |
| Optional occlusion masks | [Occluder and XSeg 2](guides/STREAMING.md#keep-hands-and-objects-visible) run on the Torch merger device for DFM and Insight swaps. Use the listed exports with the ONNX parser installed. |

The [launcher](INSTALLATION.md#startup-settings) selects PyTorch by default.
Support depends on the operations in each exported model. If an import fails,
try **Disable Torch** with the full installation to run the original file
through ONNX Runtime. Keep the original files even when using
[checkpoints](#checkpoints).

## AMP morph control

Put the AMP `.dfm` in `userdata/models/dfm/` and select **Torch CPU** or
**Torch CUDA** in **Face swap (DFM)**. The **Morph factor** slider is
enabled for models with a `morph_value` input. AMP files exported by the
original TensorFlow and Torch versions of DeepFaceLab both work with
`--torch-only`. No retraining or re-export is required.

For a slider value from 0 to 1, the decoder takes the first
`floor(channel_count * morph_value)` channels from the source and the
rest from the destination. The original exporter uses two variable-width
slices and a concatenation. Torch selects the same channels with a
fixed-size mask. The Torch exporter supplies its own mask. Both paths
read the current slider value on the device, including during NVIDIA
CUDA graph replay.

For a new export, choose **No** at **Export quantized?** for FP32 weights.
FP16 exports also load. Torch preserves the original exporter's FP16
rounding of the input image and runs the network in FP32. Small numerical
differences can affect mask pixels close to a threshold.

## TensorRT FP32

[TensorRT](INSTALLATION.md#optional-tensorrt-for-nvidia) accelerates the DFM
network on NVIDIA. Face detection still runs on every admitted frame.
Alignment, both DFM masks, [occlusion](guides/STREAMING.md#keep-hands-and-objects-visible)
and compositing keep their existing roles. Insight and Face animator use
their usual backends.

Use a trusted FP32 `.dfm`. DeepFaceLive loads the PyTorch model first,
then checks the engine's face and both masks against PyTorch using generated
inputs and a range of Morph values for AMP. Small rounding differences are
possible. Check your own model in motion before streaming.

**Engine → Change to TensorRT** can install missing packages for a supported NVIDIA
source environment. If installation fails, the graph is unsupported or the
output check fails, the panel keeps **PyTorch** active and explains why.
Some original AMP exports use variable-width slices that TensorRT cannot
import. Leave those models on PyTorch for live Morph control.

## Checkpoints

The `.dfm.pt` files described below are PyTorch checkpoints. In the DFM
panel, **Change to TensorRT** creates a separate
[engine cache](INSTALLATION.md#optional-tensorrt-for-nvidia) in `userdata/models/rt/`
using the DFM's base name and the `.rt` extension.

The `onnx` package reads the model format. `onnxruntime` executes the
original backend. Torch needs the parser only when importing an uncached
model. Both the default launcher settings and the `--torch-only`
command-line option skip the original backend.

From the repository root, run either conversion after assembling the split
weights. On Linux, activate the virtual environment, skip the PowerShell
assignment and replace `& $python` with `python`.

```powershell
$python = '.\.venv-modernization\Scripts\python.exe'
& $python -m tools.convert_dfm --bundled
& $python -m tools.convert_dfm userdata/models/dfm/example.dfm
```

The first command prepares missing `.onnx.pt` files next to the six bundled
models imported from ONNX. Allow about 900 MiB of extra disk space.
CenterFace and S3FD already use Torch weights. The second command writes
`example.dfm.pt` alongside a local DFM and requires additional space for
its weights. Neither command replaces existing checkpoints.

Keep the originals for model discovery, integrity checks and ORT playback.
A checkpoint stores weights, operations, metadata and the source digest.
Torch loads it in `weights_only` mode and imports the original if the
digest has changed. To refresh an outdated checkpoint, move that checkpoint
aside and repeat the conversion. Only use trusted models and checkpoints.
When all selected models have current checkpoints, the Torch-only pipeline
can run without importing either ONNX package.

The [validation results](VALIDATION.md) cover both exporters, both pass
counts and converted checkpoints. Comparisons with trained AMP weights
measure numerical agreement. Preview your own model to judge visual quality.

## DFM inputs and outputs

PyTorch, TensorRT and ONNX Runtime share
[DFMModel](../modelhub/DFLive/DFMModel.py) and the original
[swap worker](../apps/DeepFaceLive/backend/FaceSwapDFM.py).

- The first input contains `in_face` in its name and has fixed height and
  width. The optional second input contains `morph_value`. Use the names
  declared by the file, including any output suffix.
- The worker sharpens the aligned crop, applies pre-gamma in red, green,
  blue order and resizes for the network. The feed is float32 NHWC BGR
  in [0, 1]. A morph input receives a one-element float32 array.
- Network output order is source mask, swapped face, celebrity mask.
  `convert` restores the original dimensions and dtype, then returns face,
  celebrity mask and source mask. Masks have a single channel.
- Pass two uses the converted first face directly. There is no intermediate
  gamma, sharpening or mask composition. Keep the first source mask, the
  last face and the last celebrity mask. Preserve the original worker's
  red, blue, green post-gamma argument order after the last pass.

PyTorch runs the imported network in FP32. In two-pass mode, PyTorch
computes only the outputs needed on each pass. TensorRT reuses one graph
with all three outputs and saves the first source mask before replay.
When the crop and model dimensions match, the intermediate crop stays
on the device, including byte truncation and normalization for an 8-bit
input. If a resize is needed, the same OpenCV
conversion as in the original worker supplies the second input.
For 8-bit input, Torch converts each final output that already matches the
crop dimensions to bytes on the GPU. Outputs that still require resizing
stay in FP32 until after the resize.
