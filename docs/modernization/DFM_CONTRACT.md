# DFM inference

Use an existing local model from the application's `dfm_models` directory.
The [launcher](PHASE0_ENVIRONMENT.md#startup-settings) selects Torch by
default. Check **Disable Torch** to run an original model through ONNX
Runtime. Both engines share
[DFMModel](../../modelhub/DFLive/DFMModel.py) and the original
[swap worker](../../apps/DeepFaceLive/backend/FaceSwapDFM.py).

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

Torch runs the imported network in FP32. For two passes it computes only
the outputs needed on each pass. Matching image and model dimensions let
the intermediate crop stay on the device, including byte truncation and
normalization for an 8-bit input. If a resize is needed, the same OpenCV
conversion as in the original worker supplies the second input.
For 8-bit input, Torch converts each final output that already matches the
crop dimensions to bytes on the GPU. Outputs that still require resizing
stay in FP32 until after the resize.

## AMP morph control

Put the AMP `.dfm` in `userdata/dfm_models` and select **Torch CPU** or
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

## Checkpoints

The `onnx` package reads the model format. `onnxruntime` executes the
original backend. Torch needs the parser only when importing an uncached
model. Both the default launcher settings and the `--torch-only`
command-line option skip the original backend.

After assembling the split weights, optionally run either command in the
project environment. On Linux replace `& $python` with `python`.

```powershell
& $python -m tools.convert_dfm --bundled
& $python -m tools.convert_dfm userdata/dfm_models/example.dfm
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

The native importer supports the operations used by the tested exports.
Unsupported graphs can still be run through the original ORT selection.
The [validation results](PHASE1_STATE.md) cover both exporters, both pass
counts and converted checkpoints. Visual quality with an AMP model
trained on real faces remains unverified.
