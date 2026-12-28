# DFM inference

Use an existing local model from the application's `dfm_models` directory.
The device selector controls the inference engine. Both choices share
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

## Checkpoints

The `onnx` package reads the model format. `onnxruntime` executes the
original backend. Torch needs the parser only when importing an uncached
model. Use `--torch-only` to skip the original backend at startup.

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
Tests generate small one-input and morph models, exercise both pass counts
and check the checkpoint round trip against ORT. A trained morph model
requires separate numerical validation.
