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

## Checkpoints

```powershell
& $python -m tools.convert_dfm .dfm_fixtures/example.dfm
```

The command writes a new sibling `example.dfm.pt`. Keep the original DFM
for discovery and ORT playback. Torch can also import the DFM directly.
The optional checkpoint contains tensor weights, graph operations, input
and output metadata and the source digest. Loading uses Torch's
`weights_only` mode. A stale digest triggers import from the current DFM.
Only use model files from trusted sources.

The native importer supports the operations used by the tested exports.
Unsupported graphs can still be run through the original ORT selection.
Tests generate small one-input and morph models, exercise both pass counts
and check the checkpoint round trip against ORT. A trained morph model
requires separate numerical validation.
