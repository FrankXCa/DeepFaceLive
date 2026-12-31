# FaceMerger behavior

The [worker](../../apps/DeepFaceLive/backend/FaceMerger.py) owns alignment,
offset, scale, face ordering and settings. The [Torch implementation](../../modelhub/torch/merger.py)
receives those values on each tick. CUDA follows avecl. Torch CPU follows
the OpenCV path.

1. Multiply the enabled source, celebrity and landmark masks after dividing
   byte values by 255. With none enabled use ones. CPU retains continuous
   values. CUDA selects pixels where the product exceeds 0.5.
2. Positive erosion shrinks the mask and negative erosion expands it.
   Use a radius-one circular kernel and zero padding for
   `max(1, abs(erode) // 2)` iterations when nonzero. Zero the outer
   `blur // 2` pixels and apply Gaussian blur at sigma `blur / 4`.
3. Optional Reinhard transfer uses the aligned mask and per-channel Lab
   statistics, including the zeroed background. CUDA uses D65. CPU keeps
   OpenCV's Lab lookup tables to match quantization near color boundaries.
   With [occlusion protection](#occlusion-protection), exclude hidden pixels
   from the camera statistics and limit the softened mask before warping.
4. Warp the mask with linear interpolation. Remove values below 1/255
   on CPU and at or below 1/255 on CUDA. Cap the mask at one. Warp the face
   with bilinear, bicubic or Lanczos4 interpolation. The bilinear path
   samples face and mask together, including three-channel Insight masks.
   CUDA clamps the warped face to [0, 1]. CPU follows the OpenCV sampler.
5. Given frame `f`, face `s`, mask `m` and opacity `o`, compute
   `t = f*(1-m) + f*m*(1-o) + s*m*o`. Compress only when requested on
   the last face. Use `K = max(4, 127 - amount)` and
   `floor(t*K)/K + 2/K`. Preserve float32 values above one.

## Occlusion protection

The [optional model](../../modelhub/torch/occlusion.py) takes the original
aligned crop for each swapped face. Occluder expects 256×256 RGB in NCHW
layout and emits logits. Apply a sigmoid. XSeg 2 takes BGR in NHWC layout
and emits probabilities. Resize the score to the aligned crop and compute
`visibility = clamp((score - 0.2) / 0.6, 0, 1)`.

For Reinhard transfer, keep the swapped face statistics unchanged. In the
camera crop, sample only the selected pixels with positive visibility.
Scale both raw moments by the ratio of selected to visible sample counts
to preserve the original fraction of zero padding. Empty samples contribute
zero. Use the resulting mean and standard deviation for the transfer.

Undo any user offset and scale on the visibility map to keep the object
in place. Take the minimum of the softened face mask and this map. Applying
the limit after blur keeps the blur from filling narrow occlusions.

The ordinary merger and the single-face DFM shortcut use the same logic.
Changing the selection invalidates the captured graph. Graph replay uses
the current crop, with no mask history across frames or faces. **Off**
loads no extra model and keeps the original color statistics and mask.

## Merger comparisons

The [merger matrix command](TESTING.md#stage-comparisons) compares complete merged frames
on two independently sourced DFM crops. A full run crosses all eight mask
combinations, both color modes, two opacities, three erosion amounts, three
blur values, three compression levels and three interpolations. This gives
2,592 cases per crop. The matrix also compares the 72 distinct T6 mask
settings and three T7 sampling methods per crop before compositing.
The default crop size is 96 pixels. T6–T9 also check the 256-pixel
aligned path on the original test frames.
