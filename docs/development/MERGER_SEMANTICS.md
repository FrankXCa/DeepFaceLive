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
4. Warp the mask with linear interpolation. Remove values below 1/255
   on CPU and at or below 1/255 on CUDA. Cap the mask at one. Warp the face
   with bilinear, bicubic or Lanczos4 interpolation. The bilinear path
   samples face and mask together, including three-channel Insight masks.
   CUDA clamps the warped face to [0, 1]. CPU follows the OpenCV sampler.
5. Given frame `f`, face `s`, mask `m` and opacity `o`, compute
   `t = f*(1-m) + f*m*(1-o) + s*m*o`. Compress only when requested on
   the last face. Use `K = max(4, 127 - amount)` and
   `floor(t*K)/K + 2/K`. Preserve float32 values above one.

The [merger matrix command](TESTING.md#stage-comparisons) compares complete merged frames
on two independently sourced DFM crops. A full run crosses all eight mask
combinations, both color modes, two opacities, three erosion amounts, three
blur values, three compression levels and three interpolations. This gives
2,592 cases per crop. The matrix also compares the 72 distinct T6 mask
settings and three T7 sampling methods per crop before compositing.
The default crop size is 96 pixels. T6–T9 also check the 256-pixel
aligned path on the original test frames.
