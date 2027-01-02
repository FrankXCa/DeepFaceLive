# DeepFaceLive architecture

The PyTorch port keeps the original Qt panels, worker processes and frame
format. It selects a model session at the boundary between each worker and
its network. The original ONNX Runtime and OpenCV or OpenCL code paths
remain available for [compatibility](../MODEL_COMPATIBILITY.md) and
[comparison tests](TESTING.md).

## Why Python?

Python coordinates the controls and workers. PyTorch, NumPy and OpenCV
run the computationally intensive operations in native code. Separate
worker processes allow different stages to work on different frames.
The slowest active stage limits sustained throughput.

![Original DeepFaceLive diagram showing the UI controlling workers and reading frames from their connections](../images/architecture.png)

*Original diagram by iperov. The UI can display a frame between workers
without routing the whole video stream through the UI process.*

The [original graphics source archive](gfx_sources.zip) contains the
layered artwork for the logo and masks.

## Startup and device selection

[DeepFaceLive.bat](../../DeepFaceLive.bat) and
[DeepFaceLive.sh](../../DeepFaceLive.sh) call [main.py](../../main.py) with
`run DeepFaceLive --launcher`. The [startup dialog](../../apps/DeepFaceLive/ui/QStartupDialog.py)
reads the workspace settings. [configure_launch](../../modelhub/runtime.py)
resolves the engine and device family before workers start.

- PyTorch enumerates CPU and available CUDA or ROCm devices. The launcher
  enables NVIDIA CUDA graph replay for DFM, single-face FaceMesh and
  YOLOv5Face at 480 × 480. Other detector sizes run normally.
- [YOLOv5Face](../../modelhub/onnx/YoloV5Face/YoloV5Face.py) runs on every
  frame it receives and reuses a coordinate grid for each of its three
  detection scales. For single frames it checks scores before decoding
  box coordinates, preserving candidate order. On NVIDIA, the
  [Torch session](../../modelhub/torch/session.py) uploads a single 8-bit
  image before float32 normalization and returns the box and score
  channels in one transfer.
- ROCm uses PyTorch’s CUDA device API. Hardware support remains
  [unverified](../VALIDATION.md).
- **Disable Torch** selects ONNX Runtime for neural inference. Its available
  providers depend on the installed build and runtime libraries. A listed
  provider can still fall back to CPU. The S3 [smoke test](TESTING.md#unit-and-smoke-tests)
  checks actual execution.
- The [backend controls](../../apps/DeepFaceLive/backend/BackendBase.py)
  remember manual overrides for each launcher device and engine. A temporary
  switch to CPU preserves the saved GPU choice.
- Running `python main.py run DeepFaceLive` directly allows independent
  engine selection in the panels. See [command-line options](../INSTALLATION.md#command-line-options)
  for one-run overrides.

## Frame flow

[QLiveSwap](../../apps/DeepFaceLive/DeepFaceLiveApp.py) creates eleven
backend hosts. Each enabled host starts a worker process using `spawn`.
A fresh workspace starts eight workers. Camera input, portrait animation
and single-photo swapping start disabled.

```text
FileSource or CameraSource
    └── FaceDetector → FaceMarker → FaceAligner
        ├── FaceSwapDFM or FaceSwapInsight
        │   └── FrameAdjuster → FaceMerger → StreamOutput
        └── FaceAnimator → StreamOutput
```

The source workers share a multi-producer connection. The two swap workers
write to the same swap output. FaceAnimator writes to the merger output
connection directly, bypassing the swap, frame adjustment and blending
workers. Select one source and one face processing mode at a time.

| Worker | Processing |
| --- | --- |
| FileSource / CameraSource | Decode a video with FFmpeg, read an image sequence or capture a camera frame. |
| FaceDetector | Locate faces with YoloV5 (default), CenterFace or S3FD. |
| FaceMarker | Estimate normalized landmarks with FaceMesh (468), InsightFace2D106 (106) or OpenCV LBF (68, CPU only). |
| FaceAligner | Compute the affine crop and landmark mask. The default crop is 224 × 224. |
| FaceSwapDFM | Process a trained DFM in one or two passes, including optional AMP morph control. |
| FaceSwapInsight | Extract the source identity with ArcFace, swap a 128 × 128 crop and map it back to the aligned face. |
| FaceAnimator | Use LIA to animate a portrait from the aligned face’s motion. |
| FrameAdjuster | Forward the original packet unchanged unless median blur or bicubic degradation is enabled. |
| FaceMerger | Warp faces and masks back onto the frame and blend them in order. |
| StreamOutput | Display the selected view, save an image sequence or stream through FFmpeg. |

## Shared state

Seven `BackendConnection` instances carry frame packets. Each
`BackendConnectionData` packet contains timing, face rectangles, landmarks,
affine transforms and references to images in the 2,048 MB `BackendWeakHeap`.
The four Qt previews read the source, aligned face, swapped face and merged
frame from this shared storage. On Windows, the detector, marker and
aligner each reuse a private buffer for their source image. Every read
copies the current frame and checks that its shared storage was valid
before and after the copy. On Windows the source and merged previews
also reuse their own buffers. They release the previous Qt image on the
GUI thread before loading the next snapshot.

On Windows, StreamOutput can reuse a buffer for a single camera frame
(source or merged) when the target delay is zero. Both the window and
FFmpeg consume the image during that update. Delayed output, file playback,
side-by-side views and sequence saving keep independent snapshots.

With temporal smoothing above one, detection boxes and landmarks keep a
rolling history. A new frame without a face clears the history. A break
in frame numbering or a change in frame count also resets it. Replaying
a paused frame after a control change does not add a new observation.

Smoothing associates faces by position in the source image. Two boxes
match when each contains the other's center and neither has another
possible match. Ambiguous faces start with the current observation. The
selected sort order and face limit still determine the output slots.

Frames with no detections still travel to the output. The marker, aligner
and merger skip the source image copy when the face list is empty. Frame
filters and the selected output mode still apply.

Each processing worker waits for the next worker to pick up its previous
result before reading another frame. This keeps the stages running in
parallel without storing an extra processed frame at every step. The camera
keeps reading while its output slot is occupied. The low-latency limit,
enabled for new camera profiles, also accounts for work farther down the
pipeline.

Control sheets in [xlib/mp/csw](../../xlib/mp/csw/) synchronize each panel
with its worker. `BackendDB` stores worker settings in `settings/states.dat`
under the workspace. The application stores launcher preferences separately
in `settings/app.dat`. Workers can request that the source emit the current
frame again when a setting changes.

## Model sessions and image formats

[TorchSession](../../modelhub/torch/session.py) loads the bundled PyTorch
weights for CenterFace and S3FD. For other supported networks, it builds a
module from the original model or a matching [checkpoint](../MODEL_COMPATIBILITY.md#checkpoints).
The ONNX parser is only needed when importing uncached graphs. ONNX Runtime
is optional for the PyTorch pipeline.

- Source frames normally use byte BGR pixels. Converting bytes to float32
  divides by 255. Already floating-point images keep their numeric range.
- The [DFM worker](../../apps/DeepFaceLive/backend/FaceSwapDFM.py) checks for
  a matching engine when a model opens. Automatic loading never downloads
  packages or builds a plan. During a user-requested
  [installation](../../modelhub/tensorrt_setup.py), PyTorch keeps processing
  frames. The worker pauses for conversion or engine changes and resumes
  with the working model if the change fails.
- The builder reports completed optimization steps. The worker sends
  progress to the panel during conversion, output verification and file
  writes. The `.rt` header stores a compatibility key derived from the DFM
  contents, build policy, runtime, platform and GPU. The loader checks the
  key and payload checksum before deserialization. A verified engine
  replaces the cache file only after the write completes.
- The optional [TensorRT engine](../../modelhub/torch/dfm_tensorrt.py) runs
  inside the NVIDIA DFM worker. It binds FP32 tensors by name, disables TF32
  and captures one fixed-size execution context. Morph remains a live input.
  The worker releases Torch weights only after the face and both masks pass
  the comparison. See NVIDIA's [precision controls](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/precision-control.html)
  and [CUDA graph guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html).
- [DFM inference](../MODEL_COMPATIBILITY.md#dfm-inputs-and-outputs) preserves
  the first source mask across both passes. The second pass uses the
  converted first face without repeating sharpening or gamma correction.
  A single contiguous three-channel byte crop keeps its OpenCV resize on
  the CPU. NVIDIA Torch uploads those bytes and normalizes them to the same
  contiguous float32 network input on the GPU.
  For single NVIDIA crops, [CUDA image operations](../../modelhub/torch/cuda_kernels.py)
  resize and quantize the face and both masks together before one host copy.
  When the DFM and merger use the same NVIDIA device, a single face can be
  merged directly from these tensors for bilinear byte output. FaceMerger
  publishes settings and checks the revision on arrival. A changed source
  or setting triggers a fresh merge. Previews still use the shared heap.
  Post-gamma correction and multiple faces use the separate merger.
  Without runtime kernel compilation the regular Torch path stays available.
- [TorchMerger](../../modelhub/torch/merger.py) follows the original OpenCV
  mask and color rules on CPU and the avecl OpenCL rules on NVIDIA GPUs.
  The original GPU merger needs a system OpenCL implementation. The PyTorch
  merger runs without it. For bilinear byte output on NVIDIA, the merger
  can upload the background on a separate CUDA stream while the face and
  mask are processed. The inline DFM worker copies the source frame from
  the shared heap into a reusable pinned buffer when available. The blend
  waits for both inputs. At full opacity, it skips the zero-weight background term.
  With NVIDIA graph replay enabled, stable crop settings let the merger
  replay mask and color operations on each new set of pixels. It keeps one
  graph and runs eagerly while crop dimensions or controls are changing.
  On each device, the merger reuses one CUDA stream for graph capture so
  repeated settings changes do not cycle through the DFM capture streams.
  For bilinear byte output with one mask, a single GPU pass samples the
  transformed crop, blends it and converts to BGR bytes. It applies color
  compression to the entire frame, including pixels outside the mask.
  The worker computes the compression constants once per frame.
  The worker waits for the copy to pinned host memory before reading or
  sharing the result. Windows uses a blocking CUDA event so the CPU can
  run other work during the wait. Linux synchronizes the producing stream.
  Other interpolations and intermediate floating-point merges use the
  regular tensor operations.
- Merging uses float32 through the last face, including values above one
  from optional [color compression](MERGER_SEMANTICS.md). For a merged
  output window or UDP stream, the NVIDIA Torch merger converts the final
  image to byte BGR before copying it to the host. Window-only output rounds
  to match OpenCV. UDP output truncates for both destinations. Side-by-side
  views and window previews during sequence export keep floating-point data
  unless the same merged frame is also streamed. Other backends convert at
  the output.
- For frames of 1280 × 720 pixels or more, the Linux
  [streamer](../../xlib/streamer/FFMPEGStreamer.py) requests a 1 MiB input
  pipe to reduce blocking while writing raw BGR data to FFmpeg. If the
  kernel denies the request, streaming continues with the default pipe size.

See [validation results](../VALIDATION.md) for measured differences between
the reference backends and the effects of the performance changes.
