# Stream DeepFaceLive with OBS Studio

This Windows guide uses [OBS Studio](https://obsproject.com/kb/window-capture-sources)
to capture the processed video. Start with a [sample clip](../../README.md#try-a-swap-with-the-sample-video)
or a webcam. The screenshots come from the original DeepFaceLive guides,
so some labels may differ.

## Capture the output window

1. Check the preview in DeepFaceLive. In **Stream output**, choose **Merged frame**
   for face swaps or **Swapped face** for portrait animation.
2. Click **window** and leave **DeepFaceLive output** open.
3. In the OBS **Sources** panel, click **+**, select **Window Capture** and
   choose **DeepFaceLive output**. Check that the OBS preview shows only
   the processed video.

| DeepFaceLive | OBS source | Window selection |
| --- | --- | --- |
| ![Stream output with the window button](../images/guides/stream_output.jpg) | ![Window Capture in the OBS source menu](../images/guides/add_window_capture.jpg) | ![DeepFaceLive output selected in OBS](../images/guides/choose_dflive_output_window.jpg) |

For a call, continue to [OBS Virtual Camera](VIDEO_CALLS.md#send-video-to-your-call).
For a live stream or recording, check the audio timing below.

## Reduce camera latency

Start with **Stream output → Target delay** at **0 ms**. New camera profiles
enable **Camera source → Low latency** by default. Existing profiles keep
your choice. Profiles saved before this option was introduced keep it off.

When four camera frames are still in progress, DeepFaceLive keeps reading
the camera and skips new frames before face detection. This reduces lag
under load and can lower the output frame rate.

For a 60 fps camera and OBS **Window Capture**, compare your movements with
the preview. If motion looks uneven, try turning **Low latency** off to
favor frame rate, or limit the camera to 30 fps.

This setting leaves **File source** unchanged and pauses automatically
while **Save sequence** is active. It does not change your audio offset
or the target delay.

## Sync the microphone

**Target delay** applies to both the output window and UDP. New profiles
start at **0 ms** for immediate output. Existing profiles keep their saved
value. If you used UDP with a 500 ms setting, check it again. Earlier
versions could send the latest frame before its delay had elapsed.

For smoother playback, try **100 ms**. The delay includes processing time.
If several frames are already due, the output shows the most recent one.
**Save sequence** writes frames before this delay.

Use your existing OBS microphone or add an
[Audio Input Capture](https://obsproject.com/kb/audio-sources) source.
Capture the microphone only once to avoid an echo.

| Add a source | Choose the microphone |
| --- | --- |
| ![Audio Input Capture in OBS](../images/guides/add_audio_input_capture.jpg) | ![Microphone selection](../images/guides/select_microphone_device.jpg) |

1. In the OBS mixer, open **Advanced Audio Properties**.
2. Start with the microphone’s **Sync Offset** equal to **Target delay**
   in DeepFaceLive. Both values are in milliseconds.
3. Record a short clap test. If the sound comes before your hands meet,
   increase the microphone offset. If it comes after, decrease it.

![OBS mixer menu with Advanced Audio Properties selected](../images/guides/advanced_audio_properties.jpg)

![Example showing both delays at 500 milliseconds](../images/guides/sync_offset.jpg)

## Optional local video stream

You can also send video to OBS on the same computer over UDP. Use one
capture method per scene.

1. In **Stream output**, enable **mpegts udp** and keep the loopback address
   `127.0.0.1`. The default port is `1234`.
2. In OBS, add a [Media Source](https://obsproject.com/kb/media-sources) and
   clear **Local File**. Set **Input** to `udp://127.0.0.1:1234` and
   **Input Format** to `mpegts`. If you changed the port, match it here.
3. Check the OBS preview and repeat the audio test.

DeepFaceLive passes the source frame rate to FFmpeg. With **Camera source**,
**Auto** uses the rate reported by the driver. If the driver has no rate,
set **FPS** to match your camera or leave it on **Auto** for a 30 fps fallback.
The actual output rate depends on how fast the pipeline processes frames.

| DeepFaceLive sender | OBS source | OBS input |
| --- | --- | --- |
| ![MPEG-TS output enabled](../images/guides/media_source_stream_output.png) | ![Media Source in OBS](../images/guides/media_source.png) | ![UDP input with MPEG-TS format](../images/guides/media_source_config.png) |

[Back to Usage](../../README.md#usage) · [FAQ](../FAQ.md)
