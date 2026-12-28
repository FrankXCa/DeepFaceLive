# Use DeepFaceLive in a video call

On Windows, OBS Virtual Camera sends the processed picture to your call.
Your call app selects the microphone separately. Tell participants when
you use a face swap or animated portrait.

## Send video to your call

1. [Capture the DeepFaceLive output window in OBS](STREAMING.md#capture-the-output-window).
   Make sure the scene contains only what you want participants to see.
2. In the OBS **Controls** panel, click **Start Virtual Camera**.
3. In your call app, choose **OBS Virtual Camera** as the camera and your
   usual microphone as the audio input. Check the preview before joining.

| OBS controls | Call app camera |
| --- | --- |
| ![Start Virtual Camera in OBS](../images/guides/OBS_start_virtual_camera.jpg) | ![OBS Virtual Camera selected in a call app](../images/guides/discord_video_settings_virtual_camera.jpg) |

When finished, click **Stop Virtual Camera** in OBS. See the
[OBS Virtual Camera guide](https://obsproject.com/kb/virtual-camera-guide)
for scene and source settings.

## Optional microphone delay

If your voice arrives before the picture, the original DeepFaceLive guide
uses [VB-CABLE](https://vb-audio.com/Cable/) and
[Audio Repeater](https://vac.muzychenko.net/en/repeater.htm) to delay the
microphone signal. Follow each publisher’s setup instructions.

1. In Audio Repeater, set **Wave in** to the microphone and **Wave out**
   to **CABLE Input**.
2. Start with **Total buffer (ms)** equal to **Target delay** in DeepFaceLive.
   Start the repeater.
3. Choose **CABLE Output** as the microphone in the call app. Test with a
   short recording and adjust the buffer until speech and movement line up.

| Audio Repeater | Call app microphone |
| --- | --- |
| ![Microphone routed to CABLE Input](../images/guides/audiorepeater_select_devices.jpg) | ![CABLE Output selected as the microphone](../images/guides/discord_voice_settings_input_device.jpg) |

![Example buffer and target delay settings](../images/guides/audiorepeater_buffer_ms.jpg)

To return to direct audio, select your physical microphone again and stop
the repeater. The screenshots above are from the original Windows guide.

[Back to Usage](../../README.md#usage) · [Streaming guide](STREAMING.md) · [FAQ](../FAQ.md)
