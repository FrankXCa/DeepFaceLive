# Use an Android phone as a webcam

The [DroidCam Windows client](https://droidcam.app/windows/) makes the
phone camera available to DeepFaceLive through **Camera source**.

## Connect the phone

1. Install the [DroidCam app](https://droidcam.app/) on Android and the
   Windows client on your PC. Connect both devices to the same Wi-Fi network.
2. Open the phone app. In the desktop client, choose **Add → DroidCam**
   and select your phone. Older clients ask for the address and port shown
   on the phone.
3. Confirm that the desktop client shows the live picture before starting
   DeepFaceLive.

## Choose the camera

1. Turn off **File source** and enable **Camera source**.
2. Choose **DirectShow** under **Driver**, then select **DroidCam Video**
   under **Device index**. Older versions may show **DroidCam Source**.
3. Check **Source frame** and adjust **Resolution** or **Flip horizontal**
   if needed. If the device is missing, restart DeepFaceLive after connecting
   the phone.

![Original Windows example showing DroidCam Source in the Camera source panel](../images/guides/DroidCam_5.jpg)

[Try a swap](../../README.md#usage) · [Stream with OBS](STREAMING.md) · [Make a video call](VIDEO_CALLS.md)
