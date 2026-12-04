# Live capture

Take the board photos now, with Studio showing where to hold the board next, then calibrate the saved views.

To try it without a camera, replay a recorded folder of photos as the camera:

<div class="termy">

```console
$ ds-msp studio --live-replay calib-demo/one_camera --no-live-cameras
DS-MSP Studio: http://127.0.0.1:8765/?token=...
Press Ctrl+C to stop.
```

</div>

With a camera attached, run `ds-msp studio` and pick the camera in step 1.

<div class="studio-steps" data-autoplay="4000" data-label="Live capture in Studio">
  <figure><img src="../../assets/studio/live/01-open-live.webp" alt="Choose New calibration, then Live camera; in step 1 the replayed folder one_camera, 58 images played as a camera, is the selected camera."><figcaption>Choose New calibration, then Live camera; in step 1 the replayed folder one_camera, 58 images played as a camera, is the selected camera.</figcaption></figure>
  <figure><img src="../../assets/studio/live/02-board-settings.webp" alt="In step 2, enter 7 squares across and down and 0.1 for one square, keep the Refined detector, and leave Board made with OpenCV before 4.7 on."><figcaption>In step 2, enter 7 squares across and down and 0.1 for one square, keep the Refined detector, and leave Board made with OpenCV before 4.7 on.</figcaption></figure>
  <figure><img src="../../assets/studio/live/03-label-and-start.webp" alt="In step 3, label the camera camera_0, name the session live_demo and set the lens type to Fisheye (Kannala-Brandt)."><figcaption>In step 3, label the camera camera_0, name the session live_demo and set the lens type to Fisheye (Kannala-Brandt).</figcaption></figure>
  <figure><img src="../../assets/studio/live/04-board-found.webp" alt="With the camera running, Studio marks the 36 corners it finds and suggests how to tilt the board next."><figcaption>With the camera running, Studio marks the 36 corners it finds and suggests how to tilt the board next.</figcaption></figure>
  <figure><img src="../../assets/studio/live/05-coverage-10-views.webp" alt="After 10 kept views the corner map covers 92% of the image, and the lens check on new frames reads 0.22 px median."><figcaption>After 10 kept views the corner map covers 92% of the image, and the lens check on new frames reads 0.22 px median.</figcaption></figure>
  <figure><img src="../../assets/studio/live/06-coverage-30-views.webp" alt="At 31 kept views the panel says Enough views by every measure here, and the map covers 94%."><figcaption>At 31 kept views the panel says Enough views by every measure here, and the map covers 94%.</figcaption></figure>
  <figure><img src="../../assets/studio/live/07-capture-enough.webp" alt="Every line under Is the capture enough? is ticked, with a typical error of 0.28 px."><figcaption>Every line under Is the capture enough? is ticked, with a typical error of 0.28 px.</figcaption></figure>
  <figure><img src="../../assets/studio/live/08-calibrate-panel.webp" alt="Under Calibrate, name the result live_demo_calib and choose Calibrate 33 photos, with the lens type still Fisheye (Kannala-Brandt)."><figcaption>Under Calibrate, name the result live_demo_calib and choose Calibrate 33 photos, with the lens type still Fisheye (Kannala-Brandt).</figcaption></figure>
  <figure><img src="../../assets/studio/live/09-job-done.webp" alt="The job page ends with Proceed: every check passed; choose Open the result."><figcaption>The job page ends with Proceed: every check passed; choose Open the result.</figcaption></figure>
  <figure><img src="../../assets/studio/live/10-result-verdict.webp" alt="The result opens with Your camera is calibrated, typical error 0.28 px, 95% under 0.73 px."><figcaption>The result opens with Your camera is calibrated, typical error 0.28 px, 95% under 0.73 px.</figcaption></figure>
  <figure><img src="../../assets/studio/live/11-result-photos.webp" alt="On your photos, each dot is a found corner and each ring where the calibration expects it; this photo lands within 0.27 px."><figcaption>On your photos, each dot is a found corner and each ring where the calibration expects it; this photo lands within 0.27 px.</figcaption></figure>
</div>

## What the result tells you

The result says 0.28 px typical error and 95% of corners under 0.73 px, from 33 kept views. The
page notes that this is not validated with a second capture, so the numbers describe the photos
used. The lens was trusted over 71% of the image, 2% was over the 1 px limit and 27% was never
covered by the board.

Next: [One camera from a folder](02-one-camera.md).
