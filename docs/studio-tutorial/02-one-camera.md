# One camera from a folder

Calibrate the lens of one camera from a folder of its board photos.

The folder holds the photos directly, or one subfolder. Measure one printed square of the board with a ruler before you start.

<div class="studio-steps" data-autoplay="4000" data-label="One camera in Studio">
  <figure><img src="../../assets/studio/folder/01-start-how.webp" alt="Choose New calibration, then My photos."><figcaption>Choose New calibration, then My photos.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/02-photos-found.webp" alt="In step 1, choose the folder; Studio finds 1 camera and 58 photos and selects Intrinsics."><figcaption>In step 1, choose the folder; Studio finds 1 camera and 58 photos and selects Intrinsics.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/03-board-size.webp" alt="In step 2, Find the board in my photos fills in 7 x 7 squares; enter 0.1 metres for one square."><figcaption>In step 2, Find the board in my photos fills in 7 x 7 squares; enter 0.1 metres for one square.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/04-board-check.webp" alt="Look for this board marks 36 of 36 corners in the sample photos, with the Refined detector selected."><figcaption>Look for this board marks 36 of 36 corners in the sample photos, with the Refined detector selected.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/05-lens-measured.webp" alt="In step 3, Measure my lenses reports 129 degrees wide, so the lens type is Fisheye, and it fits at 0.25 px."><figcaption>In step 3, Measure my lenses reports 129 degrees wide, so the lens type is Fisheye, and it fits at 0.25 px.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/06-doubtful-results.webp" alt="In step 4, Give it to me with warnings is selected, so a result is always written."><figcaption>In step 4, Give it to me with warnings is selected, so a result is always written.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/07-more-settings.webp" alt="Step 5 is optional; the limit for ignoring a corner stays at 3.0 pixels."><figcaption>Step 5 is optional; the limit for ignoring a corner stays at 3.0 pixels.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/08-name-and-start.webp" alt="In step 6, name the calibration one_camera_demo and choose Start calibration."><figcaption>In step 6, name the calibration one_camera_demo and choose Start calibration.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/09-job-done.webp" alt="The job page ends with Proceed: every check passed; choose Open the result."><figcaption>The job page ends with Proceed: every check passed; choose Open the result.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/10-result-verdict.webp" alt="The result opens with Your camera is calibrated, typical error 0.31 px, 95% under 0.93 px."><figcaption>The result opens with Your camera is calibrated, typical error 0.31 px, 95% under 0.93 px.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/11-result-photos.webp" alt="On your photos, dots mark found corners and rings mark where the calibration expects them; this photo lands within 0.26 px."><figcaption>On your photos, dots mark found corners and rings mark where the calibration expects them; this photo lands within 0.26 px.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/12-result-camera-card.webp" alt="The camera card lists 58 photos used, 1,954 corners and the Kannala-Brandt lens values."><figcaption>The camera card lists 58 photos used, 1,954 corners and the Kannala-Brandt lens values.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/13-result-straightened.webp" alt="The straightened view shows a photo as taken beside the same photo with the lens distortion removed."><figcaption>The straightened view shows a photo as taken beside the same photo with the lens distortion removed.</figcaption></figure>
  <figure><img src="../../assets/studio/folder/14-result-lens-fingerprint.webp" alt="The lens fingerprint holds the Kannala-Brandt values and a Convert to another model button."><figcaption>The lens fingerprint holds the Kannala-Brandt values and a Convert to another model button.</figcaption></figure>
</div>

## What the result tells you

The result reports 0.31 px typical error with 95% of corners under 0.93 px, over 58 photos and
1,954 corners. The lens measured 129 degrees wide, which is why Fisheye was chosen; the check
in step 3 showed it fitting at 0.25 px.

The job page and the result page report different error numbers for the same run. Quote the one
on the result page.

Next: [Stereo pair](03-stereo.md).
