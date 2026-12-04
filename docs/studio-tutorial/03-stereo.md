# Stereo pair

Calibrate two cameras together: both lenses and where one camera is from the other.

Put each camera's photos in its own folder, `Cam_001` and `Cam_002`, and give photos taken at the same moment the same file name.

<div class="studio-steps" data-autoplay="4000" data-label="Stereo pair in Studio">
  <figure><img src="../../assets/studio/stereo/01-photos-found.webp" alt="In step 1, choose the folder; Studio finds 2 cameras and 198 photos, 99 moments seen by both, and selects Stereo."><figcaption>In step 1, choose the folder; Studio finds 2 cameras and 198 photos, 99 moments seen by both, and selects Stereo.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/02-board-size.webp" alt="In step 2, set 5 x 5 squares and 0.192 metres for one square."><figcaption>In step 2, set 5 x 5 squares and 0.192 metres for one square.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/03-board-check.webp" alt="Look for this board finds 16 of 16 corners in both cameras."><figcaption>Look for this board finds 16 of 16 corners in both cameras.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/04-lenses.webp" alt="In step 3, the lens values are worked out from the photos, with Standard lens set for every camera."><figcaption>In step 3, the lens values are worked out from the photos, with Standard lens set for every camera.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/05-name-and-start.webp" alt="In step 6, name the calibration stereo_demo and choose Start calibration."><figcaption>In step 6, name the calibration stereo_demo and choose Start calibration.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/06-job-running.webp" alt="While it runs, the job page lists each finished stage and the command that repeats the run from a terminal."><figcaption>While it runs, the job page lists each finished stage and the command that repeats the run from a terminal.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/07-job-done.webp" alt="The job page ends with Proceed: every check passed; choose Open the result."><figcaption>The job page ends with Proceed: every check passed; choose Open the result.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/08-result-verdict.webp" alt="The result opens with Your stereo pair is calibrated, 2 of 2 cameras ready, typical error 0.04 px."><figcaption>The result opens with Your stereo pair is calibrated, 2 of 2 cameras ready, typical error 0.04 px.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/09-result-photos-cam01.webp" alt="On your photos for cam01, the corners land within 0.03 px of where the calibration expects them."><figcaption>On your photos for cam01, the corners land within 0.03 px of where the calibration expects them.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/10-result-rig-3d.webp" alt="The rig in 3D, with cam01 selected, says cam00 is 0.7001 units from cam01, turned 0.01 degrees."><figcaption>The rig in 3D, with cam01 selected, says cam00 is 0.7001 units from cam01, turned 0.01 degrees.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/11-result-what-it-means.webp" alt="What it means gives the uncertainty of a point seen by both cameras: plus or minus 0.0008 units sideways and 0.0073 in depth at 3.2346 units."><figcaption>What it means gives the uncertainty of a point seen by both cameras: plus or minus 0.0008 units sideways and 0.0073 in depth at 3.2346 units.</figcaption></figure>
  <figure><img src="../../assets/studio/stereo/12-result-camera-links.webp" alt="How well cameras agree lists the pair&#x27;s uncertainty, at least 0.011 degrees and 0.0002 units, and Photos set aside reads None."><figcaption>How well cameras agree lists the pair's uncertainty, at least 0.011 degrees and 0.0002 units, and Photos set aside reads None.</figcaption></figure>
</div>

## What the result tells you

The result says cam00 is 0.7001 units from cam01. The true baseline of this rendered scene is 0.7, so the two differ by 0.0001. Units are those of your square size, here metres.

The typical error is 0.04 px with 2 of 2 cameras ready. The uncertainties shown count photo noise only, so read them as lower bounds.

Next: [Rig](04-rig.md).
