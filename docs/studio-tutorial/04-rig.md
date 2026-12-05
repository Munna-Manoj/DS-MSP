# Rig

Calibrate three or more cameras together: every lens and every camera's position.

Put each camera's photos in its own folder, `Cam_001`, `Cam_002` and so on, numbered from 001 with no gaps. Photos taken at the same moment carry the same file name in every folder.

<div class="studio-steps" data-autoplay="4000" data-label="Rig calibration in Studio">
  <figure><img src="../../assets/studio/rig/01-photos-found.webp" alt="In step 1, choose the folder; Studio finds 5 cameras and 495 photos, 99 moments seen by two or more, and selects Camera rig."><figcaption>In step 1, choose the folder; Studio finds 5 cameras and 495 photos, 99 moments seen by two or more, and selects Camera rig.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/02-board-size.webp" alt="In step 2, set 5 x 5 squares and 0.192 metres for one square."><figcaption>In step 2, set 5 x 5 squares and 0.192 metres for one square.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/03-board-check.webp" alt="Look for this board finds the board in 5 of 20 sample photos; Cam_001 and Cam_005 show none in theirs, and Studio notes that photos without the board are normal."><figcaption>Look for this board finds the board in 5 of 20 sample photos; Cam_001 and Cam_005 show none in theirs, and Studio notes that photos without the board are normal.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/04-lenses.webp" alt="In step 3, the lens values are worked out from the photos, with Standard lens set for every camera."><figcaption>In step 3, the lens values are worked out from the photos, with Standard lens set for every camera.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/05-name-and-start.webp" alt="In step 6, name the calibration rig_demo and choose Start calibration."><figcaption>In step 6, name the calibration rig_demo and choose Start calibration.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/06-job-running.webp" alt="While it runs, the job page shows the current stage, the typical error so far and the 154 board sightings used."><figcaption>While it runs, the job page shows the current stage, the typical error so far and the 154 board sightings used.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/07-job-done.webp" alt="The job page ends with Proceed: every check passed; choose Open the result."><figcaption>The job page ends with Proceed: every check passed; choose Open the result.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/08-result-verdict.webp" alt="The result opens with Your rig is calibrated, 5 of 5 cameras ready, typical error 0.04 px."><figcaption>The result opens with Your rig is calibrated, 5 of 5 cameras ready, typical error 0.04 px.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/09-result-photos-cam01.webp" alt="On your photos for cam01, the corners land within 0.09 px of where the calibration expects them."><figcaption>On your photos for cam01, the corners land within 0.09 px of where the calibration expects them.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/10-result-rig-3d.webp" alt="The rig in 3D shows the five cameras and the board; with cam01 selected, cam02 is 0.9750 units away, turned 15.02 degrees."><figcaption>The rig in 3D shows the five cameras and the board; with cam01 selected, cam02 is 0.9750 units away, turned 15.02 degrees.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/11-result-what-it-means.webp" alt="What it means gives the uncertainty of a point seen by cam01 and cam02: plus or minus 0.0011 units sideways and 0.0072 in depth at 3.0659 units."><figcaption>What it means gives the uncertainty of a point seen by cam01 and cam02: plus or minus 0.0011 units sideways and 0.0072 in depth at 3.0659 units.</figcaption></figure>
  <figure><img src="../../assets/studio/rig/12-result-camera-links.webp" alt="How well cameras agree lists all 10 camera pairs, weakest first; the weakest, cam02 and cam04, is at least 0.054 degrees and 0.0025 units."><figcaption>How well cameras agree lists all 10 camera pairs, weakest first; the weakest, cam02 and cam04, is at least 0.054 degrees and 0.0025 units.</figcaption></figure>
</div>

## What the result tells you

The result reads 5 of 5 cameras ready with a typical error of 0.04 px and 95% under 0.11 px.
The links table lists all 10 camera pairs; the weakest has an angle uncertainty of at least
0.054 degrees. These uncertainties count photo noise only.

Studio gives the verdict. For the full decision, print the one-page evaluation of the result
folder:

<div class="termy">

```console
$ ds-msp-calibrate-rig --evaluate calib-demo/rig_demo --length-unit m
DS-MSP rig evaluation  --  rig_demo

RESULT: PROCEED   (4 cameras besides the reference: 4 ok, 0 to check, 0 to fix)

Where each camera is, relative to camera 0 (lengths in mm, angles in deg)
cam  status           x       y       z    dist   turn |  +-pos  +-rot | fit px
  0  ref              0       0       0       0    0.0 |               | 0.05
  1  ok             992      -0    -163    1005   15.0 |    0.5  0.030 | 0.04
  2  ok            1908       0    -496    1971   30.0 |    0.8  0.040 | 0.04
  3  ok            -992      -0    -161    1005   15.0 |    0.9  0.036 | 0.04
  4  ok           -1934      -0    -509    2000   30.0 |    1.1  0.046 | 0.04
...
```

</div>

The [command-line rig tutorial](../rig/tutorial/index.md) covers the same calibration without
Studio, and [Validate](../rig/tutorial/07-validate.md) adds a second capture. The decision rules
are in [Decision](../rig/reference/decision.md).

Next: [After calibration](05-after-calibration.md).
