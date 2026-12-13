---
description: "Filter invalid projections and unprojections in Python while keeping corresponding points and pixels aligned."
---

# Work with valid pixels

Which projected points can you use? Check the **validity mask**, a yes-or-no result for each input, before using the returned coordinates.

<details class="field-guide" markdown="1">
<summary>Can an invalid input coexist with a usable output?</summary>

The red cross marks a pixel with no valid viewing direction. The crop still has a usable center and four side midpoints, enough to aim and size the virtual view. Save the crop’s sampling mask to check which output pixels have source data.

<div data-field="mask"></div>

</details>

After [installing DS-MSP](install.md), you can run the program on its own. For a first example of projection and unprojection, see [First steps](first-steps.md).

## Add a point outside this model's domain

Save the program as **valid_pixels.py**. The third point lies far behind the camera. Predict which entry the mask will reject for this particular lens.

{* docs_src/learn/validity_masks/tutorial_py310.py hl[10,11,12,13] title["valid_pixels.py"] *}

`pixels[valid]` keeps the rows accepted by projection. Unprojection returns its own mask, which applies to that smaller array. Use it to select the usable rays.

## Check the output

<div class="termy">

```console
$ python valid_pixels.py
projection mask: [True, True, False]
usable pixels: (2, 2)
unprojection mask: [True, True]
ray lengths: [1.0, 1.0]
```

</div>

You started with three points and kept two pixels. Both selected pixels could be unprojected, and both returned ray directions have unit length to the precision shown.

Testing only whether a point lies in front of the camera would reject some valid wide-angle directions. The boundary depends on the model and its parameters. The [projection-validity lesson](03_projection_validity.md) explores that boundary.

## Keep corresponding data aligned

If your points also have IDs, colors, or measurements, apply the same mask to those arrays. After a second filtering operation, apply the second mask to the already-filtered data.

| Stage | Rows | Mask belongs to |
|---|---:|---|
| Input points | 3 | `valid` |
| Selected pixels | 2 | `ray_valid` |
| Selected rays | 2 | Both filtering steps have been applied |

The mask reports mathematical validity. It does not prove that a pixel falls inside a particular image's dimensions or that the calibration fits your physical lens. Check image bounds and calibration quality separately.

## Try one change

Replace the third point with `[1., 0., 2.]`. Run the program again: the projection mask should contain three `True` values and the selected pixel array should have shape `(3, 2)`.

## Choose your next task

- [Load and use a published camera calibration](01_fisheye_and_camera_models.md) to continue the geometry track.
- [Calibrate one camera in Studio](../studio-tutorial/02-one-camera.md) if you already have board photos.
- [Start the rig tutorial](../rig/tutorial/index.md) to calibrate multiple cameras from the terminal.
