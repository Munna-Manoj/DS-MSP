---
description: Check which rays a Double Sphere model accepts, distinguish model validity from image coverage, and choose a rectification crop.
---

# Check projection validity

A crop around a board can extend past the usable part of a fisheye photograph. Before you use the crop, check whether the model gives a direction for each pixel and whether the photograph contains the samples you need.

<details class="field-guide" markdown="1">
<summary>Separate lens validity from image coverage</summary>

Find the marked corner outside the model’s valid region. The crop still works because the camera uses the center and four side midpoints to aim and size the view. Export the sampling mask to see which output pixels can draw on the original photo.

<div data-field="mask"></div>

</details>

<figure markdown="span">
![Top-down view of the Double Sphere model's valid and invalid directions](../assets/fov_cone_diagram.jpg)
<figcaption>The model's angular domain can extend beyond 90° from the forward axis. That mathematical domain does not, by itself, measure the field of view captured by a particular sensor.</figcaption>
</figure>

You will measure the valid directions of the bundled model, compare the mask with the analytic boundary, and see how rectification trades output coverage for field of view.

## Prepare the validity examples

Complete [the validity-mask introduction](validity-masks.md) and [the Double Sphere lesson](02_double_sphere_model.md). Use the [repository setup](README.md#setup-once) and run the commands from the repository root.

The examples use the bundled `test_config.json` and `assets/test_image.jpg`. No external dataset is needed. The image experiment also imports OpenCV, which is a dependency of the installed DS-MSP package.

## Separate validity from image coverage

Start with the model’s **validity mask**. Each entry tells you whether the model can project a point or unproject a pixel. For a projected point, check the image bounds next. Finally, check whether the lens illuminated that part of the sensor and whether your application kept it.

| Check | Question it answers |
|---|---|
| Model validity mask | Is this mapping valid for the model and parameters? |
| Pixel bounds | Is the pixel inside the image width and height? |
| Image or application mask | Does this location contain usable captured data? |

A valid model ray may project outside the image. A pixel inside the image rectangle may belong to a dark, unused corner. Apply the checks your operation needs instead of treating one mask as a complete visibility test.

## Measure the model's angular boundary { #2-the-validity-test-is-a-half-space-not-z-0 }

Imagine turning a ray away from the forward axis. At 90° its forward component reaches zero. Rejecting every ray at that point would discard directions that the bundled Double Sphere calibration still accepts.

Compute that boundary from the two shape parameters and check it against 4,000 projected directions.

{* docs_src/learn/projection_validity/validity_cone.py hl[24:27,33] *}

Run the module:

```bash
python -m docs_src.learn.projection_validity.validity_cone
```

Expected rounded output:

```text
xi=0.1832, alpha=0.8086
w2 = 0.3967, theta_max = 113.4 deg
numeric check: 113.3 deg
model-domain angular span: 227 deg
```

The model-domain angular span covers both sides of the optical axis, so the program doubles the limiting angle. The resulting 227° describes the equations for these parameters. To know how much of that span the camera captures, you also need the sensor bounds and lens coverage.

The sampled boundary falls slightly short of the analytic limit because the sweep tests angles at finite intervals.

<details markdown="1">
<summary>Read the angular-domain equation</summary>

Compare the point’s forward coordinate z with its distance from the camera center, d₁. The coefficient w₂ depends on the two shape parameters. The Double Sphere model accepts directions on the following side of the boundary.

$$
z > -w_2 d_1.
$$


Both sides scale equally as a point moves along its ray. That leaves a cone of directions whose boundary depends only on the lens parameters.

On a unit ray, the forward component equals the cosine of the angle from the optical axis. This gives the limiting angle.

$$
\theta_{\max} = \arccos(-w_2).
$$


The implementation also requires a sufficiently positive denominator. Read [the projection equations and parameter domain](../explain/projection_validity_and_fov.md) for the full conditions.

</details>

## Compare rectification crops

A pinhole view needs each ray to meet a plane in front of its camera. A ray at 90° runs parallel to the plane, and a ray beyond 90° points away from it. Rectification must therefore select a portion of the fisheye view.

Run the balance sweep to compare five crops of the bundled frame:

{* docs_src/learn/projection_validity/balance_sweep.py hl[23:28] *}

```bash
python -m docs_src.learn.projection_validity.balance_sweep
```

The recorded results for this image are:

| `balance` | Horizontal field of view | Nonblack output pixels |
|---|---|---|
| `0.00` | `147.0°` | `92.5%` |
| `0.25` | `139.3°` | `97.8%` |
| `0.50` | `132.1°` | `99.9%` |
| `0.75` | `125.2°` | `100.0%` |
| `1.00` | `118.7°` | `100.0%` |

The script prints the last column as `filled`. It counts pixels whose grayscale value is greater than zero, so it is an image-specific proxy for coverage, not an exact geometric validity mask. A genuinely black scene region would also reduce that count.

## Choose a view for your task

Use a tighter crop when you need a filled pinhole image. Keep a wider crop when preserving more of the scene matters and downstream code can handle unmapped borders. The exact trade-off depends on the calibration, image dimensions and source image.

If your geometry needs directions outside the pinhole crop, keep the [bearing rays](08_two_view_geometry_on_rays.md) or choose [spherical reprojection](spherical_and_cylindrical_reprojection.md). Resampling into a pinhole is not required before ray-based geometry.

## Try directions near the boundary

Change the sampled angles to include 113° and 114° for the bundled calibration, then inspect the mask. The former lies within the computed angular domain and the latter lies outside it. Pixel bounds remain a separate check even for the accepted ray.

Continue to [calibrate a real camera](capstone_calibrating_a_real_camera.md) to fit parameters from board observations. Use [projection validity and field of view](../explain/projection_validity_and_fov.md) when you need the full mathematical derivation.
