---
description: Check which rays a Double Sphere model accepts, distinguish model validity from image coverage, and choose a rectification crop.
---

# Check projection validity

A projected pixel is usable only when the model accepts the direction and the pixel falls in the image area you intend to use. This lesson shows how to keep those checks separate when working with wide-angle cameras.

<figure markdown="span">
![Top-down view of the Double Sphere model's valid and invalid directions](../assets/fov_cone_diagram.jpg)
<figcaption>The model's angular domain can extend beyond 90° from the forward axis. That mathematical domain does not, by itself, measure the field of view captured by a particular sensor.</figcaption>
</figure>

You will measure the valid directions of the bundled model, compare the mask with the analytic boundary, and see how rectification trades output coverage for field of view.

## Prepare the validity examples

Complete [the validity-mask introduction](validity-masks.md) and [the Double Sphere lesson](02_double_sphere_model.md). Use the [repository setup](README.md#setup-once) and run the commands from the repository root.

The examples use the bundled `test_config.json` and `assets/test_image.jpg`. No external dataset is needed. The image experiment also imports OpenCV, which is a dependency of the installed DS-MSP package.

## Separate validity from image coverage

The model mask answers whether its projection or inverse is defined. Image width and height answer a different question: whether the resulting pixel lies in the sensor rectangle. An image-circle mask or application crop may impose a third restriction.

| Check | Question it answers |
|---|---|
| Model validity mask | Is this mapping valid for the model and parameters? |
| Pixel bounds | Is the pixel inside the image width and height? |
| Image or application mask | Does this location contain usable captured data? |

A valid model ray may project outside the image. A pixel inside the image rectangle may belong to a dark, unused corner. Apply the checks your operation needs instead of treating one mask as a complete visibility test.

## Measure the model's angular boundary { #2-the-validity-test-is-a-half-space-not-z-0 }

For Double Sphere, testing only `z > 0` would discard every direction more than 90° from the forward axis. The model instead uses a parameter-dependent angular condition, together with a numerical denominator check. Use the returned mask in application code.

The following example computes the analytic boundary from the bundled `xi` and `alpha`, then sweeps 4,000 directions to compare it with `project()`.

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

The script's `model-domain angular span` is twice the analytic angle: the model's mathematical domain for these parameters. It does not establish that the physical camera captures a 227° image. The sampled boundary is slightly smaller because the sweep has finite angular spacing.

<details markdown="1">
<summary>Read the angular-domain equation</summary>

For a camera-frame point `(x, y, z)`, Double Sphere's angular condition is

$$
z > -w_2 d_1.
$$


Here `d1` is the point's distance from the camera origin and `w2` is derived from `xi` and `alpha`, as calculated in the example. The boundary is conical in 3D; it is not a fixed planar half-space.

For a unit ray, `d1 = 1` and `z` is the cosine of its angle from the forward axis. The boundary angle is therefore

$$
\theta_{\max} = \arccos(-w_2).
$$


The implementation also requires a sufficiently positive denominator. Read [the projection equations and parameter domain](../explain/projection_validity_and_fov.md) for the full conditions.

</details>

## Compare rectification crops

A pinhole output has its own optical axis and a finite image plane. Rays at or beyond 90° from that axis cannot all fit into that view. Rectification chooses which portion of the fisheye image to sample.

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
