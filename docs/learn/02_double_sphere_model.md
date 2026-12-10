---
description: Follow Double Sphere projection and unprojection with bundled camera data, then compare the model with a published fisheye calibration.
---

# Follow the Double Sphere model

Double Sphere maps a 3D direction to a fisheye pixel using two sphere constructions. Use this lesson to connect the camera API from [the first lesson](01_fisheye_and_camera_models.md) to the calculation inside the model.

<figure markdown="span">
![Cross-section of the Double Sphere projection](../assets/learn/double_sphere_projection.gif)
<figcaption>A direction is mapped through two spheres and onto an image plane. The parameters ξ and α change that mapping; the focal scales and principal point place the result in pixels.</figcaption>
</figure>

You will run the forward calculation on one bundled corner, recover rays with the inverse calculation, and distinguish numerical consistency from agreement between different models.

## Prepare the bundled examples

Use the [repository setup](README.md#setup-once) and run commands from the repository root. These examples read `test_config.json`, which is included in the checkout. They do not need the TUM-VI download.

You should already know that `project()` returns pixels and a mask, and that `unproject()` returns unit rays and a mask. If those are new, complete [pixels and rays](01_fisheye_and_camera_models.md) first. The optional model-conversion experiment at the end uses TUM-VI.

## Read the six parameters

Double Sphere uses four familiar pixel parameters and two shape parameters. Keep all six together when saving a calibration; matching a focal number alone does not make two models equivalent.

| Parameters | Role |
|---|---|
| `fx`, `fy` | Scale the normalized coordinates into pixels |
| `cx`, `cy` | Place the principal point in the image |
| `xi` (ξ) | Shift the second sphere construction along the optical axis |
| `alpha` (α) | Blend the terms in the final projection denominator |

Both forward projection and unprojection use closed-form expressions. DS-MSP's Kannala–Brandt inverse instead solves an angle polynomial numerically. Choose a model by its measured fit and the requirements of your task; closed-form inversion alone does not establish that a model fits your lens better.

## Project one known direction

The example starts from a detected corner in `test_config.json`, unprojects it, and places a point 2.3 metres along its ray. The highlighted calculation projects that point back to the original corner.

{* docs_src/learn/double_sphere_model/forward_projection.py hl[29:34] *}

Run the module from the repository root:

```bash
python -m docs_src.learn.double_sphere_model.forward_projection
```

Expected output, rounded by the program:

```text
3D point (camera frame, metres): x=-1.2837 y=-0.5700 z=1.8213
d1=2.3000  z1=2.2427  d2=2.6462  den=2.5690
u=593.6100  v=361.0100  (matches the original detected corner 593.61, 361.01)
ds_project() agrees:  u=593.6100  v=361.0100  valid=True
```

The last line checks the worked calculation against the library function. Matching pixels establish agreement for this point; they are not a new measurement of calibration accuracy.

### Match the variables to the figure

`d1` is the distance from the camera origin to the point. `z1 = z + xi * d1` applies the axial shift. `d2` is the norm after that shift. The denominator `den` blends `d2` and `z1` using `alpha`.

Dividing `x` and `y` by `den` produces normalized image coordinates. Multiplication by `fx` and `fy`, followed by addition of `cx` and `cy`, gives pixels. Positive changes in distance along the same valid ray leave the pixel unchanged: a central camera observes direction, not depth.

<details markdown="1">
<summary>See another view of the two-sphere construction</summary>

![Double Sphere cross-section with both image planes labeled](../assets/learn/double_sphere_2d.gif)

The diagram shows equivalent upright and inverted image-plane conventions. Use the upright pixel coordinates returned by DS-MSP in your code. For the full equations and domain restrictions, read [projection validity and field of view](../explain/projection_validity_and_fov.md).

</details>

## Recover rays with the inverse

Unprojection reverses the normalized image mapping with algebraic expressions and square roots. The validity checks matter: a formula containing a square root cannot be evaluated as a real-valued inverse outside its domain.

The example below runs the inverse on the bundled corners and projects the recovered rays back into the image.

{* docs_src/learn/double_sphere_model/closed_form_unprojection.py hl[24:28] *}

Run it from the same directory:

```bash
python -m docs_src.learn.double_sphere_model.closed_form_unprojection
```

A recorded output for the bundled data is:

```text
mx=-0.4997  my=-0.2219  r2=0.2989  mz=0.8730
pixels tested: 30 / 30
project(unproject(u)) round-trip: mean=1.89e-14px  max=1.14e-13px
```

The final digits can vary with floating-point arithmetic. Check that all 30 corners are valid and that the errors remain small. A small round-trip error checks these sampled inputs; it is neither a proof over the entire domain nor a measurement against an independent camera observation.

## Compare Double Sphere with another model

To investigate whether Double Sphere can reproduce a particular KB calibration, complete [the TUM-VI setup](README.md#setup-once), then run:

```bash
python examples/02_double_sphere_tumvi.py
```

The script fits Double Sphere to directions from TUM-VI's published KB calibration. The recorded comparison used 1,879 rays over a 179.8° angular span and reported `0.0106 px` RMS and `0.0249 px` maximum disagreement. Those values describe that sampled conversion, not every lens or every direction.

Conversion fits one model to another model. [Calibrating from board images](capstone_calibrating_a_real_camera.md) instead fits a model to observations. For your own conversion, use [the conversion guide](../how-to/convert_between_models.md) and inspect error across the field of view you intend to use.

## Change the depth, then check validity

In the forward example, change the distance from `2.3` to `4.6`. The projected corner should stay the same because the point remains on the same ray. Restore the value after the experiment.

Continue with [projection validity](03_projection_validity.md) to see which directions the model accepts. The original model is described by [Usenko, Demmel and Cremers, “The Double Sphere Camera Model” (2018)](https://arxiv.org/abs/1807.08957); the implementation is in [`ds_math.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/models/ds_math.py).
