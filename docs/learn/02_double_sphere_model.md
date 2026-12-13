---
description: Follow Double Sphere projection and unprojection with bundled camera data, then compare the model with a published fisheye calibration.
---

# Follow the Double Sphere model

A detector marked a board corner with a cyan cross in the fisheye photograph. Follow a point on that corner’s viewing ray through the Double Sphere model and check whether it lands on the cross.

<div data-optics="sphere"></div>

The inspector uses the [camera parameters and recorded corners](https://github.com/Munna-Manoj/DS-MSP/blob/main/test_config.json) bundled with DS-MSP. It places a point 2.3 metres along each viewing ray so you can follow the calculation in metres. That distance is a choice for the exercise. We did not measure the distance to the board.

For an interactive view of the two spheres, open [Lens Play](https://munna-manoj.github.io/DS-MSP/studio/#/learn). Keep the first frame selected here to reproduce the Python example.

## Read the six parameters

The [lesson on pixels and rays](01_fisheye_and_camera_models.md) starts from a pixel and finds a viewing direction. To reverse that calculation, Double Sphere projects a 3D point onto two spheres in succession. Two parameters control the shape of the mapping. Four more scale and position the result on the sensor.

| Symbol | Meaning | Bundled values, rounded |
|---|---|---:|
| $\xi$ | Axial shift per unit of distance | 0.183212 |
| $\alpha$ | Weight given to the second distance | 0.808609 |
| $f_x, f_y$ | Horizontal and vertical scales in pixels | 711.5745, 711.2367 |
| $c_x, c_y$ | Pixel coordinates of the principal point | 949.1838, 518.8057 |

## Match the variables to the figure

Start at the camera center. Measure the point's position to the right, down and forward, in that order.

$$
\mathbf{p} = (x, y, z)
$$

### Measure the distance

Apply the Pythagorean theorem in three dimensions. The result is the length of the straight line from the camera center to the point.

$$
d_1 = \sqrt{x^2 + y^2 + z^2}
$$

### Shift the origin

Keep the point and camera fixed. For the calculation, put a second origin behind the camera center on its forward axis. The positive shift parameter xi in this calibration sets the offset as a fraction of the distance to the point. Measured from the second origin, the point has a larger forward coordinate.

$$
z_1 = z + \xi d_1
$$

Only the forward coordinate changed. Use it to measure the distance from the shifted origin.

$$
d_2 = \sqrt{x^2 + y^2 + z_1^2}
$$

### Find the divisor

Dividing by forward distance alone would make the image coordinates grow sharply for points far to the side. Double Sphere blends the shifted forward coordinate with the distance from the shifted origin. The weight alpha sets how much of the second distance enters the divisor D.

$$
D = (1-\alpha)z_1 + \alpha d_2
$$

At zero weight the divisor is the shifted forward coordinate. At full weight it is the entire second distance. For the first board corner, increasing the weight makes the divisor larger. Will this move the pixel toward the image center or away from it?

### Locate the pixel

Divide each sideways coordinate by the same divisor. Apply the pixel scale and add the principal point along each axis.

$$
\begin{aligned}
u &= c_x + f_x\frac{x}{D} \\
v &= c_y + f_y\frac{y}{D}
\end{aligned}
$$

A larger divisor brings the pixel closer to the principal point. Doubling the distance along a fixed ray doubles both the numerator and divisor in each fraction. They cancel. That explains why the point stayed on the same pixel.

Check [projection validity and field of view](../explain/projection_validity_and_fov.md) before applying these equations to arbitrary directions.

## Prepare the bundled examples

Follow the [repository setup](README.md#setup-once). Run the examples from the repository root. Only the optional comparison at the end needs TUM-VI.

## Project one known direction

Now use a detected board corner from the bundled data. The program finds its ray and places a point 2.3 metres along it. The highlighted lines follow the calculation above. Look for the divisor just before the two pixel coordinates.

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

The final line compares your calculation with the library. Agreement shows that both calculations give the same pixel for the chosen point. To test calibration accuracy you would need an independent observation.



## Recover rays with the inverse

To go back from a pixel to a ray, unprojection reverses the mapping using square roots. If a value under a square root is negative, the calculation has no real solution. Check the returned validity mask before using the ray.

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

To investigate whether Double Sphere can reproduce a Kannala–Brandt calibration, complete [the TUM-VI setup](README.md#setup-once). Then run the comparison.

```bash
python examples/02_double_sphere_tumvi.py
```

The script fits Double Sphere to the published TUM-VI Kannala–Brandt calibration. The comparison covers 1,879 sampled rays across 179.8 degrees.

| Difference between predictions | Pixels |
|---|---:|
| Root mean square | 0.0106 |
| Maximum | 0.0249 |

Conversion fits one model to another model. [Calibrating from board images](capstone_calibrating_a_real_camera.md) instead fits a model to observations. For your own conversion, use [the conversion guide](../how-to/convert_between_models.md) and inspect error across the field of view you intend to use.

## Change the depth, then check validity

Double the point distance from 2.3 to 4.6 metres in the forward example. Check which lengths double and which pixel coordinates stay fixed. Restore the original distance before continuing.

Continue with [projection validity](03_projection_validity.md) to see which directions the model accepts. The original model is described by [Usenko, Demmel and Cremers, “The Double Sphere Camera Model” (2018)](https://arxiv.org/abs/1807.08957); the implementation is in [the projection source](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/models/ds_math.py).
