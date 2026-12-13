---
description: Derive Double Sphere projection-domain conditions and distinguish mathematical validity from image coverage and rectification crops.
---

# Understand projection validity and field of view

A fisheye lens can record light arriving from the side. To decide whether a 3D point has a usable pixel, check both whether the camera model accepts its direction and whether the predicted pixel falls inside the photograph.

The formulas below correspond to [`ds_project` and `ds_unproject`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/models/ds_math.py). For the model definition, see [Usenko, Demmel and Cremers, “The Double Sphere Camera Model” (2018)](https://arxiv.org/abs/1807.08957).

## The projection domain is conical

Imagine standing at the camera center and turning from straight ahead toward the side. The **projection domain** is the set of directions the model accepts. For Double Sphere, the lens parameters set a limiting angle measured from the forward axis.

Express the point in the camera frame. The coordinates x, y and z measure displacement to the right, down and forward in the same length unit. The distance from the center is

$$
d_1 = \sqrt{x^2+y^2+z^2}.
$$

Exclude the camera center itself because it has no viewing direction. For all other points, compare the forward coordinate with the distance multiplied by a dimensionless boundary coefficient, written below as w with subscript 2.

$$
z > -w_2 d_1.
$$

Moving the point twice as far along the ray doubles both sides. The test therefore depends only on direction. When the coefficient is positive, even a point with a slightly negative forward coordinate can pass.

### Compute the boundary coefficient

The first step uses the lens parameter alpha, the weight that blends a distance and a forward coordinate in the projection. Compute the intermediate coefficient from the appropriate branch.

$$
w_1 = \begin{cases}
\alpha/(1-\alpha) & \alpha \le 0.5,\\
(1-\alpha)/\alpha & \alpha > 0.5.
\end{cases}

$$

The second lens parameter, xi, shifts the projection along the optical axis. Combine it with the intermediate coefficient to obtain the boundary.

$$
w_2 = \frac{w_1+\xi}{\sqrt{2w_1\xi+\xi^2+1}}.
$$

The implementation guards the square-root denominator numerically and also requires the final projection denominator to exceed `1e-8`. In application code, use the returned mask rather than duplicating only the angular inequality.

## Convert the boundary to an angle

Divide the angular test by the distance to the point. The left side is now the forward component of a unit ray, the cosine of the angle from the optical axis. At the boundary, the two sides are equal. Taking the inverse cosine gives the limiting angle.

$$
\theta_{\max}=\arccos(-w_2).
$$

The bundled calibration illustrates the difference between a one-sided angle and a full field of view. The inequality is strict, so the limiting direction itself is excluded.

| Bundled-calibration quantity | Rounded value |
|---|---|
| `xi` | `0.1832` |
| `alpha` | `0.8086` |
| `w2` | `0.3967` |
| Maximum incidence angle | `113.4°` |
| Twice that angle | `227°` |

The model allows directions approaching 113.4° from the axis. Doubling that angle gives the width of the mathematical domain. It does not establish that the photograph spans 227°. Check the sensor bounds and usable image circle in the [validity-mask lesson](../learn/03_projection_validity.md), then compare the formula with a [sampled sweep](../learn/03_projection_validity.md#2-the-validity-test-is-a-half-space-not-z-0).

<details class="field-guide" markdown="1">
<summary>Can a direction point behind one camera and ahead of another?</summary>

Read the value for the midpoint of the left edge. The source camera’s forward axis is Z. The negative Z component means the ray points more than 90° away from that axis. The model accepts the ray. Rotating a virtual camera toward it makes the same direction point forward in the new frame.

<div data-field="mask"></div>

</details>

## Follow the forward projection

To find where an accepted direction lands, first shift the forward coordinate by xi times the distance from the camera.

$$
z_1=z+\xi d_1.
$$

Recompute the distance with that shifted coordinate to obtain the second distance.
$$
d_2=\sqrt{x^2+y^2+z_1^2}.
$$

The denominator D blends the second distance and the shifted forward coordinate using alpha.

$$
D=\alpha d_2+(1-\alpha)z_1.
$$

Divide the horizontal and vertical coordinates by D. The horizontal and vertical focal scales convert those ratios to pixels. Add the principal point, the pixel on the optical axis, to obtain the column u and row v.

$$
u=f_x x/D+c_x, \qquad v=f_y y/D+c_y.
$$

A finite column and row alone do not establish visibility. Apply the model’s validity mask and compare the coordinates with the image dimensions before sampling.

## Check all inverse-domain conditions

For the reverse operation, start with the measured column and row. Subtract the principal point and divide by the corresponding focal scales to obtain two dimensionless coordinates.

$$
m_x=(u-c_x)/f_x, \qquad m_y=(v-c_y)/f_y.
$$

Measure the squared radius in normalized image coordinates.

$$
r^2=m_x^2+m_y^2
$$

The inverse uses a square root. Its argument s must be nonnegative for the direction to be real.

$$
s=1-(2\alpha-1)r^2 \ge 0.
$$

When the blend weight exceeds one half, this condition limits the radius. At or below one half, the other inverse checks can still reject a pixel.

DS-MSP checks two other conditions. The denominator used to calculate the axial coordinate must exceed one billionth, and the second square root must also have a nonnegative argument. A rejected pixel receives a zero vector. Apply the mask before using a vector as a direction.

<details markdown="1">
<summary>Read the inverse calculation and numerical guards</summary>

The intermediate axial value is

$$
m_z=\frac{1-\alpha^2r^2}{\alpha\sqrt{s}+(1-\alpha)}.
$$

The second square-root argument is

$$
q=m_z^2+(1-\xi^2)r^2.
$$

For valid inputs, compute

$$
k=\frac{m_z\xi+\sqrt{q}}{m_z^2+r^2}.
$$

Build the direction below, then divide by its length. Numerical clamps keep intermediate values finite. Always retain the validity flag.

$$
\mathbf{b}=(k m_x,\ k m_y,\ k m_z-\xi)^\top
$$

At the following boundary the inverse denominator vanishes.

$$
\alpha=1,\qquad s=0
$$

The rig optimizer limits its search to the ranges below. Check each sampled direction even when the fitted parameters lie inside these limits.

$$
0\leq\alpha\leq1,\qquad -1\leq\xi\leq1
$$

</details>

## Choose a finite output view

A pinhole divides by its forward coordinate. At 90° from its optical axis, that coordinate is zero, so a finite pinhole image cannot include the entire angular domain of a model that extends beyond the forward hemisphere.

Move balance toward zero for a wider virtual pinhole view. Some border pixels may lose coverage. Move toward one for a tighter crop. Use the validity mask to distinguish unmapped directions from dark scene content.

The [rectification experiment](../learn/03_projection_validity.md#compare-rectification-crops) shows the trade-off on a bundled image. For wider representations, use [spherical or cylindrical charts](../learn/spherical_and_cylindrical_reprojection.md). For geometry that already accepts bearings, keep the rays directly and avoid resampling the image.
