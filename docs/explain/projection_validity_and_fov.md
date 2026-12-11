---
description: Derive Double Sphere projection-domain conditions and distinguish mathematical validity from image coverage and rectification crops.
---

# Understand projection validity and field of view

Double Sphere has a parameter-dependent domain of projectable directions. This explanation is for readers who want the equations behind the [validity-mask lesson](../learn/03_projection_validity.md), including the distinction between a mathematical domain and a physical camera's image coverage.

The formulas below correspond to [`ds_project` and `ds_unproject`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/models/ds_math.py). For the model definition, see [Usenko, Demmel and Cremers, “The Double Sphere Camera Model” (2018)](https://arxiv.org/abs/1807.08957).

## The projection domain is conical

For a camera-frame point `(x, y, z)`, the angular condition is

$$
z > -w_2 d_1.
$$


Here `d1` is the distance to the camera origin:

$$
d_1 = \sqrt{x^2+y^2+z^2}.
$$


The coefficient `w2` is determined by the calibration parameters `alpha` and `xi`. Because the point norm appears on the right-hand side, this condition describes a cone of directions in 3D, not a fixed planar half-space. Using only `z > 0` would restrict the accepted directions to the forward hemisphere.

### Compute the boundary coefficient

Define an intermediate coefficient from `alpha`:

$$
w_1 = \begin{cases}
\alpha/(1-\alpha) & \alpha \le 0.5,\\
(1-\alpha)/\alpha & \alpha > 0.5.
\end{cases}

$$

Then use `xi` to obtain the angular-boundary coefficient:

$$
w_2 = \frac{w_1+\xi}{\sqrt{2w_1\xi+\xi^2+1}}.
$$


The implementation guards the square-root denominator numerically and also requires the final projection denominator to exceed `1e-8`. In application code, use the returned mask rather than duplicating only the angular inequality.

## Convert the boundary to an angle

For a unit ray, `d1 = 1` and `z` is the cosine of the incidence angle measured from the forward axis. The angular boundary is

$$
\theta_{\max}=\arccos(-w_2).
$$


When `w2` is positive, the angular domain extends beyond 90° from that axis. The sign depends on the parameters; greater-than-180° coverage is not an unconditional property of every parameter choice.

| Bundled-calibration quantity | Rounded value |
|---|---|
| `xi` | `0.1832` |
| `alpha` | `0.8086` |
| `w2` | `0.3967` |
| Maximum incidence angle | `113.4°` |
| Twice that angle | `227°` |

The calculated angular limits describe the bundled model's mathematical angular domain. Sensor bounds, image-circle coverage, and application masks can restrict the usable image further. The [runnable boundary check](../learn/03_projection_validity.md#2-the-validity-test-is-a-half-space-not-z-0) compares the formula with a sampled sweep.

## Follow the forward projection

The forward map first computes a shifted axial coordinate and a second norm:

$$
z_1=z+\xi d_1.
$$


$$
d_2=\sqrt{x^2+y^2+z_1^2}.
$$


The projection denominator blends that norm with the shifted coordinate:

$$
D=\alpha d_2+(1-\alpha)z_1.
$$


Pixel coordinates then follow from the focal scales and principal point:

$$
u=f_x x/D+c_x, \qquad v=f_y y/D+c_y.
$$


`fx` and `fy` scale normalized coordinates into pixels; `cx` and `cy` place the principal point. A point must satisfy both the angular condition and the numerical denominator check before its returned pixel is used. The [Double Sphere walkthrough](../learn/02_double_sphere_model.md) evaluates these quantities for one bundled observation.

## Check all inverse-domain conditions

Unprojection first normalizes the pixel:

$$
m_x=(u-c_x)/f_x, \qquad m_y=(v-c_y)/f_y.
$$


The squared normalized radius is `r² = mx² + my²`. One square-root condition is

$$
s=1-(2\alpha-1)r^2 \ge 0.
$$


For `alpha > 0.5`, this gives an upper bound on `r²`; for `alpha <= 0.5`, this particular condition imposes no finite radial bound. It is not the only inverse-domain check.

DS-MSP also checks that the inverse denominator exceeds `1e-9` and that the second square-root argument is nonnegative. All three checks contribute to the returned validity mask. Invalid rays are zeroed by the implementation; downstream code must still apply the mask.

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


The ray is proportional to `(k mx, k my, k mz - xi)` and is normalized to unit length. The implementation clamps intermediate values to avoid numerical exceptions, but those clamps do not make an invalid input valid. At `alpha=1` and `s=0`, the inverse denominator vanishes; the denominator check rejects that boundary.

The rig optimizer's configured bounds include `alpha` in `[0,1]` and `xi` in `[-1,1]`. Bounds on parameters do not replace the per-point domain checks, and they should not be read as a proof about every possible parameter choice outside those bounds.

</details>

## Choose a finite output view

A pinhole divides by its forward coordinate. At 90° from its optical axis, that coordinate is zero, so a finite pinhole image cannot include the entire angular domain of a model that extends beyond the forward hemisphere.

DS-MSP's `balance` setting changes the virtual pinhole focal scale. `balance=0` favors a wider view and may leave unmapped borders; `balance=1` favors a tighter crop. Black borders are a consequence of a particular output mapping and coverage, not a requirement for every rectified image.

The [rectification experiment](../learn/03_projection_validity.md#compare-rectification-crops) shows the trade-off on a bundled image. For wider representations, use [spherical or cylindrical charts](../learn/spherical_and_cylindrical_reprojection.md). For geometry that already accepts bearings, keep the rays directly and avoid resampling the image.
