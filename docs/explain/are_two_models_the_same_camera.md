---
description: "Compare different camera models through their predicted rays and pixels, accounting for focal conventions and sampled coverage."
---

# Are two different camera models the *same camera*?

Two calibrations of the same TUM-VI fisheye lens report horizontal focal scales nearly 58 pixels apart. To see how closely Kannala–Brandt (KB) and Double Sphere (DS) agree, compare where each model places the same viewing directions.

<details class="field-guide" markdown="1">
<summary>Can small parameter differences have unequal effects?</summary>

Choose one lens setting and vary it while the viewing directions stay fixed. Look at the size of the pixel shifts near the center and edge. The simulation illustrates what to measure when comparing two fitted models.

<div data-field="lens"></div>

</details>

![Left: the two radial profiles lie on top of each other. Right: the distance between the two projections stays under 0.03 px out to 75 degrees](../assets/guide/two-models-curve.webp){ .shot }

The left plot compares how far the projected pixels land from the center. The lines almost overlap. The right plot shows their separation on a finer scale. Look at the change between 75° and 90°.

To reproduce the comparison, complete the [source and TUM-VI setup](../learn/README.md#setup-once) and run the following command from the repository root. The example selects every sixth frame. The values below come from a 73-frame run with OpenCV 5.0.0. Detection and fitting can vary across versions.

~~~bash
python examples/05_model_equivalence.py
~~~

The program fits both models to the same detected corners using the [capstone procedure](../learn/capstone_calibrating_a_real_camera.md). Compare the first two rows of the table. The horizontal and vertical scales differ substantially, while the two principal points almost coincide.

| Parameter | Kannala–Brandt | Double Sphere |
|---|---|---|
| Horizontal and vertical scales (pixels) | 190.994, 190.978 | 248.793, 248.772 |
| Principal point (pixels) | 254.956, 256.841 | 254.952, 256.842 |
| Shape | Four angle coefficients (0.00664, −0.00512, 0.00179, −0.00060) | Axial shift 0.3022, blend weight 0.7193 |

The focal parameters use different conventions. To compare the models in common units, ask how many pixels a projected point moves when its viewing angle changes by a small amount.

## 1. Compare the radial profiles

Imagine following a point as it moves to the right of the camera’s forward axis. For each model, measure from its own principal point, where that axis meets the image. Both calibrations have nearly equal horizontal and vertical scales, so a horizontal slice gives a useful first comparison.

Measure the angle from the optical axis in radians and the distance from the principal point in pixels. The **radial profile** tells you where that direction lands.

$$
\theta\longmapsto r(\theta)
$$

A match near the center says little about the rim. Check both the initial slope and the separation of the curves across the observed angles.

<span id="2-the-focal-mystery-solved-fx-is-model-relative"></span>

## 2. Compare focal scales near the optical axis

Near the optical axis, the slope of the radial profile tells you how many pixels the prediction moves per radian of rotation. That slope is the **paraxial focal length**.

$$
f_{\mathrm{eff}}=\left.\frac{dr}{d\theta}\right|_{\theta=0}
$$

Multiply that slope by a small angle to predict the pixel radius.

$$
r(\theta)\approx f_{\mathrm{eff}}\,\theta
$$

### Kannala–Brandt uses the stored horizontal focal scale

Kannala-Brandt defines the profile directly as a polynomial in the angle:

$$
r(\theta) = f_{KB} \left(\theta + k_1\theta^3 + k_2\theta^5 + k_3\theta^7 + k_4\theta^9\right)
$$

At zero angle, every higher-order term in the derivative vanishes.

$$
\left.\frac{dr}{d\theta}\right|_0 = f_{KB}
$$

### Double Sphere includes the axial shift

Use a horizontal unit ray in the [Double Sphere projection](../learn/02_double_sphere_model.md).

$$
\mathbf{f}=(\sin\theta,0,\cos\theta)^\top
$$

Its unit length simplifies the [first axial shift](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/models/ds_math.py#L20-L51).

$$
z_1 = \cos\theta + \xi
$$

$$
d_2 = \sqrt{\sin^2\theta + (\cos\theta+\xi)^2} = \sqrt{1 + 2\xi\cos\theta + \xi^2}
$$

$$
\mathrm{den} = \alpha\, d_2 + (1-\alpha)\, z_1
$$

$$
r(\theta) = f_{DS} \cdot \frac{\sin\theta}{\mathrm{den}}
$$

Take the limit near the optical axis. The last equality uses the following assumption about the axial shift.

$$
\xi>-1
$$

$$
d_2 \to \sqrt{1 + 2\xi + \xi^2} = \sqrt{(1+\xi)^2} = 1 + \xi
$$

$$
\mathrm{den} \to \alpha(1+\xi) + (1-\alpha)(1+\xi) = 1 + \xi
$$

$$
r(\theta) \to f_{DS}\, \frac{\theta}{1+\xi}
$$

$$
\left.\frac{dr}{d\theta}\right|_0 = \frac{f_{DS}}{1+\xi}
$$

Keep each model’s stored focal parameter when constructing the camera. Use the slope above only for comparison.

First check the formula on a different camera bundled with DS-MSP. The program projects a ray just off the axis and divides its image radius by the small change in angle. The result agrees with the formula to within 1.56 billionths of a pixel per radian.

{* docs_src/explain/are_two_models_the_same_camera/paraxial_focal_check.py *}

<div class="termy">

```console
$ python -m docs_src.explain.are_two_models_the_same_camera.paraxial_focal_check
fx=711.5745  xi=0.1832
closed form   fx/(1+xi)        = 601.392276
finite diff   radius(h)/h      = 601.392276   (h=1e-05 rad)
difference                     = 1.56e-09 px
```

</div>

Now return to the TUM-VI fits. The program computes the slopes using the unrounded lens parameters.

| Model | Slope near the axis (pixels per radian) |
|---|---|
| KB | 190.994 |
| DS | 191.049 |

The recorded paraxial scales differ by about 0.055 pixels per radian, or 0.03%.

## 3. Compare the predictions across the image { #3-do-the-full-maps-agree-measured-across-the-field }

Projection asks where the same direction lands in each image. Unprojection asks which direction each model assigns to the same pixel. The following excerpt from the [complete comparison](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/05_model_equivalence.py) uses the two fitted cameras and the image dimensions created earlier in that program.

```python
import numpy as np

# kb, ds: KannalaBrandtModel / DoubleSphereModel, both calibrated on the same corners
# W, H: the frame resolution

# PROJECT — pixel distance between the two images of the same ray, at each field angle
for deg in [0, 15, 30, 45, 60, 75, 90]:
    th = np.deg2rad(deg)
    phis = np.linspace(0, 2 * np.pi, 60, endpoint=False)          # sweep azimuth at this angle
    dirs = np.stack([np.sin(th) * np.cos(phis), np.sin(th) * np.sin(phis),
                     np.cos(th) * np.ones_like(phis)], axis=1)    # (60, 3) unit rays
    ukb, vk = kb.project(dirs)
    uds, vd = ds.project(dirs)
    ok = vk & vd
    d = np.linalg.norm(ukb[ok] - uds[ok], axis=1)                 # per-ray pixel gap

# UNPROJECT — angle between the KB-ray and DS-ray, over a grid of pixels
ys, xs = np.mgrid[8:H:16, 8:W:16]                                  # every 16th pixel
px = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(float)     # (N, 2) pixel grid
rk, ok1 = kb.unproject(px)
rd, ok2 = ds.unproject(px)
ok = ok1 & ok2
ang = np.rad2deg(np.arccos(np.clip(np.sum(rk[ok] * rd[ok], axis=1), -1, 1)))
```

<div class="termy">

```console
$ python examples/05_model_equivalence.py --stride 6
Calibrating KB and DS on the same 73 frames of corners ...
  KB: KannalaBrandtModel(fx=190.994, fy=190.978, cx=254.956, cy=256.841, k=[0.00664, -0.00512, 0.00179, -0.00060])
  DS: DoubleSphereModel(fx=248.793, fy=248.772, cx=254.952, cy=256.842, xi=0.3022, alpha=0.7193)
...
  PROJECT — pixel distance between the two images of the same ray:
     θ(deg)     mean Δpx     max Δpx
          0       0.0049       0.0049
         15       0.0106       0.0150
         30       0.0075       0.0116
         45       0.0100       0.0143
         60       0.0183       0.0229
         75       0.0051       0.0071
         90       0.4748       0.4799

  UNPROJECT — angle between KB-ray and DS-ray over 1020 pixels:
     median=0.0036°   mean=0.0615°   max=3.1303°

```

</div>

At each sampled angle through 75° the largest pixel gap is below 0.03 pixels. At 90° the largest gap rises to about 0.48 pixels. To interpret the change, check how far the board reached in the photographs.

The reverse test gives a different measurement. Of the 1,020 sampled pixels, half produce directions within 0.0036° of each other. The largest disagreement reaches 3.1303°. A tracker near the edge may care more about that maximum than the median.

## 4. Why the models disagree more at 90° { #4-why-the-rim-diverges-and-why-its-not-a-contradiction }

Measure the angle of each detected corner from the optical axis. The last section of the program reports the median, the 95th percentile and the largest angle.

<div class="termy">

```console
$ python examples/05_model_equivalence.py --stride 6 2>/dev/null | grep "field angle"
  field angle of detected corners: median=41.8°  p95=70.2°  max=86.4°
```

</div>

The largest measured corner angle was 86.4°, and 95% of detections lay within 70.2°. At 90°, both models extrapolate. KB extends a polynomial in angle while DS extends its two-sphere projection. Both can fit the measured corners closely yet predict different pixels beyond them.

If the application uses that outer region, photograph the board there and check the predictions on a separate set of images.

<span id="verdict"></span>

## What the comparison establishes

Each model returns its own sampled pixels to within about 10⁻¹³ pixels after unprojection and projection. That round trip checks the model’s internal consistency. It cannot tell you whether the other model agrees, or how accurately either model describes the physical lens.

For a conversion decision, report the pixel and angular errors over the region the application uses. Compare each with its own tolerance.

## Compare another focal scale or angular range { #try-it-yourself }

1. Compute the vertical slope by dividing the DS vertical scale by one plus the axial shift. Compare it with the KB vertical scale.
2. Restrict the projection comparison to 55° from the axis. Record the largest sampled pixel gap. How much does it change if you include the 90° sample?
3. Repeat the comparison with every second frame. Check whether the extra frames add any corners beyond 86.4° before attributing a change in agreement to wider coverage.

**Next:** if two models can describe the same camera, choosing one is a measurable question. See
[Is this model right for my lens?](choosing_a_camera_model.md) and the worked
[EUCM⁺ vs DS⁺ vs KB case study (historical)](case_study_eucmplus_dsplus_kb.md).

**Back to:** the [capstone](../learn/capstone_calibrating_a_real_camera.md), or the
[robust-loss deep-dive](../learn/robust_losses_and_evaluation.md).
