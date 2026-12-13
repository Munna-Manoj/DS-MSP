---
description: "Map a fisheye image into spherical, cylindrical, and pinhole coordinates while checking ray consistency and chart coverage."
---

# Reproject an image onto a sphere or cylinder

A pinhole crop can cut off a board near the edge of a fisheye photograph. How much of the board can you keep by mapping the same viewing rays onto a sphere or cylinder?

Select a corner in the source photo. Switch between **Cylinder** and **Sphere**. The corner stays in the same column, but the spacing between rows changes. Now try **Pinhole plane** and adjust the balance. Watch the gold ray and the 3D board stay fixed as the output image changes.

<div data-optics="ray" hidden></div>
<div data-board-lab="cylinder"></div>

The pink point tests a different distance on the same ray. The floor grid is spaced at 20 cm. The surface carrying the image is a drawing of directions. Its radius gives no information about the distance to the wall.

## Prepare the image-chart example { #before-you-start }

Read [pixels and rays](01_fisheye_and_camera_models.md) and [projection validity](03_projection_validity.md). Use a [repository checkout](README.md#setup-once) with DS-MSP installed and run commands from its root.

Run the example from the repository root. The photos, annotations and calibration are bundled.

~~~bash
python examples/08_reproject_sphere_cylinder.py
~~~

<span id="1-a-camera-is-a-bijection-between-rays-and-pixels"></span>

## 1. Relate rays to image coordinates

Imagine looking straight ahead, then turning to face the selected corner. The horizontal turn from forward is **azimuth**, denoted by lambda and positive to the right. The upward tilt from the horizontal is **elevation**, denoted by psi. Both angles use radians.

The camera axes point right, down and forward in that order. Because the camera’s y axis points down, the elevation calculation reverses its sign.

$$
\begin{aligned}
\lambda &= \operatorname{atan2}(x,z) \\
\psi &= \operatorname{atan2}(-y,\sqrt{x^2+z^2})
\end{aligned}
$$

Azimuth is undefined at the poles. Elsewhere the two angles give the unit direction below.

$$
(x, y, z) = (\cos\psi \sin\lambda,\; -\sin\psi,\; \cos\psi \cos\lambda)
$$


## 2. Three charts, three sets of intrinsics

A **chart** is a rule for assigning image coordinates to directions. The sphere and cylinder share a horizontal rule. To see where they differ, follow a corner above the center of the image.

Use u for column and v for row. The center coordinates carry subscripts x and y. The sphere and cylinder share a scale f. The pinhole has its own focal length in pixels.

### Sphere

In the spherical image, equal changes in either angle give equal pixel steps along the corresponding axis. An upward tilt moves the corner to a smaller row number. The first line maps angles to pixels. The second recovers the angles.

$$
\begin{aligned}
u &= c_x+f\lambda & v &= c_y-f\psi \\
\lambda &= (u-c_x)/f & \psi &= (c_y-v)/f
\end{aligned}
$$

### Cylinder

The cylinder uses the same column. Imagine following the ray outward until it hits a vertical cylinder of radius one. The height of that intersection is the tangent of elevation. As you look farther up or down, equal changes in elevation cover more rows. Use the arctangent to reverse the mapping.

$$
\begin{aligned}
u &= c_x+f\lambda & v &= c_y-f\tan\psi \\
\lambda &= (u-c_x)/f & \psi &= \arctan((c_y-v)/f)
\end{aligned}
$$

### Pinhole

Intersect a forward ray with a plane one unit ahead. Dividing by its forward component gives the horizontal and vertical offsets on that plane. Both offsets grow near the horizon.

$$
\begin{aligned}
u &= c_x+f_p\,x/z \\
v &= c_y+f_p\,y/z
\end{aligned}
$$

For the inverse, subtract the principal point and divide by focal length. Normalize this vector if you need a unit bearing.

$$
\mathbf a=\big((u-c_x)/f_p,\ (v-c_y)/f_p,\ 1\big)
$$

## 3. The maps that move a pixel between charts

Unproject in the starting chart, then project in the destination. For the same center and scale, subscript s denotes the sphere and c the cylinder.

The two images assign the same column to a ray. To find its new row, recover the elevation from its spherical row and apply the cylinder’s tangent rule.

$$
u_c = u_s, \qquad v_c = c_y - f\,\tan\!\Big(\frac{c_y - v_s}{f}\Big)
$$

$$
u_s = u_c, \qquad v_s = c_y - f\,\arctan\!\Big(\frac{c_y - v_c}{f}\Big)
$$


For a pinhole destination, recover the unit direction from the angles first. Check that it points forward before dividing. To go back, use the pinhole inverse above and recover both angles from the resulting direction. See the [implementation of the chart maps](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/08_reproject_sphere_cylinder.py#L66-L94).

<span id="the-number-that-proves-theyre-inverses-not-approximations"></span>

### Check numerical round trips

The program maps a grid of 200 by 120 pixels from sphere to cylinder and back. It repeats the test for a pinhole, restricting the input to the front hemisphere.

{* docs_src/learn/spherical_and_cylindrical_reprojection/roundtrip_maps.py hl[55,63] *}

<div class="termy">

```console
$ python3 -m docs_src.learn.spherical_and_cylindrical_reprojection.roundtrip_maps
sphere -> cylinder -> sphere: max residual = 1.71e-13 px
sphere -> pinhole  -> sphere: max residual = 1.61e-13 px   (front hemisphere only)
---> 100%
```

</div>

The recorded residuals are near float64 round-off (~1e-13 px) on the sampled valid inputs. This checks numerical consistency of the forward and inverse maps. It does not prove correctness over every input or measure the interpolation error introduced when resampling image intensities. Final digits can vary with the grid and virtual-camera settings.

## 4. The same fisheye, stored three ways

Compare the desk edge and the vertical lines in the same photograph.

| Sphere (equirectangular) | Cylinder | Pinhole (gnomonic) |
|---|---|---|
| ![sphere](../assets/learn/reproj_sphere.png) | ![cylinder](../assets/learn/reproj_cylinder.png) | ![pinhole](../assets/learn/reproj_pinhole.png) |
| wide angular coverage; vertical lines may curve | vertical world lines stay vertical when aligned with the cylinder axis | straight lines remain straight; the periphery stretches |

<button type="button" data-view-mode="sphere">Compare the measured corner in each chart</button>

The pinhole view loses rays at or beyond a right angle from its forward axis. A finite raster can lose other directions sooner. Follow the [validity checks](03_projection_validity.md) to separate these cases.

## 5. Check the annotated board corners

Unproject the 30 annotated corners, then project each bearing into the destination. The green grid connects the resulting pixels. Check whether they line up with the resampled board.

| Raw fisheye | Pinhole (gnomonic) |
|---|---|
| ![raw corners](../assets/learn/corners_raw.png) | ![pinhole corners](../assets/learn/corners_pinhole.png) |
| Sphere (equirectangular) | Cylinder |
| ![sphere corners](../assets/learn/corners_sphere.png) | ![cylinder corners](../assets/learn/corners_cylinder.png) |

The overlay is a visual consistency check. For a numerical check, compare the coordinates after mapping them back to the original image.

### The numbers behind the pictures

The example maps each annotation into a chart and back to the source photograph. These errors measure the change in pixel address.

| Representation | Mean round-trip error | Max | Corners checked |
|---|---:|---:|---:|
| Sphere (equirectangular) | 7.5e-14 px | 2.3e-13 px | 30 / 30 |
| Cylinder | 7.0e-14 px | 2.3e-13 px | 30 / 30 |
| Pinhole (gnomonic) | 7.4e-14 px | 1.6e-13 px | 30 / 30 |

The table reports coordinate consistency for these 30 corners. The resampled images can still lose detail through interpolation or cropping; coordinate round trips do not measure that loss.

## 6. Use reprojected images for geometry

Recover the corresponding unit rays before applying ray-based geometry. A chart changes the pixel labels and may restrict which directions remain available.

### Ray-based geometry transfers unchanged

The [two-view constraint](08_two_view_geometry_on_rays.md) uses the bearings expressed in the correct camera frames. A plane through the camera center intersects the unit sphere in a great circle. The same locus can curve in the flattened image.

Triangulation can reuse the recovered bearings. A fit that minimizes pixel errors also depends on the chart’s local scale. Transform the measurement uncertainty or evaluate residuals in the original capture before comparing fits.

### The cylinder's blind spot

At the poles the cylinder would need infinite height. Compare the top row for a fixed panorama size.

<div class="termy">

```console
$ python examples/08_reproject_sphere_cylinder.py
Same image height, different elevation reach (top row of the panorama):
  sphere row 0   reaches elevation  62.7 deg
  cylinder row 0 reaches elevation  47.6 deg (tan compresses it; the poles sit at infinity)
---> 100%
```

</div>

A finite cylindrical image covers a limited elevation band. Triangulate only observations represented by the chosen image and valid in the source calibration. Equirectangular coordinates can cover the full sphere, but retain a longitude seam and non-unique coordinates at the poles.

A calibration error follows the ray into every output. If a measured corner lands in the wrong place in several views, check the source lens and resolution before changing the output chart.

Continue with [two-view geometry](08_two_view_geometry_on_rays.md) to use the recovered rays for motion estimation.
