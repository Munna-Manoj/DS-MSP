---
description: "Map a fisheye image into spherical, cylindrical, and pinhole coordinates while checking ray consistency and chart coverage."
---

# Reproject an image onto a sphere or cylinder

Represent a calibrated fisheye image in spherical, cylindrical or pinhole coordinates while keeping track of the same viewing rays. Use this lesson when a pinhole crop removes directions your application needs.

<figure markdown="span">
![The same camera data represented in different image charts. Each chart assigns pixel coordinates to viewing directions and has its own coverage limits.](../assets/learn/sphere_cylinder_pinhole_morph.gif)
<figcaption>The same camera data represented in different image charts. Each chart assigns pixel coordinates to viewing directions and has its own coverage limits.</figcaption>
</figure>

## Before you start

Read [pixels and rays](01_fisheye_and_camera_models.md) and [projection validity](03_projection_validity.md). Use a [repository checkout](README.md#setup-once) with DS-MSP installed and run commands from its root.

The example uses `test_config.json`, `anns.json` and the images bundled in `assets/`. Run `python examples/08_reproject_sphere_cylinder.py`; no TUM-VI download or `[calib]` extra is needed.

## 1. A camera is a bijection between rays and pixels

A central camera models viewing rays through one optical centre. Within a valid, invertible domain, projection maps a ray direction to a pixel and unprojection maps the pixel back to that direction. The ray directions occupy part of the unit sphere $S^2$; the usable image also depends on sensor bounds and coverage.

A pinhole (gnomonic) projection divides by the forward coordinate. Its radial coordinate grows without bound as the ray approaches 90° from the optical axis:

$$\tan\theta \to \infty$$

This limit belongs to the pinhole mapping, not to flat sensors in general: a fisheye uses a different mapping onto its flat image. Spherical and cylindrical charts assign other coordinates to the viewing rays, with their own seams, singularities, and coverage limits. Changing charts does not add scene information or recover depth.

Throughout, the ray convention matches the library: x right, y down, z forward, and
`DoubleSphereCamera.project([x, y, z]) → (pixels, valid)`. Every ray has two angles:

$$\underbrace{\lambda = \operatorname{atan2}(x,\, z)}_{\text{azimuth (longitude)}}
\qquad
\underbrace{\psi = \operatorname{atan2}\!\big(-y,\, \sqrt{x^2+z^2}\big)}_{\text{elevation (latitude)}}$$

with the inverse

$$(x, y, z) = (\cos\psi \sin\lambda,\; -\sin\psi,\; \cos\psi \cos\lambda)$$

## 2. Three charts, three sets of intrinsics

Each representation is a different rule for turning a ray's two angles into a pixel.

All three have honest *intrinsics* — a focal-like scale $f$ (pixels per radian, or per unit)
and a centre $(c_x, c_y)$.

Here are the forward laws (ray → pixel); the inverse laws (pixel → ray) follow in the breakout
just below:

| Chart | Column law (azimuth) | Row law (elevation) | Valid range |
|-------|----------------------|---------------------|-------------|
| Sphere (equirectangular) | $u = c_x + f\,\lambda$ | $v = c_y - f\,\psi$ | full $S^2$ |
| Cylinder | $u = c_x + f\,\lambda$ | $v = c_y - f\,\tan\psi$ | $\lvert\psi\rvert<90°$ |
| Pinhole (gnomonic) | $u = c_x + f_p\,\dfrac{x}{z}$ | $v = c_y + f_p\,\dfrac{y}{z}$ | $z>0$ |

Inverse laws (pixel → ray). Each forward law inverts as follows.

Sphere:

$$\lambda = \frac{u-c_x}{f}$$
$$\psi = \frac{c_y-v}{f}$$

Cylinder:

$$\lambda = \frac{u-c_x}{f}$$
$$\psi = \arctan\!\frac{c_y-v}{f}$$

Pinhole — the pixel already *is* a ray:

$$\big(\tfrac{u-c_x}{f_p},\,\tfrac{v-c_y}{f_p},\,1\big)$$

Two things to notice here:

1. Sphere and cylinder share the column law exactly. Both store azimuth linearly:

    $$u = c_x + f\lambda$$

    They differ in one place only — the row. The sphere is linear in the elevation angle
    $\psi$; the cylinder is linear in $\tan\psi$ (the height where the ray pierces a unit
    cylinder).

    So *the cylinder is the sphere with a vertical $\tan$ warp* — same azimuth, re-spaced rows.

2. The pinhole bends both axes through $\tan$. Using the angles:

    $$x/z = \tan\lambda$$
    $$y/z = -\tan\psi/\cos\lambda$$

    The vertical *couples* to azimuth (that $1/\cos\lambda$) — which is why straight world
    lines stay straight in a pinhole but the periphery balloons, and why it dies at $z=0$
    ($\lambda$ or $\psi \to 90°$).

## 3. The maps that move a pixel between charts

To convert a pixel from one chart to another you do the obvious thing: unproject to a ray in
the source chart, project with the target chart.

Composing the table above gives closed forms. With sphere and cylinder sharing $(f, c_x, c_y)$:

Sphere ↔ cylinder — columns are untouched, only the row warps:

$$u_c = u_s, \qquad v_c = c_y - f\,\tan\!\Big(\frac{c_y - v_s}{f}\Big)$$
$$u_s = u_c, \qquad v_s = c_y - f\,\arctan\!\Big(\frac{c_y - v_c}{f}\Big)$$

Sphere → pinhole — go via the ray (valid only on the front hemisphere $z>0$):

$$\lambda=\tfrac{u_s-c_x}{f},\ \psi=\tfrac{c_y-v_s}{f}
\ \Rightarrow\ (x,y,z)=(\cos\psi\sin\lambda,-\sin\psi,\cos\psi\cos\lambda)
\ \Rightarrow\ u_p=c_x^p+f_p\tfrac{x}{z},\ v_p=c_y^p+f_p\tfrac{y}{z}$$

Pinhole → sphere — the easiest inverse, since a pinhole pixel *is* a ray:

$$(x,y,z)=\Big(\tfrac{u_p-c_x^p}{f_p},\,\tfrac{v_p-c_y^p}{f_p},\,1\Big)
\ \Rightarrow\ \lambda=\operatorname{atan2}(x,z),\ \psi=\operatorname{atan2}(-y,\sqrt{x^2+z^2})
\ \Rightarrow\ u_s=c_x+f\lambda,\ v_s=c_y-f\psi$$

Cylinder ↔ pinhole is the same idea (compose cylinder-inverse with pinhole-forward). These are
the functions `sphere_pix_to_ray`, `cylinder_pix_to_ray`, `ray_to_sphere_pix`,
`ray_to_cylinder_pix` in [`examples/08_reproject_sphere_cylinder.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/examples/08_reproject_sphere_cylinder.py#L66-L94).

### The number that proves they're inverses, not approximations

Round-trip a 200×120 grid of pixels through the composed maps and back — same formulas as
the table above, as real code.

The script below runs both round trips: `sphere → cylinder → sphere`, and `sphere → pinhole →
sphere` restricted to the front hemisphere where the pinhole chart is even defined:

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

Resampling the bundled fisheye through each chart (every sample taken from the real
`DoubleSphereCamera.project`) gives three genuine images:

| Sphere (equirectangular) | Cylinder | Pinhole (gnomonic) |
|---|---|---|
| ![sphere](../assets/learn/reproj_sphere.png) | ![cylinder](../assets/learn/reproj_cylinder.png) | ![pinhole](../assets/learn/reproj_pinhole.png) |
| widest; world verticals bow | verticals stay straight; height compressed | lines stay straight; periphery blows up, poles fall off the frame |

And the morph — *moving from one to another* by blending the per-pixel ray and re-projecting,
so the endpoints are the exact charts above (asserted to float precision in the render):

![sphere → cylinder → pinhole morph](../assets/learn/sphere_cylinder_pinhole_morph.gif)

Watch the azimuth (horizontal) stay fixed from sphere to cylinder — only the rows slide as
elevation re-spaces through $\tan$.

Then both axes bend through $\tan$ into the pinhole, and the top/bottom punch out to black: the
>90° cone has nowhere to land on a flat plane (the [Chapter 3](03_projection_validity.md)
story, seen from the other side).

## 5. Check the annotated board corners

The bundled fisheye has 30 annotated checkerboard corners in `anns.json`. Use these pixels to inspect chart conversion separately from image appearance.

We push each raw corner through the conversion math, `raw pixel → DS-unproject → ray → chart
pixel`, and draw it on each representation.

If the maps are right, every dot must land exactly on the checkerboard corner you can see
in that image — even though the board is shaped completely differently in each chart.

The green grid connects the corners so you can watch the board bend while the dots stay put:

| Raw fisheye | Pinhole (gnomonic) |
|---|---|
| ![raw corners](../assets/learn/corners_raw.png) | ![pinhole corners](../assets/learn/corners_pinhole.png) |
| Sphere (equirectangular) | Cylinder |
| ![sphere corners](../assets/learn/corners_sphere.png) | ![cylinder corners](../assets/learn/corners_cylinder.png) |

The board bows in the sphere, straightens to a perfect rectilinear grid in the pinhole, and
keeps its verticals straight in the cylinder — yet not one corner leaves its checkerboard
intersection. That is the conversion math working, made visible.

### The numbers behind the pictures

Round-trip every corner all the way back —
`raw → ray → chart pixel → ray → raw` — and measure how far it lands from where it started
(`python examples/08_reproject_sphere_cylinder.py` prints this table):

| Representation | Mean round-trip error | Max | Corners checked |
|---|---:|---:|---:|
| Sphere (equirectangular) | 7.5e-14 px | 2.3e-13 px | 30 / 30 |
| Cylinder | 7.0e-14 px | 2.3e-13 px | 30 / 30 |
| Pinhole (gnomonic) | 7.4e-14 px | 1.6e-13 px | 30 / 30 |

1e-13 px is float64 round-off: a corner detected in the fisheye returns to within an atom's
width of itself after a full trip through *any* representation.

The table reports coordinate consistency for these 30 corners. The resampled images can still lose detail through interpolation or cropping; coordinate round trips do not measure that loss.

## 6. Use reprojected images for geometry

Recover the corresponding unit rays before applying ray-based geometry. A chart changes the pixel labels and may restrict which directions remain available.

### Ray-based geometry transfers unchanged

Because every chart is just a relabelling of the *same rays*, anything ray-based is
representation-agnostic and transfers directly:

- [Epipolar geometry](08_two_view_geometry_on_rays.md) still holds on
  <abbr title="A unit-length direction vector — magnitude carries no information, only direction.">bearing vectors</abbr>:

    $$\mathbf{x}_2^\top E\,\mathbf{x}_1 = 0$$

    On the sphere image an epipolar *line* becomes an epipolar *great circle*.

- Triangulation, PnP, bundle adjustment operate on rays, so they don't care whether you
  stored the measurement as a sphere, cylinder, or pinhole pixel. Spherical
  <abbr title="Structure from Motion">SfM</abbr> and spherical stereo are standard for exactly
  this reason.
- A landmark drawn "on the sphere" is literally its bearing vector — the honest geometric
  thing a fisheye measures.

### The cylinder's blind spot

The cylindrical chart still represents rays from the same optical centre. Its vertical coordinate uses a $\tan$ map
that cannot represent the poles ($\pm 90°$ elevation sit at infinity). Running
`examples/08_reproject_sphere_cylinder.py` prints the gap for one panorama height:

<div class="termy">

```console
$ python examples/08_reproject_sphere_cylinder.py
Same image height, different elevation reach (top row of the panorama):
  sphere row 0   reaches elevation  62.7 deg
  cylinder row 0 reaches elevation  47.6 deg (tan compresses it; the poles sit at infinity)
---> 100%
```

</div>

A cylinder is fine for horizon-band work — panoramas, road scenes. The sphere has no such
hole, though: it's the complete central model, which is the whole reason your Double Sphere
camera carries a sphere inside it.

Don't triangulate near the caps. A cylinder silently drops the polar cone. Don't run full-sphere triangulation near its
caps — the elevation gap measured above (47.6° vs. 62.7°) means points near the poles
aren't representable in that chart.

One trap worth repeating. None of these charts *give* you intrinsics for free.

The equirectangular image is `fisheye pixel → DS-unproject → ray → sphere pixel`. The hard
part, the calibration that produced `ξ, α, f, c`, happens upstream, and the sphere just
inherits it. A representation is only as correct as the calibration it was warped from.

---

*Generated by a checked-in script:
the morph's endpoint frames are asserted equal to the true single-model reprojections, so the
animation can't drift from the library's geometry.*
