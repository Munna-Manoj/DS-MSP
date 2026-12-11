---
description: "Create a camera model, project three points into pixels, and recover their viewing directions with a complete Python example."
---

# First steps

Create a camera model, project three 3D points into pixels, and recover their viewing directions. This example uses chosen parameters, not a calibration of a physical camera.

Complete [Install DS-MSP](install.md) first. You need NumPy arrays, but no photos or dataset.

## Create a small program

Save this complete program as `first_steps.py`. The highlighted lines are the two operations to follow: `project()` maps points to pixels, and `unproject()` maps pixels to unit ray directions.

{* docs_src/learn/first_steps/tutorial_py310.py hl[10,11] title["first_steps.py"] *}

The points are expressed in the camera's coordinate system, in metres. The first point is two metres along the forward axis. The next two move one metre to the right and down, respectively.

```mermaid
flowchart LR
    A["3D point in the camera frame"] -->|project| B["Pixel: u, v"]
    B -->|unproject| C["Unit ray: direction only"]
```

A pixel identifies a direction. It does not tell you how far along that direction the point lies. That is why the program compares normalized directions rather than expecting `unproject()` to recover the original distance.

## Run the projection program { #run-it }

<div class="termy">

```console
$ python first_steps.py
valid: [True, True, True]
pixels: [[320.0, 240.0], [427.93, 240.0], [320.0, 347.93]]
unit rays: [[0.0, 0.0, 1.0], [0.447, 0.0, 0.894], [0.0, 0.447, 0.894]]
directions match: True
```

</div>

The central point lands at `[320, 240]`, the principal point chosen in the model. Moving right increases the first pixel coordinate; moving down increases the second.

`directions match: True` confirms that the returned unit rays agree with the directions of these three input points within NumPy's comparison tolerance.

## Read the returned arrays

Both operations return an array of values and a Boolean validity mask. Keep those two results together.

| Name | Shape in this example | Meaning |
|---|---|---|
| `points` | `(3, 3)` | Three camera-frame points: x, y, z |
| `pixels` | `(3, 2)` | Three image positions: u, v, in pixels |
| `valid` | `(3,)` | Whether each projection can be used |
| `rays` | `(3, 3)` | A unit direction for each selected pixel |
| `ray_valid` | `(3,)` | Whether each selected pixel can be unprojected |

The [camera contract](../reference/core.md) defines these shapes and coordinate conventions. The [Double Sphere reference](../reference/models.md) describes the model parameters.

## Try one change

Change the first point from `[0., 0., 2.]` to `[0., 0., 4.]` and run the program again. Its pixel and unit ray should stay the same: you moved the point farther along the same viewing direction.

This calculation checks the model's forward and inverse maps. It does not check whether its chosen parameters fit a real lens; that requires calibration observations.

<span id="next"></span>

## Handle invalid projections next

[Work with valid pixels](validity-masks.md): handle a point that the model cannot project.
