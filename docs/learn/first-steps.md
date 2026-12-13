---
description: "Create a camera model, project three points into pixels, and recover their viewing directions with a complete Python example."
---

# First steps

How much of a 3D point can you recover from one pixel? Project three points through a camera with known parameters, then use Python to recover their viewing directions.

<details class="field-guide" markdown="1">
<summary>Try a measured point before the three-point exercise</summary>

Choose frame 01, corner 1. The corner lies above and left of the principal point, where the camera’s forward axis meets the image. Move along the ray and check whether the measured pixel moves.

<div data-field="sphere"></div>

</details>

Complete [Install DS-MSP](install.md) first. You need NumPy arrays, but no photos or dataset.

## Create a small program

Save the program under the filename shown below. The first highlighted line projects 3D points onto the image. The second unprojects the pixels to directions of length one.

{* docs_src/learn/first_steps/tutorial_py310.py hl[10,11] title["first_steps.py"] *}

The points are expressed in the camera's coordinate system, in metres. The first point is two metres along the forward axis. The next two move one metre to the right and down, respectively.

```mermaid
flowchart LR
    A["3D point in the camera frame"] -->|project| B["Pixel: u, v"]
    B -->|unproject| C["Unit ray: direction only"]
```

Points at different distances along a ray have the same pixel. To compare the input points with the recovered directions, the program divides each input vector by its length. This operation is called **normalization**.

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

The point straight ahead lands at column 320, row 240, the principal point chosen for this exercise. Moving right increases the column. Moving down increases the row.

The final line confirms that the three returned unit rays agree with the normalized inputs within NumPy’s comparison tolerance.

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

Move the first point from two metres to four metres along the forward axis and run the program again. Its image position and unit ray should stay the same because the direction has stayed fixed.

This calculation checks the model's forward and inverse maps. It does not check whether its chosen parameters fit a real lens; that requires calibration observations.

<span id="next"></span>

## Handle invalid projections next

[Work with valid pixels](validity-masks.md): handle a point that the model cannot project.
