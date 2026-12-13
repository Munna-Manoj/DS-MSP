---
description: Follow a real fisheye pixel into 3D, undistort a photo, build a square virtual camera from a 2D box and return a metric prediction to the source frame.
---

# From a fisheye pixel to a 3D prediction

A depth estimator expects a square pinhole image, but your fisheye camera sees the board near the edge of the photograph. How do you give the estimator the view it expects and return its prediction to the camera’s 3D coordinates?

Start with **frame 01, corner 1**. The gold ring marks a measured corner. The detail view magnifies its location. Switch frames to see what happens when the same board reaches the edge of the lens.

<div data-optics="ray"></div>

## What does one pixel tell you?

A **pixel** stores an image sample. Its position is a column and a row, starting at zero at the center of the top-left pixel. The detector estimates where two edges cross, so a corner can fall between pixel centers.

In a **central camera model**, every viewing ray starts at the camera center. Calibration tells you which image position corresponds to each direction for a specific lens and sensor. The model describes geometry and leaves out lighting, blur and exposure.

Follow the first corner using the [recorded calibration](https://github.com/Munna-Manoj/DS-MSP/blob/main/test_config.json). **Unprojection** turns its measured image position into a direction of length one. **Projection** maps a 3D point on that ray back to an image position.

The **principal point** is where the camera’s forward axis projects. Corner 1 lies to its left and above it, so the rightward and downward components of the ray are both negative.

$$
\underbrace{(593.61,\ 361.01)}_{\text{column, row in pixels}}
\quad\xrightarrow{\text{unproject}}\quad
\underbrace{(-0.5581,\ -0.2478,\ 0.7919)}_{\text{right, down, forward}}
$$

## What happens to a real photo?

Drag the 3D view to see the photograph wrapped around the camera. The gold ray passes through the selected sample. Move **Simulated range** to slide the pink point along that ray. Does the projected pixel move away from the measured pixel?

<div data-board-lab></div>

White dots mark frame origins. Red **X** points right, green **Y** down and blue **Z** forward in camera coordinates. On the board, the first two axes follow increasing column and row numbers from corner one. The third is perpendicular to the board. Grid spacing on the floor is 20 cm. Arrow lengths and the size of the textured surface are display choices. Circular insets show orientation when an origin is off screen or shared.

### Why does the pink point stay at the same pixel?

Every point along the gold ray has the same direction. Call the unit direction d and the distance from the camera center rho, measured in metres. Multiplying them gives the 3D point P. The projection function pi assigns the same pixel to every positive choice of distance.

$$
\begin{aligned}
\mathbf P(\rho) &= \rho\,\mathbf d \\
\pi(\rho\,\mathbf d) &= \pi(\mathbf d)
\end{aligned}
$$

Projection discards distance. Unprojection recovers the direction. Moving the point behind the center reverses that direction. A real surface can also hide another point farther along the ray.

### How does PnP place the board?

<button type="button" data-view-mode="sphere" data-pose>Open the board pose experiment</button>

One corner gives a direction. A board adds known distances between corners. Open **Fit the board with PnP** to see how those distances constrain the board’s location and orientation, together called its **pose**.

The measured grid has six columns and five rows spaced 20 cm apart. Its inner corners span 1 m by 0.8 m. **Perspective-n-Point** uses the known corner coordinates and all 30 observed pixels to estimate one rotation and translation for the rigid grid.

1. Choose **Offset +15 cm**. This deliberately moves the estimate right. The measured gold rays stay fixed. Red segments show spatial misses. The gold crosses and cyan rings below the scene show measured and projected pixels.
2. Choose **Initial PnP**. All measured rays point forward in these two photos. Dividing the first two components by the third supplies normalized pinhole coordinates for the initial pose solver.
3. Choose **Refined pose**. The fit minimizes squared pixel errors through the calibrated fisheye model. Compare the selected corner with the root mean square across all 30. A better overall fit can move an individual prediction farther from its observation.

Close the experiment to restore the refined pose. The board supplies a metric check for the rest of this lesson. Distances to the walls and furniture remain unknown.

### Change the image representation

<button type="button" data-view-mode="plane">Compare the original and the pinhole view</button>

Choose **Pinhole plane** and move **Balance**. Keep the same board corner selected. Its position in the new image can change even though the board stays fixed.

**Undistortion** builds a new image by finding the source sample for each output pixel. In an ideal pinhole view, straight lines in space appear straight. The fisheye records the same directions at different pixel positions.

| Change | Watch the same corner |
|---|---|
| Sphere to cylinder | The cylinder stores height along its axis. Compare the ceiling near the edge. |
| Sphere to ellipsoid | The experimental surface stretches the axes unequally. The fitted board stays rigid. |
| Pinhole plane | Move balance from zero to one. Focal length doubles. Edge rays can leave the output. |
| Virtual crop | The pinhole turns toward a source box. The output remains 512 pixels square. |

The physical scene stays fixed. Changing the **output** model changes the address of each ray. Changing the **source calibration** changes our estimate of which ray was recorded. A wrong calibration can therefore distort the recovered geometry.

### Why undistortion needs no scene depth

Call the physical frame S and the virtual frame V. Both have the same optical center. The rotation R maps source coordinates into virtual coordinates. Start at output address q. Unproject it through the chosen output model, rotate the direction back and project it through the source lens. Here U means unprojection and pi means projection.

$$
\begin{aligned}
\mathbf d_V &= U_V(\mathbf q) \\
\mathbf d_S &= R^{\mathsf T}\mathbf d_V \\
\mathbf p &= \pi_S(\mathbf d_S)
\end{aligned}
$$

Sample the photograph at the resulting fractional address using the four neighboring pixels. This **inverse mapping** visits each output pixel once. Dark gaps in the preview mark missing samples. Resampling can soften detail even when the geometry is exact.

Distance cancels because a rotation takes every point on the source ray onto the same virtual ray. For a simple straightened view, the rotation is the identity. A virtual crop also turns the axes.

$$
\pi_V\!\left(R(\rho\mathbf d_S)\right)
=\pi_V\!\left(\rho R\mathbf d_S\right)
=\pi_V\!\left(R\mathbf d_S\right)
$$

**Where this stops working.** Move the optical center sideways and nearby objects shift more than distant ones. A translation in metres now enters the projection. The unknown distance generally cannot cancel. A single remap also cannot reveal surfaces hidden in the photograph. See [stereo depth](stereo_depth.md) for the case with two centers.

## Return a prediction to the physical camera

<button type="button" data-view-mode="crop">Open the 512 × 512 virtual camera</button>

Choose **All corners**. The cyan rectangle around the measured inner corners plays the role of a detection box. That box and the camera calibration are the only inputs to the crop calculation.

Choose **Front view**. In 3D, the cyan patch shows the rays inside the box. The gold square represents the virtual sensor. On the source photo, the gold outline shows which part of the photo fills the square. Its edges can curve because the two cameras map angles to pixels differently.

Compare **Selected neighborhood** near the edge of frame 02. Then try **Edge coverage** and increase **Margin**. Watch how much of the scene fits inside the gold outline.

A rectangular resize keeps the original viewing distortion. A **virtual camera** creates a new pinhole view aimed at the target. This adapts the [MeTRAbs box-oriented crop](https://github.com/isarandi/metrabs/blob/master/metrabs_pytorch/multiperson/multiperson_model.py#L287-L319). The demo uses the Double Sphere inverse and offers three framing rules. It runs no trained pose network.

### 1. Aim the new camera

Unproject the box center to obtain the new forward axis. Use source down as a reference to keep the crop upright. The cross product gives a perpendicular direction. The unit operation divides a vector by its length.

$$
\begin{aligned}
\mathbf z &= U_S(\mathbf p_{\rm center}) \\
\mathbf x &= \operatorname{unit}\big((0,1,0)^{\mathsf T}\times\mathbf z\big) \\
\mathbf y &= \mathbf z\times\mathbf x
\end{aligned}
$$

Stack those axes as rows. Each row takes the component of the source point along a virtual axis. The **Crop** inset shows these axes separately because both cameras share an origin.

$$
R=\begin{bmatrix}\mathbf x^{\mathsf T}\\\mathbf y^{\mathsf T}\\\mathbf z^{\mathsf T}\end{bmatrix}
\qquad
\mathbf P_V=R\mathbf P_S
$$

A direction parallel to the down reference needs a different roll reference. Check the center and four side bearings. Each must be valid in the source model and face forward after rotation into the virtual frame.

### 2. Fit the box into 512 pixels

<button type="button" data-view-mode="crop" data-move>Drag a detection box across the real photo</button>

Choose **Movable square**. Keep its pixel width fixed and drag it toward the image edge. The white center steers the optical axis. The four cyan dots are the side midpoints. Their directions determine how large the object looks to the virtual camera. The demo limits movement to a supported part of these captures.

**Angular size** measures how far you must turn from the center ray to reach each side midpoint. Call the largest of those four angles theta. Divide it by the zoom of 1.1 and cap the result at 75 degrees to get the half-angle beta.

At unit forward depth, the tangent of beta is the half-width of the view. Multiply it by 1.2 for padding. The focal length converts that padded half-width to 256 pixels.

$$
\begin{aligned}
\theta &= \max_i \arccos(\mathbf z^{\mathsf T}\mathbf d_i)\\
\beta &= \min(\theta/1.1,\,75^\circ)\\
f &= \frac{256}{1.2\tan\beta}
\end{aligned}
$$

<button type="button" data-view-mode="crop" data-edge>Try a box with an invalid corner</button>

The red cross marks a box corner for which the Double Sphere model gives no viewing direction. Can you still make the crop?

Check the white center and the four cyan side midpoints. All five have valid directions. The left midpoint even points behind the physical camera, yet it faces forward in the rotated view. Those five directions are enough to aim and size the virtual camera. You can then sample its pixels directly from the fisheye photograph.

The cap limits the requested field of view. For this box the largest midpoint angle is 29.94 degrees and the virtual focal length is 414.81 pixels. Of the 262,144 output pixels, 245,729 have all four source samples for interpolation.

The angular rule controls framing. It cannot guarantee that every corner fits or recover missing source pixels. The PNG marks unsupported samples transparent. The edge coverage option requires valid boundary samples and is unavailable for this box.

**Midpoint spans** follows the [MeTRAbs sizing calculation](https://github.com/isarandi/metrabs/blob/master/metrabs_pytorch/multiperson/multiperson_model.py#L287-L316) for a square-pixel virtual camera. Divide each rotated midpoint ray by its forward component. Measure the top-to-bottom and left-to-right distances in that plane. Divide 512 by the larger distance. A box can project asymmetrically, so a corner can fall outside even if the span fits.

**Edge coverage** is a third choice. Rotate the sampled box bearings into the new frame. For each forward bearing, divide its first two components by its third. The largest absolute coordinate gives the required normalized half-width, called e below. The demo samples 64 positions per edge, so this is a sampled coverage check.

$$
e=\max_i\left\{\left|X_i/Z_i\right|,\left|Y_i/Z_i\right|\right\}
$$

Pixel centers run from 0 to 511. Their midpoint is 255.5. Reserve a fraction m of each half-width as margin. The focal length in pixels follows by making the limiting coordinate land at the remaining half-width.

$$
f=\frac{255.5(1-m)}{e}
\qquad
K_V=\begin{bmatrix}f&0&255.5\\0&f&255.5\\0&0&1\end{bmatrix}
$$

| Frame 01, all corners | Focal length | Measured corners inside |
|---|---:|---:|
| Angular size | 556.89 px | 30 of 30 |
| Midpoint spans | 608.95 px | 26 of 30 |
| Edge coverage, 15% margin | 465.34 px | 30 of 30 |

**What does 30 of 30 mean?** These are the measured checkerboard intersections. The rectangular box also contains empty space. In frame 02 the angular crop keeps all 30 intersections, yet one rectangle corner projects about 85 pixels beyond the left edge. Check the support your task requires.

Choose the rule used during training before sending a crop into a model. Fixed resolution alone does not fix the virtual field of view.

For **Edge coverage** on frame 01 with all corners and 15% margin, the normalized extent is approximately 0.46671 and the focal length is 465.34 pixels. Increasing the margin reduces focal length and includes more context. The output dimensions stay fixed.

### 3. Follow a pixel in both directions

The first line maps a source pixel p to a virtual pixel q. Unproject the source pixel, rotate its ray into the virtual frame and apply the virtual camera matrix K, which contains the focal lengths and principal point. The second line reverses those steps to locate the source sample for an output pixel. A tilde appends a final coordinate of one. The divide operation divides the first two entries by the third.

$$
\begin{aligned}
\mathbf q &= \operatorname{divide}\big(K_V R U_S(\mathbf p)\big) \\
\mathbf p &= \pi_S\big(R^{\mathsf T}K_V^{-1}\widetilde{\mathbf q}\big)
\end{aligned}
$$

With **Edge coverage** and the settings above, frame 01, corner 1 lands near column 78.89 and row 103.26. Its **fitted** position projects near column 78.70 and row 103.53. The small difference is the fit residual. The next check uses the fitted projection and its matching depth together.

### 4. Lift the prediction and rotate it back

The virtual pixel coordinates are u and v. Remove the principal point and focal scale to obtain a direction whose forward component is one.

$$
\mathbf a=K_V^{-1}\widetilde{\mathbf q}
=\begin{bmatrix}(u-255.5)/f\\(v-255.5)/f\\1\end{bmatrix}
$$

**Forward depth** measures distance along virtual Z. **Range** measures distance from the shared camera center. Both are in metres here. Use the expression matching the model output.

$$
\mathbf P_V=
\begin{cases}
Z_V\,\mathbf a & \text{forward depth} \\
\rho\,\mathbf a/\lVert\mathbf a\rVert & \text{range}
\end{cases}
$$

A model that already returns metric virtual XYZ needs only the inverse rotation. The rotation has orthonormal rows, so the transpose undoes the change of basis.

$$
\mathbf P_S=R^{\mathsf T}\mathbf P_V
=R^{\mathsf T}R\mathbf P_S
$$

A root-relative prediction still needs the root position for absolute placement. A scale-free prediction still needs metric scale. The box alone supplies neither.

<button type="button" data-view-mode="crop" data-policy="edges">Test a depth convention mistake</button>

With frame 01, corner 1 and **All corners**, switch between **Forward depth** and **Range**. Both return the same fitted source point. Choose **Mistake · depth as range**. The pink point stops about **160 mm short** because forward depth is 1.347 m and range is 1.506 m. Its image address still agrees. A pixel round trip alone would miss this error.

Use **Save crop PNG**, **Save validity mask** and **Save camera JSON** together.

In the mask, white means all four source samples are available for interpolation. Black means at least one is missing. A genuinely dark object can have a white mask pixel. The PNG omits the overlays. Transparent pixels lack source support. The JSON preserves the box, margin, intrinsics, rotations and pixel convention.

A small return error checks the coordinate conversion against a fitted point. It cannot establish the accuracy of a learned prediction.


### Reproduce the crop in Python

From the [source checkout](README.md#setup-once), run the following module with NumPy and OpenCV installed. It uses **Angular size** by default and writes a transparent PNG named **board-crop.png** in the working directory. It computes the camera before reading the fitted point. The browser and OpenCV use different interpolation precision, so compare geometry before comparing image bytes.

```bash
python -m docs_src.learn.fisheye_and_camera_models.virtual_crop
```

Expected output

```text
Focal length 556.89 px
Fitted pixel 43.91, 73.62
Depth as range error 159.58 mm
```

#### Inspect the box, inverse map and return calculation

The program stores batches as rows. Right multiplication by a transposed matrix applies the same rotation as left multiplication on a column vector.

{* docs_src/learn/fisheye_and_camera_models/virtual_crop.py *}

## Prepare for the pixel-to-ray example { #before-you-start }

Install Python 3.10 or later and [install DS-MSP](install.md). Basic Python and NumPy arrays are enough for the first example. You can copy the program into a file and run it from any directory.

The [real-image example](#try-a-real-fisheye-image) later in this page needs a repository checkout and the TUM-VI dataset. Its setup is separate so you can learn the API before downloading data.

## Turn pixels into viewing directions

Now reproduce the first step of the crop in Python. Each row of the output gives the rightward, downward and forward components of a unit direction. Use the signs to check which side of the principal point each corner occupies.

| Operation | Input | Output |
|---|---|---|
| `unproject()` | Image pixels, shape `(N, 2)` | Unit rays, shape `(N, 3)`, and a validity mask |
| `project()` | Camera-frame points or directions, shape `(N, 3)` | Image pixels, shape `(N, 2)`, and a validity mask |

Select frame 01 and compare corners 1, 6 and 30. The program includes their measured coordinates and the same lens parameters as the inspector. Save it under the filename shown in the run command.

{* docs_src/learn/fisheye_and_camera_models/tutorial_py310.py hl[14:17] *}

Run the program:

```bash
python camera_rays.py
```

Expected output:

```text
valid pixels: [True, True, True]
unit rays: [[-0.5581, -0.2478, 0.7919], [0.1315, -0.3046, 0.9434], [0.1237, 0.3993, 0.9085]]
round-trip below 1e-9 px: True
```

Read the three rows in order. Corner 1 lies above and left of the principal point, so the first two components are negative. Corner 6 lies above and right. Corner 30 lies below and right. Compare those signs with the photograph.

## Check what the round trip tells you

The program unprojects each pixel and projects the resulting ray back into the image. A small difference checks that the two operations agree for those pixels. The program measures error only where both operations report valid results.

Passing this check does not show that the model matches a physical lens. Even incorrect calibration parameters can round-trip consistently. To assess calibration quality, compare predicted pixels with independent observations. The [camera calibration lesson](capstone_calibrating_a_real_camera.md) shows that distinction.

Small floating-point differences are normal. The example checks a tolerance of one billionth of a pixel rather than requiring the last printed digit to be identical on every computer. See [validity masks](validity-masks.md) before using results outside the model's valid domain.

## Read the camera's parameters

The Double Sphere calibration has six parameters. Keep them together with the model name when you save the lens.

| Parameters | Meaning | Units |
|---|---|---|
| `fx`, `fy` | Horizontal and vertical focal scales | Pixels |
| `cx`, `cy` | Principal point, where the optical axis meets the image | Pixels |
| `xi` | Axial shift per unit of distance | Dimensionless |
| `alpha` | Weight in the projection divisor | Dimensionless |

For your own camera, [load its calibration from Kalibr YAML](../how-to/read_write_kalibr.md). Check the model before copying any values. Different lens models interpret their coefficients differently.

## Understand the straightened image

A pinhole camera divides the horizontal and vertical coordinates by the forward distance. As the viewing angle approaches a right angle, that distance approaches zero for a unit ray. The image coordinates grow without bound.

A fisheye model uses a different mapping to represent wide viewing angles. Rectification chooses a virtual pinhole camera and, for each output pixel, finds the corresponding ray and source fisheye pixel. The output samples the original image at that location.

Choose how much of the virtual image to keep.

| Setting | What to expect |
|---|---|
| `balance=0.0` | A wider view, potentially with black borders |
| `balance=1.0` | A tighter view, reducing unmapped borders |

A single finite pinhole image cannot retain rays at or beyond 90° from its own optical axis. Use [spherical or cylindrical reprojection](spherical_and_cylindrical_reprojection.md) when a pinhole crop discards directions you need.

## Try a real fisheye image

The repository includes a complete example that loads TUM-VI's published calibration, checks a 1,600-pixel grid and rectifies one image. Follow [the repository and dataset setup](README.md#setup-once), then run this command from the repository root:

```bash
python examples/01_realdata_fisheye_tumvi.py
```

Check that the script loads the published camera calibration and prints the round-trip error. Compare its two output files.

| File | What to inspect |
|---|---|
| `results/learn/01_fisheye_raw.png` | Curved scene lines in the original frame |
| `results/learn/01_fisheye_rectified.png` | The same scene sampled into a pinhole view |

If the room sequence is missing, finish the dataset download. If Python cannot find the script, check that you are in the repository root.

## Change one pixel, then continue

Replace the second sample with corner 5 from frame 01. Predict which component will change sign.

| Corner | Column | Row |
|---|---:|---:|
| 6 | 1029.46 | 332.90 |
| 5 | 926.50 | 333.51 |

??? question "What should the program print?"
    The horizontal component becomes negative because corner 5 lies to the left of the principal point. The round trip should still pass.

Continue with [the Double Sphere model](02_double_sphere_model.md) to follow the geometry behind this calibration. For practical image processing, go directly to [undistort an image](../how-to/undistort_images.md).
