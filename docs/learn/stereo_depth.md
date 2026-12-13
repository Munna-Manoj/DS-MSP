---
description: Compute a sphere-sweep depth map from calibrated camera views and understand range, pose direction, and matching limitations.
---

# Reconstruct a room from stereo

Two synchronized fisheye cameras in the TUM Visual-Inertial dataset (TUM-VI) photograph the same room. How far away is a feature on the wall, and how much does the estimate change if its match slips by one pixel?

## Test a real stereo pair

Press **Play sweep**. The selected pixel in the left image fixes a direction. The distance from the left camera to the feature, called **range**, is still unknown. Watch the trial point move from far to near along the blue ray. At each stop, compare the patch in the left photograph with the patch predicted in the right one.

Each camera has its own axes. Red **X** points right, green **Y** points down and blue **Z** points forward in that camera’s frame. The reconstruction uses the left frame. When the origins get too close on screen, the right axes move into a circular orientation inset. Use the **baseline**, the distance between camera centers, to judge scale. Arrow lengths are for visibility.

<div data-space></div>

### Read the sweep

1. **Unproject.** The blue ray locates the pixel on the left camera sphere. Its distance into the room is still unknown.
2. **Compare.** At each of 96 trial ranges, project the candidate into the right image. The orange bar marks its score. Short bars indicate a better match. The insets show the two local image regions. Scoring uses a warped right patch and evidence from neighboring pixels.
3. **Reconstruct.** The green bar marks the lowest score. Refinement and filtering can shift the final distance. The animation reveals the saved estimates from near to far so you can see the cloud form. The estimates were computed offline.

For the starting feature, the best of the sampled distances is 1.481 metres. Refining that estimate gives 1.507 metres. A separate method matches the feature directly between images and estimates 1.546 metres. The difference gives you a reason to inspect the match before using the point.

Drag to orbit. **Rig** moves your viewpoint closer to the two photographic spheres. **Room** moves it back. Neither control moves the cameras relative to the reconstructed points. The camera centers are about 10.1 centimetres apart. The sphere radius of 4.6 centimetres is a display choice.

### Where the surface comes from

The dense reconstruction tests 96 distances per left pixel. It compares patches seven pixels across and combines evidence along four scan directions, allowing sharper depth changes at image edges. A local quadratic fit refines the distance between samples. A median filter suppresses isolated spikes. The display keeps 247,221 samples after excluding failed matches, high patch costs and estimates pinned to the search limits.

The **Color cloud** uses orange for near points and blue for distant ones. The original TUM-VI frames are grayscale. Brightness carries image detail. Choose **Range mesh** to connect neighboring samples or **Photo surface** to see the original tones. Inspect edges and occlusions carefully. Smooth walls can inherit a nearby depth through regularization.

Turn on **Tracks** and select a cyan point, or choose a feature in either image. Cyan landmarks use a separate feature tracker. A landmark can disagree with the dense surface. Compare the two estimates before deciding which to trust. At 502 tracked pixels with both estimates, the median absolute range difference was 6.8 centimetres. Both methods use the same images, so agreement cannot establish absolute accuracy. The floor grid gives scale only.

### Match a point and recover its position

**Unprojection** converts a measured pixel into a unit direction. Rotate the right bearing into the left frame and start it at the right camera center. The two rays usually miss each other slightly. **Triangulation** takes the midpoint of the shortest segment between them.

Move **Right offset** by one pixel. Watch the estimated range and the gap between rays. When the rays are nearly parallel, a tiny change in direction can move their closest approach a long way along the left ray. A small gap alone gives little assurance about the distance.

### Project a distance back into the image

Choose **Sweep**. Each trial moves a point along the blue ray. **Projection** predicts its right pixel. The white square follows the curved path of possible matches. Stop where it meets the recorded feature and compare the trial distance with the triangulated range.

### How much error reaches 3D?

Choose **Noise** and start with the yaw and baseline controls at zero. Increase the pixel limit. Then try each extrinsic error alone. Yaw rotates the right bearing about the left camera’s down axis. The baseline control changes the separation along the original baseline direction.

The exercise tries three values for each of four quantities. It tests the negative limit, zero and positive limit for both horizontal pixel coordinates, yaw and camera separation. The resulting 81 combinations show how sensitive the estimate is to the selected changes.

The displayed interval covers only those samples. Intermediate values, vertical pixel motion and other pose changes can produce different results. A rejected trial may have no finite forward intersection. Check the rejected count before trusting a narrow interval.

For the starting match, moving only the right measurement one pixel to the right changes the reconstructed range from 1.546 to 1.670 metres. That is about 12 centimetres of movement from one pixel. Use the limits that describe your detector and calibration before deciding whether a measurement is useful.

## Compare stereo coverage after cropping

Your downstream model expects a pinhole image. How much of the left frame can still be matched if you crop the right one?

Choose the third left pixel. Move the slider to project points along that ray into the right frame. The bars show the absolute intensity difference for each candidate. Shorter green bars mean a closer match. Gray marks missing samples. The orange line tracks your selection.

<div data-sweep></div>

Switch the right view to **Pinhole**, then **Tight crop**. For that third pixel, 48 candidates are visible in the original pair, 40 in the pinhole view and none in the crop. The scene has stayed still. The virtual camera discarded the necessary rays.

| Right view | Left pixels with at least one candidate |
|---|---:|
| Original fisheye | 257,706 |
| Pinhole | 118,925 |
| Tight crop | 55,655 |

The range map shows the lowest-cost candidate at each supported left pixel. Black means no usable projection. The bar chart rescales to each sample’s largest cost. Use the numerical readout to compare views. Several equally short bars mean the pixel gives little evidence for choosing one range.

### What changed between views?

The photographs come from the same timestamp in room1. Both original cameras use the published Kannala–Brandt calibration. We kept the right optical center and orientation fixed while resampling its image into two square pinhole views. Both outputs have 512 pixels per side. Doubling the focal length halves the span of normalized coordinates that fits in the output.

The left camera stays fixed. Call the candidate’s coordinates in the two frames p left and p right. Use the published rotation R to express the left coordinates along the right camera’s axes. Add t, the position of the left camera center in the right frame. Both the coordinates and the translation use metres.

$$
\mathbf p_{\mathrm{right}} = R_{\mathrm{right}\leftarrow\mathrm{left}}\,\mathbf p_{\mathrm{left}} + \mathbf t_{\mathrm{right}\leftarrow\mathrm{left}}
$$

We tested 48 candidates from 0.4 to 8 metres, equally spaced in inverse range. Select **Lowest cost** to see the winning distance. Reprojection and interpolation can change intensity, even where both lenses see the same point. The winner is an estimate without independent depth validation.

### Reproduce the comparison

Use the [dataset setup](README.md#setup-once) with calibration dependencies installed. From the repository root, regenerate the three maps and the saved cost samples.

```bash
python -m tools.build_stereo_lesson datasets/tumvi/dataset-room1_512_16
python -m tools.build_stereo_tracks datasets/tumvi/dataset-room1_512_16
python -m tools.build_stereo_surface
```

Images and calibration from Schubert et al., [The TUM VI Benchmark for Evaluating Visual-Inertial Odometry](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset), 2018, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The room1 frame timestamp is 1520530338150863679 nanoseconds. We converted the frames to eight-bit grayscale and generated the virtual views and range maps.

## Prepare calibrated views

[Install DS-MSP](install.md). The complete program below renders two views of a synthetic textured plane, so it needs no photos or dataset. This gives you a known distance for checking the implementation. Use Python 3.10 or later and save the program under the name in the run command.

For real images, you need a calibrated model for each view and the transform from the reference camera to every source camera. The translation and candidate depths must use the same length unit.

## Sweep candidate distances

The Python example uses a simpler score than the room reconstruction. For each reference pixel, **sphere sweep** tests points at several distances along its unit ray. Points at a given trial distance lie on a sphere centered on the camera, which gives the method its name.

Project each candidate into the other images and compare intensities one pixel at a time. The resulting mismatch is the **photometric cost**. The example picks the distance with the lowest cost. The room viewer also uses surrounding patches and neighboring pixels.

{* docs_src/learn/stereo_depth/tutorial_py310.py hl[20:23] *}

Run the program.

```bash
python stereo_depth.py
```

Expected output

```text
cost volume: (120, 120, 64)
point cloud has XYZ columns: True
central median range error below 5%: True
```

The last check evaluates only the central window of 50 pixels per side of this synthetic scene. It does not imply 5% accuracy across the full image or on real photos. The example retains the cost volume so you can inspect ambiguous matches rather than trusting the chosen distance alone.

## Read the three returned arrays

The depth map stores distance along a unit ray, sometimes called range. For an off-axis pixel, that distance differs from its forward coordinate. The point cloud helper multiplies the ray by the selected distance to recover a reference-frame 3D point.

| Result | Shape | Meaning |
|---|---|---|
| `depth` | `(H, W)` | Selected candidate distance along each ray |
| `cost` | `(H, W, K)` | Photometric error for each of `K` depth candidates |
| `valid` | `(H, W)` | At least one hypothesis had enough usable source views |

A positive validity flag does not mean the depth is accurate or uniquely determined. The returned mask describes usable source-view hypotheses; combine it with the reference camera’s unprojection mask before converting to points. Inspect matching quality separately.

## Recognize ambiguous depth estimates

The current implementation uses per-pixel absolute intensity differences. It does not aggregate a spatial patch or enforce a smooth surface. Repeated texture, flat regions, occlusion, and exposure differences can therefore create incorrect minima. Zero baseline provides no depth information even when the output is finite.

Use candidate depths appropriate to your scene and evaluate against known geometry before relying on the result. The full cost volume uses memory proportional to the pixel count times the number of candidates. Start with smaller images and fewer candidates when exploring a dataset.

## Connect depth to your own rig

Replace the synthetic views with synchronized images and the transforms from [a validated rig](../rig/tutorial/07-validate.md). Check the pose direction and resolution before interpreting a depth map. The [stereo API reference](../reference/stereo.md) documents source tuples, inverse-depth sampling, and rectification alternatives.

As an exercise, reduce the candidate count from 64 to 16 while keeping the scene fixed. Compare the central error to see the effect of coarser depth sampling.
