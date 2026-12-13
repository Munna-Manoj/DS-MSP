---
description: "Derive the essential matrix and relative-pose constraints on bearing rays, including decomposition and numerical considerations."
---

<span id="two-view-geometry-on-bearing-vectors-derivations-proofs-and-numerical-notes"></span>

# Derive two-view geometry on bearing vectors

When two cameras see the same point, each measured pixel determines a direction from its camera center. Several matches can recover the rotation between cameras and the direction of translation, but the distance between the cameras needs a separate measurement.

<details class="field-guide" markdown="1">
<summary>Find the epipolar plane in a real pair</summary>

Choose a match. The line between the camera centers and the ray through the left pixel define a plane, the **epipolar plane**. The ray through the matching right pixel should lie in that plane. Shift the right observation and look for a gap between the rays.

<div data-field="match"></div>

[Pair, calibration and data credit](../learn/stereo_depth.md#test-a-real-stereo-pair)

</details>

![60 random points around camera 1, 28 of them behind its image plane; the epipolar residual is 2.8e-17 for all of them](../assets/guide/two-view-rays.webp){ .shot }

The synthetic example checks the sign of the recovered motion. The cameras differ by 20°. Of the 60 points, 28 have a negative forward coordinate in camera 1. All 60 satisfy the plane equation to within 2.8 × 10⁻¹⁷ and the recovered rotation error rounds to 0.0°. The following sections explain why those 28 points still contribute.

<details markdown="1">
<summary>Run the implementation checks</summary>

After [source setup](../learn/README.md#setup-once), install the test dependencies and run the geometry checks. The sample transcript records an earlier run.

~~~bash
python -m pip install -r requirements-dev.txt
~~~

<div class="termy">

```console
$ pytest tests/mvg/test_two_view.py -q
...............                                                          [100%]
15 passed in 0.21s
```

</div>

The [tests](https://github.com/Munna-Manoj/DS-MSP/blob/main/tests/mvg/test_two_view.py) check selected identities and numerical cases in the [implementation](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/mvg/two_view.py). They do not cover every degenerate input.

</details>

## Setup and conventions

Assume two central cameras view the same static point. Write X with subscript 1 or 2 for its coordinates in each camera. The rotation R changes the axes from camera 1 to camera 2. The translation t gives the first camera center in the second frame. Use the same length unit for both points and the translation.

$$
X_2 = R\,X_1 + t, \qquad R \in SO(3) .
$$

Each camera measures a pixel. Its calibration converts the pixel into a **unit bearing vector**, a direction of length one. For a known 3D point, dividing its coordinates by its distance from the camera gives the same direction.

$$
f_1 = \frac{X_1}{\lVert X_1\rVert}, \qquad f_2 = \frac{X_2}{\lVert X_2\rVert} .
$$

Once both pixels have been converted to directions, the remaining steps use the same geometry for any central lens model.

For each camera i, let lambda denote the distance from the camera center to the point.

$$
\lambda_i = \lVert X_i\rVert > 0 .
$$

Multiply each direction by its distance to reconstruct the original point in that camera’s frame.

$$
X_1 = \lambda_1 f_1, \qquad X_2 = \lambda_2 f_2 .
$$

## 1. The epipolar constraint holds on rays

Rotate the first bearing into the second camera frame. Crossing the translation with that rotated bearing gives a normal to the epipolar plane. Its dot product with the second bearing must vanish. The **essential matrix** E combines the rotation and cross product in this test.

$$
f_2^\top E\, f_1 = 0, \qquad E = [t]_\times R .
$$

Here the translation cross-product operator is the skew matrix defined by

$$
[t]_\times v = t \times v .
$$

**Proof.** Substitute the scaled bearings for the point coordinates in the pose relation:

$$
\lambda_2 f_2 = \lambda_1 R f_1 + t .
$$

Take the cross product of the translation with both sides, then take the dot product with the second bearing. The left side vanishes because the cross product is perpendicular to that bearing.

$$
f_2^\top [t]_\times f_2 = 0 .
$$

That leaves

$$
0 = \lambda_1\, f_2^\top [t]_\times R\, f_1 + f_2^\top [t]_\times t .
$$

The last term also vanishes, since

$$
[t]_\times t = t \times t = 0 .
$$

With nonzero depth in camera 1, divide through:

$$
f_2^\top \underbrace{[t]_\times R}_{E}\, f_1 = 0. \qquad\blacksquare
$$

Geometrically, the second bearing, the translation, and the rotated first bearing are coplanar — they all lie in the epipolar plane. The
scalar triple product states exactly that:

$$
f_2 \cdot (t \times R f_1) = 0 .
$$

*Tests:* `test_epipolar_constraint_holds_on_rays`, `test_essential_matches_skew_t_times_R_up_to_sign`.

## 2. Properties of the essential matrix

A cross product with a nonzero translation removes the component parallel to the translation. In the perpendicular plane it turns vectors by a quarter turn and scales their lengths by the distance between camera centers. The rotation preserves lengths. The result has two equal nonzero singular values, which measure the two surviving scale factors, and a third value of zero.

$$
\sigma(E) = (\lVert t\rVert,\lVert t\rVert,0)
$$

$$
\operatorname{rank} E = 2, \qquad \det E = 0 .
$$

The code normalizes the singular values to one, one and zero, since scale is unrecoverable.

*Tests:* `test_essential_singular_values_are_one_one_zero`, `test_essential_determinant_is_zero`.

**Algebraic characterization (Huang–Faugeras).** A nonzero real three-by-three matrix is essential if and only if

$$
2\,E E^\top E - \operatorname{tr}(E E^\top)\,E = 0 .
$$

The matrix equation is the polynomial form of "two equal singular values and one zero." Take the
<abbr title="Singular Value Decomposition">SVD</abbr>:

$$
E = U\,\mathrm{diag}(a,b,c)\,V^\top .
$$

The equation then reduces (up to permutation) to

$$
a = b, \qquad c = 0 .
$$

A minimal five-point solver enforces this matrix constraint directly.

*Test:* `test_essential_satisfies_characterization_equation`.

**Scale invariance.** The exact constraint is unchanged by nonzero rescaling of its rays, and `E` is defined up to scale and sign. Normalize inputs as required by the API: rescaling rows can change the weighting of a noisy least-squares fit.

*Test:* `test_essential_is_scale_invariant_in_the_rays`.

## 3. The eight-point algorithm and the manifold projection

Each match supplies one equation in nine unknown entries. Multiplying all entries by the same nonzero number leaves the zero dot product unchanged, so only eight independent constraints are needed in a nondegenerate configuration. Stack the entries of E row by row into a vector e.

$$
e = \operatorname{vec}(E) .
$$

The epipolar constraint is then linear in the vector of entries:

$$
f_2^\top E f_1 = (f_2 \otimes f_1)^\top e .
$$

Stacking at least eight rows gives a homogeneous system:

$$
A e = 0, \qquad A_i = f_2^{(i)} \otimes f_1^{(i)} \in \mathbb{R}^9 .
$$

Compute the full singular value decomposition (SVD) of the design matrix. Take the last right singular vector and reshape its nine entries into three rows. With exactly eight independent rows, a reduced SVD omits the null vector you need.

Noise can break the equal singular values condition. Decompose the raw estimate before correcting it.

$$
\hat E = U\,\mathrm{diag}(\sigma_1,\sigma_2,\sigma_3)\,V^\top .
$$

Replace the singular values by one, one and zero:

$$
E = U\,\mathrm{diag}(1,1,0)\,V^\top .
$$

**Optimality (Eckart–Young).** Among all matrices with singular values equal in the first two positions and zero in the third,
the Frobenius-nearest to the raw estimate keeps the same singular vectors and takes

$$
\bar\sigma = \tfrac{1}{2}(\sigma_1 + \sigma_2) .
$$

Setting the smallest singular value to zero removes its direction. The mean minimizes the sum of squared changes to the other two. Rescaling that mean to one preserves the epipolar geometry. The nearest matrix claim applies before rescaling.

*Tests:* `test_recover_pose_matches_ground_truth`, and `test_too_few_correspondences_raises`
(the eight-match guard).

## 4. Decomposition into four pose candidates

The same epipolar equations allow two rotations and two possible signs for the translation. To construct those four combinations, start with the corrected essential matrix. Choose the signs of the singular vectors so the two basis matrices U and V are rotations.

$$
E = U\,\mathrm{diag}(1,1,0)\,V^\top, \qquad \det U = \det V = +1 .
$$

Use the following fixed rotation to build the two alternatives.

$$
W = \begin{pmatrix}0&-1&0\\1&0&0\\0&0&1\end{pmatrix} .
$$

The candidate rotation and translation are

$$
R \in \{\,U W V^\top,\; U W^\top V^\top\,\} ,
$$

$$
t = \pm\,U_{:,3} \quad (\text{unit}) .
$$

The decomposition yields **four** combinations. They are the genuine reconstructions plus their *twisted
pairs* — a 180° rotation about the baseline and a reflected reconstruction. In a nondegenerate, noiseless configuration, the positive-ray-depth check selects the physical candidate. Noise and degeneracies can make the selection ambiguous.

*Test:* `test_decompose_gives_four_proper_rotations` (each rotation orthogonal, determinant one, unit translation).

## 5. Choose the pose using distances along the rays { #5-cheirality-and-why-z-0-is-the-wrong-test-for-wide-fov }

For each candidate pose, estimate a 3D point from each match using the next section. A physical point must lie along each observed ray, in the direction away from its camera center. This sign check is called **cheirality**.

For a pinhole, the test is

$$
z > 0 .
$$

A wide-angle camera can see a point to the side or even slightly behind its forward hemisphere. At or beyond 90° the point satisfies

$$
z \le 0 ,
$$

A [valid fisheye observation](../learn/03_projection_validity.md) can therefore fail the pinhole check. Instead, require both signed distances along the measured rays to be positive.

$$
\lambda_1 > 0 \quad\text{and}\quad \lambda_2 > 0 ,
$$

For each of the four candidate poses, count how many matches pass both checks. DS-MSP chooses the candidate with the highest count. Weak parallax or mismatches can still lead to the wrong choice.

*Tests:* `test_recover_pose_matches_ground_truth` (selects the correct sign: positive dot product with the true translation),
`test_all_triangulated_points_are_in_front`.

## 6. Midpoint triangulation

The two measured rays rarely intersect exactly because the detected pixels have some error. Find the closest point on each line and take their midpoint as the 3D estimate. First express both lines in camera 1 coordinates.

Ray 1 passes through the origin:

$$
P(\lambda_1) = \lambda_1 f_1 .
$$

Camera 2's centre in the camera-1 frame comes from its own origin (zero coordinates in camera 2):

$$
c_2 = -R^\top t .
$$

Ray 2's direction is

$$
d_2 = R^\top f_2 ,
$$

and it traces the line

$$
Q(\lambda_2) = c_2 + \lambda_2 d_2 .
$$

Choose the two signed distances that minimize the squared separation between the points on the lines.

$$
\lVert P(\lambda_1) - Q(\lambda_2)\rVert^2 .
$$

Setting the gradient to zero gives the standard two-by-two system. Both the first bearing and the transformed second bearing are unit
vectors, so

$$
f_1\!\cdot\!f_1 = d_2\!\cdot\!d_2 = 1 .
$$

Define the intermediate scalars:

$$
w_0 = -c_2, \qquad b = f_1\!\cdot d_2 ,
$$

$$
d = f_1\!\cdot w_0, \qquad e = d_2\!\cdot w_0 .
$$

The depths then solve the system:

$$
\lambda_1 = \frac{b e - d}{1 - b^2}, \qquad \lambda_2 = \frac{e - b d}{1 - b^2} .
$$

The triangulated point is the midpoint of the two closest-approach points:

$$
X = \tfrac12\big(\lambda_1 f_1 + c_2 + \lambda_2 d_2\big) .
$$

The denominator equals the squared sine of the angle between the rays.

$$
1 - b^2 = \sin^2\theta .
$$

The denominator vanishes for parallel or antiparallel directions. Nearly aligned lines make depth sensitive to small angular errors. Exact reprojection onto both rays is possible for consistent noiseless observations; noisy rays generally do not intersect.

*Tests:* `test_triangulation_recovers_points_at_true_scale`,
`test_triangulated_points_reproject_onto_both_rays`.

## 7. Numerical stability and degeneracies

**Conditioning and spherical whitening.** Unit bearings have bounded coordinates. A narrow cluster of bearings can still give a poorly conditioned design matrix. Pixel normalization assumes a plane, so it needs adapting to the sphere.

The analogue — `normalize=True`, the 360-8PA idea — whitens the ray covariance, solves in the
whitened frame, and maps back:

$$
T = (\mathrm{Cov} + \varepsilon I)^{-1/2} ,
$$

$$
E = T_2^\top E' T_1 .
$$

An invertible change of coordinates preserves the noiseless constraint when undone on the matrix. In a recorded forward-cone experiment with 3 mrad noise, median pose error fell from 10.5° to 4.7°.

For a very narrow cone the covariance is nearly singular. Whitening can amplify noise along the weakest axis. The regularizer uses one percent of the largest covariance eigenvalue.

$$
\varepsilon = 10^{-2}\lambda_{\max}
$$

Regularization limits that amplification. The recorded clustered-ray test improves median pose error, but whitening is not guaranteed to improve every configuration.

*Tests:* `test_spherical_normalization_is_exact_in_the_noise_free_limit`,
`test_spherical_normalization_improves_conditioning_on_clustered_rays`.

**Robust estimation.** A few mismatched rays break the least-squares eight-point. So
`ransac_relative_pose` wraps it in <abbr title="Random Sample Consensus">RANSAC</abbr>, scored by
the **angular Sampson residual** (radians, tangent-plane gradients), with an adaptive iteration
count.

A controlled test with 30% outliers compares RANSAC with an unprotected fit. See the [runnable comparison](../learn/08_two_view_geometry_on_rays.md#naive-vs-robust) for recorded errors, precision, and recall; these are not general outlier-tolerance guarantees.

*Tests:* `test_ransac_recovers_pose_under_30pct_outliers`,
`test_ransac_beats_naive_eight_point_with_outliers`.

**Backward stability.** Both the null-space solve and the decomposition are pure SVD, which is
backward stable. The noise-free pipeline recovers pose to about one millionth of a degree.

**Noise sensitivity.** A recorded synthetic test showed approximately linear error growth over its tested noise range (`1e-4` rad produced about `0.01°`). Near-degenerate scenes can behave differently.

*Test:* `test_noise_degrades_gracefully_and_monotonically`.

**Degeneracy — pure rotation.** As the baseline shrinks to zero the essential matrix collapses:

$$
E = [t]_\times R \to 0 .
$$

The translation direction is then undefined — it is the null singular vector of an essentially
arbitrary matrix.

Inspect parallax and compare with a rotation-only explanation. A singular-value ratio alone does not reliably identify pure rotation; the data must support a translation direction before it is used.

**Degeneracy — planar / collinear scene.** When all points are coplanar, the calibrated two-view
problem can have ambiguous pose solutions and the eight-point fit becomes unreliable (a planar test scene
here lands several degrees off).

Use a plane-aware (homography-decomposition) path, or ensure non-degenerate 3D coverage — the
same "the data must exercise the geometry" lesson as the
[calibration FOV-coverage](are_two_models_the_same_camera.md) point.

## Manifold-correct refinement

The nonlinear refinement (`mvg.refine_two_view`) and the calibration bundle do **not** optimize an absolute axis-angle vector. Local updates avoid using one global rotation coordinate chart throughout the optimization.

The optimizers use a **local perturbation** retracted through the exponential map:

```text
R ← R₀·Exp([δω]_×)    with δω starting at 0
```

The rotation update uses the SO(3) `exp`/`log` and **right Jacobian** in
[`ds_msp/core/lie.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/core/lie.py)
verified by finite difference:

```text
∂(Exp(w)v)/∂w = -Exp(w)[v]_× J_r(w)
```

The calibrator's analytic extrinsic Jacobian is then:

```text
∂Xc/∂δω = -R[Xw]_× J_r(δω)
```

The rotation derivatives are checked numerically. Local rotation updates do not guarantee convergence from a poor initial pose.

<span id="what-this-unlocks"></span>

## Use the geometry in a workflow

Follow the [two-view exercise](../learn/08_two_view_geometry_on_rays.md) to recover motion from real images. If you know the distance between the cameras, scale the translation to that distance before triangulating. The reconstructed points then use the same length unit as your measured baseline.
