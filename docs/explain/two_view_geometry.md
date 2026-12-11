---
description: "Derive the essential matrix and relative-pose constraints on bearing rays, including decomposition and numerical considerations."
---

<span id="two-view-geometry-on-bearing-vectors-derivations-proofs-and-numerical-notes"></span>

# Derive two-view geometry on bearing vectors

Derive relative-pose recovery from calibrated viewing rays, including rays beyond a pinhole camera’s forward hemisphere. This mathematical companion assumes matrix algebra, cross products, and the [runnable two-view lesson](../learn/08_two_view_geometry_on_rays.md).

![60 random points around camera 1, 28 of them behind its image plane; the epipolar residual is 2.8e-17 for all of them](../assets/guide/two-view-rays.webp){ .shot }

The figure is a synthetic pair with a 20 degree rotation. Every point, in front or behind the image plane, satisfies $f_2^\top E f_1 = 0$ to 2.8e-17, and `recover_pose` returns the rotation with 0.0 degrees of error. To run the associated tests, first complete the [source setup](../learn/README.md#setup-once). From the repository root, install development dependencies with `python -m pip install -r requirements-dev.txt`, then run the command below. The transcript is historical; counts and timings can change:

<div class="termy">

```console
$ pytest tests/mvg/test_two_view.py -q
...............                                                          [100%]
15 passed in 0.21s
```

</div>

Formal companion to [`ds_msp/mvg/two_view.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/mvg/two_view.py). Selected identities and numerical cases are checked in [`tests/mvg/test_two_view.py`](https://github.com/Munna-Manoj/DS-MSP/blob/main/tests/mvg/test_two_view.py),
to help detect implementation regressions. Finite tests do not prove every mathematical claim or cover every degenerate input.

For the hands-on, runnable version of this material — recovering pose from a real image pair —
see [Chapter 8, Two-view geometry on rays](../learn/08_two_view_geometry_on_rays.md).

## Setup and conventions

Two central cameras observe a 3D point. The relative pose $(R, t)$ maps a point from camera 1 to
camera 2:

$$
X_2 = R\,X_1 + t, \qquad R \in SO(3) .
$$

Each camera measures a **unit bearing vector** (a ray), not a pixel:

$$
f_1 = \frac{X_1}{\lVert X_1\rVert}, \qquad f_2 = \frac{X_2}{\lVert X_2\rVert} .
$$


After unprojection, this derivation uses only viewing directions. It is therefore **model-agnostic** — Double Sphere, UCM, KB, … all produce bearing vectors and share this
geometry.

Write $\lambda_i$ for the **depth along the ray**:

$$
\lambda_i = \lVert X_i\rVert > 0 .
$$

Each point then splits into depth times direction:

$$
X_1 = \lambda_1 f_1, \qquad X_2 = \lambda_2 f_2 .
$$


## 1. The epipolar constraint holds on rays

**Claim.** The epipolar constraint holds on rays:

$$
f_2^\top E\, f_1 = 0, \qquad E = [t]_\times R .
$$

Here $[t]_\times$ is the skew matrix defined by

$$
[t]_\times v = t \times v .
$$


**Proof.** Substitute $\lambda_i f_i$ for $X_i$ in the pose relation:

$$
\lambda_2 f_2 = \lambda_1 R f_1 + t .
$$

Left-multiply by $f_2^\top [t]_\times$. Because $[t]_\times$ is skew, the term on the left
vanishes:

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

With nonzero depth $\lambda_1$, divide through:

$$
f_2^\top \underbrace{[t]_\times R}_{E}\, f_1 = 0. \qquad\blacksquare
$$

Geometrically, $f_2$, $t$, and $R f_1$ are coplanar — they all lie in the epipolar plane. The
scalar triple product states exactly that:

$$
f_2 \cdot (t \times R f_1) = 0 .
$$


*Tests:* `test_epipolar_constraint_holds_on_rays`, `test_essential_matches_skew_t_times_R_up_to_sign`.

## 2. Properties of the essential matrix

**Rank and singular values.** For nonzero translation, $[t]_\times$ is skew and rank 2, with singular values
$\{\lVert t\rVert, \lVert t\rVert, 0\}$. Right-multiplying by the orthogonal $R$ preserves
singular values, so $E$ inherits the same set — **two equal, one zero**. Hence $E$ is rank 2
with zero determinant:

$$
\operatorname{rank} E = 2, \qquad \det E = 0 .
$$

The code normalizes the singular values to $(1, 1, 0)$, since scale is unrecoverable.

*Tests:* `test_essential_singular_values_are_one_one_zero`, `test_essential_determinant_is_zero`.

**Algebraic characterization (Huang–Faugeras).** A nonzero real $3\times3$ matrix is essential if and only if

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

Each correspondence gives one linear equation in the 9 entries of $E$. Vectorize $E$ row-major:

$$
e = \operatorname{vec}(E) .
$$

The epipolar constraint is then linear in $e$:

$$
f_2^\top E f_1 = (f_2 \otimes f_1)^\top e .
$$

Stacking $N \ge 8$ rows gives a homogeneous system:

$$
A e = 0, \qquad A_i = f_2^{(i)} \otimes f_1^{(i)} \in \mathbb{R}^9 .
$$


The unit-norm least-squares solution is the **right-singular vector of $A$ with the smallest
singular value** (SVD), reshaped to $3\times3$.

That raw $\hat E$ does not generally satisfy the rank / equal-singular-value structure. Project
it onto the essential manifold. Take the SVD:

$$
\hat E = U\,\mathrm{diag}(\sigma_1,\sigma_2,\sigma_3)\,V^\top .
$$

Replace the singular values by $(1,1,0)$:

$$
E = U\,\mathrm{diag}(1,1,0)\,V^\top .
$$


**Optimality (Eckart–Young).** Among all matrices with singular values $(\bar\sigma,\bar\sigma,0)$,
the Frobenius-nearest to $\hat E$ keeps the same singular vectors and takes

$$
\bar\sigma = \tfrac{1}{2}(\sigma_1 + \sigma_2) .
$$

The third singular value drops to 0 because that is the nearest rank-2 matrix. Fixing $\bar\sigma$
to 1 only rescales, and scale is free. So the projection is the optimal essential-matrix
correction of the noisy linear estimate.

*Tests:* `test_recover_pose_matches_ground_truth`, and `test_too_few_correspondences_raises`
(the $N\ge8$ guard).

## 4. Decomposition into four $(R, t)$ candidates

Start from the projected essential matrix, with $U$ and $V$ made proper rotations:

$$
E = U\,\mathrm{diag}(1,1,0)\,V^\top, \qquad \det U = \det V = +1 .
$$

Flip signs otherwise, so the results are rotations rather than reflections. Define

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

*Test:* `test_decompose_gives_four_proper_rotations` (each $R$ orthogonal, $\det = +1$, $t$ unit).

## 5. Cheirality — and why `z > 0` is the wrong test for wide-FOV

To pick the physical solution, triangulate each correspondence. Keep the candidate whose points
lie **in front of both cameras**.

For a pinhole, the test is

$$
z > 0 .
$$

For a fisheye that test is **wrong**. A ray past $90°$ has

$$
z \le 0 ,
$$

yet it is a perfectly valid observation — the same >180° point made in
[Chapter 3](../learn/03_projection_validity.md).

The correct, model-free test is **positive depth *along the bearing vector***:

$$
\lambda_1 > 0 \quad\text{and}\quad \lambda_2 > 0 ,
$$

where $\lambda_i$ are the triangulated depths of §6. `recover_pose` counts correspondences
satisfying this and takes the maximum — robust to a few mistriangulated points.

*Tests:* `test_recover_pose_matches_ground_truth` (selects the correct sign: $\hat t \cdot t > 0$),
`test_all_triangulated_points_are_in_front`.

## 6. Midpoint triangulation

Given the pose $(R, t)$, express both rays in **camera-1** coordinates.

Ray 1 passes through the origin:

$$
P(\lambda_1) = \lambda_1 f_1 .
$$

Camera 2's centre in the camera-1 frame comes from its own origin ($X_2 = 0$):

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


The point closest to both lines minimizes their squared gap:

$$
\lVert P(\lambda_1) - Q(\lambda_2)\rVert^2 .
$$


Setting the gradient to zero gives the standard $2\times2$ system. Both $f_1$ and $d_2$ are unit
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


The denominator equals $\sin^2\theta$, where $\theta$ is the angle between the rays:

$$
1 - b^2 = \sin^2\theta .
$$

The denominator vanishes for parallel or antiparallel directions. Nearly aligned lines make depth sensitive to small angular errors. Exact reprojection onto both rays is possible for consistent noiseless observations; noisy rays generally do not intersect.

*Tests:* `test_triangulation_recovers_points_at_true_scale`,
`test_triangulated_points_reproject_onto_both_rays`.

## 7. Numerical stability and degeneracies

**Conditioning and spherical whitening.** Unit bearing vectors are already $O(1)$ and
well-scaled. So $A$ is far better conditioned than the pixel design matrix the classic
eight-point must Hartley-normalize. Pixel-domain Hartley normalization does **not** transfer to
the sphere.

The analogue — `normalize=True`, the 360-8PA idea — whitens the ray covariance, solves in the
whitened frame, and maps back:

$$
T = (\mathrm{Cov} + \varepsilon I)^{-1/2} ,
$$

$$
E = T_2^\top E' T_1 .
$$


The normalization preserves the exact constraint for noiseless, nondegenerate data. A recorded test lowered median pose error on clustered rays: for a forward cone at $\sigma = 3$ mrad, from $10.5°$ to $4.7°$.

The $\varepsilon I$ term (with $\varepsilon = 10^{-2}\lambda_{\max}$) is **load-bearing**. For a
*very* narrow cone $\mathrm{Cov}$ is near-singular, so an unregularized $\mathrm{Cov}^{-1/2}$
amplifies the degenerate axis and makes the estimate *worse*.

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
backward stable. The noise-free pipeline recovers pose to $\sim10^{-6}$°.

**Noise sensitivity.** A recorded synthetic test showed approximately linear error growth over its tested noise range (`1e-4` rad produced about `0.01°`). Near-degenerate scenes can behave differently.

*Test:* `test_noise_degrades_gracefully_and_monotonically`.

**Degeneracy — pure rotation ($t \to 0$).** As $t \to 0$ the essential matrix collapses:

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

Relative pose + triangulation on rays is the front end of **Structure-from-Motion**. Chain
two-view poses, triangulate a point cloud, and refine by manifold bundle adjustment with the
**angular reprojection residual** — all without ever flattening the fisheye to a pinhole.

A robust wrapper (RANSAC + spherical normalization) sits on top of the whole pipeline.
