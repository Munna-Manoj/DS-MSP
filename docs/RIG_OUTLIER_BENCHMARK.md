---
description: "Compare pose estimators under controlled synthetic corner corruption, with rotation, translation, and leverage-error measurements."
---

<span id="outlier-handling-benchmark-better-weighting-no-rejection"></span>

# Compare pose estimators with corrupted corners

How far does a camera pose move when some corner measurements are wrong? This benchmark deliberately moves selected corners and compares the resulting rotation and translation errors for three estimators. The measured errors apply to the simulated corruption used here.

<details class="field-guide" markdown="1">
<summary>How does a controlled outlier affect a measured image?</summary>

Compare the three pose fits with one displaced corner. This small experiment isolates the mechanism. The rig benchmark below corrupts a fraction of observations and evaluates different methods.

<div data-field="loss"></div>

</details>

## Understand the experiment

The experiment estimates a board pose in each of 60 synthetic views. A controlled fraction of corners receives a 50 px gross shift. The tables report median pose errors before any later bundle adjustment.

- **L2:** fit all corners with ordinary squared error.
- **Reject:** estimate a pose with RANSAC, then refine the accepted observations.
- **Reweight:** use `robust_pose_irls` to reduce the influence of inconsistent corners while retaining all observations.

The reweighting method starts with a graduated truncated-loss estimate, then applies iterative reweighted least squares (IRLS) with a Cauchy loss. It estimates the noise scale and accounts for observations with unusually large influence. The [loss lesson](learn/robust_losses_and_evaluation.md) explains robust weights before the implementation details.

## Read the recorded measurements

Read rotation and translation separately: a method can improve one without improving the other. The percentage reduction uses the L2 rotation error as its baseline.

### Rotation error (degrees)

| Corrupted corners | L2 | Reject | Reweight |
|---|---|---|---|
| 0% | 0.045 | 0.156 | 0.046 |
| 5% | 1.054 | 0.181 | 0.051 |
| 10% | 149.796 | 0.172 | 0.052 |
| 20% | 172.476 | 0.186 | 0.048 |
| 30% | 174.010 | 0.326 | 0.059 |
| 40% | 177.233 | 0.375 | 0.059 |

### Translation error (scene length units)

| Corrupted corners | L2 | Reject | Reweight |
|---|---|---|---|
| 0% | 0.0015 | 0.0105 | 0.0015 |
| 5% | 0.0359 | 0.0120 | 0.0017 |
| 10% | 4.3065 | 0.0124 | 0.0019 |
| 20% | 4.4629 | 0.0212 | 0.0017 |
| 30% | 4.5272 | 0.0404 | 0.0019 |
| 40% | 5.4416 | 0.0372 | 0.0022 |

### Rotation-error reduction relative to L2

| Corrupted corners | Reduction |
|---|---|
| 0% | -2.5% |
| 5% | 95.2% |
| 10% | 100.0% |
| 20% | 100.0% |
| 30% | 100.0% |
| 40% | 100.0% |

The reductions rounded to 100.0% still leave nonzero error. The mean reduction for corruption rates of at least 10% exceeded this benchmark's 50% criterion; it is not a general guarantee. At zero corruption, the reweighted result was slightly worse than L2 in this recorded run.

## Reproduce the benchmark

Complete the [source-example setup](learn/README.md#setup-once) and run `python scripts/benchmark_outliers.py` from the repository root. No external dataset is needed. New measurements are written to `work/benchmarks/outliers.md`, leaving this historical page intact.

The following transcript records an earlier run, including its former output path:

<div class="termy">

```console
$ python scripts/benchmark_outliers.py
mean rotation-error reduction vs naive L2 at >=10% outliers: 100.0%  (PASS >50%)
self-masking leverage outlier — studentize cuts rotation error by 78.5% (0.814° -> 0.175°)
wrote docs/RIG_OUTLIER_BENCHMARK.md
```

</div>

Repeated runs in the original environment reproduced the robust-estimator columns. Platform and numerical-library changes can affect results, especially when an unprotected fit settles near different poor solutions.

<span id="studentized-leverage-the-self-masking-outlier-a-residual-kernel-cannot-see"></span>

## Inspect a high-influence observation

An off-axis corner can move the fitted pose enough to reduce its own residual. This is called **leverage**: the observation has unusually strong influence on the estimate. A residual-only rule may then understate its inconsistency.

Studentizing adjusts the residual for that influence. In the recorded experiment, median rotation error fell from **0.814° to 0.175°**, a **78.5% reduction**. This tests one constructed failure case, not every possible misdetection.

Continue with [fisheye pose estimation](how-to/solve_pnp_on_fisheye.md) to choose a public API. The benchmark implementation is [benchmark_outliers.py](https://github.com/Munna-Manoj/DS-MSP/blob/main/scripts/benchmark_outliers.py); its estimator is [robust_pose_irls](https://github.com/Munna-Manoj/DS-MSP/blob/main/ds_msp/rig/pose_init.py).
