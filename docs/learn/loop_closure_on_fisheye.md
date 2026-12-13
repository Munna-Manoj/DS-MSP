---
description: "Retrieve candidate revisits in fisheye image sequences, verify them geometrically, and evaluate loop-closure precision and recall."
---

# Verify a loop closure on fisheye images

A camera in the TUM-VI room sequence passes near an earlier position. Does the camera see the same part of the room again?

<details class="field-guide" markdown="1" open>
<summary>Is a nearby camera necessarily looking at the same scene?</summary>

Compare samples 28 and 4. Check how far apart the camera positions are, then compare the directions the camera faces. A **loop closure** links two visits to the same place. To justify that link, look for matching details whose viewing rays agree with a single camera motion.

<div data-field="loop"></div>

</details>

## Prepare the TUM-VI revisit example { #before-you-start }

After [repository and TUM-VI setup](README.md#setup-once), run the room1 evaluation from the repository root to measure precision and recall.

~~~bash
python examples/12_loop_closure_tumvi.py
~~~

A similar-looking image is only a candidate revisit. Check how many candidates survive the test on viewing rays. The program evaluates these matches and leaves any corrections to the camera path for a separate step.

<span id="1-the-retrieval-cascade"></span>

## 1. Find a candidate revisit

Start by finding small patches that look alike. An **ORB descriptor** summarizes a patch as a string of bits. Grouping similar descriptors into **visual words** lets you search for an entire image before checking individual matches.

Follow one query from its patch descriptions to a candidate image and a geometric check.

```text
ORB descriptors
  → hierarchical binary vocabulary
  → sparse TF-IDF image vector
  → inverted-file top candidate
  → temporal exclusion
  → calibrated bearing-ray RANSAC
  → precision/recall operating point
```

The viewer pairs individual ORB descriptors. To search an entire sequence, assign each descriptor to a leaf in a vocabulary tree and count visits to each leaf. This **bag of visual words** loses spatial order. Check geometry after retrieval.

At each branch of the tree, count how many bits differ between the descriptor and each candidate center. This count is the **Hamming distance**. Follow the branch with the smallest count. With at most k branches at each of L levels, a large vocabulary needs relatively few comparisons.

\[
\text{maximum words}=k^L,\qquad
\text{comparisons per descriptor}\leq kL
\]

For binary descriptors a cluster center is the majority bit at each position. An arithmetic
mean of descriptor bytes is not a valid ORB center.

<span id="2-weight-words-by-documents-not-descriptors"></span>

## 2. Weight visual words by how informative they are

**Term frequency (TF)** measures how often a word occurs within an image. **Inverse document frequency (IDF)** reduces the weight of words common across many images. Here a “document” means an image.

The lower-case count records occurrences of a word in one image. The upper-case counts give the total training images and the subset containing that word. Use words observed in training.

\[
\operatorname{tf}_{i,d} = \frac{n_{i,d}}{\sum_j n_{j,d}}, \qquad
\operatorname{idf}_i = \log \frac{N}{N_i}.
\]

A pattern repeated many times on one wall contributes many occurrences in one image.
It still counts only once toward the number of images containing the word. After combining the two weights,
the example divides each image’s vector by the sum of its entries.

For nonnegative vectors normalized to sum to one, the vocabulary similarity score has three equivalent forms:

\[
s(v,w)=1-\frac{1}{2}\lVert v-w\rVert_1
      =\frac{1}{2}\sum_i(|v_i|+|w_i|-|v_i-w_i|)
      =\sum_i\min(v_i,w_i).
\]

Images with no shared words score zero. Identical normalized vectors score one.
An **inverted file** lists the images that contain each word. The search visits only images that share words with the query
and sums the smaller weight for each shared word. Absent words contribute zero, so the score stays exact.

## 3. Freeze the vocabulary before evaluation

Training and testing on the same images cannot establish generalization: the evaluation descriptors influence both cluster centers and IDF weights.

This example uses disjoint image indices:

- vocabulary frames: every 43rd source frame;
- retrieval/evaluation frames: every 20th source frame, excluding vocabulary frames;
- vocabulary, preprocessing, ORB configuration, and deterministic seed are fixed before a
  query is evaluated.

For a stronger benchmark, train on separate sequences and hold out the evaluation trajectory. Disjoint indices from one sequence can still contain highly similar nearby images.

## 4. Exclude trivial neighbors

At 20 Hz the previous image usually looks very similar to the query.
Matching consecutive frames tells you little about whether the camera has returned after a longer trip.

The example ignores images taken in the last 15 seconds. Choose the exclusion time for your trajectory
and sampling rate so that nearby frames cannot dominate the search.

Repeated detections of the same revisit should also be grouped. Adding ten highly correlated
edges does not create ten independent pieces of information.

<span id="5-raw-fisheye-pixels-are-not-pinhole-pixels"></span>

## 5. Verify the candidate using calibrated rays

A similar-looking image can show a different section of the same patterned wall. Check whether the matches agree with one camera motion.

1. Compare ORB descriptors by Hamming distance. Reject ambiguous matches by comparing the nearest match with the next closest.
2. Unproject both sets of pixels with the calibrated TUM-VI camera to obtain viewing directions.
3. Use [random sample consensus (RANSAC)](08_two_view_geometry_on_rays.md#5-make-it-robust-ransac-against-wrong-matches) to find a relative pose supported by the viewing rays.
4. Count the matches that agree within the angular tolerance. Require both a minimum count and a minimum fraction of these **inliers**.

For a consistent match, the two rays and the line joining the cameras lie in one plane. The essential matrix expresses this constraint on calibrated directions. Applying a pinhole
essential-matrix threshold directly to raw fisheye pixels silently changes the geometry,
especially near the image boundary.

Before using the link to correct a map, compare the proposed motion with the trajectory
estimated from consecutive frames or with other verified revisits. A false link can pull the map out of shape.
Even if the optimizer reduces the influence of inconsistent links,
you still need to reject weak matches before inserting them.

## 6. Choose the threshold from precision/recall

A **true positive (TP)** is a real revisit the system accepts. A **false positive (FP)** is an incorrect link it accepts. A **false negative (FN)** is a real revisit it misses. Precision asks what fraction of accepted links are correct. Recall asks what fraction of real revisits the system finds.

\[
\mathrm{precision}=\frac{TP}{TP+FP}, \qquad
\mathrm{recall}=\frac{TP}{TP+FN}.
\]

A missed loop leaves drift in the estimated path. A false loop can deform the whole map. Plot precision against recall
as you vary the threshold. Report recall at zero observed false positives, then choose a threshold
based on the cost of a false link in your application.

The example labels pairs using motion-capture position and orientation. It reports recall at zero observed false positives and the best F1 score before and after ray verification. F1 is the harmonic mean of precision and recall. Zero observed false positives on this sequence is not a guarantee for future data.

<span id="7-what-belongs-in-ds-msp"></span>

## 7. Connect the example to an application

The example intentionally keeps the vocabulary implementation in the teaching layer:

- DS-MSP provides pixel-to-ray conversion and robust relative-pose estimation.
- A deployment can use an external retrieval engine such as DBoW3 instead of this teaching vocabulary.
- A future `ds_msp.vo` loop-closure service should accept a retrieval backend interface,
  enforce the temporal/geometric/graph-consistency policy, and remain camera-model agnostic.

The proposed loop-closure service is [planned work](../ROADMAP.md#tier-2-monocular-visual-odometry-vo). The current example evaluates candidates; it does not optimize a pose graph.

Try changing the temporal exclusion interval while keeping the vocabulary fixed. Compare candidate counts, false positives, and recall. Use the [multi-view API](../reference/mvg.md) to integrate ray verification into your own pipeline.
