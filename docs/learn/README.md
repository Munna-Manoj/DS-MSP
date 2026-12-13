---
description: Set up the DS-MSP source examples and optional datasets so you can run the programs used in the geometry book.
---

# Get the book's example files

Get the Python programs, recorded observations and images that accompany the book. You can use Studio or run the [first Python example](first-steps.md) without downloading the source.

<details class="field-guide" markdown="1">
<summary>Which files are needed for a paired observation?</summary>

Select a numbered marker, called a tag, then switch image pairs. The left and right files in a pair share a timestamp. Keep both files together with the lens calibration and board description so you can identify the same corner in each view.

<div data-field="grid"></div>

</details>

## Set up the source examples { #setup-once }

You need Python 3.10 or later, the active environment from [Install DS-MSP](install.md), and Git. If Git is not installed, use the [Git installation instructions](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git) before running the clone command.

```console
$ git clone https://github.com/Munna-Manoj/DS-MSP.git
$ cd DS-MSP
$ python -m pip install -e ".[calib]"
```

The **repository root** is the DS-MSP folder you just entered. Stay in that folder with the environment active whenever a lesson asks you to run a module from the book. Those modules live in the docs_src directory, which the installed package omits.

## Download data only when a lesson needs it

Skip the download for lessons that generate their own points or use bundled images. For the real-camera experiments, the TUM Visual-Inertial benchmark (TUM-VI) provides both photographs and a published calibration.

Run the download command from the repository root in Bash. On Windows, use Git Bash or WSL. Read the [dataset guide](https://github.com/Munna-Manoj/DS-MSP/blob/main/datasets/README.md) for download details and disk requirements before starting.

```bash
bash scripts/download_datasets.sh tumvi
```

If you are calibrating your own camera, use your own photographs and skip this dataset.

## Reproduce the interactive examples

The browser downloads small saved examples. To regenerate the AprilGrid, trajectory and loss panels from a source checkout, install the calibration extras and download the calibration and room 1 sequences at 512 pixels. Run the following command at the repository root.

~~~bash
python -m tools.build_field_examples datasets/tumvi
~~~

**Source and license.** The photographs and calibration come from Schubert et al., [The TUM VI Benchmark for Evaluating Visual-Inertial Odometry](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset), 2018, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The examples convert the frames to 8-bit grayscale and store the calibration pairs as PNG and the room images as JPEG.

| Experiment | What is recorded | What is computed |
|---|---|---|
| AprilGrid | Calibration sequence, synchronized pairs 316, 158 and 276 in filename order starting at zero | Tag detections at native, double and triple scale. A pose fit per view uses combined observations, published lens parameters and an 88 mm tag side. |
| Motion | Room 1, left images and reference poses of the inertial measurement unit (IMU) | Sample 32 views, pair each with a reference pose within 6 ms and use the calibrated rotation and translation between the IMU and camera to recover the camera poses. Express each pose relative to the first camera pose. Match local image features with the ORB detector and descriptor before JPEG compression. |
| Outlier | Bundled checkerboard, frame 01 | Move one observation and refit pose with SciPy using a loss on each coordinate separately. The main calibration solver can instead weight a corner as a pair. |
| Rig links | Recorded synthetic Scenario 2 tutorial results | Switch among four [reported runs](../rig/tutorial/06-weak-links.md). The diagram shows connections, not physical positions. |

The [single-camera lesson](01_fisheye_and_camera_models.md) includes the crop calculation. The [stereo lesson](stereo_depth.md) explains how the room reconstruction was generated.

## Return to your lesson

Follow [the book's reading sequence](book.md) when you want to learn the concepts. If your goal is to calibrate your own camera now, use [the calibration guide](../how-to/README.md). For software integration, use [Build with Python](../reference/index.md).
