---
description: "Install the rig calibration tools and prepare board-image folders and a calibration configuration before the first run."
---

<span id="1-install-and-data"></span>

# 1. Prepare the rig images and configuration

Prepare the images and configuration used throughout the terminal rig tutorial. You will finish with five camera folders and a `calib_param.yml` file that describes their board and lens model.

![Four of the sample photos: the board seen by cameras 1 and 2 in one frame, and by cameras 3 and 4 in another](../../assets/guide/rig-photos.webp){ .shot }

The photos are:

- `Cam_002` and `Cam_003` of frame 00098.
- `Cam_004` and `Cam_005` of frame 00099.

Each frame shows the board to two neighbouring cameras at most. That is why a rig of five links by chains of frames.

The Studio guide does the same setup with a [folder picker](../../studio-tutorial/04-rig.md).

Start with Python 3.10 or later and an isolated environment from [Install DS-MSP](../../learn/install.md). The commands below assume that environment is active.

This terminal walkthrough uses Bash-compatible shell syntax and Unix tools such as `head`, `grep`, `sed`, and `wc`. Run it in a suitable macOS or Linux shell. The command blocks are not PowerShell instructions. On Windows, the [Studio walkthrough](../../studio-tutorial/index.md) provides the browser route; use a separately configured compatible shell if you want to follow these exact terminal commands.

<span id="step-1-install"></span>

## Step 1: install the calibration command

Install DS-MSP. It provides the command `ds-msp-calibrate-rig`.

<div class="termy">

```console
$ pip install ds-msp
$ ds-msp-calibrate-rig --help | head -3
usage: ds-msp-calibrate-rig [-h] [--config CONFIG] [--init-config PATH]
                            [--init-intrinsics PATH]
                            [--init-accuracy-profile PATH] [--set KEY=VALUE]
```

</div>

<span id="step-2-get-the-images"></span>

## Step 2: download the sample camera images

The tutorial uses the 5-camera Blender scene "Scenario_2" from the [MC-Calib](https://github.com/rameau-fr/MC-Calib) project. It is a synthetic rig with a known truth.

1. Download MC-Calib's [synthetic data](https://drive.google.com/file/d/1CxaXUbO4E9WmaVrYy5aMeRLKmrFB_ARl/view?usp=sharing), linked from its README.
2. Unpack it. The name of the top folder depends on the archive; the commands below call it `Blender_Images`.
3. Copy the five camera folders of `Scenario_2/Images` into `rig_data/`.

The layout is one folder per camera, named `Cam_001`, `Cam_002` and so on. Photos taken at the same moment have the same file name.

<div class="termy">

```console
$ cp -r Blender_Images/Scenario_2/Images rig_data
$ ls rig_data
Cam_001
Cam_002
Cam_003
Cam_004
Cam_005
$ ls rig_data/Cam_001 | wc -l
99
```

</div>

The scene's cameras have ordinary (pinhole) lenses. For fisheye lenses, set `camera_models` in the next step to one of:

- `ds`
- `kb`
- `eucm`
- `ucm`

<span id="step-3-write-the-config"></span>

## Step 3: describe the board and image folders

Save this as `calib_param.yml`. It describes the board (5 x 5 squares, 0.192 m per square), the camera count and where the images are.

```yaml
%YAML:1.0
number_x_square: 5
number_y_square: 5
length_square: 0.04
length_marker: 0.03
number_board: 1
square_size: 0.192
length_unit: "m"
number_camera: 5
camera_models: ["radtan"]
root_path: "rig_data"
save_path: "out"
```

`length_square` and `length_marker` describe the marker-to-square proportions in the board definition. `square_size` is the physical length used to scale the reconstructed board. Keep those roles separate when adapting the example to a printed board.

Lengths in the results (camera separations and positions) use the unit of `square_size`. `length_unit: "m"` declares that unit as metres, so the evaluation page can show millimetres.

The file produces no output yet; the next page runs it. To see every key:

- `ds-msp-calibrate-rig --init-config full.yml` writes them all to a file.
- [Config keys](../reference/config-keys.md) describes each one.

<span id="next"></span>

## Continue with one camera

[2. One camera](02-one-camera.md)
