# 1. Install and data

Get the tool, a folder of board images, and a config file.

## Step 1: install

Install DS-MSP. The command `ds-msp-calibrate-rig` comes with it.

<div class="termy">

```console
$ pip install ds-msp
$ ds-msp-calibrate-rig --help | head -3
usage: ds-msp-calibrate-rig [-h] [--config CONFIG] [--init-config PATH]
                            [--init-intrinsics PATH]
                            [--init-accuracy-profile PATH] [--set KEY=VALUE]
```

</div>

## Step 2: get the images

The tutorial uses the 5-camera Blender scene "Scenario_2" from the [MC-Calib](https://github.com/rameau-fr/MC-Calib) project (a synthetic rig with a known truth). Download MC-Calib's [synthetic data](https://drive.google.com/file/d/1CxaXUbO4E9WmaVrYy5aMeRLKmrFB_ARl/view?usp=sharing) (linked from its README), unpack it, then copy the five camera folders of `Scenario_2/Images` into `rig_data/`. The top folder's name depends on the archive; the commands below call it `Blender_Images`.

The layout is one folder per camera, named `Cam_001`, `Cam_002`, and so on, with the same file name for photos taken at the same moment.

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

/// info
The scene uses ordinary (pinhole) lenses. For a fisheye rig, put `ds`, `kb`, `eucm` or `ucm` in `camera_models` below; nothing else changes.
///

## Step 3: write the config

Save this as `calib_param.yml`. It describes the board (5 x 5 squares, 0.192 per square), the camera count and where the images are.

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

Lengths in the results (baselines, positions) use the unit of `square_size`; `length_unit: "m"` tells the tool that unit is metres, so the final page of a run can show millimetres. The file has no output of its own; the next page runs it. To see every key, run `ds-msp-calibrate-rig --init-config full.yml` and read [Config keys](../reference/config-keys.md).

## Recap

* `pip install ds-msp` gives the `ds-msp-calibrate-rig` command.
* Images: one `Cam_NNN` folder per camera, matching file names per moment (99 per camera here).
* One short YAML file describes the board, the cameras and the paths.

## Next

[2. One camera](02-one-camera.md)
