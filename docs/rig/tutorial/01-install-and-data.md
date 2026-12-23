---
description: "Install the rig calibration tools and prepare board-image folders and a calibration configuration before the first run."
---

<span id="1-install-and-data"></span>

# 1. Prepare the rig images and configuration

Prepare one image folder per camera and a configuration describing the target and lenses. In the synthetic five-camera example, matching filenames tell the solver which cameras saw the board at the same instant.

<details class="field-guide" markdown="1">
<summary>Why must image filenames identify the same instant?</summary>

The interactive example uses a separate TUM-VI stereo recording. The same timing rule applies to the five-camera exercise. Switch between synchronized pairs and watch the board move. If the left and right images came from different instants, the solver could mistake that movement for a difference between camera poses.

<div data-field="grid"></div>

</details>

![Four of the sample photos: the board seen by Cam_002 and Cam_003 in one frame, and by Cam_004 and Cam_005 in another](../../assets/guide/rig-photos.webp){ .shot }

The four rendered views come from two frames. Reports name each camera after its folder.

- Frame 00098 shows the board in `Cam_002` and `Cam_003`.
- Frame 00099 shows the board in `Cam_004` and `Cam_005`.

At most two neighbouring cameras see the board in each frame. Across many frames, those pairs form a chain connecting all five cameras.

The Studio guide does the same setup with a [folder picker](../../studio-tutorial/04-rig.md).

Start with Python 3.10 or later and an isolated environment from [Install DS-MSP](../../learn/install.md). The commands below assume that environment is active.

The commands use Bash and Unix utilities on macOS or Linux. On Windows, use a Bash-compatible shell or follow the [Studio walkthrough](../../studio-tutorial/index.md).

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

Use Scenario_2 from the [MC-Calib](https://github.com/rameau-fr/MC-Calib) Blender scenes. It includes the original camera parameters and poses for comparison with your estimates.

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

### How the image folders are read

`root_path` holds one folder per camera. Leave the photos as they came from the cameras:

- **Other files are left out and named.** A file that is not an image, such as `notes.txt`, is skipped, and the run prints one line for it: `[ds-msp] Cam_001: 1 file left out, not an image (e.g. notes.txt).`
- **Photos are paired across cameras by name.** Photos of one moment must share a frame number or another exact part of their names; they are never paired by order or by time. [Frame matching](../reference/config-keys.md) lists the rules and the `frame_pattern` key for unusual names.
- **Each photo is detected once.** A later run on the same photos, for one camera, a pair or the full rig, reuses the corners already found.
- **Your files are not moved or renamed.** Results name the cameras by their folder names.

The configuration is ready for the first calibration. To inspect settings omitted from the example, use either of these resources.

- `ds-msp-calibrate-rig --init-config full.yml` writes them all to a file.
- [Config keys](../reference/config-keys.md) describes each one.

<span id="next"></span>

## Continue with one camera

[2. One camera](02-one-camera.md)
