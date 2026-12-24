---
description: Print an A4 checkerboard, ChArUco board or AprilGrid, measure it in both directions and check a photo before calibration. Includes two distinct ChArUco boards for rigs.
---

# Make and measure a calibration board

Print **ChArUco A** for a first calibration in Studio. The numbered markers tell DS-MSP which part of the board the camera can see. A ruler gives DS-MSP the distance between corners. Even a perfect corner detection cannot tell you whether the printer shrank the page.

## 1. Choose a target

### Design a target in Studio

Follow the [visual Studio tutorial](../studio-tutorial/00-board.md) to generate a ChArUco target, save the PDF and its settings, and check both sheets on a practice image. To use one sheet, leave **Sheets** at one. Select the number of panels you will mount together, regardless of how many cameras you have.

For a **checkerboard** or **AprilGrid**, download **Board YAML** alongside the PDF. Use those settings in the single-camera terminal workflow below.

### Download a ready-made target

These A4 PDFs use vector shapes. Download the file for your workflow. The dimensions describe the pattern and exclude the white margins. Each sheet prints its settings above the pattern and a millimetre scale bar below it and along its left edge, outside the area the detector needs to be clear.

| Workflow | Printable PDF | Pattern across × down | Full detection |
|---|---|---|---|
| Studio, stereo or rig | [ChArUco A](../assets/boards/charuco-a.pdf) | 5 × 7 squares, 30 mm each | 24 inner corners |
| A second board in the same rig | [ChArUco B](../assets/boards/charuco-b.pdf) | Same size, different codes | 24 inner corners |
| One camera in the terminal, full board visible | [Checkerboard](../assets/boards/checkerboard.pdf) | 6 × 9 squares, 20 mm each | 40 inner corners |
| One camera in the terminal, numbered AprilTags | [AprilGrid](../assets/boards/aprilgrid.pdf) | 4 × 6 tags, 30 mm each | 96 tag corners |

For a rig with two targets, print **one A and one B**. Label the backs before mounting. Two copies of A give the detector identical marker IDs in two places.

??? info "Using Calib.io or a board you already own?"

    The [Calib.io generator](https://calib.io/pages/camera-calibration-pattern-generator) is an optional source for internal development or education. Check its terms before use. Commercial use or resale requires prior consent. The PDFs above are independent DS-MSP examples.

    For a ChArUco board, choose **ChArUco**, a page 210 mm wide and 297 mm high, 7 rows, 5 columns and 30 mm squares. Choose the 6 × 6 dictionary and start at ID 0 for A or 17 for B. With seven square rows the legacy switch leaves the layout unchanged.

    Check the marker width and IDs on the resulting board before using the settings below. A matching square count alone does not establish compatibility. DS-MSP reads any OpenCV dictionary: set the one the board uses, as in [Marker dictionary and tag family](#marker-dictionary-and-tag-family). The examples on this page use `DICT_6X6_1000`, MC-Calib's dictionary.

??? example "Generate a custom board from the terminal or Python"

    Install the PDF renderer. Choose a new output folder for each board.

    ```bash
    python -m pip install "ds-msp[boards]"
    ds-msp board charuco target --grid 5 7 --size-mm 30 --marker-mm 22.5
    ```

    The command writes a PDF, an SVG and `board.yml`. That file holds the single-camera settings and, for ChArUco, a `rig` section for the rig configuration (step 4). Use the same folder for the photo check in step 5.

    ```text
    target / board.pdf, board.svg, board.yml
    Print A4 at 100%. The pattern spans 150 x 210 mm; measure it and both scale bars, then pass --measured ACROSS DOWN if they differ.
    For a rig, set board_file to this board.yml in calib_param.yml, or pass --board to ds-msp rig.
    ```

    Add `--dictionary DICT_4X4_50` for another ChArUco dictionary, or `--family t25h9` for another AprilGrid family.

    In Python, generate a second sheet with marker IDs starting at 17. The settings file records that offset so you can check this sheet on its own.

    ```python
    from ds_msp.boards import Charuco

    board = Charuco(squares=(5, 7), square_mm=30, marker_mm=22.5, first_id=17)
    board.export_pdf("second.pdf", paper="A4")
    board.export_svg("second.svg")
    board.export_config("second.yml")
    ```

    To reproduce all four examples, download [make_boards.py](../assets/boards/make_boards.py) and run it from a directory without an existing boards folder.

### Marker dictionary and tag family

A ChArUco board can use any of OpenCV's dictionaries: `DICT_4X4_50` to `DICT_7X7_1000`, `DICT_ARUCO_ORIGINAL`, `DICT_ARUCO_MIP_36h12` and the AprilTag dictionaries `DICT_APRILTAG_16h5`, `DICT_APRILTAG_25h9`, `DICT_APRILTAG_36h10` and `DICT_APRILTAG_36h11`. The default is `DICT_6X6_1000`, which MC-Calib uses. A smaller dictionary tells its markers apart more surely, but it must hold every marker of every sheet: `DICT_4X4_50` fits two 5 × 7 boards (17 markers each) but not three.

An AprilGrid uses the tag family `t36h11` (the Kalibr default), `t25h9` or `t16h5`. These are the families that DS-MSP both prints and detects.

The sheet prints its dictionary or family in the label above the pattern. Set the same name when you calibrate:

| Where | ChArUco | AprilGrid |
|---|---|---|
| Studio | **Marker dictionary** under Corner detection | — |
| Single-camera `board` section | `dictionary: DICT_4X4_50` | `family: t25h9` |
| Rig `calib_param.yml` | `charuco_dictionary: "DICT_4X4_50"` | — |

When Studio's board check finds no board, it reads the photos with every kind of marker. If they show another dictionary, it names that dictionary. **Find my board** sets it for you.

## 2. Print and mount one copy

1. Open the PDF in a PDF viewer. Choose **A4 portrait** and **Actual size** or **100%**. Turn off fit, shrink, borderless expansion and multiple pages per sheet.
2. Check the preview. Leave a white margin on every side. If the printer clips a pattern, use larger paper at actual size. A wider white margin is harmless if the printed squares keep their size.
3. Print on matte stock and mount it flat on a rigid backing. Check for bubbles, curled edges and reflections. Measure again after mounting.

## 3. Check the scale in two directions

Align the ruler with the two outer edges of the pattern. Measure across several squares in one reading, then repeat down the board. For AprilGrid, include the small black squares around the perimeter. Measure from the left edge of the top-left small square to the right edge of the top-right one. Repeat down the left side.

<div data-board-check data-assets="../../assets/boards/" markdown="1">

**Expected spans in millimetres**

ChArUco measures 150 across and 210 down. The checkerboard measures 120 across and 180 down. AprilGrid measures 165 across and 243 down, including the perimeter squares.

</div>

Select **Simulate 95%** to see how shrinking the page affects the measurements. The dashed outline shows the original pattern. Enter your ruler readings to check your sheet.

For ChArUco, also measure the **black marker** inside a white square. On these sheets it is 22.5 mm wide.

??? info "Why can the printed size differ from the OpenCV settings?"

    OpenCV’s [board image renderer](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/aruco/aruco_board.cpp#L435-L490) fits the grid to the requested pixel canvas. For example, five squares across a 210 mm page with no side margins occupy 42 mm each. Choosing a 30 mm square in the board definition alone does not set the page scale.

    Even when the board fits, a marker can land between pixels. At ten pixels per millimetre, a centered 22.5 mm marker in a 30 mm square needs 37.5 pixels of padding on each side. OpenCV 4.11 and 5.0 gave 37 pixels on one side and 38 on the other in that test.

    The DS-MSP examples use OpenCV’s [marker coordinates](https://docs.opencv.org/4.x/d4/db2/classcv_1_1aruco_1_1Board.html) and marker codes. The generator draws them as vector shapes in millimetres on A4. On both ChArUco sheets the page margins are 30 mm left and right and 43.5 mm top and bottom. Each marker has 3.75 mm of white space on all four sides. Your printer can still rescale the page.

On **AprilGrid**, a 30 mm tag includes its black border. Measure the 9 mm white gap between the middle of two facing edges. Divide the gap by the tag width to get a spacing ratio of 0.30.

The [Kalibr pattern](https://github.com/ethz-asl/kalibr/blob/master/aslam_offline_calibration/kalibr/python/kalibr_create_target_pdf#L68-L79) places a small black square at each gap intersection and around the perimeter. Each tag corner then looks like a checkerboard crossing. The 35 small squares help locate the corners. Count only the 24 coded AprilTags when configuring the detector.

- **Both spans agree with the design within your measurement precision.** Check the opposite edges and both diagonals. The two diagonals should match.
- **Both spans shrank by the same fraction.** Reprint at actual size or use the measured dimensions throughout. The command `ds-msp board ... --measured ACROSS DOWN` and the **Measure the print** fields in Studio work out the printed square size for you and refuse a print whose two directions differ by more than 0.3%. If five squares measure 142.5 mm, each is 28.5 mm. Entering 30 mm would make an ideal 1 m distance appear about 1.053 m. The camera can still fit the pixels by scaling every distance by the same factor.
- **Different scale across and down, unequal diagonals or a bowed sheet.** Repeat the measurements. If the discrepancy exceeds your measurement uncertainty, reprint or remount. One square size cannot describe a stretched or warped board.

## 4. Enter the dimensions

Choose the tab for the interface you use. These settings assume a full-size print. Replace nominal lengths with the measurements from your mounted board.

=== "Studio"

    Choose **ChArUco**. Enter **5 squares across**, **7 down** and **30 mm** for one square. For a two-board rig, choose two boards with the same dimensions and marker size. Keep the sheets rigidly fixed relative to each other throughout the capture.

    The marker occupies 75% of the square width. If you enter printed board indices, use **0 and 1**. The second board starts at marker 17 because each sheet contains 17 markers.

=== "Single camera"

    In the [single-camera configuration](../CALIBRATE_GUIDE.md), replace the board section with one example below. Count the crossings where four squares meet. Five squares across give four interior crossings. Lengths below are in metres.

    **ChArUco A**

    ```yaml
    board:
      type: charuco
      cols: 4
      rows: 6
      square_size: 0.030
      length_square: 0.030
      length_marker: 0.0225
    ```

    **Checkerboard**

    ```yaml
    board:
      type: checkerboard
      cols: 5
      rows: 8
      square_size: 0.02
    ```

    **AprilGrid** uses tag counts. Install the [calibration extra](../learn/install.md) for the AprilGrid detector. The spacing is a ratio, so it has no length unit.

    ```yaml
    board:
      type: aprilgrid
      tag_cols: 4
      tag_rows: 6
      tag_size: 0.030
      tag_spacing: 0.30
      family: t36h11
    ```

=== "Two-board rig"

    In the [rig configuration](../rig/tutorial/01-install-and-data.md#step-3-write-the-config), replace the board fields at the top level. Keep the header, camera settings and paths. The rig counts **squares**. Both panels must stay fixed together.

    For a board made by `ds-msp board` or Studio, point `board_file` at its `board.yml`, relative to the configuration. Its `rig` section sets the board keys, including the dictionary. A key that the configuration also sets must have the same value.

    ```yaml
    board_file: "boards/board.yml"
    ```

    For the two example sheets, set the keys yourself:

    ```yaml
    number_board: 2
    boards_index: [0, 1]
    number_x_square: 5
    number_y_square: 7
    length_square: 0.030
    length_marker: 0.0225
    square_size: 0.030
    length_unit: "m"
    ```

    **Board indices** identify sheets in the printed set. **Marker IDs** identify individual codes. Board 0 uses IDs 0 through 16. Board 1 uses 17 through 33. Entering 17 as the second board index would skip 17 entire sheets.

## 5. Inspect a photo before collecting a full set

Take one sharp photo of the whole target at your working distance. In Studio, select **Look for this board** in the board setup when available. Start with the board centered, then repeat near the edge of the lens.

For a single-camera terminal check, [install DS-MSP](../learn/install.md), download [check_board.py](../assets/boards/check_board.py) and save one of the single-camera sections above as **board.yml**. In the same folder, save the photo as **sample.jpg** and run the following command. Choose a new output name for each check.

```bash
python check_board.py board.yml sample.jpg corners.png
```

Open **corners.png** at full resolution. A complete view of ChArUco A should give the following output.

```text
24 corners in corners.png
```

<details class="field-guide" markdown="1">
<summary>Where should a corner mark land on a real AprilGrid?</summary>

Open pair 276 from the TUM-VI recording and change the detection scale. Inspect the marks on the outer black corners of the tags. The recording uses a different board from the A4 examples. Use it to check what a correct overlay looks like.

<div data-field="detect"></div>

</details>

**Check placement as well as count.** For a checkerboard or ChArUco board, the rings should center on the inner crossings. For AprilGrid, they should center on the outer black corners of each tag.


If the rings fall in the gaps, check the tag family and border, then repeat the check at another distance. Exclude photos with misplaced marks.

For two sheets, check A alone, B alone and then both together. Confirm that each keeps its own identity. Include views of both sheets together so the solver can estimate their relative pose.

Once the scale and marks agree, [take calibration photos](../studio-tutorial/01-live.md) or [choose a calibration workflow](README.md).
