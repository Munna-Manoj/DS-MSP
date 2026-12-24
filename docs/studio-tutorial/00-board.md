---
description: "Design two ChArUco sheets in Studio, print them at the correct scale, load their settings and check that the detector finds both boards in one image."
---

# From a printed board to a checked photo

Before you collect a full set of photos, check that Studio recognizes every panel of your target. A photo can show **24 of 24 corners found** even when Studio recognizes only one of two boards.

In this walkthrough, one camera sees two ChArUco sheets mounted together. Each sheet has its own numbered markers. You'll print both pages, load their settings and check the marks on one image. You can also [try the check without a printer](#step-4-load-the-settings).

**How many sheets do you need?** Use one if the cameras can see the same board. Use multiple sheets when you need separate panels, for example on different faces of a rigid target. A stereo pair can share one sheet.

## Step 1. Design two sheets

[Start Studio](index.md#install-and-start-studio) and select **New calibration**. Below the camera choices, click **Design a board**.

![New calibration in the Studio toolbar](../assets/studio/guide/one/01-new-calibration.webp){ .shot }

Choose **ChArUco** and **A4**. Keep five squares across and seven down. Each square is 30 mm wide and each black marker is 22.5 mm wide.

Set **Sheets** <span class="mk">1</span> to **2** and leave **First board index** at zero. Switch the preview above the page <span class="mk">2</span>. The pattern should change while the dimensions stay the same.

<div class="board-tour-shot" markdown="1">

![The Studio designer with two sheets selected and the second sheet visible. Under the preview are the PDF, SVG and settings buttons; on the left, below the board settings, are the fields for the measured print.](../assets/boards/studio-design.png){ .shot }

<span class="mk" style="left:20%;top:67%" aria-hidden="true">1</span>
<span class="mk" style="left:78%;top:15%" aria-hidden="true">2</span>
<span class="mk" style="left:50.5%;top:82%" aria-hidden="true">3</span>
<span class="mk" style="left:96.5%;top:82%" aria-hidden="true">4</span>

</div>

Board 0 uses marker IDs **0–16**. Board 1 uses **17–33**. Print each page once. Two copies of page one would give Studio the same IDs in two places.

## Step 2. Save the PDF and settings together

Click **PDF · 2 sheets** <span class="mk">3</span> and **Studio settings** <span class="mk">4</span>. Keep both files in a folder named for the physical target. If you change the design, save a new pair.

| Output | What to do with it |
|---|---|
| [Two-page PDF](../assets/boards/charuco-A4.pdf) | Send both pages to the printer. The preview selection does not limit the PDF. |
| [Studio settings](../assets/boards/charuco-A4.yml){ download="charuco-A4.yml" } | Load this file after capture to restore the square size, layout and board indices. Choose your camera folders separately. |
| **Sheet SVG** | Use this optional vector drawing if a print shop needs the selected sheet alone. Select the second sheet before saving its drawing. |

If you're staying in Studio, click **Use for calibration**. The board step should already show **5 × 7** and a square size equivalent to **30 mm**. You can go straight to the photo folder after measuring your print.

![Studio shows ChArUco applied to all cameras, the board size in the checklist and the Choose the photo folder button.](../assets/boards/studio-applied.webp){ .shot }

## Step 3. Measure the mounted print

Print at **Actual size** or **100%**. Turn off **Fit to page**. Mount both sheets flat and keep them fixed relative to each other. Label the backs 0 and 1.

Measure the ink from the outside edge of the first square to the outside edge of the last. Leave out the paper margins. Each sheet should measure **150 mm across** and **210 mm down**.

<div data-board-check data-assets="../../assets/boards/" markdown="1">

A sheet printed at 95% measures 142.5 mm by 199.5 mm. Each square is then 28.5 mm wide.

</div>

Select **Simulate 95%**. Each square is now **28.5 mm** wide. The marker IDs stay the same. Return to **Design size**, enter your measurements and repeat for the other sheet.

In the Studio designer, type your two readings under **Measure the print**. Studio compares them with the design. For a uniform change it puts the printed square size into **Use for calibration** and the settings file; the PDF keeps the design. If the two directions differ by more than 0.3%, it gives no settings and asks you to reprint.

If both sheets shrank uniformly by the same amount and you set up the board by hand, correct **Size of one square** in Studio. If the two directions disagree beyond your measurement precision, or the panels differ in scale, [check the print before proceeding](../how-to/prepare_calibration_board.md#3-check-the-scale-in-two-directions).

## Step 4. Load the settings

If you already clicked **Use for calibration**, go straight to the folders below.

To start with the example files or resume later, [start Studio](index.md#install-and-start-studio) and open **New calibration**. Drop the [saved settings file](../assets/boards/charuco-A4.yml){ download="charuco-A4.yml" } onto the page or select **A settings file**. Look for **Settings loaded**. The saved size is in metres, so **0.03 m** is the same as **30 mm**.

=== "Practice without a printer"

    Download the [practice image](../assets/boards/frame001.png){ download="frame001.png" }. It shows both PDF pages rendered side by side. Save it in the following folder structure and keep the number at the end of the filename.

    ```text
    Board-check/
    └── Cam_001/
        └── frame001.png
    ```

    This image is for checking the settings and detector. It contains no camera measurements.

=== "Use camera photos"

    Take a sharp photo with both panels visible. For stereo or a rig, save synchronized images in separate camera folders. Matching numbers must refer to the same exposure time.

    ```text
    Board-check/
    ├── Cam_001/
    │   └── frame001.png
    └── Cam_002/
        └── frame001.png
    ```

    Add one folder for each additional camera. Use your measured square size when checking the board step.

Select **Choose the photo folder**. Open the parent folder **Board-check** and click **Use this folder**. For the practice image, expect **one camera and one image**. The two printed panels appear in that same image.

![Choose the photo folder in the first setup step](../assets/studio/guide/one/03-choose-folder.webp){ .shot }

## Step 5. Check both boards

Click **Next: Board**. Confirm the square counts, the size and unit, and **two** physical boards. Under **See it found in your photos**, click **Look for this board**. The saved settings already specify the pattern.

Switch between the two detector runs below. They use exactly the same practice image. The dots show the measured corner positions returned by Studio. Only the list of boards to look for changes.

=== "Both boards configured"

    ![Blue dots mark 24 intersections on the left sheet and orange dots mark 24 on the right.](../assets/boards/check-both.svg){ .shot }

    Look for **Board 0, Board 1** below the thumbnail. Each sheet has four columns and six rows of interior intersections. That gives **24 corners per sheet** and **48 across the image**.

=== "Only Board 0 configured"

    ![The same image with dots only on the first sheet. The second sheet is outside the configuration.](../assets/boards/check-first.svg){ .shot }

    The label still reads **24 of 24 corners found**. It reports the best individual board in the sample. Only **Board 0** appears in the list. Restore the two boards and their indices in the board step, then click **Look again**.

A full count tells you the detector found the intersections. Check the board names and confirm the dots sit on the grid crossings. Use your ruler readings to confirm the print scale.

## Step 6. Repeat with real photos

Here is a camera photo from the [one-camera walkthrough](02-one-camera.md#step-4-describe-the-board). The photographed board has seven squares in both directions. Its six rows of six inner corners explain the **36 of 36** result. Keep your own board settings when you follow that guide.

![Studio marks the intersections on a photographed 7 by 7 board. The green message counts photos and the caption counts corners.](../assets/studio/guide/one/08-board-check.webp){ .shot }

**If you used the practice image, stop here.** Start a new calibration with the settings for your physical target. Collect varied views, including tilted views and views near the image edges. Keep the practice image out of the capture folders.

Once you have selected your real folders and checked the boards, choose **Next: Lenses**. Continue with the walkthrough for [one camera](02-one-camera.md#step-5-measure-the-lens), [a stereo pair](03-stereo.md#step-5-measure-the-lenses) or [a camera rig](04-rig.md#step-5-measure-the-lenses).
