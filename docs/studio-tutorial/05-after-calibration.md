# After calibration

A finished calibration appears under Results. From there you can export lens files for a device or simulator, or convert the lens to another camera model.

Export writes a TI LDC mesh for a lens-correction engine on a TI Jacinto board and an Isaac Sim lens LUT. Export also accepts a calibration file (MC-Calib or DS-MSP rig YAML, a Kalibr or DS-MSP camchain, COLMAP `cameras.txt`, nerfstudio `transforms.json`, or a DS-MSP camera model file) or values you type in. Convert re-fits the lens to another model from a one-kilobyte `lensinfo.dsl` file, without the photos.

<div class="studio-steps" data-autoplay="4000" data-label="Results, export and convert in Studio">
  <figure><img src="../../assets/studio/after/01-results-list.webp" alt="Results lists every calibration Studio finds, with its kind, cameras, lens models and typical error."><figcaption>Results lists every calibration Studio finds, with its kind, cameras, lens models and typical error.</figcaption></figure>
  <figure><img src="../../assets/studio/after/02-export-pick-result.webp" alt="In Export, step 1 offers each result; one_camera_demo is selected, with its 1 camera found."><figcaption>In Export, step 1 offers each result; one_camera_demo is selected, with its 1 camera found.</figcaption></figure>
  <figure><img src="../../assets/studio/after/03-export-cameras.webp" alt="Step 2 lists the cameras; camera_0, Fisheye at 2592 x 1800, is chosen."><figcaption>Step 2 lists the cameras; camera_0, Fisheye at 2592 x 1800, is chosen.</figcaption></figure>
  <figure><img src="../../assets/studio/after/04-export-what-to-write.webp" alt="Step 3 turns on TI LDC mesh and Isaac Sim lens LUT; for the mesh the grid is 16 px, and the measured error is 0.048 / 0.13 px, marked Usable."><figcaption>Step 3 turns on TI LDC mesh and Isaac Sim lens LUT; for the mesh the grid is 16 px, and the measured error is 0.048 / 0.13 px, marked Usable.</figcaption></figure>
  <figure><img src="../../assets/studio/after/05-export-name-and-start.webp" alt="In step 4, name the export one_camera_demo_exports and choose Start the export."><figcaption>In step 4, name the export one_camera_demo_exports and choose Start the export.</figcaption></figure>
  <figure><img src="../../assets/studio/after/06-export-done.webp" alt="The job page lists the mesh as Usable, with typical and worst error of 0.047 / 0.13 px, and the LUT as Written."><figcaption>The job page lists the mesh as Usable, with typical and worst error of 0.047 / 0.13 px, and the LUT as Written.</figcaption></figure>
  <figure><img src="../../assets/studio/after/07-export-preview.webp" alt="The preview shows the test room as the camera sees it beside the room after the mesh correction."><figcaption>The preview shows the test room as the camera sees it beside the room after the mesh correction.</figcaption></figure>
  <figure><img src="../../assets/studio/after/08-convert-open-lens.webp" alt="In Convert, open a lensinfo.dsl; Studio draws the Kannala-Brandt lens and offers DS, EUCM, KB, RadTan and UCM as targets, with DS selected."><figcaption>In Convert, open a lensinfo.dsl; Studio draws the Kannala-Brandt lens and offers DS, EUCM, KB, RadTan and UCM as targets, with DS selected.</figcaption></figure>
  <figure><img src="../../assets/studio/after/09-convert-done.webp" alt="Convert to Double Sphere reports how closely the new model fits the stored views: 5.914 px RMS over 58 views, 95% under 9.99 px."><figcaption>Convert to Double Sphere reports how closely the new model fits the stored views: 5.914 px RMS over 58 views, 95% under 9.99 px.</figcaption></figure>
</div>

## What the result tells you

The mesh error is how far the stored mesh sends a corrected pixel from where the lens values say it belongs: here 0.047 px typical and 0.13 px worst, and Studio marks the mesh Usable. A mesh marked Do not use had shifts too large for the file; the [LDC how-to](../how-to/export_ldc_mesh.md#read-the-ldc-error) explains how to read the error.

Convert shows how closely the new model matches the stored views, 5.914 px RMS here for Kannala-Brandt to Double Sphere. Check that number against what you need before using the converted lens. The same conversion runs from a terminal as `ds-msp convert --lensinfo lensinfo.dsl --to ds --output ds.json`.

The preview pictures are drawn by Studio with the same interpolation the board uses; they simulate the correction and do not check it on a board. The [LDC how-to](../how-to/export_ldc_mesh.md#use-a-mesh-on-the-board) lists the settings to load a mesh with on the board.

Next: [Reference](reference.md).
