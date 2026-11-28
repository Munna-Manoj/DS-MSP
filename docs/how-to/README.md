# How-to guides

Task-oriented recipes: each page solves one concrete problem with the library, start to
finish, no theory. For the *why* behind a recipe, follow the links to
[Explanation](../explain/README.md); for complete signatures, see the
[API Reference](../reference/index.md).

## Recipes

Recipes available now:

- [Calibrate any model](calibrate_any_model.md) — recover intrinsics from a calibration board using any camera model.
- [Convert between models](convert_between_models.md) — translate a calibration from one model to another without images.
- [Convert from a calibration lensinfo](convert_with_lensinfo.md) — get another model, within about 1% of calibrating it directly on the tested cameras, from the 1 KB file every calibration writes.
- [Undistort images](undistort_images.md) — rectify a fisheye frame to a pinhole view, controlling the <abbr title="Field of View">FOV</abbr>-vs-border trade-off.
- [Solve PnP on fisheye](solve_pnp_on_fisheye.md) — recover camera pose from 3D-to-2D correspondences on wide-FOV data.
- [Export a TI LDC mesh](export_ldc_mesh.md) — generate the displacement LUT for on-chip hardware undistortion on TI Jacinto SoCs, from any camera model.
- [Export an Isaac Sim camera LUT](export_isaac_sim_lut.md) — reproduce any calibrated DS-MSP projection with `OmniLensDistortionLutAPI`.
- [Export LDC meshes and Isaac Sim LUTs](export_lens_files_in_studio.md) — write both for every
  camera, while calibrating or from values you already have, in Studio or with `ds-msp export`,
  with each mesh's measured error.
- [Read/write Kalibr YAML](read_write_kalibr.md) — load a Kalibr camchain into DS-MSP and write a model back out as Kalibr YAML.
- [Reproduce and audit a rig calibration](reproduce_rig_calibration.md) — verify immutable inputs,
  replay a calibration safely, interpret mismatches, and retain production evidence.
- [Calibrate a rig in DS-MSP Studio](calibrate_a_rig_in_studio.md) — set up a rig calibration
  in a browser, start it, watch it run and open its result, with no config file to write.
- [View rig results in DS-MSP Studio](view_rig_results_in_studio.md) — open a rig calibration
  in a browser: a verdict, the next steps, and per camera where the errors are and where the
  lens can be trusted.

/// note | More export targets
COLMAP and nerfstudio export are already available via `ds_msp.io` (`export_colmap`,
`export_nerfstudio`). A dedicated how-to page for them is coming soon.
///
