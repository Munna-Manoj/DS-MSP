# How-to guides

Task-oriented recipes: each page solves one concrete problem with the library, start to
finish, no theory. For the *why* behind a recipe, follow the links to
[Explanation](../explain/README.md); for complete signatures, see the
[API Reference](../reference/index.md).

## Recipes

- [Calibrate any model](calibrate_any_model.md) — recover intrinsics from a calibration board using any camera model.
- [Convert between models](convert_between_models.md) — translate a calibration from one model to another without images.
- [Convert from a calibration lensinfo](convert_with_lensinfo.md) — get another model, within about 1% of calibrating it directly on the tested cameras, from the 1 KB file every calibration writes.
- [Undistort images](undistort_images.md) — rectify a fisheye frame to a pinhole view, controlling the <abbr title="Field of View">FOV</abbr>-vs-border trade-off.
- [Solve PnP on fisheye](solve_pnp_on_fisheye.md) — recover camera pose from 3D-to-2D correspondences on wide-FOV data.
- [Export a TI LDC mesh](export_ldc_mesh.md) — generate the displacement LUT for on-chip hardware undistortion on TI Jacinto SoCs, from any camera model.
- [Export an Isaac Sim camera LUT](export_isaac_sim_lut.md) — reproduce any calibrated DS-MSP projection with `OmniLensDistortionLutAPI`.
- [Read/write Kalibr YAML](read_write_kalibr.md) — load a Kalibr camchain into DS-MSP and write a model back out as Kalibr YAML.
- [Studio tutorial](../studio-tutorial/index.md): calibrate live, from a folder, a stereo pair or a rig in
  the browser, then export lens files or convert the lens.

There is no how-to page for COLMAP or nerfstudio export yet. The exporters exist in `ds_msp.io`
(`export_colmap`, `export_nerfstudio`); their signatures are in the
[I/O reference](../reference/io.md).
