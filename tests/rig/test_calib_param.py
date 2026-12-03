"""MC-Calib calib_param.yml parsing + the single-file ``calibrate_from_config`` entry."""
import importlib.resources
import os
import sys
import textwrap

import numpy as np
import pytest

from ds_msp.rig.calib_param import calibrate_from_config, load_config

# Resolved the same way the shipped CLI resolves them (ds_msp/rig/cli.py's --init-config /
# --init-intrinsics), not a path relative to the test file -- these templates live inside the
# ds_msp package (ds_msp/rig/configs/) specifically so they ship as package data with
# `pip install ds-msp`; resolving them the same way here means a test failure here would also
# have caught them going missing from a real wheel.
_CONFIGS_DIR = importlib.resources.files("ds_msp.rig") / "configs"
_TEMPLATE = _CONFIGS_DIR / "calib_param.template.yml"
_INTRINSICS_TEMPLATE = _CONFIGS_DIR / "camera_intrinsics.template.yml"
_KEYPOINTS_TEMPLATE = _CONFIGS_DIR / "calib_param.keypoints.template.yml"
_ACCURACY_TEMPLATE = _CONFIGS_DIR / "accuracy_profile.template.json"


@pytest.mark.req("FR-RIG-004")
def test_keypoints_reuse_template_exists_and_parses():
    """The detect-once / calibrate-many template must ship and parse: keypoints reuse is the
    documented fast path (no image detection), so its template is a supported, tested artifact."""
    assert _KEYPOINTS_TEMPLATE.exists(), f"missing keypoints template at {_KEYPOINTS_TEMPLATE}"
    cfg = load_config(str(_KEYPOINTS_TEMPLATE))
    assert cfg.number_camera >= 1 and cfg.number_board >= 1
    assert cfg.keypoints_path is not None        # reuse mode points at a saved keypoints file
    assert _KEYPOINTS_TEMPLATE.read_text().lstrip().startswith("%YAML:1.0")


@pytest.mark.req("FR-RIG-002", "FR-RIG-005")
def test_base_template_exists_and_parses():
    """DS-MSP[rig] must always ship a base, parseable MC-Calib-compatible config template.

    Guards against the template going missing or drifting out of sync with the parser."""
    assert _TEMPLATE.exists(), f"missing base config template at {_TEMPLATE}"
    cfg = load_config(str(_TEMPLATE))
    # MC-Calib core keys are honored
    assert cfg.number_camera >= 1
    assert cfg.number_board >= 1 and len(cfg.boards) == cfg.number_board
    assert cfg.boards[0].n_x >= 2 and cfg.boards[0].n_y >= 2
    # default distortion_model 0 -> radtan; per-camera model list is materialized
    assert cfg.camera_models and all(isinstance(m, str) for m in cfg.camera_models)
    # the CLI --init-config copies exactly this file
    assert _TEMPLATE.read_text().lstrip().startswith("%YAML:1.0")


def _write_cfg(tmp_path, body):
    p = tmp_path / "calib_param.yml"
    p.write_text("%YAML:1.0\n" + textwrap.dedent(body))
    return str(p)


@pytest.mark.req("FR-RIG-024")
def test_accuracy_profile_template_ships_and_config_path_resolves(tmp_path):
    from ds_msp.rig.accuracy import load_accuracy_profile

    assert _ACCURACY_TEMPLATE.exists()
    profile = load_accuracy_profile(_ACCURACY_TEMPLATE)
    assert profile.length_unit == "m" and len(profile.roi_points) > 1
    cfgp = _write_cfg(tmp_path, """
        number_camera: 1
        accuracy_profile_path: "profiles/deployment.json"
    """)
    assert load_config(cfgp).accuracy_profile_path == str(tmp_path / "profiles/deployment.json")


@pytest.mark.req("FR-RIG-024")
def test_cli_can_emit_accuracy_profile_template(tmp_path, monkeypatch):
    from ds_msp.rig.accuracy import load_accuracy_profile
    from ds_msp.rig.cli import main

    out = tmp_path / "accuracy.json"
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate-rig", "--init-accuracy-profile", str(out)])
    main()
    assert load_accuracy_profile(out).sha256


# --- true/false config booleans (replacing the old, confusing 0/1 numeric convention) ---

@pytest.mark.req("FR-RIG-015")
def test_bool_config_fields_accept_true_false(tmp_path):
    """The new, intuitive form: every genuinely-boolean field written as true/false."""
    cfgp = _write_cfg(tmp_path, """
        number_camera: 1
        fix_intrinsic: true
        save_detection: true
        save_reprojection: false
        verbose: false
        webviewer: false
    """)
    cfg = load_config(cfgp)
    assert cfg.fix_intrinsic is True
    assert cfg.save_detection is True
    assert cfg.save_reprojection is False
    assert cfg.verbose is False
    assert cfg.webviewer is False


@pytest.mark.req("FR-RIG-015")
def test_bool_config_fields_still_accept_legacy_0_1_and_match_true_false(tmp_path):
    """Backward compatibility: older config files wrote these as 0/1. Both forms must parse to
    the identical RigConfig, so no existing config file breaks when DS-MSP is upgraded."""
    legacy_dir, modern_dir = tmp_path / "legacy", tmp_path / "modern"
    legacy_dir.mkdir()
    modern_dir.mkdir()
    legacy = _write_cfg(legacy_dir, """
        number_camera: 1
        fix_intrinsic: 1
        save_detection: 1
        save_reprojection: 0
        verbose: 0
        webviewer: 0
    """)
    modern = _write_cfg(modern_dir, """
        number_camera: 1
        fix_intrinsic: true
        save_detection: true
        save_reprojection: false
        verbose: false
        webviewer: false
    """)
    cfg_legacy = load_config(legacy)
    cfg_modern = load_config(modern)
    for field in ("fix_intrinsic", "save_detection", "save_reprojection", "verbose", "webviewer"):
        assert isinstance(getattr(cfg_legacy, field), bool)
        assert getattr(cfg_legacy, field) == getattr(cfg_modern, field)


@pytest.mark.req("FR-RIG-015")
def test_bool_config_field_strips_a_trailing_inline_comment(tmp_path):
    """cv2.FileStorage does NOT strip a trailing `# comment` from an unquoted bareword value
    (verified against the real parser -- it does for numeric 0/1, not for true/false), so a
    real config file like configs/calib_param.template.yml, with `webviewer: true  # ...`,
    must still parse correctly rather than choking on 'true  # ...' as an unrecognized value."""
    cfgp = _write_cfg(tmp_path, """
        number_camera: 1
        fix_intrinsic: false               # comment on the same line, exactly like the templates
        webviewer: true    # another inline comment
    """)
    cfg = load_config(cfgp)
    assert cfg.fix_intrinsic is False
    assert cfg.webviewer is True


@pytest.mark.req("FR-RIG-015")
def test_bool_config_field_errors_clearly_on_a_colon_in_an_unquoted_inline_comment(tmp_path):
    """A much more severe, previously-hidden cv2.FileStorage quirk: an unquoted true/false whose
    trailing comment contains a ':' (e.g. `false: refine // true: hold fixed`, exactly the
    style this repo's own templates originally used) makes the parser misread the VALUE as a
    nested mapping (isMap() true, not isString()) -- _scalar then silently falls through to a
    DBL_MAX sentinel, which `bool(int(...))` turns into a wrong `True` with NO error at all. This
    must instead raise a clear, actionable error (the real fix: quote the value)."""
    cfgp = _write_cfg(tmp_path, """
        number_camera: 1
        fix_intrinsic: false   # false: refine  //  true: hold fixed
    """)
    with pytest.raises(ValueError, match="quote"):
        load_config(cfgp)


@pytest.mark.req("FR-RIG-015")
def test_bool_config_field_quoted_value_is_safe_even_with_a_colon_in_the_comment(tmp_path):
    """The documented, templates-wide fix for the colon-in-comment quirk: quoting the value
    sidesteps it entirely, regardless of what the trailing comment says."""
    cfgp = _write_cfg(tmp_path, """
        number_camera: 1
        fix_intrinsic: "false"   # false: refine  //  true: hold fixed
    """)
    cfg = load_config(cfgp)
    assert cfg.fix_intrinsic is False


@pytest.mark.req("FR-RIG-015")
def test_bool_config_field_rejects_an_unrecognized_value(tmp_path):
    cfgp = _write_cfg(tmp_path, """
        number_camera: 1
        fix_intrinsic: maybe
    """)
    with pytest.raises(ValueError, match="fix_intrinsic"):
        load_config(cfgp)


# --- noise_bound configurability (GNC-TLS on/off from config, FR-RIG-019) ---

@pytest.mark.req("FR-RIG-019")
def test_noise_bound_defaults_to_gnc_tls_on_unchanged_for_existing_configs(tmp_path):
    """The pre-existing default (GNC-TLS active, noise_bound=1.0) must be untouched --
    no config that doesn't mention noise_bound moves."""
    cfgp = _write_cfg(tmp_path, "number_camera: 1\n")
    assert load_config(cfgp).noise_bound == 1.0


@pytest.mark.req("FR-RIG-019")
def test_noise_bound_le_zero_disables_gnc_tls(tmp_path):
    """noise_bound<=0 (physically meaningless as a pixel sigma) is the config-layer sentinel for
    None -- the only way to express "plain robust IRLS, no GNC-TLS" from calib_param.yml,
    since refine() routes to the GNC-TLS path whenever noise_bound is not None."""
    cfgp = _write_cfg(tmp_path, "number_camera: 1\nnoise_bound: 0\n")
    assert load_config(cfgp).noise_bound is None


@pytest.mark.req("FR-RIG-019")
def test_noise_bound_honors_set_override(tmp_path):
    """noise_bound previously did not honor --set/overrides at all, unlike every other config
    field (path_key, _bool_field) -- a real gap closed by _noise_bound_field."""
    cfgp = _write_cfg(tmp_path, "number_camera: 1\nnoise_bound: 1.0\n")
    assert load_config(cfgp, overrides={"noise_bound": 0}).noise_bound is None
    assert load_config(cfgp, overrides={"noise_bound": 0.5}).noise_bound == 0.5


# --- trust-layer config fields (observability audit + certificate, FR-RIG-021/022) ---

@pytest.mark.req("FR-RIG-021")
def test_audit_gate_defaults_to_warn_parses_all_modes_and_honors_overrides(tmp_path):
    """The observability audit is default-ON (warn): a config that never mentions it still
    gets the audit attached -- its whole value is catching a capture the user did not
    suspect. refuse/off are explicit choices; --set audit_gate=... works like other fields."""
    assert load_config(_write_cfg(tmp_path, "number_camera: 1\n")).audit_gate == "warn"
    for mode in ("off", "warn", "refuse"):
        d = tmp_path / f"mode_{mode}"
        d.mkdir()
        cfg = load_config(_write_cfg(d, f"number_camera: 1\naudit_gate: {mode}\n"))
        assert cfg.audit_gate == mode
    d = tmp_path / "ovr"
    d.mkdir()
    cfgp = _write_cfg(d, "number_camera: 1\n")
    assert load_config(cfgp, overrides={"audit_gate": "refuse"}).audit_gate == "refuse"


@pytest.mark.req("FR-RIG-021")
def test_audit_gate_rejects_unknown_mode(tmp_path):
    with pytest.raises(ValueError, match="audit_gate"):
        load_config(_write_cfg(tmp_path, "number_camera: 1\naudit_gate: maybe\n"))


@pytest.mark.req("FR-RIG-022")
def test_certify_defaults_off_and_is_settable(tmp_path):
    """The rotation-backbone certificate is opt-in (like report_covariance)."""
    assert load_config(_write_cfg(tmp_path, "number_camera: 1\n")).certify is False
    d = tmp_path / "on"
    d.mkdir()
    assert load_config(_write_cfg(d, "number_camera: 1\ncertify: true\n")).certify is True


@pytest.mark.req("FR-RIG-014")
def test_webviewer_defaults_true_and_is_independent_of_verbose(tmp_path):
    """`webviewer` must default to the pre-existing always-on behavior (no silent UX change for
    configs that don't mention it), and must be settable independently of `verbose` -- a headless
    run wants webviewer=false with verbose still true (terminal progress, no browser)."""
    cfgp = _write_cfg(tmp_path, """
        number_camera: 1
        verbose: true
    """)
    cfg = load_config(cfgp)
    assert cfg.webviewer is True                # default, even though verbose was set explicitly
    assert cfg.verbose is True

    other_dir = tmp_path / "b"
    other_dir.mkdir()
    cfgp2 = _write_cfg(other_dir, """
        number_camera: 1
        verbose: true
        webviewer: false
    """)
    cfg2 = load_config(cfgp2)
    assert cfg2.verbose is True and cfg2.webviewer is False


@pytest.mark.req("FR-RIG-014")
def test_calibrate_from_config_constructs_animator_from_webviewer_not_verbose(tmp_path, monkeypatch):
    """The live browser view must be gated by `webviewer`, decoupled from `verbose` (terminal
    progress lines) -- this is the exact wiring bug this test would have caught: passing
    `verbose=cfg.verbose` to WebLive3DAnimator would silently re-couple the two.

    ``calibrate_from_config`` does ``from .web3d import WebLive3DAnimator`` as a *function-local*
    import (deliberately, so importing ``ds_msp.rig.calib_param`` alone never pulls in the
    http.server/webbrowser machinery) -- so the patch target is ``ds_msp.rig.web3d``, the module
    the name is actually resolved from at call time, not ``calib_param``'s own namespace."""
    import ds_msp.rig.calib_param as calib_param_mod
    import ds_msp.rig.web3d as web3d_mod

    captured = {}

    class _StopHere(Exception):
        pass

    class _FakeAnimator:
        def __init__(self, *a, verbose=True, **k):
            captured["verbose"] = verbose

        def bind_scene(self, *a, **k):
            pass

    def _boom(*a, **k):
        raise _StopHere()

    monkeypatch.setattr(web3d_mod, "WebLive3DAnimator", _FakeAnimator)
    monkeypatch.setattr(calib_param_mod, "_detect_obs", _boom)
    monkeypatch.setattr(calib_param_mod, "_try_load_object", lambda cfg: None)
    monkeypatch.setattr(calib_param_mod, "_reconstruct", _boom)

    cfgp = _write_cfg(tmp_path, """
        number_camera: 1
        number_board: 1
        verbose: true
        webviewer: false
    """)
    with pytest.raises(_StopHere):
        calibrate_from_config(cfgp)
    assert captured["verbose"] is False           # cfg.webviewer, NOT cfg.verbose (which was True)


@pytest.mark.req("FR-RIG-002", "FR-RIG-005")
def test_parse_models_precedence(tmp_path):
    # camera_models (extension) overrides distortion_model
    cfg = load_config(_write_cfg(tmp_path, """
        number_camera: 3
        number_board: 1
        number_x_square: 5
        number_y_square: 5
        square_size: 0.192
        distortion_model: 0
        camera_models: [ ds, ucm, eucm ]
        keypoints_path: "None"
        root_path: "None"
    """))
    assert cfg.camera_models == ["ds", "ucm", "eucm"]
    assert cfg.number_board == 1 and cfg.boards[0].n_x == 5


@pytest.mark.req("FR-RIG-005")
def test_distortion_model_mapping(tmp_path):
    # 0 -> radtan (Brown), 1 -> kb (Kannala); per-camera overrides the global
    cfg = load_config(_write_cfg(tmp_path, """
        number_camera: 3
        number_board: 1
        distortion_model: 1
        distortion_per_camera: [ 0, 1, 0 ]
        keypoints_path: "None"
    """))
    assert cfg.camera_models == ["radtan", "kb", "radtan"]


_S2 = "../MC-Calib/Blender_Images/Scenario_2"


@pytest.mark.req("FR-RIG-002")
@pytest.mark.skipif(not os.path.isdir(os.path.join(_S2, "Images")),
                    reason="Blender Scenario_2 images not present")
def test_calibrate_from_config_raw_images(tmp_path):
    """One config file → raw images → output with the legacy baseline diagnostic under 1%."""
    cfgp = "../MC-Calib/configs/Blender_Images/calib_param_synth_Scenario2.yml"
    ov = {"root_path": os.path.abspath(os.path.join(_S2, "Images")),
          "keypoints_path": "None", "save_path": str(tmp_path),
          "camera_models": ["radtan", "ucm", "eucm", "ds", "radtan"]}
    res = calibrate_from_config(cfgp, ov)
    assert res["models"] == {0: "radtan", 1: "ucm", 2: "eucm", 3: "ds", 4: "radtan"}
    assert res["metrics"]["worst_baseline_pct_vs_gt"] < 1.0
    for fn in ("calibrated_cameras_data.yml", "calibrated_objects_data.yml",
               "calibrated_objects_pose_data.yml"):
        assert (tmp_path / fn).exists()


# --- intrinsic initialization from cam_params_path (init_K seeding + model conversion) ---

@pytest.mark.req("FR-RIG-003")
def test_init_model_native_is_exact_and_conversion_reproduces_lens():
    """``_init_model`` returns the file's native params for the matching model, and converts the
    *same lens* into another model so it reprojects the source over the FOV (sub-pixel for a
    moderate fisheye — the "two models, one camera" identity used by the fixed-intrinsic path)."""
    from ds_msp.io.mccalib import CameraGT
    from ds_msp.models.kb import KannalaBrandtModel
    from ds_msp.rig.calib_param import _init_model, _source_model

    K = np.array([[420.0, 0, 320.0], [0, 421.0, 240.0], [0, 0, 1.0]])
    kb = CameraGT(K=K, dist=np.array([-0.02, 0.004, -0.001, 0.0003]), pose=np.eye(4))
    wh = (640, 480)

    native = _init_model(kb, "kb", wh)                       # native: exact stored params
    assert native.name == "kb"
    assert np.allclose(native.params, KannalaBrandtModel(K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                                                         *kb.dist).params)

    src = _source_model(kb)
    uu, vv = np.meshgrid(np.linspace(0.1 * wh[0], 0.9 * wh[0], 30),
                         np.linspace(0.1 * wh[1], 0.9 * wh[1], 30))
    pix = np.column_stack([uu.ravel(), vv.ravel()])
    rays, val = src.unproject(pix)
    val = np.asarray(val).ravel().astype(bool)
    rays, pix = np.asarray(rays, float)[val], pix[val]
    for name in ("ucm", "eucm", "ds"):
        m = _init_model(kb, name, wh)
        assert m.name == name
        uv, ok = m.project(rays)
        ok = np.asarray(ok).ravel().astype(bool)
        rms = float(np.sqrt(np.mean(np.sum((uv[ok] - pix[ok]) ** 2, axis=1))))
        assert rms < 1.0, f"{name} conversion RMS {rms:.3f}px"


# --- camera_parameters yaml: explicit per-camera model + the intrinsics policy ---------------

@pytest.mark.req("FR-RIG-003", "FR-RIG-005")
def test_intrinsics_template_states_and_round_trips_every_model():
    """The shipped camera-intrinsics template names every DS-MSP model and round-trips through the
    reader + reconstructor to the exact same model (the inverse of how the rig serializes them)."""
    from ds_msp.io.mccalib import _load_cameras
    from ds_msp.rig.calib_param import _provided_model_name, _source_model

    assert _INTRINSICS_TEMPLATE.exists(), f"missing intrinsics template at {_INTRINSICS_TEMPLATE}"
    cams, _ = _load_cameras(str(_INTRINSICS_TEMPLATE))
    expect = {0: "radtan", 1: "kb", 2: "ucm", 3: "eucm", 4: "ds"}
    assert set(cams) == set(expect)
    for c, name in expect.items():
        assert _provided_model_name(cams[c]) == name          # model read from the file's statement
        assert _source_model(cams[c]).name == name            # and reconstructed natively


def _cfg(cam_params_path, fix, models):
    from ds_msp.rig.calib_param import RigConfig
    return RigConfig(boards=[], number_camera=len(models), camera_models=models,
                     root_path=None, cam_prefix="Cam_", keypoints_path=None,
                     fix_intrinsic=fix, cam_params_path=cam_params_path, save_path=None,
                     camera_params_file_name="", save_detection=False, save_reprojection=False,
                     ransac_threshold=10.0, number_iterations=1000, he_approach=0)


@pytest.mark.req("FR-RIG-003")
def test_fix_intrinsic_holds_matching_model_natively():
    from ds_msp.rig.calib_param import _resolve_init_intrinsics
    cfg = _cfg(str(_INTRINSICS_TEMPLATE), True, ["radtan"])
    init_cameras, init_K = _resolve_init_intrinsics(cfg, [0], {0: "radtan"}, {0: (1280, 960)})
    assert init_cameras[0].name == "radtan" and 0 in init_K


@pytest.mark.req("FR-RIG-003")
def test_fix_intrinsic_model_mismatch_is_an_error():
    from ds_msp.rig.calib_param import _resolve_init_intrinsics
    cfg = _cfg(str(_INTRINSICS_TEMPLATE), True, ["ds"])     # cam 0 is stored as radtan
    with pytest.raises(ValueError, match="must match"):
        _resolve_init_intrinsics(cfg, [0], {0: "ds"}, {0: (1280, 960)})


@pytest.mark.req("FR-RIG-003")
def test_fix_intrinsic_missing_camera_is_an_error():
    from ds_msp.rig.calib_param import _resolve_init_intrinsics
    cfg = _cfg(str(_INTRINSICS_TEMPLATE), True, ["radtan"])
    with pytest.raises(ValueError, match="no intrinsics"):
        _resolve_init_intrinsics(cfg, [99], {99: "radtan"}, {99: (1280, 960)})


@pytest.mark.req("FR-RIG-003")
def test_fix_intrinsic_without_file_is_an_error():
    from ds_msp.rig.calib_param import _resolve_init_intrinsics
    cfg = _cfg(None, True, ["radtan"])
    with pytest.raises(FileNotFoundError):
        _resolve_init_intrinsics(cfg, [0], {0: "radtan"}, {0: (1280, 960)})


@pytest.mark.req("FR-RIG-003")
def test_optimize_model_mismatch_warns_and_converts(capsys):
    from ds_msp.rig.calib_param import _resolve_init_intrinsics
    cfg = _cfg(str(_INTRINSICS_TEMPLATE), False, ["ds"])    # cam 0 stored radtan, chosen ds
    init_cameras, init_K = _resolve_init_intrinsics(cfg, [0], {0: "ds"}, {0: (1280, 960)})
    assert init_cameras[0].name == "ds" and 0 in init_K     # converted into the chosen model
    err = capsys.readouterr().err
    assert "WARNING" in err and "convert()" in err


@pytest.mark.req("FR-RIG-003")
def test_no_intrinsics_file_initializes_from_scratch():
    from ds_msp.rig.calib_param import _resolve_init_intrinsics
    cfg = _cfg(None, False, ["radtan"])
    assert _resolve_init_intrinsics(cfg, [0], {0: "radtan"}, {0: (1280, 960)}) == (None, None)


def test_init_K_seeds_front_end_and_bypasses_heterogeneous_consensus():
    """A provided ``init_K`` seeds each camera's focal and bypasses the cross-camera focal
    consensus reset, so a rig whose cameras have very different focals (a mixed-resolution /
    mixed-lens rig) is not collapsed onto the median focal."""
    from ds_msp.models.radtan import RadTanModel
    from ds_msp.rig.calibrate import make_bundle_front_end, paraxial_focal

    from ._synth import make_rig

    w, h = 1280, 960

    def mf(cam_id, rng):
        f = 820.0 if cam_id == 0 else 380.0                  # >25% apart -> consensus would reset
        return RadTanModel(f, f, w / 2, h / 2, -0.05, 0.01, 0.0, 0.0, 0.0)

    obj, obs, img_size, _gt_ext, gt_models = make_rig(n_cam=2, n_frame=40, w=w, h=h,
                                                      model_factory=mf, seed=3)
    from collections import defaultdict
    obs_by_cam = defaultdict(list)
    for o in obs:
        obs_by_cam[o.cam_id].append(o)
    init_K = {c: gt_models[c].K for c in (0, 1)}
    cams = make_bundle_front_end({0: "radtan", 1: "radtan"}, init_K=init_K)(obj, obs_by_cam, img_size)
    # the low-focal camera keeps its own focal, not the ~600 median it would be reset to.
    assert abs(paraxial_focal(cams[1])[0] - 380.0) / 380.0 < 0.1
    assert abs(paraxial_focal(cams[0])[0] - 820.0) / 820.0 < 0.1


@pytest.mark.req("FR-RIG-004")
def test_try_load_object_ignores_stray_file_in_save_path(tmp_path):
    """A ``calibrated_objects_data.yml`` left in ``save_path`` by an earlier run of this (or any
    other) config must NOT be silently reused when ``object_path``/``keypoints_path`` are both
    unset -- that combination is an explicit "reconstruct from scratch" declaration, and
    honoring it must not depend on whatever state ``save_path`` happens to already be in.

    Regression for a real bug: ``_try_load_object`` used to also check
    ``<save_path>/calibrated_objects_data.yml`` unconditionally, so a "from scratch" config
    would silently warm-start from a stray prior run's output the moment its save_path was
    reused -- non-reproducible, undisclosed, and specifically NOT the documented opt-in reuse
    contract (the rig config reference, Reusing detections: point ``keypoints_path``/``object_path`` at a saved
    file explicitly). Planted content is deliberately invalid YAML for this schema: if the fix
    regresses, ``_try_load_object`` will try to load it and blow up loudly instead of silently
    passing.
    """
    from ds_msp.rig.calib_param import RigConfig, _try_load_object

    save_dir = tmp_path / "save"
    save_dir.mkdir()
    (save_dir / "calibrated_objects_data.yml").write_text("not a real calibrated_objects_data.yml")

    cfg = RigConfig(
        boards=[], number_camera=1, camera_models=["radtan"], root_path=str(tmp_path),
        cam_prefix="Cam_", keypoints_path=None, fix_intrinsic=False, cam_params_path=None,
        save_path=str(save_dir), camera_params_file_name="", save_detection=False,
        save_reprojection=False, ransac_threshold=10.0, number_iterations=1000, he_approach=0,
        object_path=None,
    )
    assert _try_load_object(cfg) is None


@pytest.mark.req("FR-RIG-004")
def test_try_load_object_warns_on_target_next_to_keypoints(tmp_path, monkeypatch, capsys):
    """Reusing the target found next to ``keypoints_path`` is the documented opt-in, but it skips
    reconstruction, and pointing at an earlier run's output folder triggers it by accident. The
    run must say so. An explicit ``object_path`` is a deliberate choice and stays silent."""
    import ds_msp.rig.calib_param as cp

    kp = tmp_path / "detected_keypoints_data.yml"
    kp.write_text("")
    target = tmp_path / "calibrated_objects_data.yml"
    target.write_text("")
    monkeypatch.setattr(cp, "_load_object", lambda path: path)
    base = dict(boards=[], number_camera=1, camera_models=["radtan"], root_path=None,
                cam_prefix="Cam_", fix_intrinsic=False, cam_params_path=None,
                save_path=str(tmp_path / "out"), camera_params_file_name="", save_detection=False,
                save_reprojection=False, ransac_threshold=10.0, number_iterations=1000,
                he_approach=0)

    assert cp._try_load_object(cp.RigConfig(**base, keypoints_path=str(kp), object_path=None)) \
        == str(target)
    assert "reconstruction is skipped" in capsys.readouterr().err

    assert cp._try_load_object(cp.RigConfig(**base, keypoints_path=str(kp),
                                            object_path=str(target))) == str(target)
    assert "WARNING" not in capsys.readouterr().err


@pytest.mark.req("FR-RIG-002")
@pytest.mark.parametrize("n_board", [1, 2])
def test_a_board_found_in_no_image_is_reported_as_that(tmp_path, n_board):
    """A board description that does not match the target used to end in
    ``IndexError: list index out of range``."""
    import cv2

    for cam in ("Cam_001", "Cam_002"):
        (tmp_path / "Images" / cam).mkdir(parents=True)
        for k in range(3):
            cv2.imwrite(str(tmp_path / "Images" / cam / f"{k:04d}.png"),
                        np.full((120, 160), 128, np.uint8))
    cfgp = _write_cfg(tmp_path, f"""
        number_camera: 2
        number_board: {n_board}
        number_x_square: 9
        number_y_square: 7
        root_path: "{tmp_path / 'Images'}"
        save_path: "{tmp_path / 'out'}/"
        verbose: "false"
        webviewer: "false"
        """)
    with pytest.raises(ValueError, match="board was not found in any image.*9 x 7"):
        calibrate_from_config(cfgp)
