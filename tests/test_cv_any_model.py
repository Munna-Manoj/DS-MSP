"""OpenCV-shaped operations must dispatch through the camera contract."""
import cv2
import numpy as np
import pytest

from ds_msp import cv
from ds_msp.models.registry import _BY_NAME

pytestmark = pytest.mark.req("FR-INTEROP-001")


class ContractCamera:
    """Unregistered camera: fail if the adapter guesses a concrete model."""
    K = np.array([[80., 0., 32.], [0., 85., 24.], [0., 0., 1.]])

    def project(self, points):
        points = np.asarray(points, float)
        valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
        safe = np.where(valid, points[..., 2], 1)
        uv = points[..., :2] / safe[..., None]
        uv = uv * np.diag(self.K)[:2] + self.K[:2, 2]
        return np.where(valid[..., None], uv, 0), valid

    def unproject(self, pixels):
        pixels = np.asarray(pixels, float)
        valid = np.isfinite(pixels).all(axis=-1) & (pixels[..., 0] >= 0)
        xy = (pixels - self.K[:2, 2]) / np.diag(self.K)[:2]
        rays = np.concatenate([xy, np.ones((*xy.shape[:-1], 1))], axis=-1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        return np.where(valid[..., None], rays, 0), valid


@pytest.fixture(params=[*_BY_NAME, "custom"])
def camera(request):
    return ContractCamera() if request.param == "custom" else _BY_NAME[request.param].sample()


def test_projection_roundtrip_and_pose(camera):
    rng = np.random.default_rng(812)
    points = rng.uniform(-.4, .4, (30, 3))
    rvec, tvec = np.array([.1, -.07, .04]), np.array([.04, -.03, 3.])
    rotation = cv2.Rodrigues(rvec)[0]
    world = points @ rotation.T + tvec
    expected, valid = camera.project(world)
    assert valid.all()
    actual, jacobian = cv.projectPoints(points[:, None, :], rvec, tvec, model=camera)
    assert actual.shape == (30, 1, 2) and jacobian is None
    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-9)
    normalized = cv.undistortPoints(actual, model=camera)
    np.testing.assert_allclose(normalized[:, 0], world[:, :2] / world[:, 2:], atol=1e-7)
    recovered = cv.distortPoints(normalized, model=camera)
    np.testing.assert_allclose(recovered, actual, atol=1e-5)
    ok, rv, tv = cv.solvePnP(points, actual, model=camera)
    assert ok and rv.shape == tv.shape == (3, 1)
    np.testing.assert_allclose(cv2.Rodrigues(rv)[0], rotation, atol=1e-6)
    np.testing.assert_allclose(tv.ravel(), tvec, atol=1e-6)


def test_rotated_map_image_and_matrix(camera):
    size = (64, 48)
    target = np.array([[90., 2., 31.], [0., 95., 23.], [0., 0., 1.]])
    rotation = cv2.Rodrigues(np.array([.05, -.1, .02]))[0]
    mx, my = cv.initUndistortRectifyMap(R=rotation, P=target, size=size, model=camera)
    grid = np.stack(np.meshgrid(np.arange(64), np.arange(48)), axis=-1)
    rays = np.concatenate([grid, np.ones((48, 64, 1))], axis=-1) @ np.linalg.inv(target).T
    expected, valid = camera.project(rays @ rotation)
    np.testing.assert_allclose(mx[valid], expected[..., 0][valid], atol=1e-4)
    np.testing.assert_allclose(my[valid], expected[..., 1][valid], atol=1e-4)
    assert mx.dtype == my.dtype == np.float32
    packed, weights = cv.initUndistortRectifyMap(R=rotation, P=target, size=size,
                                               m1type=cv2.CV_16SC2, model=camera)
    assert packed.shape == (48, 64, 2) and packed.dtype == np.int16
    assert weights.shape == (48, 64)
    combined, unused = cv.initUndistortRectifyMap(P=target, size=size,
                                                m1type=cv2.CV_32FC2, model=camera)
    assert combined.shape == (48, 64, 2) and unused is None
    # A pixel and its remap entry refer to the same rectified camera.
    pixels = np.array([[31., 23.], [15., 12.]])
    source, _ = camera.project(np.c_[pixels, np.ones(2)] @ np.linalg.inv(target).T @ rotation)
    back = cv.undistortPoints(source, R=rotation, P=target, model=camera)
    np.testing.assert_allclose(back[:, 0], pixels, atol=1e-6)
    img = np.arange(64 * 48, dtype=np.uint8).reshape(48, 64)
    out = cv.undistortImage(img, Knew=target, model=camera)
    ix, iy = cv.initUndistortRectifyMap(P=target, size=size, model=camera)
    np.testing.assert_array_equal(out, cv2.remap(img, ix, iy, cv2.INTER_LINEAR))
    k = cv.estimateNewCameraMatrixForUndistortRectify(image_size=size, model=camera)
    assert k.shape == (3, 3) and np.isfinite(k).all()


def test_invalid_points_and_behind_rectified_plane():
    camera = ContractCamera()
    uv, _ = cv.projectPoints([[0, 0, -1]], np.zeros(3), np.zeros(3), model=camera)
    assert np.isnan(uv).all()
    assert np.isnan(cv.undistortPoints([[-1., 2.]], model=camera)).all()
    flip = np.diag([-1., 1., -1.])
    assert np.isnan(cv.undistortPoints([[32., 24.]], R=flip, model=camera)).all()
    mx, my = cv.initUndistortRectifyMap(R=flip, P=camera.K, size=(4, 3), model=camera)
    assert (mx == -1).all() and (my == -1).all()


@pytest.mark.parametrize("n", [0, 1])
def test_empty_and_single_points(n):
    camera = ContractCamera()
    pts = np.tile([0., 0., 1.], (n, 1))
    uv, _ = cv.projectPoints(pts, np.zeros(3), np.zeros(3), model=camera)
    assert uv.shape == (n, 1, 2)
    assert cv.undistortPoints(uv, model=camera).shape == (n, 1, 2)
    assert cv.distortPoints(np.zeros((n, 2)), model=camera).shape == (n, 1, 2)


def test_ambiguous_camera_arguments_rejected():
    with pytest.raises(ValueError, match="model.*K.*D"):
        cv.projectPoints([[0., 0., 1.]], np.zeros(3), np.zeros(3),
                         K=np.eye(3), D=np.zeros(2), model=ContractCamera())


@pytest.mark.parametrize("name", ["kb", "radtan"])
def test_native_opencv_projection_oracle(name):
    camera = _BY_NAME[name].sample()
    points = np.array([[-.3, .2, 2.], [.1, -.4, 3.], [.5, .6, 2.]])[:, None, :]
    rv, tv = np.array([.03, .02, -.01]), np.array([.1, .02, .5])
    native = cv2.fisheye.projectPoints if name == "kb" else cv2.projectPoints
    expected = native(points, rv, tv, camera.K, camera.distortion)[0]
    actual = cv.projectPoints(points, rv, tv, model=camera)[0]
    np.testing.assert_allclose(actual, expected, atol=1e-7)


@pytest.mark.parametrize('name,family', [('kb', 'fisheye'), ('radtan', 'pinhole')])
def test_native_calibration_roundtrip(name, family):
    source = _BY_NAME[name].sample()
    K, D, actual_family = cv.toOpenCV(source)
    assert actual_family == family
    restored = cv.fromOpenCV(K, D, family=family)
    np.testing.assert_array_equal(restored.params, source.params)
    K[:] = 0
    D[:] = 0
    np.testing.assert_array_equal(restored.params, source.params)


@pytest.mark.parametrize('D', [None, [], [0., 0., 0., 0.], [0.] * 5])
def test_native_pinhole_zero_distortion(D):
    camera = cv.fromOpenCV(np.eye(3), D, family='pinhole')
    np.testing.assert_array_equal(camera.distortion, np.zeros(5))


@pytest.mark.parametrize('name', ['ds', 'ucm', 'eucm'])
def test_native_export_refuses_wrong_distortion_semantics(name):
    with pytest.raises(ValueError, match='no exact native OpenCV'):
        cv.toOpenCV(_BY_NAME[name].sample())


@pytest.mark.parametrize('D,family', [([0.] * 8, 'pinhole'), ([0.] * 12, 'pinhole'),
                                     ([0.] * 14, 'pinhole'), ([0., 0.], 'fisheye'),
                                     ([np.nan] * 4, 'fisheye'), ([0.] * 4, 'auto')])
def test_native_import_rejects_unsupported_calibrations(D, family):
    with pytest.raises(ValueError):
        cv.fromOpenCV(np.eye(3), D, family=family)


def test_native_import_rejects_skew():
    K = np.eye(3)
    K[0, 1] = .01
    with pytest.raises(ValueError, match='zero skew'):
        cv.fromOpenCV(K, np.zeros(4), family='fisheye')


def test_explicit_options_are_not_silently_ignored():
    camera = ContractCamera()
    with pytest.raises(ValueError, match='alpha'):
        cv.distortPoints([[0., 0.]], alpha=.1, model=camera)
    with pytest.raises(ValueError, match='jacobian'):
        cv.projectPoints([[0., 0., 1.]], np.zeros(3), np.zeros(3),
                         jacobian=np.empty((2, 10)), model=camera)
    with pytest.raises(ValueError, match='useExtrinsicGuess'):
        cv.solvePnP(np.zeros((4, 3)), np.zeros((4, 2)), model=camera, useExtrinsicGuess=True)
    for name in ('rvec', 'tvec'):
        with pytest.raises(ValueError, match='rvec/tvec'):
            cv.solvePnP(np.zeros((4, 3)), np.zeros((4, 2)), model=camera,
                        **{name: np.zeros((3, 1))})
    with pytest.raises(ValueError, match='m1type'):
        cv.initUndistortRectifyMap(size=(4, 3), model=camera, m1type=-9)
    with pytest.raises(ValueError, match='nonidentity R'):
        cv.estimateNewCameraMatrixForUndistortRectify(image_size=(4, 3), model=camera,
                                                    R=np.diag([-1., -1., 1.]))
    base = cv.estimateNewCameraMatrixForUndistortRectify(image_size=(4, 3), model=camera)
    scaled = cv.estimateNewCameraMatrixForUndistortRectify(image_size=(4, 3), model=camera,
                                                         fov_scale=2)
    assert scaled[0, 0] == base[0, 0] / 2
    ok, rv, tv = cv.solvePnP(np.zeros((3, 3)), np.zeros((3, 2)), model=camera)
    assert not ok and not rv.any() and not tv.any()


@pytest.mark.parametrize("layout", ["flat", "column", "row"])
def test_opencv_point_layouts(camera, layout):
    points = np.array([[-.4, -.2, 0.], [.3, -.2, .1], [.3, .3, -.1],
                       [-.4, .3, .2], [.1, .1, .3], [-.1, .2, -.2]])
    rvec, tvec = np.array([.07, -.03, .02]), np.array([.03, -.02, 3.])

    def shaped(p):
        return {"flat": p, "column": p[:, None], "row": p[None]}[layout]

    expected = cv.projectPoints(points, rvec, tvec, model=camera)[0]
    actual = cv.projectPoints(shaped(points), rvec[None], tvec[:, None], model=camera)[0]
    np.testing.assert_allclose(actual, expected)
    normalized = cv.undistortPoints(shaped(expected[:, 0]), model=camera)
    np.testing.assert_allclose(cv.distortPoints(shaped(normalized[:, 0]), model=camera),
                               expected, atol=1e-5)
    ok, r, t = cv.solvePnP(shaped(points), shaped(expected[:, 0]), model=camera)
    assert ok
    np.testing.assert_allclose(r.ravel(), rvec, atol=1e-6)
    np.testing.assert_allclose(t.ravel(), tvec, atol=1e-6)


@pytest.mark.parametrize("name", ["kb", "radtan"])
def test_native_rectification_with_stereo_projection(name):
    camera = _BY_NAME[name].sample()
    R = cv2.Rodrigues(np.array([.02, -.03, .01]))[0]
    P = np.array([[120., 0., 31.], [0., 125., 23.], [0., 0., 1.]])
    stereo_P = np.column_stack([P, [300., -70., 11.]])
    # Moderate angles stay in both implementations' shared inverse domain.
    rays = np.array([[-.05, .1, 1.], [.12, -.05, 1.], [.02, .03, 1.]])
    pixels, valid = camera.project(rays)
    assert valid.all()
    native = cv2.fisheye if name == "kb" else cv2
    reference = native.undistortPoints(pixels[:, None], camera.K, camera.distortion, R=R,
                                       P=stereo_P)
    actual = cv.undistortPoints(pixels[None], R=R, P=stereo_P, model=camera)
    np.testing.assert_allclose(actual, reference, atol=1e-7)
    np.testing.assert_allclose(actual, cv.undistortPoints(pixels, R=R, P=P, model=camera))
    expected_maps = native.initUndistortRectifyMap(camera.K, camera.distortion, R, stereo_P,
                                                  (64, 48), cv2.CV_32FC1)
    maps = cv.initUndistortRectifyMap(R=R, P=stereo_P, size=(64, 48), model=camera)
    for actual_map, expected_map in zip(maps, expected_maps):
        np.testing.assert_allclose(actual_map, expected_map, atol=3e-5, rtol=0)
    # The baseline column cannot translate a depth-free ray.
    changed = stereo_P.copy()
    changed[:, 3] *= -1000
    same_maps = cv.initUndistortRectifyMap(R=R, P=changed, size=(64, 48), model=camera)
    for before, after in zip(maps, same_maps):
        np.testing.assert_array_equal(before, after)


def test_native_map_inverse_for_finite_nonorthogonal_rectification():
    camera = _BY_NAME["radtan"].sample()
    R = np.array([[1., .02, 0.], [0., .99, .01], [0., 0., 1.]])
    P = np.array([[120., 2., 31.], [0., 125., 23.], [0., 0., 1.]])
    expected = cv2.initUndistortRectifyMap(camera.K, camera.distortion, R, P, (64, 48),
                                          cv2.CV_32FC1)
    actual = cv.initUndistortRectifyMap(R=R, P=P, size=(64, 48), model=camera)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, atol=3e-5, rtol=0)


def test_legacy_double_sphere_calls_keep_distortion_and_option_semantics():
    from ds_msp.core.pinhole import balanced_pinhole_K
    from ds_msp.models.double_sphere import DoubleSphereModel

    camera = DoubleSphereModel(80., 85., 32., 24., .5, .6)
    K, D = camera.K, np.r_[camera.distortion, 17., 23.]
    objects = np.array([[-.2, -.1, 0.], [.2, -.1, .1], [.2, .1, -.1],
                        [-.2, .1, .2], [0., .2, -.2], [.1, .1, .3]])
    rotation, translation = np.zeros(3), np.array([0., 0., 2.])
    projected = camera.project(objects + translation)[0]
    actual, jac = cv.projectPoints(objects[None], rotation, translation, K, D,
                                   alpha=.4, jacobian=np.empty((1, 1)))
    np.testing.assert_allclose(actual[:, 0], projected)
    assert jac is None
    normalized = np.array([[-.1, .2], [.1, -.05]])
    expected = camera.project(np.c_[normalized, np.ones(2)])[0]
    distorted = cv.distortPoints(normalized[None], K, D, alpha=.3)
    np.testing.assert_allclose(distorted[:, 0], expected)
    rays, _ = camera.unproject(expected)
    P = K.copy()
    P[0, 1] = 12.  # Legacy point/map wrappers used only the diagonal intrinsics.
    restored = cv.undistortPoints(distorted, K, D, P=P)
    plane = rays[:, :2] / (rays[:, 2:] + 1e-10)
    np.testing.assert_allclose(restored[:, 0], plane * [80., 85.] + [32., 24.])
    maps = cv.initUndistortRectifyMap(K, D, np.eye(3), P, (64, 48), cv2.CV_32FC2)
    assert all(m.shape == (48, 64) and m.dtype == np.float32 for m in maps)
    no_skew_maps = cv.initUndistortRectifyMap(K, D, np.eye(3), K, (64, 48), cv2.CV_32FC1)
    for a, b in zip(maps, no_skew_maps):
        np.testing.assert_array_equal(a, b)
    image = np.arange(64 * 48, dtype=np.uint8).reshape(48, 64)
    np.testing.assert_array_equal(cv.undistortImage(image, K, D, P),
                                  cv2.remap(image, *maps, cv2.INTER_LINEAR))
    np.testing.assert_array_equal(
        cv.estimateNewCameraMatrixForUndistortRectify(K, D, (64, 48),
                                                     R=np.zeros((3, 3)), fov_scale=5.),
        balanced_pinhole_K(80., 85., 64, 48, 0.))
    ok, r, t = cv.solvePnP(objects[None], actual.transpose(1, 0, 2), K, D,
                           rvec=np.ones(3), tvec=np.ones(3), useExtrinsicGuess=True)
    assert ok
    np.testing.assert_allclose(r.ravel(), rotation, atol=1e-6)
    np.testing.assert_allclose(t.ravel(), translation, atol=1e-6)


@pytest.mark.parametrize("family,name", [("fisheye", "kb"), ("pinhole", "radtan")])
def test_native_parameters_are_named_and_independent(family, name):
    camera = _BY_NAME[name].sample()
    native = cv.toOpenCV(camera)
    assert isinstance(native, cv.OpenCVParameters)
    assert native.family == family
    for distortion in [native.D, native.D[:, None], native.D[None]]:
        restored = cv.fromOpenCV(native.K, distortion, family=family)
        np.testing.assert_array_equal(restored.params, camera.params)
    native.K[:] = 0
    native.D[:] = 0
    assert camera.K[0, 0] > 0
    assert camera.distortion.any()


@pytest.mark.parametrize("shape", [(2, 2), (1, 2, 2)])
def test_native_distortion_must_be_a_vector(shape):
    with pytest.raises(ValueError, match="coefficient vector"):
        cv.fromOpenCV(np.eye(3), np.zeros(shape), family="fisheye")


@pytest.mark.parametrize("points", [np.zeros((2, 2, 3)), np.zeros((2, 4)), np.zeros((1, 1, 1, 3))])
def test_reject_ambiguous_object_point_shapes(points):
    with pytest.raises(ValueError, match="Expected"):
        cv.projectPoints(points, np.zeros(3), np.zeros(3), model=ContractCamera())


@pytest.mark.parametrize("bad", [np.zeros(2), np.eye(3), [np.nan, 0., 0.]])
def test_projection_requires_finite_pose_vectors(bad):
    with pytest.raises(ValueError, match="rvec"):
        cv.projectPoints([[0., 0., 1.]], bad, np.zeros(3), model=ContractCamera())
    with pytest.raises(ValueError, match="tvec"):
        cv.projectPoints([[0., 0., 1.]], np.zeros(3), bad, model=ContractCamera())


@pytest.mark.parametrize("size", [(0, 2), (2.5, 3), (np.inf, 3), (np.nan, 3), None, 3])
def test_map_requires_positive_integer_dimensions(size):
    with pytest.raises(ValueError):
        cv.initUndistortRectifyMap(size=size, model=ContractCamera())


def test_map_rejects_singular_projection():
    with pytest.raises(ValueError, match="invertible"):
        cv.initUndistortRectifyMap(P=np.zeros((3, 3)), size=(4, 3), model=ContractCamera())
