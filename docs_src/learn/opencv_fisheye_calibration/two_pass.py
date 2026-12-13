import cv2 as cv

from staged import F, load, score

size, (board, pixels), test = load()
checks = F.CALIB_CHECK_COND | F.CALIB_RECOMPUTE_EXTRINSIC | F.CALIB_FIX_SKEW
stop = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 100, 1e-9)
hold = F.CALIB_FIX_K2 | F.CALIB_FIX_K3 | F.CALIB_FIX_K4


def report(name, rms, K, D):
    count, error, *_ = score((rms, K, D), test)
    print(f"{name}  fx {K[0, 0]:.2f} px")
    print("  k1 to k4", *(f"{v:.6f}" for v in D.ravel()))
    print(f"  train {rms:.4f} px  test {error:.4f} px  ({count} corners)")


print("OpenCV", cv.__version__, "TUM-VI left", len(board), "views")
# Direct fit. All four distortion coefficients start free.
try:
    direct = cv.fisheye.calibrate(
        board, pixels, size, None, None, flags=checks, criteria=stop
    )
except cv.error as exc:
    print("Direct", exc.err)
else:
    report("Direct", *direct[:3])

# Control. Keep every distortion coefficient at zero.
zero = cv.fisheye.calibrate(
    board, pixels, size, None, None,
    flags=checks | hold | F.CALIB_FIX_K1, criteria=stop,
)
report("All fixed", *zero[:3])

# Pass 1. Only k1 can change among the distortion terms.
rms1, K1, D1, *_ = cv.fisheye.calibrate(
    board, pixels, size, None, None,
    flags=checks | hold, criteria=stop,
)
report("Pass 1", rms1, K1, D1)

# Pass 2. Reuse the lens, remove the holds and refit all four terms.
rms2, K2, D2, *_ = cv.fisheye.calibrate(
    board, pixels, size, K1.copy(), D1.copy(),
    flags=checks | F.CALIB_USE_INTRINSIC_GUESS, criteria=stop,
)
report("Pass 2", rms2, K2, D2)
