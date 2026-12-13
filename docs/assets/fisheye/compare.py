"""Recreate the radius and slope table for measured corner 27."""
import cv2 as cv
import numpy as np

from replay import curve
from staged import COMMON, F, fit, load


def describe(name, K, D):
    radius, stop, peak, _ = curve(K, D.ravel(), train[1][21][0])
    r = radius[27]
    coefficients = np.zeros(10)
    coefficients[1] = 1
    coefficients[3::2] = D.ravel()
    g = np.polynomial.Polynomial(coefficients)
    slope = g.deriv()
    candidates = [0, np.pi / 2]
    for t in slope.deriv().roots():
        if abs(t.imag) < 1e-9 and 0 < t.real < np.pi / 2:
            candidates.append(t.real)
    minimum = min(slope(t) for t in candidates)
    roots = [t.real for t in (g-r).roots() if abs(t.imag) < 1e-9 and 0 <= t.real <= stop]
    angle = f"{np.degrees(roots[0]):.2f} deg" if roots else "no solution"
    print(f"{name:19} {r:.5f}  {peak:.5f}  {minimum:6.3f}  {angle}")


size, train, _ = load()
hold = F.CALIB_FIX_K2 | F.CALIB_FIX_K3 | F.CALIB_FIX_K4
print("Lens                 radius   limit    min g'  angle")
for name, extra in [("Direct update 1", 0), ("Pass 1 update 1", hold)]:
    # Pause after the intrinsic update, before a new pose can fail.
    flags = (COMMON & ~F.CALIB_RECOMPUTE_EXTRINSIC) | F.CALIB_FIX_SKEW | extra
    _, k, d, *_ = cv.fisheye.calibrate(
        *train, size, None, None, flags=flags, criteria=(3, 1, 1e-9)
    )
    describe(name, k, d)
first = fit(size, train, order=1)
second = fit(size, train, initial=first[1:])
describe("Pass 1 final", *first[1:])
describe("Pass 2 final", *second[1:])
