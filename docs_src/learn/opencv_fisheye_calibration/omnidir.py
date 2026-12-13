import cv2 as cv

from staged import load

size, (board, pixels), _ = load()
stop = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 100, 1e-8)
rms, K, xi, D, rotations, translations, used = cv.omnidir.calibrate(
    board, pixels, size, None, None, None, flags=0, criteria=stop
)
print(f"Used {used.size} of {len(board)} views")
print(f"Shift {xi.item():.4f}  training RMS {rms:.4f} px")
print("Omitted view indices", sorted(set(range(len(board))) - set(used.ravel().tolist())))
