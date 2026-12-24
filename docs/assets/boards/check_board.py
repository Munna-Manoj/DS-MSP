"""Overlay a single-camera board detection on one photo before calibration."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ds_msp.calib.config import build_board, load_config


def check(config, image, output):
    """Save the observed corners at the native resolution, without fitting a lens."""
    if output.exists():
        raise FileExistsError(f"Choose a new output path: {output}")
    frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot read {image}")
    board = build_board(load_config(str(config)))
    observations = board.detect([str(image)])
    if not observations:
        raise ValueError("No board found. Check the board settings, focus and framing.")
    count = 0
    for obs in observations:
        for pixel in obs.pixels[obs.visibility]:
            point = tuple(np.rint(pixel).astype(int))
            cv2.circle(frame, point, 6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(frame, point, 6, (0, 210, 255), 1, cv2.LINE_AA)
            count += 1
    if not cv2.imwrite(str(output), frame):
        raise OSError(f"Cannot write {output}")
    print(f"{count} corners in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(args.config, args.image, args.output)
