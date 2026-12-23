"""List the frames each camera pair shares, from the report's decision record."""
import json
import sys


def main(results: str) -> None:
    report = json.load(open(f"{results}/calibration_report.json"))
    names = report.get("camera_names") or {}  # camera number -> your name for it (the folder)
    for link in report["decision"]["links"]:
        if link["shared_frames"] > 0:  # only pairs that saw the board together
            a, b = (names.get(c, c) for c in link["pair"].split("-"))
            print(f"{a} and {b}: {link['shared_frames']:>2} shared frames, "
                  f"rotation 1-sigma {link['rotation_sigma_deg']:.4f} deg")


if __name__ == "__main__":
    main(sys.argv[1])
