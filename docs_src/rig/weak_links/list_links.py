"""List the frames each camera pair shares, from the report's decision record."""
import json
import sys


def main(results: str) -> None:
    report = json.load(open(f"{results}/calibration_report.json"))
    for link in report["decision"]["links"]:
        if link["shared_frames"] > 0:  # only pairs that saw the board together
            print(f"pair {link['pair']}: {link['shared_frames']:>2} shared frames, "
                  f"rotation 1-sigma {link['rotation_sigma_deg']:.4f} deg")


if __name__ == "__main__":
    main(sys.argv[1])
