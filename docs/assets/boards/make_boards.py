"""Rebuild the guide's four A4 sheets with the installed DS-MSP generator."""

from pathlib import Path

from ds_msp.boards import AprilGrid, Charuco, Checkerboard

if __name__ == "__main__":
    folder = Path("boards")
    folder.mkdir()
    a, b = Charuco().sheets(2)
    for name, target in [
        ("checkerboard", Checkerboard()),
        ("charuco-a", a),
        ("charuco-b", b),
        ("aprilgrid", AprilGrid()),
    ]:
        target.export_pdf(folder / f"{name}.pdf")
        target.export_config(folder / f"{name}.yml")
        print(folder / f"{name}.pdf")
