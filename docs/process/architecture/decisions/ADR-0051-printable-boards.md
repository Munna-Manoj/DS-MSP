# ADR-0051 — Share physical target definitions between printing and calibration

- **Status** Accepted
- **Relates to** FR-BOARDS-001, NFR-ARCH-001, ARC-BOARDS, ARC-DATA, ARC-MARKERS, ARC-DETECT, ARC-UI

## Context

A 5 × 7 ChArUco sheet has 24 interior corners and 17 marker IDs. A second sheet starting at ID 17 needs that offset even when the user checks it alone. The rig loader counts squares and board indices. The single-camera loader counts interior corners. Both must describe the same sheet.

## Decision

We will keep board configuration and metric geometry in the data layer. Generation and detection use a common OpenCV marker adapter. The board capability lays out shapes in millimetres once for PDF and SVG. Studio and the terminal use this capability. The detector and the solver remain independent of the renderer.

## Consequences

The existing calibration and detection import paths remain available. The PDF dependency belongs to the boards and UI extras. Paper that cannot accommodate the requested pattern and margins is rejected. The margin holds a printed description of the board and two millimetre scale bars, 3 mm from the pattern, or one square from a checkerboard, whose corner search needs a white border that wide. A measured print with the same scale in both directions gives the printed square size for calibration; one whose directions differ by more than 0.3% gives no settings. The Studio generator allocates disjoint IDs to equal-size ChArUco panels. Camera count remains a separate setting. The physical print still needs measurement.

## Verification

The [print tests](../../../../tests/test_boards.py) compare four guide sheets with fresh PDF renders and pass the exports to the detectors. The [Studio tests](../../../../tests/studio/test_printing.py) load the settings for one, two and eight cameras and check each page against its assigned IDs.
