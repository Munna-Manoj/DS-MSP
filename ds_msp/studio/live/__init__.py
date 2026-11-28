"""Live camera capture for Studio's intrinsics setup (ADR-0039).

A frame source (:mod:`.sources`) delivers images: a V4L2 camera on Linux, or a folder of images
played as a camera. A session (:mod:`.session`) detects the board on each frame, measures the
frame's quality, saves chosen frames into a camera folder with a manifest and keeps the capture
guidance (:mod:`.guidance`) up to date. The saved folder is calibrated by the normal Studio rig
job, so live capture adds no second calibration path.
"""
