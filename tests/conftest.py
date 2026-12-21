"""Settings for the whole test run."""
import os
import tempfile

# Keep board detections the tests make out of the user's cache (ds_msp.detect.store): one
# store per test run, shared by its subprocesses. A test that checks the store sets its own.
os.environ.setdefault("DS_MSP_DETECTION_CACHE",
                      tempfile.mkdtemp(prefix="ds-msp-test-detections-"))
