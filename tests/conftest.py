"""Settings for the whole test run."""
import os
import tempfile

# Keep board detections the tests make out of the user's cache (ds_msp.detect.store): one
# store per test run, shared by its subprocesses. A test that checks the store sets its own.
os.environ.setdefault("DS_MSP_DETECTION_CACHE",
                      tempfile.mkdtemp(prefix="ds-msp-test-detections-"))
# Keep the tests' runs out of the user's ledger of calibrated photos (ds_msp.io.results_ledger),
# and keep one test's run from stopping another that calibrates the same photos: off for the
# whole run. A test that checks the ledger sets its own.
os.environ.setdefault("DS_MSP_LEDGER", "off")
