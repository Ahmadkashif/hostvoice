"""Hostvoice: a podcast host's own voice, kept when the show goes into Spanish."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
STORE_DIR = DATA_DIR / "p15_hostvoice"          # git-ignored: downloads, recordings, every cloned file
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SCRIPT_PATH = PROJECT_DIR / "docs/OWNER_SCRIPT.md"
VOICE_RATE_HZ = 24_000                          # Kokoro and Chatterbox both write 24 kHz
MODEL_RATE_HZ = 16_000                          # what the recognisers and the speaker model read
DEFAULT_SEED = 0


def threads() -> int:
    """CPU threads per model. One is allowed at any time; more needs a quiet window."""
    return int(os.environ.get("HOSTVOICE_THREADS", "1"))


# The math libraries read these once, when they load, so this has to run before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = str(threads())
os.environ["ORT_DISABLE_TELEMETRY"] = "1"      # onnxruntime 1.31 otherwise keeps a device ID and an event queue
