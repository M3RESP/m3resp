"""Importing m3resp does not import the EMG vendor readers.

The ADInstruments reader needs the ADInstruments SDK, which runs on Windows
only: on Windows, importing the reader without the SDK raises ImportError, so
an eager import breaks `import m3resp` for every install without the SDK. The
Poly5 reader needs mne. Both readers are imported only when a file of their
type is read.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.emg

VENDOR_MODULES = (
    "m3resp.emg.io.vendors.adinstruments",
    "m3resp.emg.io.vendors.poly5reader",
)


def test_importing_m3resp_does_not_import_the_vendor_readers():
    # `adi` is the module of the ADInstruments SDK: hide it, as on an install
    # without the SDK.
    code = (
        "import sys\n"
        "sys.modules['adi'] = None\n"
        "import m3resp, m3resp.emg, m3resp.emg.io\n"
        f"print(sorted(name for name in {VENDOR_MODULES!r} if name in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
