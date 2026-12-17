"""M3resp-native EMG I/O module."""

from __future__ import annotations

from .file_data import EMGFileData
from .loaders import (
    _load_adicht,
    _load_biopac_txt,
    _load_csv,
    _load_mat,
    _load_npy,
    _load_poly5,
    load,
    read_emg_file,
    register_loader,
)

__all__ = [
    "EMGFileData",
    "_load_adicht",
    "_load_biopac_txt",
    "_load_csv",
    "_load_mat",
    "_load_npy",
    "_load_poly5",
    "load",
    "read_emg_file",
    "register_loader",
]


def _poly5_reader():
    """Import the vendor Poly5 reader only when needed (it pulls in mne and tkinter)."""
    try:
        from .vendors.poly5reader import Poly5Reader
    except ImportError as exc:
        from m3resp.core.exceptions import OptionalDependencyError

        msg = (
            f"Reading .Poly5 files needs extra dependencies ({exc}). "
            'Install them with: pip install "m3resp[all]"'
        )
        raise OptionalDependencyError(msg) from exc
    return Poly5Reader


def _adicht_reader():
    """Import the vendor ADInstruments reader only when needed (it only runs on Windows)."""
    try:
        from .vendors.adinstruments import AdichtReader
    except ImportError as exc:
        from m3resp.core.exceptions import OptionalDependencyError

        msg = (
            f"Reading .adicht files needs the ADInstruments SDK ({exc}). It "
            "runs on Windows only: pip install adinstruments_sdk_python"
        )
        raise OptionalDependencyError(msg) from exc
    return AdichtReader
