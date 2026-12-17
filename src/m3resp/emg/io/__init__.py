"""M3resp-native EMG I/O module."""

from __future__ import annotations

from .loaders import (
    _load_adicht,
    _load_biopac_txt,
    _load_csv,
    _load_mat,
    _load_npy,
    _load_poly5,
    _LoaderMixin,
)

__all__ = [
    "_LoaderMixin",
    "_load_adicht",
    "_load_biopac_txt",
    "_load_csv",
    "_load_mat",
    "_load_npy",
    "_load_poly5",
]


def _poly5_reader():
    """Import the vendor Poly5 reader only when needed (it pulls in mne and tkinter)."""
    try:
        from .vendors.poly5reader import Poly5Reader
    except ImportError as exc:
        raise ImportError(
            f"Reading .Poly5 files needs extra dependencies ({exc}). "
            'Install them with: pip install "m3resp[all]"'
        ) from exc
    return Poly5Reader


def __getattr__(name: str):
    """Import `AdichtReader` only when it is used.

    The ADInstruments reader needs the ADInstruments SDK, which runs on Windows
    only: on Windows, importing it without the SDK raises ImportError.
    """
    if name == "AdichtReader":
        from .vendors.adinstruments import AdichtReader

        return AdichtReader
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
