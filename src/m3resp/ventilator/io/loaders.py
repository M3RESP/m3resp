"""Registry mapping a file extension to a ventilator-file reader.

Loading otherwise dispatches between two known sources by file suffix - the
EIT ``*.bin`` and the multi-channel sEMG export (see `_core.resolve_ventilator_source`).
A third kind of file, in a format this module knows nothing about, previously
needed a caller to hand-write ``loader=``/``eit_loader=`` on every
`~m3resp.ventilator.Ventilator`/``M3Session``
construction that reads it. This registry lets that be declared once instead:
register a reader for an extension, and every subsequent load of that
extension uses it automatically - the same shape as `register_channel_alias`
letting a new vendor's channel naming be declared once rather than patched
into source.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

#: ``normalized extension -> (loader, source)``. Empty by default: no
#: third-party format is assumed. `source` is one of ``"eit"``/``"emg"``/
#: ``"ventilator"`` (see `_core.resolve_ventilator_source`) and decides which
#: clock the loaded channels are treated as sharing for synchronization.
_VENTILATOR_LOADERS: dict[str, tuple[Callable[..., Any], str]] = {}

_VALID_SOURCES = frozenset({"eit", "emg", "ventilator"})

#: File suffixes whose ventilator waveforms live inside an EIT recording.
_EIT_SUFFIXES = (".bin",)


def resolve_ventilator_source(path: Any, source: str | None = None) -> str:
    """Which modality's file a ventilator recording arrives in.

    ``"eit"`` or ``"emg"`` when the ventilator waveforms are carried inside
    that modality's own file, which means they share its clock: aligning that
    modality aligns the ventilator channels with it, and they must not also be
    shifted by a ventilator offset of their own.

    Resolution order: an explicit `source` always wins; otherwise a loader
    registered for the path's extension via `register_ventilator_loader`
    decides it; otherwise ``"eit"`` for a `.bin` suffix, ``"emg"`` for
    anything else, since the multi-channel export shared with the sEMG is the
    common case.

    A standalone ventilator or monitor export has no host modality and is
    aligned on its own, which is what `M3Session.synchronize_raw_modalities`'
    ventilator offset is for.
    """

    if source is not None:
        if source not in {"eit", "emg", "ventilator"}:
            msg = (
                f"Ventilator load `source` must be 'eit', 'emg' or "
                f"'ventilator', got {source!r}."
            )
            raise ValueError(msg)
        return source

    registered = registered_ventilator_loader(path)
    if registered is not None:
        return registered[1]

    return "eit" if str(path).lower().endswith(_EIT_SUFFIXES) else "emg"


def _normalize_extension(extension: str) -> str:
    ext = extension.strip().lower()
    return ext if ext.startswith(".") else f".{ext}"


def register_ventilator_loader(
    extension: str,
    loader: Callable[..., Any],
    *,
    source: str = "ventilator",
) -> None:
    """Register a reader for ventilator files with the given extension.

    After the registration, ``Ventilator.load`` and
    ``M3Session.load_ventilator`` read every file with this extension with
    ``loader``. The registration holds for every session until Python stops.
    With ``source="eit"`` or ``source="emg"`` in the load call, the built-in
    readers read the file.

    For ``source="ventilator"`` or ``"emg"``, ``loader(path, **kwargs)``
    returns ``{"array": ..., "metadata": {"fs": ..., "labels": [...],
    "units": [...]}}``: the samples with one row per channel, the samples per
    second in Hz, and one label and one unit per row. The labels give the
    channels, for example ``"Paw"`` the airway pressure. For
    ``source="eit"``, it returns an ``EITRecording`` or ``EITFileData`` with
    the ventilator waveforms in ``signals``.

    Example:
        ``register_ventilator_loader(".csv", read_ventilator_csv)``. The docs
        guide "How to read a ventilator file in another format" gives
        ``read_ventilator_csv``.

    Args:
        extension (str): The file extension, with or without the dot, in
            upper or lower case.
        loader (Callable[..., Any]): The function that reads one file.
        source (str): The clock of the channels. Options are:
            - ``"ventilator"`` (default): the file has its own clock.
            - ``"eit"`` or ``"emg"``: the format holds the ventilator data
            of an EIT or EMG recording, and the channels have the clock
            of that recording.

    Raises:
        ValueError: If ``source`` is not ``"eit"``, ``"emg"`` or
            ``"ventilator"``.
    """

    if source not in _VALID_SOURCES:
        msg = (
            f"Ventilator loader `source` must be one of {sorted(_VALID_SOURCES)}, "
            f"got {source!r}."
        )
        raise ValueError(msg)
    _VENTILATOR_LOADERS[_normalize_extension(extension)] = (loader, source)


def registered_ventilator_loader(path: Any) -> tuple[Callable[..., Any], str] | None:
    """The registered ``(loader, source)`` for `path`'s extension, if any."""

    return _VENTILATOR_LOADERS.get(Path(str(path)).suffix.lower())


def ventilator_loaders() -> dict[str, str]:
    """A copy of the currently registered ``extension -> source`` map."""

    return {extension: source for extension, (_, source) in _VENTILATOR_LOADERS.items()}


def unregister_ventilator_loader(extension: str) -> None:
    """Remove one registered extension, if present."""

    _VENTILATOR_LOADERS.pop(_normalize_extension(extension), None)


def reset_ventilator_loaders() -> None:
    """Remove every registered loader."""

    _VENTILATOR_LOADERS.clear()


def load(path: str, **kwargs: Any) -> Any:
    """Load a ventilator recording.

    Picks the reader once:
    - explicit ``source=`` -> built-in reader for that source (or ``loader=``/``eit_loader=``)
    - else a reader registered for the extension
    - else by suffix: ``.bin`` is EIT, anything else the sEMG file reader

    EIT recordings are unpacked into the ``{"array", "metadata"}`` payload.
    """
    loader = kwargs.pop("loader", None)
    eit_loader = kwargs.pop("eit_loader", None)
    for name, func in (("loader", loader), ("eit_loader", eit_loader)):
        if func is not None and not callable(func):
            msg = f"{name} should be a callable."
            raise TypeError(msg)

    explicit_source = kwargs.pop("source", None)
    source = resolve_ventilator_source(path, explicit_source)
    registered = None if explicit_source else registered_ventilator_loader(path)

    if registered is not None:
        reader = registered[0]
    elif source == "eit":
        reader = eit_loader or _read_eit
    else:
        reader = loader or _read_emg_file

    if source != "eit":
        return reader(str(path), **kwargs)

    from m3resp.ventilator.io.eit_source import (
        DEFAULT_EIT_CHANNELS,
        ventilator_payload_from_eit,
    )

    channels = kwargs.pop("ventilator_channels", DEFAULT_EIT_CHANNELS)
    fs = kwargs.pop("fs", None)
    return ventilator_payload_from_eit(
        reader(str(path), **kwargs), channels=channels, fs=fs
    )


def _read_emg_file(path: str, **kwargs: Any) -> Any:
    from m3resp.emg.io.loaders import load as load_emg_file

    return load_emg_file(path, **kwargs)


def _read_eit(path: str, **kwargs: Any) -> Any:
    from m3resp.modalities.eit import load as load_eit

    return load_eit(path, **kwargs)
