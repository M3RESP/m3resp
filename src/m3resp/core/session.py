"""The central Stage 1 M3Resp session object."""

from __future__ import annotations

import copy
import dataclasses
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from m3resp.adapters.ventilator_adapter import (
    RECORDING_KEY,
    VentilatorAdapter,
    infer_ventilator_duration,
    infer_ventilator_fs,
    infer_ventilator_time,
    normalize_ventilator_breaths,
    primary_channel,
    ventilator_recording_name,
)
from m3resp.core.exceptions import (
    MissingModalityDataError,
    UnsupportedWorkflowError,
    VariantAlreadyExistsError,
)
from m3resp.core.metadata import SessionMetadata
from m3resp.core.provenance import ProvenanceRecord, record
from m3resp.data import _display
from m3resp.data.breaths import as_breath_events
from m3resp.data.collections import (
    IntervalDataCollection,
    ParameterResultCollection,
    PixelMaskCollection,
    QualityReport,
    SignalCollection,
)
from m3resp.data.events import (
    BreathEvent,
    Event,
    coerce_breath_events,
    reuse_matching_breaths,
)
from m3resp.data.linked_breath import LinkedBreath
from m3resp.data.parameters import ParameterResult
from m3resp.data.processing import ProcessingHistory
from m3resp.data.quality import QualityFlag
from m3resp.eit.processing.preprocess import (
    PER_BREATH_KEYS,
    preprocess_eit_recording,
)
from m3resp.eit.processing.quality import TIMING_ERRORS_FLAG, timing_error_flag
from m3resp.emg import ReSurfEMG
from m3resp.export.session_export import export_session_summary
from m3resp.export.tables import interval_data_to_rows_and_archive
from m3resp.modalities.eit import (
    EITLoader,
    EITLoaderChoice,
    EITRecording,
    frame_window,
    keep_frames,
)
from m3resp.modalities.eit import load as load_eit_recording
from m3resp.modalities.emg import EMGRecording, first_sample_time
from m3resp.modalities.emg import keep_samples as keep_emg_samples
from m3resp.modalities.emg import load as load_emg_recording
from m3resp.modalities.emg import sample_window as emg_sample_window
from m3resp.modalities.names import VENTILATOR, normalize_modality
from m3resp.modalities.ventilator import (
    DEFAULT_VENTILATOR_NAME,
    VentilatorRecording,
    ventilator_clock,
    ventilator_payload,
    ventilator_raw,
    ventilator_recordings,
)
from m3resp.modalities.ventilator import keep_samples as keep_ventilator_samples
from m3resp.modalities.ventilator import load as load_ventilator_recording
from m3resp.modalities.ventilator import sample_window as ventilator_sample_window
from m3resp.modalities.ventilator import window_indices as ventilator_window_indices
from m3resp.processing.slicing import SLICE_CLOCKS, PartialInterval, SliceClock
from m3resp.synchronization.alignment import (
    breath_reference_modality,
    offsets_relative_to_reference,
    raw_reference_modality,
    resolve_alignment_offsets,
    ventilator_start_key,
)
from m3resp.synchronization.breath_timing_parameters import (
    compute_breath_timing_parameters,
    is_breath_timing_result,
)
from m3resp.synchronization.clock import MANUAL, NONE, SessionClock
from m3resp.synchronization.linking import link_breaths_by_time
from m3resp.synchronization.raw_traces import raw_synchronization_traces, shift_trace
from m3resp.synchronization.result_cut import cut_results
from m3resp.synchronization.sequences import RecordingSequence, save_sequences
from m3resp.synchronization.window_join import (
    WINDOW_KEY,
    join_window_sessions,
    window_numbers,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from m3resp.data.events import BreathEvent
    from m3resp.data.linked_breath import LinkedBreath
    from m3resp.datamodel.recorder import DataModelRecorder

ALIGNMENT_EVENT_LISTS = {
    "eit": "eit_breaths",
    "emg": "emg_breaths",
    VENTILATOR: "ventilator_breaths",
}


#: `DEFAULT_VENTILATOR_NAME` (imported above) is the name the first ventilator
#: recording is filed under when the caller does not give one. It is also the
#: recording `session.ventilator` and `session.raw["ventilator"]` point at, so
#: single-recording code is unchanged.


def set_ventilator_raw(raw: dict[str, Any], recording: Any) -> None:
    """Store a ventilator recording under both `session.raw` keys.

    ``"ventilator"`` is canonical; ``"vent"`` is the key Stage 1 shipped and is
    still read by existing notebooks and specs. Both reference the *same*
    object, and slicing changes the underlying payload in place, so the two
    views can never drift apart.

    `M3Session.load_ventilator` passes a `VentilatorRecording` here, matching
    what `raw["eit"]`/`raw["emg"]` hold. A bare payload dict (what Stage 1
    stored) is still accepted, and
    `m3resp.modalities.ventilator.ventilator_payload` unwraps either shape.
    """

    raw[VENTILATOR] = recording
    raw["vent"] = recording


def _eit_breaths_of(data: Any, **kwargs: Any) -> list[BreathEvent]:
    """Return the EIT breaths of processed EIT data as ``BreathEvent``s.

    Args:
        data (Any): The result of ``preprocess_eit``, or the raw recording.
        **kwargs (Any): ``detector=``, a function called as
            ``detector(data, **other_kwargs)`` that returns the breaths; the
            other keyword arguments go to it.

    Returns:
        list[BreathEvent]: The breaths, modality ``"eit"``. Breaths of a
            ``detector`` without a source get the source ``"custom_detector"``.

    Raises:
        UnsupportedWorkflowError: If there is no ``detector`` and ``data``
            has no ``breath_intervals``.
    """

    detector = kwargs.pop("detector", None)
    if detector is not None:
        return coerce_breath_events(
            detector(data, **kwargs), modality="eit", source="custom_detector"
        )
    if not isinstance(data, dict) or "breath_intervals" not in data:
        raise UnsupportedWorkflowError(
            "Default EIT breath detection expects processed EIT data from "
            "`preprocess_eit()`. Pass `detector=callable` to normalize "
            "custom detections."
        )
    return as_breath_events(
        data["breath_intervals"], modality="eit", function="detect_eit_breaths"
    )


def _eit_event_key(variant: str | None) -> str:
    """Return ``eit_breaths`` or ``eit_breaths:<variant>`` for a named variant."""

    return "eit_breaths" if variant is None else f"eit_breaths:{variant}"


def _read_defaults(
    defaults: str | os.PathLike[str] | Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Return the checked changed step settings given to a session."""

    if defaults is None:
        return {}
    from m3resp.workflows.defaults import check_step_defaults, read_step_defaults

    if isinstance(defaults, Mapping):
        return check_step_defaults(defaults, source="session defaults")
    return read_step_defaults(defaults)


#: Characters that a folder name cannot hold on every operating system.
_FOLDER_NAME_CHARACTERS = re.compile(r'[/\\:*?"<>|]')


def _check_nested_part_folders(session: Any) -> None:
    """Check the export folder names of the parts of the parts of a session.

    Args:
        session (M3Session): The session to export.

    Raises:
        ValueError: As for `_part_folders`, for any part at any depth.
    """

    for part in session.parts.values():
        _part_folders(part.parts)
        _check_nested_part_folders(part)


def _number_results(parts: Mapping[str, Any]) -> list[str]:
    """Return the names of the results of the parts with one number per breath.

    Args:
        parts (Mapping[str, Any]): The parts of a session, by name.

    Returns:
        list[str]: The names of the ``IntervalData`` results whose values
            hold one number per interval in every part, sorted.
    """

    numbers: set[str] = set()
    arrays: set[str] = set()
    for part in parts.values():
        for item in part.interval_data:
            if item.values is None:
                continue
            if all(np.ndim(value) == 0 for value in item.values):
                numbers.add(item.name)
            else:
                arrays.add(item.name)
    return sorted(numbers - arrays)


def _part_folders(parts: Mapping[str, Any]) -> dict[str, str]:
    """Return the export folder name of each part.

    The folder name is the name of the part with ``_`` for each character
    that a folder name cannot hold, and without dots and spaces at the end.

    Args:
        parts (Mapping[str, Any]): The parts of a session, by name.

    Returns:
        dict[str, str]: The folder name of each part, by part name.

    Raises:
        ValueError: If a name gives an empty folder name (for example
            ``".."``), or two names give the same folder name.
    """

    folders = {
        name: _FOLDER_NAME_CHARACTERS.sub("_", name).rstrip(". ") for name in parts
    }
    for name, folder in folders.items():
        if not folder:
            msg = f"The part {name!r} cannot be a folder name; rename its sequence."
            raise ValueError(msg)
    by_folder: dict[str, list[str]] = {}
    for name, folder in folders.items():
        by_folder.setdefault(folder.casefold(), []).append(name)
    clashes = [names for names in by_folder.values() if len(names) > 1]
    if clashes:
        msg = (
            f"The parts {clashes[0]} get the same export folder name; rename "
            "one of their sequences."
        )
        raise ValueError(msg)
    return folders


#: The records that describe the loaded recordings: loading, synchronization
#: and cuts. A part of a session (`M3Session.cut_sequence`) starts with a copy
#: of these records, so its own records name the recording files.
_RECORDING_ACTIONS = frozenset(
    {
        "load_eit",
        "load_emg",
        "load_ventilator",
        "synchronize_raw_modalities",
        "skip_synchronization",
        "slice_eit",
        "slice_emg",
        "slice_ventilator",
        "apply_sequence",
        "cut_sequence",
    }
)

#: Built-in settings of `M3Session.emg_moving_baseline`.
_MOVING_BASELINE_DEFAULTS: dict[str, float] = {
    "window_seconds": 7.5,
    "step_seconds": 0.2,
    "percentile": 33.0,
}

#: Built-in settings of `M3Session.emg_slopesum_baseline`.
_SLOPESUM_BASELINE_DEFAULTS: dict[str, float] = {
    **_MOVING_BASELINE_DEFAULTS,
    "augmented_percentile": 25.0,
    "moving_average_seconds": 0.5,
    "percentile_window_seconds": 1.0,
}


class M3Session:
    """Recordings, processing results and provenance for a multimodal study session."""

    def __init__(
        self,
        *,
        emg_adapter: ReSurfEMG | None = None,
        metadata: SessionMetadata | dict[str, Any] | None = None,
        allow_overwrite: bool = False,
        ventilator_adapter: Any | None = None,
        eit_loader: EITLoader | None = None,
        defaults: str
        | os.PathLike[str]
        | Mapping[str, Mapping[str, Any]]
        | None = None,
    ):
        """Create a session for recordings, processing results and their history.

        Args:
            emg_adapter: EMG loading and processing methods. ``None`` uses
                ``ReSurfEMG``.
            metadata: Recording description as ``SessionMetadata`` or a
                dictionary. ``None`` creates empty metadata.
            allow_overwrite: Allow preprocessing calls to replace a result
                stored under the same variant name.
            ventilator_adapter: Ventilator loading and processing methods.
                ``None`` creates an adapter using this session's EIT and EMG
                loaders for files that contain ventilator channels.
            eit_loader: A custom EIT loader for files that the vendor readers
                cannot read. It is called as ``eit_loader(path, vendor=...,
                **options)`` and returns an ``m3resp.eit.io.EITFileData``.
                ``load_eit`` and ``eit.load_custom`` use it.
            defaults: Changed default settings of the workflow steps, as a
                defaults file or as a mapping of step names to settings (see
                `m3resp.workflows.defaults`). The session methods that run a
                step (for example ``preprocess_emg`` for ``emg.preprocess``)
                use them for every setting the call leaves out, and a
                workflow run on this session uses them with the lowest
                priority.

        Raises:
            WorkflowSpecError: If ``defaults`` names an unknown step or
                setting, or gives a value that the setting does not accept.
            OSError: If the defaults file cannot be read.
        """

        self.eit_loader = eit_loader
        self.emg_adapter = emg_adapter or ReSurfEMG()
        # Ventilator processing is native (`VentilatorAdapter` wraps no upstream
        # library), but *loading* borrows whichever adapter owns the file the
        # ventilator channels arrived in: the sEMG's multi-channel export, or
        # the EIT `*.bin` that stores ventilator waveforms beside its impedance
        # frames. Wiring both through this session's own adapters means a
        # loader injected for EMG or EIT covers the ventilator path too, with
        # no second injection. Pass `ventilator_adapter=` to separate them.
        self.ventilator_adapter = ventilator_adapter or VentilatorAdapter(
            loader=lambda path, **kwargs: self.emg_adapter.load(path, **kwargs),
            eit_loader=lambda path, **kwargs: load_eit_recording(
                path, custom_loader=self.eit_loader, **kwargs
            ),
        )

        self.eit: EITRecording | None = None
        self.emg: EMGRecording | None = None
        self.ventilator: VentilatorRecording | None = None
        # Ventilator data can arrive from several instruments at once - a
        # ventilator export and the EIT `*.bin`'s own Medibus channels both
        # carry an airway pressure, and they are different measurements. Each
        # loaded recording is filed under a name here; `self.ventilator` is the
        # primary one, so code that only ever loads one is unaffected.
        self.ventilators: dict[str, VentilatorRecording] = {}
        self.raw: dict[str, Any] = {}
        # The start time of each recording on the shared clock, and how it was
        # found. See `m3resp.synchronization.clock`.
        self.clock = SessionClock(self)
        self.processed: dict[str, Any] = {}
        # Named alternate preprocessing results, e.g. for algorithms that
        # need the same raw recording preprocessed differently (see
        # preprocess_eit`/`preprocess_emg`'s `variant` parameter).
        self.processed_variants: dict[str, dict[str, Any]] = {
            "eit": {},
            "emg": {},
            VENTILATOR: {},
        }
        # Session-wide default for preprocess_eit/preprocess_emg's `overwrite`
        # kwarg, so notebook/exploratory code can set this once instead of
        # passing `overwrite=True` on every call. Left off by default so code
        # copied into reusable/production paths is safe unless it opts in
        # explicitly, per-call, or here.
        self.allow_overwrite = allow_overwrite
        self.events: dict[str, Any] = {}
        self.parameters: dict[str, Any] = {}
        # Signals and results shared by EIT, EMG and ventilator processing.
        self.signals = SignalCollection()
        self.parameter_results = ParameterResultCollection()
        # Results with one value per breath (or other interval), e.g. EIT
        # TIV and EELI, and the masks that select a region of EIT pixels.
        # Their times are on each recording's own clock, like `events`.
        self.interval_data = IntervalDataCollection()
        self.pixel_masks = PixelMaskCollection()
        self.quality = QualityReport()
        # Breaths matched across modalities by `link_breaths`.
        self.linked_breaths: list[LinkedBreath] = []
        self.metadata = _coerce_metadata(metadata)
        self.provenance: list[ProvenanceRecord] = []
        # Changed step settings: step name -> setting name -> value.
        self.defaults: dict[str, dict[str, Any]] = _read_defaults(defaults)
        # The workflow engine records each step's settings and timing here.
        self.processing_history = ProcessingHistory()
        # The parts of this session, by sequence name: one session for each
        # sequence cut with `cut_sequence` or joined with `join_windows`.
        self.parts: dict[str, M3Session] = {}
        # Attach a recorder to save processing history and results in the data model.
        self.datamodel: DataModelRecorder | None = None

    @property
    def sequence_results(self) -> dict[str, M3Session]:
        """Results of each named selection, also available as ``parts``."""
        return self.parts

    def _loaded_modalities(self) -> list[str]:
        """Return the names of the loaded recordings, for example ``["eit", "ventilator"]``."""

        names = [name for name in ("eit", "emg") if getattr(self, name) is not None]
        if self.ventilators or self.ventilator is not None:
            names.append("ventilator")
        return names

    def __repr__(self) -> str:
        """One line: the loaded recordings and the number of results."""

        counts = [
            (len(self.signals), "signal"),
            (len(self.events), "event list"),
            (len(self.pixel_masks), "mask"),
            (len(self.parameter_results), "parameter"),
            (len(self.quality), "flag"),
            (len(self.parts), "part"),
        ]
        return _display.short_repr(
            "M3Session",
            " + ".join(self._loaded_modalities()) or "nothing loaded",
            *(_display.count_text(count, noun) for count, noun in counts if count),
            f"{len(self.interval_data)} interval data"
            if len(self.interval_data)
            else None,
        )

    def summary(self) -> str:
        """Return an overview of the loaded recordings and the stored results.

        Returns:
            str: The ``repr`` of the session, then one line per recording and
                per collection that holds items, the names of the event
                lists, and the names of the parts.
        """

        lines = [repr(self)]
        for name in ("eit", "emg"):
            recording = getattr(self, name)
            if recording is not None:
                lines.append(f"  {recording!r}")
        for name, recording in self.ventilators.items():
            lines.append(f"  {name}: {recording!r}")
        if not self.ventilators and self.ventilator is not None:
            lines.append(f"  {self.ventilator!r}")
        for collection in (
            self.signals,
            self.interval_data,
            self.pixel_masks,
            self.parameter_results,
            self.quality,
        ):
            if len(collection):
                lines.append(f"  {collection!r}")
        if self.events:
            lines.append("  events: " + ", ".join(self.events))
        if self.linked_breaths:
            lines.append(
                "  " + _display.count_text(len(self.linked_breaths), "linked breath")
            )
        if self.parts:
            lines.append("  parts: " + ", ".join(self.parts))
        return "\n".join(lines)

    def load_eit(
        self,
        path: str | Path | Sequence[str | Path],
        vendor: str | None = None,
        *,
        loader: EITLoaderChoice = "auto",
        **kwargs: Any,
    ) -> EITRecording:
        """Load EIT data and store it under `raw["eit"]`.

        A newly loaded recording has not been synchronized yet: any EIT start
        time and synchronization record from before are cleared.

        Args:
            path (str | Path | list): The EIT file to read, or a list of
                files recorded one after the other, read as one recording.
                The files are joined in the given order; a pause between two
                files stays in the time axis and gives a warning.
                ``first_frame`` and ``max_n_frames`` work with one file
                only; use ``slice_eit`` after loading several files.
            vendor (str | None): The EIT device maker, passed to
                the M3Resp reader (for example ``"draeger"``).
            loader (str): ``"vendor"`` reads a Draeger, Sentec or Timpel file
                with the m3resp reader of ``vendor``; ``"custom"`` uses
                ``session.eit_loader`` (``M3Session(eit_loader=...)``);
                ``"auto"`` uses that custom loader when there is one, else
                the vendor reader.
            **kwargs (Any): Passed on to the EIT file reader:
                ``first_frame`` and ``max_n_frames``, or the options of the
                custom loader.

        Returns:
            EITRecording: The loaded recording (`session.eit`).
        """

        recording = load_eit_recording(
            path,
            vendor=vendor,
            custom_loader=self.eit_loader,
            loader=loader,
            **kwargs,
        )
        self.eit = recording
        self.raw["eit"] = recording
        self.clock.forget("eit")
        recorded_path: str | list[str] = (
            [str(item) for item in recording.paths]
            if not isinstance(path, str | Path)
            else str(path)
        )
        self._record(
            "load_eit", "eit", path=recorded_path, vendor=vendor, loader=loader
        )
        return recording

    def load_emg(self, path: str | Path, **kwargs: Any) -> Any:
        """Load EMG data and store it under `raw["emg"]`.

        A newly loaded recording has not been synchronized yet: any EMG start
        time and synchronization record from before are cleared.

        Args:
            path (str | Path): The EMG file to read.
            **kwargs (Any): Passed on to the EMG file reader.

        Returns:
            Any: The loaded EMG data (`session.emg.data`), a dictionary with
                the samples under ``"array"`` and the file details under
                ``"metadata"``.
        """

        recording = load_emg_recording(path, adapter=self.emg_adapter, **kwargs)
        self.emg = recording
        self.raw["emg"] = recording
        self.clock.forget("emg")
        self._record("load_emg", "emg", path=str(path))
        return recording.data

    def load_ventilator(
        self, path: str | Path, *, name: str | None = None, **kwargs: Any
    ) -> Any:
        """Load ventilator data and store it under `raw["ventilator"]`.

        Mirrors `load_eit`/`load_emg`. The recording is additionally stored
        under the legacy `raw["vent"]` key, pointing at the same object.

        A newly loaded standalone recording has not been synchronized yet: its
        own start time and synchronization record from before are cleared.
        Ventilator data from the EIT or EMG file follows that file's clock.

        Args:
            path (str | Path): The file the ventilator data arrives in: the
                multi-channel export shared with the sEMG, or an EIT ``*.bin``
                carrying ventilator waveforms beside its impedance frames.
                `VentilatorAdapter` picks by file suffix.
            name (str | None): Files this recording alongside any already
                loaded, for a study where more than one instrument recorded
                ventilator data - a ventilator export and the EIT file's own
                Medibus channels, say, each with its own airway pressure.
                Without a name the recording is the primary one, which is what
                `session.ventilator` and `raw["ventilator"]` point at.
                Preprocess a named recording with
                `preprocess_ventilator(name=...)`, which qualifies its channel
                keys so the two airway pressures stay distinct in
                `session.signals`.
            **kwargs (Any): Passed on to the ventilator file reader. Use
                ``source="eit"``/``"emg"``/``"ventilator"`` to choose the file
                type, and ``ventilator_channels=`` to select which channels to
                read from a ``*.bin`` (see
                `m3resp.adapters.ventilator_adapter`).

        Returns:
            Any: The loaded ventilator data (`VentilatorRecording.data`), a
                dictionary with the samples under ``"array"`` and the file
                details under ``"metadata"``.
        """

        recording = load_ventilator_recording(
            path, adapter=self.ventilator_adapter, **kwargs
        )
        key = name or DEFAULT_VENTILATOR_NAME
        # The name travels with the reader metadata into the channel bundle,
        # so the breaths found in this recording can name it.
        payload = ventilator_payload(recording)
        if payload is not None and isinstance(payload.get("metadata"), dict):
            payload["metadata"][RECORDING_KEY] = key
        self.ventilators[key] = recording
        if key == DEFAULT_VENTILATOR_NAME or self.ventilator is None:
            self.ventilator = recording
            set_ventilator_raw(self.raw, recording)
        if ventilator_clock(recording) == VENTILATOR:
            self.clock.forget(ventilator_start_key(key))
        self._record("load_ventilator", VENTILATOR, path=str(path), name=key)
        return recording.data

    def primary_ventilator_name(self) -> str | None:
        """The name of the recording `session.ventilator` points at.

        Returns:
            str | None: The name, or None when no ventilator recording is
                loaded.
        """

        if DEFAULT_VENTILATOR_NAME in self.ventilators:
            return DEFAULT_VENTILATOR_NAME
        return next(iter(self.ventilators), None)

    def get_ventilator(self, name: str | None = None) -> VentilatorRecording:
        """A loaded ventilator recording by name, or the primary one.

        Args:
            name (str | None): The name the recording was loaded under (see
                `load_ventilator`). None gives the primary recording.

        Returns:
            VentilatorRecording: The loaded recording.
        """

        key = name or self.primary_ventilator_name()
        if key is None or key not in self.ventilators:
            known = sorted(self.ventilators)
            msg = (
                f"No ventilator recording named {key!r}. "
                f"Loaded: {known or 'none'}. Call load_ventilator(path"
                f"{', name=...' if known else ''}) first."
            )
            raise MissingModalityDataError(msg)
        return self.ventilators[key]

    def preprocess_eit(
        self,
        *,
        variant: str | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Preprocess the loaded EIT recording and store the results.

        Results are stored in ``session.processed_variants['eit']`` under the
        variant name, or ``'default'`` when omitted. The default result is
        also stored in ``session.processed['eit']``. The preprocessing
        (``m3resp.eit.processing.preprocess.preprocess_eit_recording``) adds
        the global impedance of the filtered pixel impedance, the rates, the values per breath, the
        functional impedance and the lung space mask (with ``lung_space``)
        and quality flags to the session's collections. For a file that
        stores timing errors (Draeger), the flag ``"no_timing_errors"`` fails
        when one or more frames have a timing error. Per-breath results reuse
        breaths stored under the matching variant's event key.

        Args:
            variant (str | None): Name to store this result under. None
                stores it as ``"default"``.
            overwrite (bool): Replace a result already stored under the same
                name. ``session.allow_overwrite`` also permits replacement.
            **kwargs (Any): Passed on to ``preprocess_eit_recording`` (for
                example ``filter_mode``). ``preprocess=`` replaces the
                whole step with a function of your own: it is called as
                ``preprocess(session.eit, **kwargs)``, and its output is
                stored directly in the processed-result dictionaries.

        Returns:
            Any: The preprocessing result, also stored in
                `session.processed_variants["eit"]`.

        Raises:
            MissingModalityDataError: If an EIT recording has yet to be loaded.
            VariantAlreadyExistsError: If the variant already exists and
                replacement is disabled.
        """

        kwargs = self._with_changed_defaults("preprocess_eit", kwargs)

        recording = self._require_raw("eit")
        name = variant if variant is not None else "default"
        if (
            not (overwrite or self.allow_overwrite)
            and name in self.processed_variants["eit"]
        ):
            msg = (
                f"EIT preprocessing variant {name!r} already exists; pass "
                "a different `variant=`, or `overwrite=True` to replace it."
            )
            raise VariantAlreadyExistsError(msg)
        preprocess = kwargs.pop("preprocess", None)
        if preprocess is None:
            result = preprocess_eit_recording(recording, **kwargs)
            self._extend_typed_collections_from_eit(
                result, event_key=_eit_event_key(variant)
            )
            # One timing error flag per recording: it replaces the flag of an
            # earlier run of preprocess_eit.
            self.quality.items = [
                flag for flag in self.quality if flag.name != TIMING_ERRORS_FLAG
            ]
            timing_flag = timing_error_flag(getattr(recording, "events", {}))
            if timing_flag is not None:
                self.quality.add(timing_flag)
        else:
            # The output of a custom `preprocess` function can have any form,
            # so it goes to the processed results only.
            result = preprocess(recording, **kwargs)
        self.processed_variants["eit"][name] = result
        if name == "default":
            self.processed["eit"] = result
        self._record("preprocess_eit", "eit", variant=variant, **kwargs)
        return result

    def preprocess_emg(
        self,
        *,
        variant: str | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Run EMG preprocessing through the adapter.

        See `preprocess_eit` for what `variant`/`overwrite`/`allow_overwrite`
        do - it persists this result under
        `session.processed_variants["emg"][name]`, raising
        `VariantAlreadyExistsError` if `name` is already populated, and
        mirrors it onto `session.processed["emg"]` only when `name` is
        `"default"`.

        When the result has ``"ecg_peak_indices"``, the ECG R peaks are also
        stored as events under `session.events["ecg_peaks"]`, or
        `session.events["ecg_peaks:<name>"]` for a named variant.

        Args:
            variant (str | None): Name to store this result under. None
                stores it as ``"default"``.
            overwrite (bool): Replace a result already stored under the same
                name.
            **kwargs (Any): Passed on to `ReSurfEMG.preprocess`.
                ``preprocess=`` replaces the whole step with a function of
                your own.

        Returns:
            Any: The preprocessing result. The default step gives a
                dictionary that includes the ``"filtered"`` and
                ``"envelope"`` signals, the ``"channel"`` used, the
                sampling rate ``"fs"`` in Hz and the ``"ecg_peak_indices"``
                found for ECG removal.
        """

        kwargs = self._with_changed_defaults("preprocess_emg", kwargs)

        recording = self._require_raw("emg")
        name = variant if variant is not None else "default"
        if (
            not (overwrite or self.allow_overwrite)
            and name in self.processed_variants["emg"]
        ):
            msg = (
                f"EMG preprocessing variant {name!r} already exists; pass "
                "a different `variant=`, or `overwrite=True` to replace it."
            )
            raise VariantAlreadyExistsError(msg)
        result = self.emg_adapter.preprocess(recording.data, **kwargs)
        if self.emg is not None and isinstance(result, dict):
            self.emg.filtered = result.get("filtered")
            self.emg.ecg_cleaned = result.get("ecg_cleaned")
            self.emg.envelope = result.get("envelope")
            self.emg.channel = result.get("channel")
            self.emg.fs = result.get("fs")
        for signal in self.emg_adapter.to_signals(result):
            self.signals.add(signal)
        ecg_peak_indices = (
            result.get("ecg_peak_indices") if isinstance(result, dict) else None
        )
        event_key = "ecg_peaks" if variant is None else f"ecg_peaks:{variant}"
        if ecg_peak_indices is None:
            # A new preprocessing result without ECG removal: earlier peaks
            # no longer describe it.
            self.events.pop(event_key, None)
        else:
            fs = float(result["fs"])
            first_time = first_sample_time(result)
            self.add_events(
                event_key,
                [
                    Event(
                        name="ecg_peak",
                        modality="emg",
                        time=first_time + float(index) / fs,
                        sample_index=int(index),
                        signal_name="filtered",
                        sample_frequency=fs,
                    )
                    for index in ecg_peak_indices
                ],
            )
        self.processed_variants["emg"][name] = result
        if name == "default":
            self.processed["emg"] = result
        self._record("preprocess_emg", "emg", variant=variant, **kwargs)
        return result

    def preprocess_ventilator(
        self,
        *,
        name: str | None = None,
        variant: str | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Extract ventilator channels and optionally apply a low-pass filter.

        Stores the result in `processed_variants["ventilator"]`, adds signals,
        parameters and quality flags from the adapter, and records provenance.
        Updates the recording's `airway_pressure`, `flow`, `volume` and `fs` fields.
        The default and primary-recording variants also update
        `processed["ventilator"]`.

        Args:
            name (str | None): Loaded recording to preprocess. None selects the
                primary recording. Other recordings get channel keys ending in
                their name, such as "airway_pressure__pod".
            variant (str | None): Name for the stored result. Defaults to the
                recording name supplied in `name`, or "default" when name is None.
            overwrite (bool): Allow replacement of an existing variant. The
                session's `allow_overwrite` setting also allows replacement.
            **kwargs (Any): Options for `VentilatorAdapter.preprocess`, including
                `channels`, explicit channel indices, `fs` in Hz, `lowpass_hz`
                in Hz, and `filter_order`. The default selection is airway_pressure,
                flow and volume. With lowpass_hz=None, values retain their recorded
                units and are copied into the channel arrays. `preprocess` may
                supply a custom function.

        Returns:
            Any: Adapter result. The default result contains channel arrays,
                raw and filtered channel mappings, per-channel units, and `fs`
                in Hz. Filtering is applied when lowpass_hz is supplied.

        Raises:
            MissingModalityDataError: If the selected recording is unavailable.
            VariantAlreadyExistsError: If the variant exists and overwriting is
                disabled.
            UnresolvedChannelError: If a requested channel cannot be found.
        """

        primary = self.primary_ventilator_name()
        if name is None or name == primary:
            recording = self._require_raw(VENTILATOR)
            target = self.ventilator
        else:
            recording = self.get_ventilator(name)
            target = recording
            # A second instrument's airway pressure is a different
            # measurement from the first's, so its channels are named apart.
            kwargs.setdefault("origin", name)
            kwargs.setdefault("qualify", True)

        variant_name = variant if variant is not None else (name or "default")
        if (
            not (overwrite or self.allow_overwrite)
            and variant_name in self.processed_variants[VENTILATOR]
        ):
            msg = (
                f"Ventilator preprocessing variant {variant_name!r} already "
                "exists; pass a different `variant=`, or `overwrite=True` to "
                "replace it."
            )
            raise VariantAlreadyExistsError(msg)
        result = self.ventilator_adapter.preprocess(recording, **kwargs)
        if target is not None and isinstance(result, dict):
            target.airway_pressure = result.get(
                primary_channel(result, "airway_pressure") or ""
            )
            target.flow = result.get(primary_channel(result, "flow") or "")
            target.volume = result.get(primary_channel(result, "volume") or "")
            target.fs = result.get("fs")
        recording_name = name or primary
        for signal in self.ventilator_adapter.to_signals(result):
            # Which loaded recording this came from, so its synchronization
            # can be looked up later (e.g. by the data model recorder). The
            # channel name alone cannot tell: a `__pod` suffix may mean a second
            # recording or a pod channel inside the first one.
            if recording_name is not None:
                signal.metadata.setdefault("recording", recording_name)
            self.signals.add(signal)
        for parameter in self.ventilator_adapter.to_parameters(result):
            self.parameter_results.add(parameter)
        for flag in self.ventilator_adapter.to_quality_flags(result):
            self.quality.add(flag)
        self.processed_variants[VENTILATOR][variant_name] = result
        # `session.processed` means "the primary recording's result", so mirror
        # it whether that recording was reached by default or asked for by its
        # own name. Testing only for `"default"` missed the second case, and
        # `detect_ventilator_breaths` then silently re-split the raw recording
        # with default settings instead of using what was preprocessed here.
        if variant_name in ("default", primary):
            self.processed[VENTILATOR] = result
        self._record("preprocess_ventilator", VENTILATOR, variant=variant, **kwargs)
        return result

    def synchronize_raw_modalities(
        self,
        method: str = "manual_offset",
        offset_seconds: float | Mapping[str, float] = 0.0,
        reference_modality: str | None = None,
    ) -> dict[str, Any]:
        """Set when each loaded recording started, on one shared clock.

        No samples are removed: every recording keeps its full length. The
        start times are stored in `session.clock.start_times` and are added to
        breath times only when modalities are compared
        (`synchronize_multimodal_breaths`, `link_breaths`), so each
        modality's own results stay on its own clock. Calling this again
        replaces the start times rather than adding to them. See
        `m3resp.synchronization.clock`.

        Args:
            method (str): How the start times are found. Only
                ``"manual_offset"`` is supported.
            offset_seconds (float | Mapping[str, float]): Start time of each
                modality in seconds, for example ``{"emg": 5.0}`` for "EMG
                started 5 s after EIT", or ``{"emg": -5.0}`` for "EMG started
                5 s before EIT". A single number is the EMG start time.
                ``"ventilator"`` is the start time of the standalone ventilator
                recordings (those loaded with ``source="ventilator"``). When
                two of them started at different moments, give one its own
                start time with ``"ventilator:<name>"``, the name it was loaded
                under, e.g. ``{"ventilator": 0.0, "ventilator:monitor": 12.5}``.
                Ventilator data that came inside the EIT or EMG file always
                uses that file's start time.
            reference_modality (str | None): The recording that start times
                are counted from, so its own start time is always 0. A
                modality name or ``"ventilator:<name>"``. When None: the
                ventilator if one is loaded, otherwise EIT, otherwise EMG.

        Returns:
            dict[str, Any]: ``{modality: {"start_time_seconds": ...}}`` for
                every loaded modality, plus a ``"ventilator:<name>"`` entry for
                each standalone ventilator recording given its own start time.
        """

        if method != "manual_offset":
            msg = "Stage 1 supports only method='manual_offset'"
            raise ValueError(msg)

        configured_offsets = resolve_alignment_offsets(offset_seconds)
        self._check_ventilator_start_keys(configured_offsets)
        resolved_reference = raw_reference_modality(self, reference_modality)
        offsets = offsets_relative_to_reference(configured_offsets, resolved_reference)
        clock = self.clock
        clock.start_times = {
            modality: float(offset) for modality, offset in offsets.items()
        }
        for key in self._synchronizable_keys():
            clock.sync_methods[key] = MANUAL

        synchronized: dict[str, Any] = {}
        traces: dict[str, Any] = {}
        for modality in clock.loaded_modalities():
            start_time = clock.recording_start_time(modality)
            synchronized[modality] = {"start_time_seconds": start_time}
            shift = clock.shared_clock_shift(modality)
            for trace_name, before in raw_synchronization_traces(
                self, modality
            ).items():
                traces[trace_name] = {
                    "before": before,
                    "after": shift_trace(before, shift),
                    "start_time_seconds": start_time,
                }
        for key in clock.start_times:
            if key.startswith(ventilator_start_key("")):
                synchronized[key] = {"start_time_seconds": clock.start_times[key]}

        self.processed["raw_synchronization"] = traces
        self.parameters["raw_alignment"] = {
            "method": method,
            "reference_modality": resolved_reference,
            "requested_reference_modality": reference_modality,
            "offset_seconds": offsets,
            "configured_offset_seconds": configured_offsets,
            "start_time_seconds": dict(clock.start_times),
            "synchronized_modalities": sorted(synchronized),
        }
        self._record(
            "synchronize_raw_modalities",
            parameters={
                "method": method,
                "reference_modality": resolved_reference,
                "offset_seconds": offsets,
                "configured_offset_seconds": configured_offsets,
                "start_time_seconds": dict(clock.start_times),
            },
        )
        return synchronized

    def _own_clock_window(
        self,
        modality: str,
        start_time: float | None,
        end_time: float | None,
        clock: str,
        name: str | None = None,
    ) -> tuple[float | None, float | None]:
        """Return a time window on the clock of one recording.

        Args:
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            start_time (float | None): Start of the window, in seconds.
            end_time (float | None): End of the window, in seconds.
            clock (str): ``"own"`` when the times are on the clock of the
                recording, ``"shared"`` when they are on the shared clock.
            name (str | None): The ventilator recording.

        Returns:
            tuple[float | None, float | None]: The start and the end on the
                clock of the recording.

        Raises:
            ValueError: If ``clock`` is not ``"own"`` or ``"shared"``.
        """

        if clock not in SLICE_CLOCKS:
            choices = " or ".join(repr(choice) for choice in SLICE_CLOCKS)
            msg = f"clock must be {choices}; got {clock!r}."
            raise ValueError(msg)
        if clock == "own":
            return start_time, end_time
        shift = self.clock.shared_clock_shift(modality, name)
        return (
            None if start_time is None else float(start_time) - shift,
            None if end_time is None else float(end_time) - shift,
        )

    def slice_emg(
        self,
        *,
        start_time: float | None = None,
        end_time: float | None = None,
        clock: SliceClock = "own",
        end_inclusive: bool = False,
    ) -> dict[str, Any]:
        """Keep only the part of the loaded EMG recording between two times.

        The kept part holds the samples with ``start_time <= t < end_time``,
        or ``start_time <= t <= end_time`` with ``end_inclusive``. With
        ``clock="own"`` the times are on the clock of the EMG recording: 0 s
        is the first sample of the file. With ``clock="shared"`` they are on
        the shared clock of the session (`synchronize_raw_modalities`).
        Ventilator channels recorded in the same file (for example airway
        pressure on a Biopac export) keep their own samples in the same
        window, so they stay lined up with the EMG.

        The kept samples keep their times, and the EMG start time in
        `session.clock.start_times` moves later, so the EMG stays lined up
        with the other recordings. Run this before `preprocess_emg`. The
        removed samples are gone from the loaded recording; reload the file
        to get them back.

        Args:
            start_time (float | None): Start of the part to keep, in seconds.
                None keeps everything from the first sample.
            end_time (float | None): End of the part to keep, in seconds.
                None keeps everything up to the last sample.
            clock (str): ``"own"`` or ``"shared"``: the clock of the two
                times.
            end_inclusive (bool): Also keep a sample at ``end_time``.

        Returns:
            dict[str, Any]: The window, its clock, and the number of samples
                removed from the start and the end and kept. Also stored in
                `session.parameters["emg_slice"]`.

        Raises:
            MissingModalityDataError: If no EMG recording is loaded.
            ValueError: If ``clock`` is unknown, or no sample lies in the
                window.
        """

        recording = self.emg
        if (
            recording is None
            or not isinstance(recording.data, dict)
            or "array" not in recording.data
        ):
            msg = "slice_emg needs a loaded EMG recording."
            raise MissingModalityDataError(msg)
        own_start, own_end = self._own_clock_window("emg", start_time, end_time, clock)
        window = emg_sample_window(
            recording, own_start, own_end, end_inclusive=end_inclusive
        )
        # Ventilator channels from the same file are on the EMG clock, so
        # they keep their own samples in the same time window. All windows are
        # found first, so an error leaves every recording as it was.
        on_emg_clock = []
        for item in ventilator_recordings(self):
            if ventilator_clock(item) != "emg":
                continue
            indices = ventilator_window_indices(
                item, own_start, own_end, end_inclusive=end_inclusive
            )
            if indices is not None:
                on_emg_clock.append((item, indices))
        keep_emg_samples(recording, window.start_index, window.end_index)
        for item, (first, last) in on_emg_clock:
            keep_ventilator_samples(item, first, last)
        self.clock.move_start("emg", window.shift_seconds)
        summary = {
            "start_time": start_time,
            "end_time": end_time,
            "clock": clock,
            "end_inclusive": end_inclusive,
            "removed_samples_start": window.start_index,
            "removed_samples_end": window.n_samples - window.end_index,
            "kept_samples": window.end_index - window.start_index,
        }
        self.parameters["emg_slice"] = summary
        self._record("slice_emg", "emg", parameters=summary)
        return summary

    def slice_eit(
        self,
        *,
        start_time: float | None = None,
        end_time: float | None = None,
        clock: SliceClock = "own",
        end_inclusive: bool = False,
        partial: PartialInterval | None = None,
    ) -> dict[str, Any]:
        """Keep only the part of the loaded EIT recording between two times.

        The kept part holds the frames with ``start_time <= t < end_time``,
        or ``start_time <= t <= end_time`` with ``end_inclusive``. With
        ``clock="own"`` the times are the frame times of the file: for a
        Draeger file often the time of day, for example 36528.6 s. With
        ``clock="shared"`` they are on the shared clock of the session
        (`synchronize_raw_modalities`).

        m3resp cuts the pixel impedance, waveforms, device marks and breaths
        together. A ventilator recording from the same EIT file is cut at
        those frames too, so it stays lined up with the EIT. EIT frame times
        keep their values; the EIT start time in `session.clock.start_times`
        moves later, so the EIT stays lined up with the other recordings.

        Run this before `preprocess_eit`. The removed frames are gone from
        the loaded recording; reload the file to get them back.

        Args:
            start_time (float | None): Start of the part to keep, in seconds.
                None keeps everything from the first frame.
            end_time (float | None): End of the part to keep, in seconds.
                None keeps everything up to the last frame.
            clock (str): ``"own"`` or ``"shared"``: the clock of the two
                times.
            end_inclusive (bool): Also keep a frame at ``end_time``.
            partial (str | None): What happens to a breath or another
                interval partly inside the window: ``"drop"`` leaves it out,
                ``"keep"`` keeps all of it, ``"cut"`` keeps the part inside.
                None uses the choice stored with each list of intervals, and
                ``"drop"`` when there is none.

        Returns:
            dict[str, Any]: The window, its clock, the number of frames
                removed from the start and the end and kept, and how many
                ventilator recordings were cut with the EIT. Also stored in
                `session.parameters["eit_slice"]`.

        Raises:
            MissingModalityDataError: If no EIT recording is loaded.
            ValueError: If the EIT was already preprocessed, ``clock`` is
                unknown, or no frame lies in the window.
        """

        recording = self.eit
        if recording is None:
            msg = "slice_eit needs a loaded EIT recording."
            raise MissingModalityDataError(msg)
        if self.processed_variants["eit"]:
            msg = (
                "slice_eit must run before preprocess_eit: the EIT has already "
                "been preprocessed, and those results would still cover the "
                "whole recording. Reload the file, slice, then preprocess."
            )
            raise ValueError(msg)

        own_start, own_end = self._own_clock_window("eit", start_time, end_time, clock)
        window = frame_window(
            recording, own_start, own_end, end_inclusive=end_inclusive
        )

        # Ventilator data loaded from the same EIT file has one sample per EIT
        # frame, so it is cut at exactly the same frames.
        on_eit_clock = [
            item
            for item in ventilator_recordings(self)
            if ventilator_clock(item) == "eit"
        ]
        for item in on_eit_clock:
            payload = ventilator_payload(item)
            if (
                payload is not None
                and np.asarray(payload["array"]).shape[-1] != window.n_samples
            ):
                msg = (
                    "slice_eit: a ventilator recording from the EIT file has "
                    f"{np.asarray(payload['array']).shape[-1]} samples but the "
                    f"EIT has {window.n_samples} frames, so they cannot be cut "
                    "at the same frames."
                )
                raise ValueError(msg)

        keep_frames(recording, window.start_index, window.end_index, partial=partial)
        for item in on_eit_clock:
            keep_ventilator_samples(item, window.start_index, window.end_index)

        self.clock.move_start("eit", window.shift_seconds)
        summary = {
            "start_time": start_time,
            "end_time": end_time,
            "clock": clock,
            "end_inclusive": end_inclusive,
            "partial": partial,
            "removed_frames_start": window.start_index,
            "removed_frames_end": window.n_samples - window.end_index,
            "kept_frames": window.end_index - window.start_index,
            "ventilator_recordings_cut": len(on_eit_clock),
        }
        self.parameters["eit_slice"] = summary
        self._record("slice_eit", "eit", parameters=summary)
        return summary

    def slice_ventilator(
        self,
        *,
        start_time: float | None = None,
        end_time: float | None = None,
        clock: SliceClock = "own",
        end_inclusive: bool = False,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Keep only the part of standalone ventilator recordings between two
        times.

        "Standalone" means a ventilator or monitor export with a clock of its
        own, loaded with ``load_ventilator(path, source="ventilator")``.
        Ventilator data that came inside the EIT or EMG file is on that
        file's clock and is cut with it by `slice_eit` or `slice_emg`;
        asking to cut it here raises an error, since cutting it alone would
        move it out of line with its host recording.

        The kept part holds the samples with ``start_time <= t < end_time``,
        or ``start_time <= t <= end_time`` with ``end_inclusive``. With
        ``clock="own"`` the times are on the clock of each recording: the
        times that the reader gave, or seconds from the first sample of the
        file. With ``clock="shared"`` they are on the shared clock of the
        session, so recordings with different clocks are cut at the same
        moment.

        The kept samples keep their times. The start time of each cut
        recording moves later: it is stored under its own
        ``"ventilator:<name>"`` entry in `session.clock.start_times`, so the
        recording stays lined up with the other modalities and no other
        recording moves.

        Run this before `preprocess_ventilator`. The removed samples are
        gone from the loaded recording; reload the file to get them back.

        Args:
            start_time (float | None): Start of the part to keep, in seconds.
                None keeps everything from the first sample.
            end_time (float | None): End of the part to keep, in seconds.
                None keeps everything up to the last sample.
            clock (str): ``"own"`` or ``"shared"``: the clock of the two
                times.
            end_inclusive (bool): Also keep a sample at ``end_time``.
            name (str | None): Cut only the recording loaded under this name.
                None cuts every standalone ventilator recording.

        Returns:
            dict[str, Any]: The window, its clock and, under
                ``"recordings"``, the number of samples removed from the start
                and the end and kept for each recording that was cut. Also
                stored in `session.parameters["ventilator_slice"]`.

        Raises:
            MissingModalityDataError: If no ventilator recording is loaded,
                or none has this name.
            ValueError: If the data came inside the EIT or EMG file, the
                ventilator was already preprocessed, ``clock`` is unknown, or
                no sample lies in the window.
        """

        named = self.ventilators or (
            {DEFAULT_VENTILATOR_NAME: ventilator_raw(self)}
            if ventilator_raw(self) is not None
            else {}
        )
        if not named:
            msg = "slice_ventilator needs a loaded ventilator recording."
            raise MissingModalityDataError(msg)
        if name is not None:
            if name not in named:
                msg = (
                    f"No ventilator recording named {name!r}. Loaded: {sorted(named)}."
                )
                raise MissingModalityDataError(msg)
            named = {name: named[name]}
        standalone = {
            name: recording
            for name, recording in named.items()
            if ventilator_clock(recording) == VENTILATOR
        }
        if not standalone:
            hosts = sorted(
                {ventilator_clock(recording) for recording in named.values()}
            )
            msg = (
                "slice_ventilator: the loaded ventilator data came inside the "
                f"{' and '.join(h.upper() for h in hosts)} file, so it is on "
                "that file's clock. Cut it together with its host recording "
                f"using {' or '.join(f'slice_{h}' for h in hosts)}. To load a "
                "standalone ventilator export, pass source='ventilator' to "
                "load_ventilator."
            )
            raise ValueError(msg)
        if self.processed_variants[VENTILATOR]:
            msg = (
                "slice_ventilator must run before preprocess_ventilator: the "
                "ventilator data has already been preprocessed, and those "
                "results would still cover the whole recording. Reload the "
                "file, slice, then preprocess."
            )
            raise ValueError(msg)

        windows = {}
        for key, recording in standalone.items():
            own_start, own_end = self._own_clock_window(
                VENTILATOR, start_time, end_time, clock, key
            )
            windows[key] = ventilator_sample_window(
                recording, own_start, own_end, name=key, end_inclusive=end_inclusive
            )
        for key, window in windows.items():
            keep_ventilator_samples(
                standalone[key], window.start_index, window.end_index
            )
            self.clock.move_start(VENTILATOR, window.shift_seconds, key)
        summary = {
            "start_time": start_time,
            "end_time": end_time,
            "clock": clock,
            "end_inclusive": end_inclusive,
            "recordings": {
                key: {
                    "removed_samples_start": window.start_index,
                    "removed_samples_end": window.n_samples - window.end_index,
                    "kept_samples": window.end_index - window.start_index,
                }
                for key, window in windows.items()
            },
        }
        self.parameters["ventilator_slice"] = summary
        self._record("slice_ventilator", VENTILATOR, parameters=summary)
        return summary

    def cut_sequence(
        self,
        sequence: RecordingSequence,
        *,
        overwrite: bool = False,
        keep_results: bool = False,
    ) -> M3Session:
        """Cut the recordings to a sequence and store the result as a part.

        The part is a session that holds copies of the loaded recordings of
        the modalities of the sequence, cut to the window of the sequence
        (``start <= t < end``). It takes the start times and synchronization
        methods of this session, and those that the sequence holds replace
        them, so the kept samples have the same times on the shared clock as
        in this session. It has the loaders and the changed default settings
        of this session.

        Two orders of processing are possible:

        - ``keep_results=False`` (the default): the part has none of the
          results of this session. Run the processing on the part, so the
          filters and the breath detection see only its window, and never
          run across a change of setting such as a PEEP step. A short part
          gives less reliable rates; pass the rates of the whole recording
          to ``preprocess_eit`` (``respiratory_rate_hz``, ``heart_rate_hz``).
        - ``keep_results=True``: the part also gets the results of this
          session inside its window: the signals (for example the filtered
          global impedance and the EMG envelope), the values per breath, the
          breaths and the pixel masks (`cut_results`). The filters then ran
          once over the whole recording, so the part loses no breaths at its
          edges. ``parameters["kept_results"]`` names the kept results.

        The part is stored in ``session.parts`` under the name of the
        sequence, so one session holds one part for each sequence, for
        example one for each PEEP step of a PEEP trial. This session stays
        as it is and records ``add_part``. The records of the part start
        with the records of this session that describe the recordings
        (loading, synchronization and earlier cuts), then the cut.

        Args:
            sequence (RecordingSequence): The sequence, with one window.
            overwrite (bool): Replace a part with the same name.
                ``session.allow_overwrite`` also allows the replacement.
            keep_results (bool): Also give the part the results of this
                session inside the window.

        Returns:
            M3Session: The part, also in ``session.parts[sequence.name]``.
                ``parameters["sequence"]`` holds the sequence, and
                ``parameters["eit_slice"]``, ``parameters["emg_slice"]`` and
                ``parameters["ventilator_slice"]`` the cuts.

        Raises:
            MissingModalityDataError: If a modality of the sequence has no
                loaded recording.
            ValueError: If a part with the name of the sequence exists and
                ``overwrite`` is False, the sequence has several windows,
                ventilator data from the EIT or EMG file is chosen without
                that modality, or a recording has no sample in the window.
        """

        self._check_part_name(sequence.name, overwrite)
        part = self._cut(sequence, keep_results=keep_results)
        self._add_part(sequence.name, part)
        return part

    def add_part(self, part: M3Session, *, overwrite: bool = False) -> M3Session:
        """Store a processed session as a part of this session.

        A workflow that runs its steps once for each sequence stores each
        result in this way. The name of the part is the name of the sequence
        in ``part.parameters["sequence"]``.

        Args:
            part (M3Session): The part, with the sequence in
                ``parameters["sequence"]`` (a dictionary of
                `RecordingSequence.to_dict`).
            overwrite (bool): Replace a part with the same name.
                ``session.allow_overwrite`` also allows the replacement.

        Returns:
            M3Session: The part, also in ``session.parts[name]``.

        Raises:
            ValueError: If the part has no sequence, or a part with the same
                name exists and ``overwrite`` is False.
        """

        sequence = part.parameters.get("sequence")
        if not isinstance(sequence, Mapping) or not sequence.get("name"):
            msg = (
                "add_part needs the sequence of the part in "
                "part.parameters['sequence'], with its name."
            )
            raise ValueError(msg)
        name = str(sequence["name"])
        self._check_part_name(name, overwrite)
        self._add_part(name, part)
        return part

    def _check_part_name(self, name: str, overwrite: bool) -> None:
        """Check that a part named `name` can be stored.

        Args:
            name (str): The name of the new part.
            overwrite (bool): Allow the replacement of a part with this name.

        Raises:
            ValueError: If a part named ``name`` exists and neither
                ``overwrite`` nor ``session.allow_overwrite`` is True.
        """

        if name in self.parts and not (overwrite or self.allow_overwrite):
            msg = (
                f"The session has a part named {name!r} already. Pass "
                "overwrite=True to replace it, or give the sequence another name."
            )
            raise ValueError(msg)

    def _add_part(self, name: str, part: M3Session) -> None:
        """Store a part and record ``add_part`` with its name and sequence.

        A replaced part keeps its earlier ``add_part`` record.

        Args:
            name (str): The name of the part.
            part (M3Session): The part.
        """

        self.parts[name] = part
        self._record(
            "add_part",
            parameters={
                "name": name,
                "sequence": copy.deepcopy(part.parameters.get("sequence")),
            },
        )

    def _recording_records(
        self, modalities: Sequence[str], *, keep_results: bool = False
    ) -> list[ProvenanceRecord]:
        """Return copies of the records that describe the data of a new part.

        Args:
            modalities (Sequence[str]): The modalities of the new part. A
                record without a modality (a synchronization) is always
                copied.
            keep_results (bool): Also copy the records of the processing, for
                a part that gets the results of this session.

        Returns:
            list[ProvenanceRecord]: Copies of the records of this session
                whose action is in ``_RECORDING_ACTIONS`` (with
                ``keep_results``: every record except ``add_part`` and
                ``export_summary``), in their order.
        """

        def wanted(action: str) -> bool:
            if keep_results:
                return action not in {"add_part", "export_summary"}
            return action in _RECORDING_ACTIONS

        return [
            copy.deepcopy(item)
            for item in self.provenance
            if wanted(item.action)
            and (item.modality is None or item.modality in modalities)
        ]

    def _cut(
        self, sequence: RecordingSequence, *, keep_results: bool = False
    ) -> M3Session:
        """Return a session with the recordings cut to the window of a sequence.

        The cut is the one that `cut_sequence` makes, without the storage in
        ``self.parts``.

        Args:
            sequence (RecordingSequence): The sequence, with one window.
            keep_results (bool): Also cut the results of this session to the
                window (`cut_results`).

        Returns:
            M3Session: The cut session.

        Raises:
            MissingModalityDataError: If a modality of the sequence has no
                loaded recording.
            ValueError: As for `cut_sequence`.
        """

        start, end = sequence.window
        loaded = self.clock.loaded_modalities()
        missing = [item for item in sequence.modalities if item not in loaded]
        if missing:
            msg = (
                f"Sequence {sequence.name!r} covers {list(sequence.modalities)}, "
                f"but the session has no {' or '.join(missing)} recording loaded."
            )
            raise MissingModalityDataError(msg)
        ventilators: dict[str, Any] = {}
        if VENTILATOR in sequence.modalities:
            ventilators = dict(self.ventilators) or {
                DEFAULT_VENTILATOR_NAME: ventilator_raw(self)
            }
        for name, recording in ventilators.items():
            host = ventilator_clock(recording)
            if host != VENTILATOR and host not in sequence.modalities:
                msg = (
                    f"Sequence {sequence.name!r}: the ventilator recording "
                    f"{name!r} came inside the {host.upper()} file and is cut "
                    f"with it. Add {host!r} to the modalities of the sequence."
                )
                raise ValueError(msg)

        new = M3Session(
            emg_adapter=self.emg_adapter,
            metadata=copy.deepcopy(self.metadata),
            allow_overwrite=self.allow_overwrite,
            ventilator_adapter=self.ventilator_adapter,
            eit_loader=self.eit_loader,
            defaults=self.defaults,
        )
        new.provenance = self._recording_records(
            sequence.modalities, keep_results=keep_results
        )
        # One deepcopy for all recordings, so an object that two recordings
        # share stays one object in the copy. The EMG copy leaves out the
        # filtered EMG and the envelope of an earlier preprocessing.
        eit, emg, ventilators = copy.deepcopy(
            (
                self.eit if "eit" in sequence.modalities else None,
                self.emg if "emg" in sequence.modalities else None,
                ventilators,
            )
        )
        if eit is not None:
            new.eit = eit
            new.raw["eit"] = eit
        if emg is not None:
            new.emg = dataclasses.replace(
                emg, filtered=None, ecg_cleaned=None, envelope=None
            )
            new.raw["emg"] = new.emg
        for name, recording in ventilators.items():
            new.ventilators[name] = recording
        if ventilators:
            primary = self.primary_ventilator_name()
            new.ventilator = (
                ventilators[primary]
                if primary in ventilators
                else next(iter(ventilators.values()))
            )
            set_ventilator_raw(new.raw, new.ventilator)
        new.clock.start_times = {**self.clock.start_times, **sequence.start_times}
        new.clock.sync_methods = {**self.clock.sync_methods, **sequence.sync_methods}

        window: dict[str, Any] = {
            "start_time": start,
            "end_time": end,
            "clock": sequence.clock,
        }
        if new.eit is not None:
            new.slice_eit(**window)
        if new.emg is not None:
            new.slice_emg(**window)
        if any(ventilator_clock(item) == VENTILATOR for item in ventilators.values()):
            new.slice_ventilator(**window)
        new.parameters["sequence"] = sequence.to_dict()
        record: dict[str, Any] = {"sequence": sequence.to_dict()}
        if keep_results:
            kept = cut_results(
                self,
                new,
                (start, end),
                clock=sequence.clock,
                modalities=sequence.modalities,
            )
            new.parameters["kept_results"] = kept
            record["kept_results"] = kept
        new._record("cut_sequence", parameters=record)
        return new

    def cut_windows(
        self, sequence: RecordingSequence, *, keep_results: bool = False
    ) -> list[M3Session]:
        """Return one new session for each window of a sequence.

        Each window is cut as `cut_sequence` cuts a sequence with one window,
        so the filters, the baseline and the breath detection run on each
        window on its own. Run the processing on each new session, then join
        the per-breath results with `join_windows`, which stores them as one
        part of this session. The window sessions themselves are not stored.

        A sequence with several windows covers, for example, two periods with
        the same ventilator setting, or one period with an interference
        period left out.

        Args:
            sequence (RecordingSequence): The sequence, with one or more
                windows.
            keep_results (bool): Also give each window session the results of
                this session inside its window, as `cut_sequence` does.

        Returns:
            list[M3Session]: One new session for each window, in time order.
                ``parameters["sequence"]`` holds the sequence with the one
                window of the session, and ``parameters["sequence_window"]``
                the name of the sequence, the window number (1 for the first
                window), the number of windows and the start and end time of
                the window in seconds.

        Raises:
            MissingModalityDataError: If a modality of the sequence has no
                loaded recording.
            ValueError: If ventilator data from the EIT or EMG file is chosen
                without that modality, or a recording has no sample in a
                window.
        """

        sessions = []
        for number, (start, end) in enumerate(sequence.windows, start=1):
            part = dataclasses.replace(sequence, windows=((start, end),))
            new = self._cut(part, keep_results=keep_results)
            new.parameters["sequence_window"] = {
                "sequence": sequence.name,
                "window": number,
                "windows": len(sequence.windows),
                "start_time": start,
                "end_time": end,
            }
            sessions.append(new)
        return sessions

    def join_windows(
        self, windows: Sequence[M3Session], *, overwrite: bool = False
    ) -> M3Session:
        """Join the processed window sessions of one sequence into one part.

        The results are joined as `join_window_sessions` joins them: the
        breaths and the values per breath of all windows one after the
        other, in window order, each with its window number. The joined
        session is stored in ``session.parts`` under the name of the
        sequence, and this session records ``add_part``. The records of the
        joined part hold the records of each window, with the window number
        in their ``parameters``, so the records of the recordings appear once
        for each window.

        Args:
            windows (Sequence[M3Session]): Window sessions from
                `cut_windows` of one sequence, after their processing. Leave
                a window out to join only the others.
            overwrite (bool): Replace a part with the same name.
                ``session.allow_overwrite`` also allows the replacement.

        Returns:
            M3Session: The joined part, also in ``session.parts``.
                ``parameters["sequence"]`` holds the sequence with the
                windows that were joined.

        Raises:
            ValueError: If ``windows`` is empty, a session does not come from
                `cut_windows`, the sessions come from different sequences, a
                window is given twice, or a part with the name of the
                sequence exists and ``overwrite`` is False.
        """

        if not windows:
            msg = "join_windows needs one or more window sessions from cut_windows."
            raise ValueError(msg)
        names = {
            (window.parameters.get("sequence_window") or {}).get("sequence")
            for window in windows
        }
        if None in names:
            msg = "join_windows takes only window sessions from cut_windows."
            raise ValueError(msg)
        if len(names) > 1:
            msg = (
                "join_windows takes the windows of one sequence; got windows "
                f"of {sorted(str(name) for name in names)}."
            )
            raise ValueError(msg)
        name = str(names.pop())
        numbers = window_numbers(windows)
        repeated = sorted({number for number in numbers if numbers.count(number) > 1})
        if repeated:
            msg = f"join_windows got window {repeated[0]} of {name!r} more than once."
            raise ValueError(msg)
        self._check_part_name(name, overwrite)
        in_order = [
            window
            for _, window in sorted(
                zip(numbers, windows, strict=True), key=lambda pair: pair[0]
            )
        ]
        joined = join_window_sessions(in_order)
        joined.parameters["sequence"] = {
            **in_order[0].parameters["sequence"],
            "windows": [
                [
                    window.parameters["sequence_window"]["start_time"],
                    window.parameters["sequence_window"]["end_time"],
                ]
                for window in in_order
            ],
        }
        self._add_part(name, joined)
        return joined

    def sequence_table(
        self, name: str, *, selection: str | None = None
    ) -> pd.DataFrame:
        """Return one table with a result per breath of every part.

        For example ``session.sequence_table("continuous_tivs")`` gives the
        TIV of each breath of each PEEP step, to compare the steps of a PEEP
        trial.

        Args:
            selection (str | None): Workflow output key of the sequence set.
            name (str): The name of an ``IntervalData`` result of the parts,
                for example ``"continuous_tivs"``.

        Returns:
            pandas.DataFrame: One row per breath, in the order of the parts
                and of the breaths. The column ``sequence`` holds the name of
                the part, and ``window`` the window number of the breath in
                a part from `join_windows` (None in other parts); the other
                columns are those of
                ``interval_data.csv`` in the export (``start_time``,
                ``end_time`` and ``value`` in the unit of the result, among
                others). A part without the result gives no rows.

        Raises:
            ValueError: If the session has no parts, no part has a result
                named ``name``, or the result holds arrays (for example pixel
                maps) and so has no single number per breath.
        """

        if not self.parts:
            msg = "The session has no parts; make them with cut_sequence."
            raise ValueError(msg)
        rows: list[dict[str, Any]] = []
        found = False
        sets = {
            part.parameters.get("sequence_set")
            for part in self.parts.values()
            if part.interval_data.for_name(name)
        }
        if selection is None and len(sets) > 1:
            raise ValueError(
                f"Several selections contain {name!r}. Choose a sequence set with selection=."
            )
        if selection is not None and selection not in sets:
            raise ValueError(f"No result {name!r} in selection {selection!r}.")
        for part_name, part in self.parts.items():
            if (
                selection is not None
                and part.parameters.get("sequence_set") != selection
            ):
                continue
            results = part.interval_data.for_name(name)
            found = found or bool(results)
            part_rows, archive, _ = interval_data_to_rows_and_archive(results)
            if archive:
                msg = (
                    f"The result {name!r} of part {part_name!r} holds arrays, "
                    "for example pixel maps; sequence_table needs one number "
                    "per breath."
                )
                raise ValueError(msg)
            window_of_breath = [
                interval.metadata.get(WINDOW_KEY)
                for item in results
                for interval in item.intervals
            ]
            for row, window in zip(part_rows, window_of_breath, strict=True):
                del row["result_index"]
                rows.append({"sequence": part_name, "window": window, **row})
        if not found:
            names = sorted(
                {
                    item.name
                    for part in self.parts.values()
                    for item in part.interval_data
                }
            )
            msg = f"No part has a result named {name!r}. The parts have: {names}."
            raise ValueError(msg)
        return pd.DataFrame(rows)

    def apply_sequence(
        self, sequence: RecordingSequence, modality: str, *, name: str | None = None
    ) -> dict[str, Any]:
        """Cut a loaded recording to a sequence, with the start times of the sequence.

        The load steps of a workflow call this when they get a ``sequence``
        input. The recording first takes the start time and synchronization
        method that the sequence holds for it, and is then cut to the window
        of the sequence. Ventilator data from the EIT or EMG file is cut on
        the clock of that file, which must be loaded first.

        Args:
            sequence (RecordingSequence): The sequence, with one window.
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            name (str | None): For ``"ventilator"``: the recording loaded
                under this name. None cuts every ventilator recording.

        Returns:
            dict[str, Any]: The summary of the cut, as from `slice_eit`,
                `slice_emg` or `slice_ventilator`, with the name of the
                sequence under ``"sequence"``.

        Raises:
            MissingModalityDataError: If no recording of the modality is
                loaded.
            ValueError: If the sequence does not cover the modality or has
                several windows, ventilator data from the EIT or EMG file is
                loaded without that recording, or the recording has no sample
                in the window.
        """

        modality = normalize_modality(modality)
        if modality not in sequence.modalities:
            msg = (
                f"Sequence {sequence.name!r} covers {list(sequence.modalities)}, "
                f"not {modality!r}."
            )
            raise ValueError(msg)
        start, end = sequence.window
        window: dict[str, Any] = {
            "start_time": start,
            "end_time": end,
            "clock": sequence.clock,
        }
        if modality in ("eit", "emg"):
            self._take_sequence_clock(sequence, modality)
            slicer = self.slice_eit if modality == "eit" else self.slice_emg
            summary = slicer(**window)
            return {**summary, "sequence": sequence.name}

        named = self.ventilators or (
            {DEFAULT_VENTILATOR_NAME: ventilator_raw(self)}
            if ventilator_raw(self) is not None
            else {}
        )
        if name is not None:
            named = {name: self.get_ventilator(name)}
        if not named:
            msg = "apply_sequence needs a loaded ventilator recording."
            raise MissingModalityDataError(msg)
        recordings: dict[str, Any] = {}
        standalone = [
            key for key, item in named.items() if ventilator_clock(item) == VENTILATOR
        ]
        for key in standalone:
            self._take_sequence_clock(sequence, VENTILATOR, key)
            cut = self.slice_ventilator(**window, name=key)
            recordings.update(cut["recordings"])
        for key, item in named.items():
            host = ventilator_clock(item)
            if host == VENTILATOR:
                continue
            if getattr(self, host) is None:
                msg = (
                    f"The ventilator recording {key!r} came inside the "
                    f"{host.upper()} file. Load the {host.upper()} recording "
                    "first, so the ventilator data is cut on its clock."
                )
                raise ValueError(msg)
            own_start, own_end = self._own_clock_window(
                VENTILATOR, start, end, sequence.clock, key
            )
            indices = ventilator_window_indices(item, own_start, own_end)
            if indices is None:
                continue
            payload = ventilator_payload(item)
            n_samples = np.asarray(payload["array"]).shape[-1] if payload else 0
            keep_ventilator_samples(item, *indices)
            recordings[key] = {
                "removed_samples_start": indices[0],
                "removed_samples_end": n_samples - indices[1],
                "kept_samples": indices[1] - indices[0],
            }
        summary = {**window, "recordings": recordings, "sequence": sequence.name}
        self.parameters["ventilator_slice"] = summary
        self._record("apply_sequence", VENTILATOR, parameters=summary)
        return summary

    def _take_sequence_clock(
        self, sequence: RecordingSequence, modality: str, name: str | None = None
    ) -> None:
        """Copy the start time and synchronization method of one recording from a sequence."""

        if modality == VENTILATOR and name is not None:
            self.clock.forget(ventilator_start_key(name))
        self.clock.start_times.update(sequence.start_times_of(modality, name))
        self.clock.sync_methods.update(sequence.sync_methods_of(modality, name))

    def detect_eit_breaths(self, *, variant: str | None = None, **kwargs: Any) -> Any:
        """Detect EIT breaths and store them as ``BreathEvent`` objects.

        Breaths matching an existing per-breath EIT result by modality and
        exact start and end time reuse that result's breath object, including
        its identifier. Detection is recorded in the session's history.

        Args:
            variant (str | None): Detect breaths in the
                ``preprocess_eit(..., variant=<name>)`` result. Events are
                stored under ``session.events['eit_breaths:<name>']``.
                ``None`` uses the default processed result, falling back to
                the raw recording, and stores events under ``'eit_breaths'``.
            **kwargs (Any): ``detector=`` replaces the detection with a
                function of your own: it is called as ``detector(data,
                **other_kwargs)`` with the processed result (or the raw
                recording) and returns breaths in a form of
                ``coerce_breath_events``. Without ``detector``, the breaths
                are the ``breath_intervals`` of the processed result.

        Returns:
            list[BreathEvent]: Detected breaths in detector order, also stored
                in ``session.events``. Times use the input recording's clock.

        Raises:
            MissingModalityDataError: If the named preprocessing variant is
                unavailable, or default processed EIT data and a raw recording
                are both unavailable.
            UnsupportedWorkflowError: If there is no ``detector`` and the
                data has no ``breath_intervals`` (no ``preprocess_eit`` run).
        """

        if variant is not None:
            data = self.processed_variants["eit"].get(variant)
            if data is None:
                msg = (
                    f"No EIT preprocessing variant {variant!r}; call "
                    f"preprocess_eit(variant={variant!r}, ...) first."
                )
                raise MissingModalityDataError(msg)
        else:
            data = self.processed.get("eit") or self._require_raw("eit")
        event_key = _eit_event_key(variant)
        events = _eit_breaths_of(data, **kwargs)
        # The same breaths may already be stored with TIV/EELI values; store
        # those breath objects, so each value points to its stored breath.
        events = reuse_matching_breaths(
            events,
            (
                interval
                for result in self.interval_data.for_modality("eit")
                for interval in result.intervals
            ),
        )
        self.add_events(event_key, events)
        self._record("detect_eit_breaths", "eit", variant=variant, **kwargs)
        return self.events[event_key]

    def _processed_emg(self, variant: str | None) -> Any:
        """The `preprocess_emg` result named `variant`, or the current
        processed EMG (None when there is none) when `variant` is None.
        """

        if variant is None:
            return self.processed.get("emg")
        data = self.processed_variants["emg"].get(variant)
        if data is None:
            msg = (
                f"No EMG preprocessing variant {variant!r}; call "
                f"preprocess_emg(variant={variant!r}, ...) first."
            )
            raise MissingModalityDataError(msg)
        return data

    def emg_moving_baseline(
        self,
        *,
        window_seconds: float | None = None,
        step_seconds: float | None = None,
        percentile: float | None = None,
        variant: str | None = None,
    ) -> Any:
        """Compute the moving baseline of the EMG envelope (Grasshoff et al. 2021).

        The baseline is the quiet level of the envelope: a percentile of the
        envelope in a moving window. Breath detection measures its threshold
        above this level, so compute it before `detect_emg_breaths` and pass
        it on, with the same ``variant``::

            baseline = session.emg_moving_baseline()
            session.detect_emg_breaths(baseline=baseline)

        The baseline is added to `session.signals` as
        ``<channel>_moving_baseline`` (``<channel>_moving_baseline:<variant>``
        for a variant), replacing the one from an earlier call, and the call
        is recorded in `session.provenance`.

        A setting left at None takes the changed default of the session
        (``emg.moving_baseline`` in ``session.defaults``) or else the
        built-in default.

        Args:
            window_seconds (float | None): Window length in seconds; 7.5 s by
                default.
            step_seconds (float | None): Time between baseline updates, in
                seconds; 0.2 s by default.
            percentile (float | None): Percentile of the envelope in each
                window, 0 to 100; 33 by default.
            variant (str | None): Use the `preprocess_emg` result with this
                name; None uses the current processed EMG.

        Returns:
            numpy.ndarray: One baseline value per envelope sample, in the
                units of the envelope.

        Raises:
            MissingModalityDataError: If there is no processed EMG (or no such
                variant).
            ValueError: If the processed EMG has no envelope, or a setting is
                out of range.
        """

        from m3resp.workflows.steps.emg.baseline import compute_moving_baseline

        processed = self._processed_emg(variant)
        if processed is None:
            msg = "No processed EMG; call preprocess_emg() first."
            raise MissingModalityDataError(msg)
        settings = self._baseline_settings(
            "emg_moving_baseline",
            _MOVING_BASELINE_DEFAULTS,
            window_seconds=window_seconds,
            step_seconds=step_seconds,
            percentile=percentile,
        )
        baseline, signal, parameters = compute_moving_baseline(
            self, processed, variant=variant, **settings
        )
        self.signals.items[:] = [
            existing
            for existing in self.signals.items
            if not (existing.modality == "emg" and existing.name == signal.name)
        ]
        self.signals.add(signal)
        self._record("emg_moving_baseline", "emg", variant=variant, **parameters)
        return baseline

    def emg_slopesum_baseline(
        self,
        *,
        window_seconds: float | None = None,
        step_seconds: float | None = None,
        percentile: float | None = None,
        augmented_percentile: float | None = None,
        moving_average_seconds: float | None = None,
        percentile_window_seconds: float | None = None,
        variant: str | None = None,
    ) -> Any:
        """Compute the slope-sum baseline of the EMG envelope (ReSurfEMG).

        The slope-sum baseline is the quiet level of the envelope with its
        slope added: in each window it is 1.2 times a percentile of the
        envelope plus its absolute, smoothed slope. The calculation is the
        same as in the ``emg.slopesum_baseline`` step. Breath detection
        measures its threshold above this level, so pass it on, with the same
        ``variant``::

            baseline = session.emg_slopesum_baseline()
            session.detect_emg_breaths(baseline=baseline)

        Three signals are added to `session.signals`:
        ``<channel>_slopesum_baseline``, and the running mean and running
        standard deviation of the moving baseline,
        ``<channel>_slopesum_baseline_running_mean`` and ``..._running_std``
        (each with ``:<variant>`` at the end for a variant). They replace the
        ones from an earlier call. The call is recorded in
        `session.provenance`.

        A setting left at None takes the changed default of the session
        (``emg.slopesum_baseline`` in ``session.defaults``) or else the
        built-in default.

        Args:
            window_seconds (float | None): Window length in seconds; 7.5 s by
                default.
            step_seconds (float | None): Time between updates of the moving
                baseline, in seconds; 0.2 s by default.
            percentile (float | None): Percentile of the envelope in each
                window for the moving baseline, 0 to 100; 33 by default.
            augmented_percentile (float | None): Percentile of the envelope
                plus its slope in each window, 0 to 100; 25 by default.
            moving_average_seconds (float | None): Smoothing window of the
                envelope slope, in seconds; 0.5 s by default.
            percentile_window_seconds (float | None): Time between updates of
                the slope-sum baseline, in seconds; 1.0 s by default.
            variant (str | None): Use the `preprocess_emg` result with this
                name; None uses the current processed EMG.

        Returns:
            numpy.ndarray: One baseline value per envelope sample, in the
                units of the envelope.

        Raises:
            MissingModalityDataError: If there is no processed EMG (or no such
                variant).
            ValueError: If the processed EMG has no envelope, or a setting is
                out of range.
        """

        from m3resp.workflows.steps.emg.baseline import compute_slopesum_baseline

        processed = self._processed_emg(variant)
        if processed is None:
            msg = "No processed EMG; call preprocess_emg() first."
            raise MissingModalityDataError(msg)
        settings = self._baseline_settings(
            "emg_slopesum_baseline",
            _SLOPESUM_BASELINE_DEFAULTS,
            window_seconds=window_seconds,
            step_seconds=step_seconds,
            percentile=percentile,
            augmented_percentile=augmented_percentile,
            moving_average_seconds=moving_average_seconds,
            percentile_window_seconds=percentile_window_seconds,
        )
        baseline, signals, _detail, parameters = compute_slopesum_baseline(
            self, processed, variant=variant, **settings
        )
        names = {signal.name for signal in signals}
        self.signals.items[:] = [
            existing
            for existing in self.signals.items
            if not (existing.modality == "emg" and existing.name in names)
        ]
        for signal in signals:
            self.signals.add(signal)
        self._record("emg_slopesum_baseline", "emg", variant=variant, **parameters)
        return baseline

    def detect_emg_breaths(self, *, variant: str | None = None, **kwargs: Any) -> Any:
        """Detect EMG breaths and store normalized events.

        Args:
            variant (str | None): Detect breaths in the `preprocess_emg`
                result with this name, stored under
                `session.events["emg_breaths:<name>"]`. See
                `detect_eit_breaths`.
            **kwargs (Any): Passed on to `ReSurfEMG.detect_breaths`
                (for example ``baseline=``). ``detector=`` replaces the
                detection with a function of your own.

        Returns:
            Any: The detected breaths, a list of `BreathEvent`.
        """

        kwargs = self._with_changed_defaults("detect_emg_breaths", kwargs)

        data = self._processed_emg(variant)
        if variant is not None:
            event_key = f"emg_breaths:{variant}"
        else:
            data = data or self._require_raw("emg").data
            event_key = "emg_breaths"
        defaults = (
            {"distance_seconds": 0.5}
            if "distance_seconds" not in kwargs and kwargs.get("detector") is None
            else {}
        )
        events = self.emg_adapter.detect_breaths(
            data,
            **kwargs,
            **defaults,
        )
        self.add_events(event_key, events)
        recorded = {**kwargs, **defaults}
        if "baseline" in recorded:
            # The baseline is a full-length array; record that one was used,
            # not its samples.
            recorded["baseline"] = recorded["baseline"] is not None
        self._record("detect_emg_breaths", "emg", variant=variant, **recorded)
        return self.events[event_key]

    def detect_ventilator_breaths(
        self, *, variant: str | None = None, **kwargs: Any
    ) -> Any:
        """Detect ventilator breaths from the volume channel.

        This promotes what used to be a side effect of `postprocess_emg` into a
        method of its own, so ventilator breaths can be detected without
        running EMG postprocessing first. `postprocess_emg` still populates
        `session.events["ventilator_breaths"]` as before.

        Args:
            variant (str | None): Detect breaths in the
                `preprocess_ventilator` result with this name, stored under
                `session.events["ventilator_breaths:<name>"]`. See
                `detect_eit_breaths`. When None and the ventilator has not
                been preprocessed, it is preprocessed here with the default
                settings.
            **kwargs (Any): Passed on to `VentilatorAdapter.detect_breaths`
                (for example ``breath_width_seconds``). ``detector=``
                replaces the detection with a function of your own.

        Returns:
            Any: The detected breaths, a list of `BreathEvent`.
        """

        kwargs = self._with_changed_defaults("detect_ventilator_breaths", kwargs)

        if variant is not None:
            data = self.processed_variants[VENTILATOR].get(variant)
            if data is None:
                msg = (
                    f"No ventilator preprocessing variant {variant!r}; call "
                    f"preprocess_ventilator(variant={variant!r}, ...) first."
                )
                raise MissingModalityDataError(msg)
            event_key = f"ventilator_breaths:{variant}"
        else:
            data = self.processed.get(VENTILATOR)
            if data is None:
                # Detection needs the split channels, which raw data doesn't
                # have - so preprocess on the fly rather than failing, matching
                # how `postprocess_emg` accepts a raw ventilator recording.
                data = self.ventilator_adapter.preprocess(self._require_raw(VENTILATOR))
            event_key = "ventilator_breaths"
        events = self.ventilator_adapter.detect_breaths(data, **kwargs)
        self.add_events(event_key, events)
        self._record("detect_ventilator_breaths", VENTILATOR, variant=variant, **kwargs)
        return self.events[event_key]

    def add_events(self, name: str, events: Any) -> list[Any]:
        """Store a named event list while keeping `session.events` as backing data.

        Args:
            name (str): The name to store the events under, for example
                ``"emg_breaths"``. An existing list with this name is
                replaced.
            events (Any): The events, for example a list of `BreathEvent`.

        Returns:
            list[Any]: The stored events.
        """
        self.events[name] = list(events)
        return self.events[name]

    def get_events(self, name: str, default: Any = None) -> Any:
        """Return a named event list from `session.events`.

        Args:
            name (str): The name the events were stored under, for example
                ``"emg_breaths"``.
            default (Any): What to return when no events have this name.

        Returns:
            Any: The stored events, or `default`.
        """
        return self.events.get(name, default)

    def postprocess_emg(self, **kwargs: Any) -> Any:
        """Run EMG postprocessing through the adapter.

        Uses the default EMG preprocessing result and the breaths in
        `session.events["emg_breaths"]`. Any ventilator breaths found during
        postprocessing are stored in `session.events["ventilator_breaths"]`.

        Args:
            **kwargs (Any): Passed on to `ReSurfEMG.postprocess`, for
                example ``ventilator``, ``ventilator_fs`` (Hz) and
                ``ventilator_breath_width_seconds``.

        Returns:
            Any: The postprocessing result, a dictionary with the values
                computed (``"computed"``), those skipped (``"skipped"``) and
                the settings used (``"settings"``). Also stored in
                `session.parameters["emg_postprocessing"]`.
        """

        kwargs = self._with_changed_defaults("postprocess_emg", kwargs)
        variant = kwargs.get("variant")
        if variant is not None:
            if variant not in self.processed_variants["emg"]:
                msg = (
                    f"No EMG preprocessing variant {variant!r}; call "
                    f"preprocess_emg(variant={variant!r}, ...) first."
                )
                raise MissingModalityDataError(msg)
            data = self.processed_variants["emg"][variant]
        else:
            data = self.processed.get("emg")

        data = data or self._require_raw("emg").data
        events = (
            self.events.get("emg_breaths")
            if variant is None
            else self.events.get(f"emg_breaths:{variant}")
        )
        self.parameters["emg_postprocessing"] = self.emg_adapter.postprocess(
            data,
            events=events,
            **kwargs,
        )
        for parameter in self.emg_adapter.to_parameters(
            self.parameters["emg_postprocessing"]
        ):
            self.parameter_results.add(parameter)
        for flag in self.emg_adapter.to_quality_flags(
            self.parameters["emg_postprocessing"]
        ):
            self.quality.add(flag)
        ventilator_breaths = self._normalize_ventilator_breaths(
            self.parameters["emg_postprocessing"],
            ventilator=kwargs.get("ventilator"),
            ventilator_fs=kwargs.get("ventilator_fs"),
            ventilator_breath_width_seconds=kwargs.get(
                "ventilator_breath_width_seconds",
            ),
        )
        if ventilator_breaths:
            self.add_events("ventilator_breaths", ventilator_breaths)
        self._record("postprocess_emg", "emg", **kwargs)
        return self.parameters["emg_postprocessing"]

    def synchronize_multimodal_breaths(
        self,
        method: str = "manual_offset",
        offset_seconds: float | Mapping[str, float] = 0.0,
        reference_modality: str | None = None,
    ) -> dict[str, Any]:
        """Apply basic Stage 1 alignment to stored breath event lists.

        Named to mirror `synchronize_raw_modalities`: that one shifts raw
        signals in time before processing, this one shifts already-detected
        breath events (`ALIGNMENT_EVENT_LISTS`) in time after detection.
        Previously named `align_modalities`, kept below as an alias.

        Offsets are resolved relative to `reference_modality` (or the
        auto-detected one - see
        `m3resp.synchronization.alignment.breath_reference_modality`) before
        being applied, so the reference modality's own events are shifted by zero and
        every other modality moves by its offset *relative to* the reference,
        matching `synchronize_raw_modalities`. `self.parameters["alignment"]`
        keeps both: `offset_seconds` (relative, what was actually applied) and
        `configured_offset_seconds` (the raw per-modality values passed in).

        The start times set by `synchronize_raw_modalities` are added on top,
        so the shifted breaths are on the shared clock. The two add up:
        `offset_seconds` is only for a further correction after detection.
        `start_time_shift_seconds` records what was added for each modality.

        Args:
            method (str): How the breaths are shifted. Only
                ``"manual_offset"`` is supported.
            offset_seconds (float | Mapping[str, float]): Extra shift of each
                modality's breaths in seconds, on top of the start times, for
                example ``{"emg": 0.2}``. A single number is the EMG shift.
            reference_modality (str | None): The modality whose breaths are
                not shifted by an extra offset. When None: the ventilator if
                there are ventilator breaths, otherwise EIT.

        Returns:
            dict[str, Any]: The shifted breath lists, keyed by list name (for
                example ``"emg_breaths"``). Also stored in
                `session.processed["synchronized"]`.
        """

        if method != "manual_offset":
            msg = "Stage 1 supports only method='manual_offset'"
            raise ValueError(msg)

        configured_offsets = resolve_alignment_offsets(offset_seconds)
        requested_reference = reference_modality
        resolved_reference, fallback_reference = breath_reference_modality(
            self, reference_modality
        )
        # `configured_offsets` are each modality's raw, independently-configured
        # offset. Applying those directly (as this used to) shifts every
        # modality including the reference one by its own offset, so the
        # reference's events move too - the opposite of what naming a reference
        # modality means. Relativizing first, as `synchronize_raw_modalities`
        # already does, is what makes the reference modality's own events stay
        # put (offset 0) and every other modality move by its offset *relative
        # to* the reference.
        offsets = offsets_relative_to_reference(configured_offsets, resolved_reference)
        start_time_shifts = self.clock.shared_clock_shifts()
        synchronized: dict[str, Any] = {}
        aligned_event_lists: list[str] = []
        missing_event_lists: list[str] = []
        for name in ALIGNMENT_EVENT_LISTS.values():
            events = self.events.get(name)
            if events is None:
                missing_event_lists.append(name)
                continue
            if not isinstance(events, list):
                continue
            synchronized[name] = self.clock.on_shared_clock(events, offsets)
            aligned_event_lists.append(name)
        for modality, name in ALIGNMENT_EVENT_LISTS.items():
            if name in aligned_event_lists:
                self.clock.sync_methods[self.clock.clock_key(modality)] = MANUAL

        self.processed["synchronized"] = synchronized
        self.parameters["alignment"] = {
            "method": method,
            "reference_modality": resolved_reference,
            "requested_reference_modality": requested_reference,
            "fallback_reference_modality": fallback_reference,
            "offset_seconds": offsets,
            "configured_offset_seconds": configured_offsets,
            "start_time_shift_seconds": start_time_shifts,
            "aligned_event_lists": aligned_event_lists,
            "missing_event_lists": missing_event_lists,
        }
        self._record(
            "synchronize_multimodal_breaths",
            parameters={
                "method": method,
                "reference_modality": resolved_reference,
                "offset_seconds": offsets,
            },
        )
        return synchronized

    def align_modalities(
        self,
        method: str = "manual_offset",
        offset_seconds: float | Mapping[str, float] = 0.0,
        reference_modality: str | None = None,
    ) -> dict[str, Any]:
        """Deprecated alias for `synchronize_multimodal_breaths` - kept for
        backward compatibility with existing calling code.

        Args:
            method (str): See `synchronize_multimodal_breaths`.
            offset_seconds (float | Mapping[str, float]): See
                `synchronize_multimodal_breaths`.
            reference_modality (str | None): See
                `synchronize_multimodal_breaths`.

        Returns:
            dict[str, Any]: The shifted breath lists, keyed by list name.
        """

        return self.synchronize_multimodal_breaths(
            method, offset_seconds, reference_modality=reference_modality
        )

    def skip_synchronization(self) -> list[str]:
        """Use the loaded recordings as they are, without synchronizing them.

        For recordings that really did start at the same moment - for
        example when one trigger started every device. Each loaded recording
        that has not been synchronized is recorded as ``"none"`` in
        `session.clock.sync_methods`, so steps that compare recordings skip their
        missing-synchronization warning, while the choice stays visible in
        the provenance log and the exported summary. Recordings already synchronized keep their record.
        Breath lists added directly with `add_events`, without a loaded
        recording, are covered too. Recordings loaded later are not.

        Returns:
            list[str]: The recordings marked ``"none"``.
        """

        skipped = [
            key
            for key in self._synchronizable_keys()
            if key not in self.clock.sync_methods
        ]
        for key in skipped:
            self.clock.sync_methods[key] = NONE
        self._record("skip_synchronization", parameters={"recordings": skipped})
        return skipped

    def link_breaths(self, *, time_tolerance: float = 0.5) -> list[LinkedBreath]:
        """Link breaths across modalities into `LinkedBreath` objects (Milestone 2.5).

        Prefers the aligned breath lists produced by
        `synchronize_multimodal_breaths` (``self.processed["synchronized"]``)
        over the per-modality event lists in ``self.events``. A list that was
        not aligned there is moved onto the shared clock here, using the
        start times from `synchronize_raw_modalities`, so breaths are always
        matched on one time axis.

        Warns (`UnsynchronizedDataWarning`) when the breaths come from
        recordings on different clocks and one of them was never
        synchronized; see `skip_synchronization`.

        Args:
            time_tolerance (float): Largest time difference, in seconds, at
                which two breaths from different modalities are still linked.
                The closest match wins; a breath with no match gets a
                `LinkedBreath` of its own.

        Returns:
            list[LinkedBreath]: The linked breaths. Also stored in
                `session.linked_breaths`.
        """

        synchronized = self.processed.get("synchronized")
        if not isinstance(synchronized, dict):
            synchronized = {}
        self.clock.warn_if_not_synchronized(
            [
                modality
                for modality, name in ALIGNMENT_EVENT_LISTS.items()
                if synchronized.get(name) or self.events.get(name)
            ],
            action="link_breaths",
        )

        def _breaths(name: str) -> list[BreathEvent] | None:
            events = synchronized.get(name)
            if events is not None:
                return events
            stored = self.events.get(name)
            if not isinstance(stored, list):
                return stored
            breaths: list[BreathEvent] = stored
            return self.clock.on_shared_clock(breaths)

        self.linked_breaths = link_breaths_by_time(
            {
                "eit": _breaths("eit_breaths"),
                "emg": _breaths("emg_breaths"),
                VENTILATOR: _breaths("ventilator_breaths"),
            },
            time_tolerance=time_tolerance,
        )
        self._record("link_breaths", parameters={"time_tolerance": time_tolerance})
        return self.linked_breaths

    def compute_breath_timing_parameters(
        self,
        *,
        delay_pairs: Sequence[tuple[str, str]] | None = None,
        duration_pairs: Sequence[tuple[str, str]] | None = None,
        anchor: str = "start",
    ) -> list[ParameterResult]:
        """Compute and store breath timing measures from `linked_breaths`.

        Call `link_breaths` after aligning the recordings' time axes. Each successful
        call replaces all stored multimodal breath-timing results, including those
        from earlier pairs or anchors, and records provenance. Other parameter
        results are retained. Empty linked breaths clear the previous timing
        results and return an empty list.

        Args:
            delay_pairs (Sequence[tuple[str, str]] | None): Ordered pairs (from,
                to) for delays and event agreement. Positive delays mean the second
                modality occurs later. None selects every unordered pair of
                observed modalities in alphabetical order; [] selects none.
            duration_pairs (Sequence[tuple[str, str]] | None): Ordered pairs (a,
                b) for duration(a) minus duration(b). None uses every observed
                pair in alphabetical order; [] selects none.
            anchor (str): Breath point for delays: "start" (default), "extremum",
                or "end".

        Returns:
            list[ParameterResult]: Stored results: per-breath delays and duration
                differences in seconds, and aggregate agreement fractions per
                delay pair. Agreement counts links holding either modality and
                measures the fraction holding both. Per-breath results require
                both breaths; delays also require both selected anchors.

        Raises:
            ValueError: If the anchor name is invalid, including for empty inputs.
                Existing parameter results are retained when validation fails.
        """

        results = compute_breath_timing_parameters(
            self.linked_breaths,
            delay_pairs=delay_pairs,
            duration_pairs=duration_pairs,
            anchor=anchor,
        )
        self.parameter_results.items = [
            parameter
            for parameter in self.parameter_results.items
            if not is_breath_timing_result(parameter)
        ]
        for parameter in results:
            self.parameter_results.add(parameter)
        self._record(
            "compute_breath_timing_parameters",
            parameters={
                "anchor": anchor,
                "delay_pairs": _pairs_as_lists(delay_pairs),
                "duration_pairs": _pairs_as_lists(duration_pairs),
                "n_linked_breaths": len(self.linked_breaths),
            },
        )
        return results

    def run_preset(
        self, name: str, *, config: Mapping[str, Mapping[str, Any]] | None = None
    ) -> M3Session:
        """Run a registered preset on this session.

        The built-in presets are eit, emg and multimodal. Each runs a fixed
        sequence of session methods or registered steps using the supplied settings.
        Load the required recordings first; the multimodal preset uses previously
        detected breaths to store aligned events.

        Args:
            name: Registered preset name.
            config: Keyword arguments grouped by the preset's configuration keys,
                e.g. ``{"preprocess": {"high_pass_hz": 20.0}}`` for emg. None uses
                the preset's defaults. See `m3resp.presets` for the supported groups.

        Returns:
            M3Session: This session with results and provenance added by the preset's
                operations. Changes made before an operation fails remain available.

        Raises:
            UnknownPresetError: If name is unregistered.
            MissingModalityDataError: If an operation needs an unavailable recording.
        """

        from m3resp.presets import get_preset

        preset_cls = get_preset(name)
        return preset_cls().run(self, config=config)

    def export_summary(
        self, output_dir: str | Path, *, processing_run_id: str | None = None
    ) -> Path:
        """Write session tables, JSON summaries and array archives.

        Creates the destination directory and records the export in the session's
        provenance after writing. See `export_session_summary` for file contents.

        A session with parts (`cut_sequence`, `join_windows`) also writes the
        folder ``sequences``: the file ``sequences.yaml`` with the sequence of
        each part, one file ``<result>.csv`` for each result with one number
        per breath (`sequence_table`, for example ``continuous_tivs.csv``),
        and one folder per part with the same export files. The
        folder of a part has the name of its sequence, with each of the
        characters ``/ \\ : * ? " < > |`` replaced by ``_`` and without dots
        and spaces at the end. A part with parts of its own writes them in
        the same way inside its folder. Each part records its export too.
        Folders of earlier parts in ``output_dir`` stay.

        Args:
            output_dir: Destination folder; existing export files are replaced.
            processing_run_id: Optional ProcessingRun identifier, typically from
                WorkflowResult.processing_run_id. When a data-model recorder is
                attached, links written array archives to that run.

        Returns:
            Path: Directory containing the exported files.

        Raises:
            OSError: If the directory or an export file cannot be written.
            ValueError: If two parts of one session get the same folder name,
                or the name of a part gives an empty folder name. Nothing is
                written then.
        """

        output_path = export_session_summary(
            self, output_dir, processing_run_id=processing_run_id
        )
        self._record("export_summary", parameters={"output_dir": str(output_path)})
        return output_path

    def _export_parts(self, output_path: Path, **options: Any) -> None:
        """Write each selection and its per-breath tables under the parent folder."""
        folders = _part_folders(self.parts)
        if self.parts:
            sequences_path = output_path / "sequences"
            sequences_path.mkdir(exist_ok=True)
            save_sequences(
                [
                    RecordingSequence.from_dict(part.parameters["sequence"])
                    for part in self.parts.values()
                    if part.parameters.get("sequence")
                ],
                sequences_path / "sequences.yaml",
            )
            for result_name in _number_results(self.parts):
                sets = dict.fromkeys(
                    part.parameters.get("sequence_set")
                    for part in self.parts.values()
                    if part.interval_data.for_name(result_name)
                )
                labels = _part_folders({key or "session": None for key in sets})
                for selection in sets:
                    prefix = (
                        "" if len(sets) == 1 else labels[selection or "session"] + "_"
                    )
                    view = copy.copy(self)
                    view.parts = {
                        n: p
                        for n, p in self.parts.items()
                        if p.parameters.get("sequence_set") == selection
                    }
                    view.sequence_table(result_name).to_csv(
                        sequences_path / f"{prefix}{result_name}.csv", index=False
                    )
            for name, part in self.parts.items():
                folder = export_session_summary(
                    part, sequences_path / folders[name], **options
                )
                part._record("export_summary", parameters={"output_dir": str(folder)})

    def _synchronizable_keys(self) -> list[str]:
        """The `sync_methods` keys a synchronization call covers: every loaded
        recording with a clock of its own, plus the clock of any breath list
        added without a loaded recording (e.g. through `add_events`).
        """

        keys = self.clock.recording_keys()
        for modality, name in ALIGNMENT_EVENT_LISTS.items():
            if self.events.get(name):
                key = self.clock.clock_key(modality)
                if key not in keys:
                    keys.append(key)
        return keys

    def _require_raw(self, modality: str) -> Any:
        if modality not in self.raw:
            msg = f"No raw {modality.upper()} data loaded. Call load_{modality} first."
            raise MissingModalityDataError(msg)
        return self.raw[modality]

    def _extend_typed_collections_from_eit(
        self, preprocessed: dict[str, Any], *, event_key: str = "eit_breaths"
    ) -> None:
        """Add EIT signals, rates, values per breath, the lung space and quality flags.

        The functional impedance goes to ``self.signals`` and the lung space
        mask to ``self.pixel_masks``.

        Per-breath values reuse matching breaths already stored under
        ``event_key``.
        """

        filtered_waveform = preprocessed.get("filtered_global_impedance")
        functional = preprocessed.get("functional_impedance")
        for signal in (filtered_waveform, functional):
            if signal is not None:
                self.signals.add(signal)
        lung_space_mask = preprocessed.get("lung_space_mask")
        if lung_space_mask is not None:
            self.pixel_masks.add(lung_space_mask)
        for name in ("respiratory_rate", "heart_rate"):
            rate = preprocessed.get(f"{name}_hz")
            if rate is not None:
                self.parameter_results.add(
                    ParameterResult(
                        name=name,
                        value=float(rate),
                        modality="eit",
                        unit="Hz",
                        method="m3resp.eit.processing.detect_rates",
                    )
                )
        results = [
            preprocessed[key]
            for key in PER_BREATH_KEYS
            if preprocessed.get(key) is not None
        ]
        if results:
            breaths = reuse_matching_breaths(
                as_breath_events(
                    preprocessed["breath_intervals"],
                    modality="eit",
                    function="preprocess_eit",
                ),
                self.get_events(event_key, None),
            )
            for result in results:
                self.interval_data.add(
                    dataclasses.replace(
                        result, intervals=list(breaths), metadata=dict(result.metadata)
                    )
                )
        # Whether the rates and the breaths, which later steps need, were found.
        for name, key in (
            ("respiratory_rate_detected", "respiratory_rate_hz"),
            ("breath_intervals_detected", "breath_intervals"),
        ):
            self.quality.add(
                QualityFlag(
                    name=name,
                    passed=preprocessed.get(key) is not None,
                    severity="warning",
                    modality="eit",
                )
            )

    def _with_changed_defaults(
        self, method: str, settings: dict[str, Any]
    ) -> dict[str, Any]:
        """Add the session's changed defaults for the settings left out.

        A call with a function of the user's own (``preprocess=`` or
        ``detector=``) gets no changed defaults.

        Args:
            method (str): Name of the session method.
            settings (dict[str, Any]): The settings given to the call.

        Returns:
            dict[str, Any]: ``settings``, with the changed defaults of the
                step that the method runs for every setting it leaves out.
        """

        if not self.defaults or {"preprocess", "detector"} & settings.keys():
            return settings
        from m3resp.workflows.defaults import session_method_defaults

        changed = session_method_defaults(self.defaults, method)
        return {
            **{name: value for name, value in changed.items() if name not in settings},
            **settings,
        }

    def _baseline_settings(
        self, method: str, builtin: Mapping[str, float], **given: float | None
    ) -> dict[str, float]:
        """Return the settings of a baseline method.

        Args:
            method (str): Name of the session method.
            builtin (Mapping[str, float]): The built-in default of each
                setting.
            **given (float | None): The settings of the call; None means
                left out.

        Returns:
            dict[str, float]: The given value, else the changed default of
                the session, else the built-in default, for each setting.
        """

        settings = self._with_changed_defaults(
            method, {name: value for name, value in given.items() if value is not None}
        )
        return {**builtin, **settings}

    def _record(
        self,
        action: str,
        modality: str | None = None,
        parameters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        record_parameters = parameters or kwargs
        provenance_record = record(action, modality, **record_parameters)
        self.provenance.append(provenance_record)
        if self.datamodel is not None:
            self.datamodel.record_provenance(provenance_record)

    def _check_ventilator_start_keys(self, offsets: Mapping[str, float]) -> None:
        """Refuse a ``"ventilator:<name>"`` start time that would be ignored:
        one for a recording that is not loaded, or for ventilator data that
        came inside the EIT or EMG file (which uses that file's start time).
        """

        prefix = ventilator_start_key("")
        for key in offsets:
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :]
            recording = self.ventilators.get(name)
            if recording is None:
                msg = (
                    f"Start time {key!r}: no ventilator recording named "
                    f"{name!r}. Loaded: {sorted(self.ventilators) or 'none'}."
                )
                raise ValueError(msg)
            clock = ventilator_clock(recording)
            if clock != VENTILATOR:
                msg = (
                    f"Start time {key!r}: ventilator recording {name!r} came "
                    f"inside the {clock.upper()} file, so it always uses the "
                    f"{clock!r} start time. Give that one instead."
                )
                raise ValueError(msg)

    def _normalize_ventilator_breaths(
        self,
        postprocessing: Any,
        *,
        ventilator: Any | None,
        ventilator_fs: float | None,
        ventilator_breath_width_seconds: float | None,
    ) -> list[BreathEvent]:
        detections = (
            postprocessing.get("computed", {})
            .get("event_detection", {})
            .get("detect_ventilator_breath", [])
            if isinstance(postprocessing, dict)
            else []
        )
        if detections is None:
            return []

        fs = infer_ventilator_fs(ventilator, ventilator_fs)
        width_seconds = (
            0.0
            if ventilator_breath_width_seconds is None
            else float(ventilator_breath_width_seconds)
        )
        duration_seconds = infer_ventilator_duration(ventilator, fs)
        return normalize_ventilator_breaths(
            detections,
            fs=fs,
            width_seconds=width_seconds,
            duration_seconds=duration_seconds,
            time=infer_ventilator_time(ventilator),
            recording=ventilator_recording_name(ventilator),
        )


def _coerce_metadata(
    metadata: SessionMetadata | dict[str, Any] | None,
) -> SessionMetadata:
    if metadata is None:
        return SessionMetadata()
    if isinstance(metadata, SessionMetadata):
        return metadata
    return SessionMetadata(attributes=dict(metadata))


def _pairs_as_lists(
    pairs: Sequence[tuple[str, str]] | None,
) -> list[list[str]] | None:
    """Convert modality pairs to lists for JSON provenance; preserve None."""

    if pairs is None:
        return None
    return [list(pair) for pair in pairs]
