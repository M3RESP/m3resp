"""The central Stage 1 M3Resp session object."""

from __future__ import annotations

import dataclasses
import functools
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from m3resp.core.exceptions import (
    MissingModalityDataError,
    UnsupportedWorkflowError,
    VariantAlreadyExistsError,
)
from m3resp.core.metadata import SessionMetadata
from m3resp.core.provenance import ProvenanceRecord, record
from m3resp.data.collections import (
    IntervalDataCollection,
    ParameterResultCollection,
    PixelMaskCollection,
    QualityReport,
    SignalCollection,
)
from m3resp.data.events import (
    BreathEvent,
    coerce_breath_events,
    reuse_matching_breaths,
)
from m3resp.data.linked_breath import LinkedBreath
from m3resp.data.parameters import ParameterResult
from m3resp.data.processing import ProcessingHistory
from m3resp.data.quality import QualityFlag
from m3resp.data.signals import Signal
from m3resp.eit.processing.breath_inputs import breath_intervals_to_breath_events
from m3resp.eit.processing.preprocess import (
    PER_BREATH_KEYS,
    preprocess_eit_recording,
)
from m3resp.emg.io.loaders import load as load_emg_file
from m3resp.emg.processing.baseline import moving_baseline as emg_moving_baseline
from m3resp.emg.processing.baseline import slopesum_baseline as emg_slopesum_baseline
from m3resp.emg.processing.breath_detection import detect_breaths as detect_emg_breaths
from m3resp.emg.processing.postprocess import EMGPostprocessResult, postprocess_emg
from m3resp.emg.processing.preprocess import preprocess_emg_recording
from m3resp.export.session_export import export_session_summary
from m3resp.modalities.eit import (
    EITLoader,
    EITLoaderChoice,
    EITRecording,
    frame_window,
    keep_frames,
)
from m3resp.modalities.eit import load as load_eit_recording
from m3resp.modalities.emg import EMGLoader, EMGRecording
from m3resp.modalities.emg import keep_samples as keep_emg_samples
from m3resp.modalities.emg import load as load_emg_recording
from m3resp.modalities.emg import sample_window as emg_sample_window
from m3resp.modalities.names import VENTILATOR
from m3resp.modalities.ventilator import (
    DEFAULT_VENTILATOR_NAME,
    VentilatorRecording,
    cut_seconds_off_ends,
    ventilator_clock,
    ventilator_payload,
    ventilator_raw,
    ventilator_recordings,
)
from m3resp.modalities.ventilator import keep_samples as keep_ventilator_samples
from m3resp.modalities.ventilator import load as load_ventilator_recording
from m3resp.modalities.ventilator import sample_window as ventilator_sample_window
from m3resp.synchronization.alignment import (
    align_events_by_modality_offset,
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
from m3resp.synchronization.linking import link_breaths_by_time
from m3resp.synchronization.raw_traces import raw_synchronization_traces
from m3resp.synchronization.start_times import (
    loaded_modalities,
    recording_start_time,
    shared_clock_shift,
    shared_clock_shifts,
    shift_trace,
)
from m3resp.synchronization.sync_methods import (
    MANUAL,
    NONE,
    clock_key,
    recording_keys,
    warn_if_not_synchronized,
)
from m3resp.ventilator import detect_breaths as detect_ventilator_breath_events
from m3resp.ventilator import preprocess as preprocess_ventilator_recording
from m3resp.ventilator import primary_channel
from m3resp.ventilator import to_signals as ventilator_to_signals

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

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
    return breath_intervals_to_breath_events(data["breath_intervals"])


def _eit_event_key(variant: str | None) -> str:
    """Return ``eit_breaths`` or ``eit_breaths:<variant>`` for a named variant."""

    return "eit_breaths" if variant is None else f"eit_breaths:{variant}"


class M3Session:
    """Recordings, processing results and provenance for a multimodal study session."""

    def __init__(
        self,
        *,
        emg_loader: EMGLoader | None = None,
        metadata: SessionMetadata | dict[str, Any] | None = None,
        allow_overwrite: bool = False,
        ventilator_loader: Callable[..., Any] | None = None,
        eit_loader: EITLoader | None = None,
    ):
        """Create a session for recordings, processing results and their history.

        Args:
            emg_loader: A custom EMG reader, called as
                ``emg_loader(path, **options)``. It returns the
                ``{"array", "metadata"}`` dict of the built-in readers.
                ``load_emg`` and ventilator files shared with the sEMG use it.
            metadata: Recording description as ``SessionMetadata`` or a
                dictionary. ``None`` creates empty metadata.
            allow_overwrite: Allow preprocessing calls to replace a result
                stored under the same variant name.
            ventilator_loader: A custom reader for ventilator files that are
                not EIT ``*.bin`` files, called as
                ``ventilator_loader(path, **options)``. It returns the
                ``{"array", "metadata"}`` dict of the built-in readers.
                ``None`` reads them with this session's EMG reader (and
                ``emg_loader``, when set). EIT files always use the session's
                EIT reader.
            eit_loader: A custom EIT loader for files that the vendor readers
                cannot read. It is called as ``eit_loader(path, vendor=...,
                **options)`` and returns an ``m3resp.eit.io.EITFileData``.
                ``load_eit`` and ``eit.load_custom`` use it.
        """

        self.eit_loader = eit_loader
        self.emg_loader = emg_loader
        # Ventilator channels arrive in the sEMG's multi-channel export or in
        # the EIT `*.bin` beside the impedance frames, so by default they are
        # read with this session's EMG and EIT readers: a loader given for EMG
        # or EIT covers the ventilator file too. `ventilator_loader=` reads
        # the non-EIT files with a reader of their own instead.
        self.ventilator_loader = ventilator_loader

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
        # Where each recording's first sample sits on the shared clock, in
        # seconds, set by `synchronize_raw_modalities`. Empty means every
        # recording is taken to have started at the same moment. See
        # `m3resp.synchronization.start_times`.
        self.start_times: dict[str, float] = {}
        # How each recording was placed on the shared clock ("manual",
        # "none", ...), keyed like `start_times`. A recording missing here was
        # never synchronized, and steps that compare it with a recording on
        # another clock warn. See `m3resp.synchronization.sync_methods`.
        self.sync_methods: dict[str, str] = {}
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
        # The workflow engine records each step's settings and timing here.
        self.processing_history = ProcessingHistory()
        # Attach a recorder to save processing history and results in the data model.
        self.datamodel: DataModelRecorder | None = None

    def _session_ventilator_loaders(self) -> dict[str, Any]:
        """The session's readers, in the form `m3resp.ventilator.load` takes."""
        return {
            "loader": self.ventilator_loader or self._read_emg_file,
            "eit_loader": functools.partial(
                load_eit_recording, custom_loader=self.eit_loader
            ),
        }

    def _read_emg_file(self, path: str, **kwargs: Any) -> Any:
        """Read an EMG file with this session's EMG loader, if it has one."""
        kwargs.setdefault("loader", self.emg_loader)
        return load_emg_file(path, **kwargs)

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
                files stays in the time axis and gives a warning. With
                ``first_frame``/``max_frames`` apply to one file; use
                ``slice_eit`` after loading several files.
            vendor (str | None): The EIT device maker, passed to
                the M3Resp reader (for example ``"draeger"``).
            loader (str): ``"vendor"`` reads a Draeger, Sentec or Timpel file
                with the m3resp reader of ``vendor``; ``"custom"`` uses
                ``session.eit_loader`` (``M3Session(eit_loader=...)``);
                ``"auto"`` uses that custom loader when there is one, else
                the vendor reader.
            **kwargs (Any): Passed on to the EIT file reader:
                ``sample_frequency`` (Hz), ``first_frame`` and ``max_frames``,
                or the options of the custom loader.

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
        self._forget_synchronization("eit")
        recorded_path: str | list[str] = (
            [str(item) for item in recording.paths]
            if not isinstance(path, str | Path)
            else str(path)
        )
        self._record(
            "load_eit", "eit", path=recorded_path, vendor=vendor, loader=loader
        )
        return recording

    def load_emg(self, path: str | Path, **kwargs: Any) -> EMGRecording:
        """Load EMG data and store it under `raw["emg"]`.

        A newly loaded recording has not been synchronized yet: any EMG start
        time and synchronization record from before are cleared.

        Args:
            path (str | Path): The EMG file to read.
            **kwargs (Any): Passed on to the EMG file reader
                (`m3resp.emg.io.read_emg_file`): ``sample_frequency`` (Hz)
                for files that store none, or the options of the format's
                reader. ``loader=`` replaces the reader for this call;
                without it, ``session.emg_loader`` is used when set.

        Returns:
            EMGRecording: The loaded recording (`session.emg`), with one raw
                Signal per channel in ``signals``.
        """

        kwargs.setdefault("loader", self.emg_loader)
        recording = load_emg_recording(path, **kwargs)
        self.emg = recording
        self.raw["emg"] = recording
        self._forget_synchronization("emg")
        self._record("load_emg", "emg", path=str(path))
        return recording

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
                The file suffix picks the reader.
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
                read from a ``*.bin`` (see `m3resp.ventilator`).

        Returns:
            Any: The loaded ventilator data (`VentilatorRecording.data`), a
                dictionary with the samples under ``"array"`` and the file
                details under ``"metadata"``.
        """
        for key, session_loader in self._session_ventilator_loaders().items():
            # A `loader=`/`eit_loader=` given to this call still wins.
            kwargs.setdefault(key, session_loader)

        recording = load_ventilator_recording(path, **kwargs)
        key = name or DEFAULT_VENTILATOR_NAME
        self.ventilators[key] = recording
        if key == DEFAULT_VENTILATOR_NAME or self.ventilator is None:
            self.ventilator = recording
            set_ventilator_raw(self.raw, recording)
        if ventilator_clock(recording) == VENTILATOR:
            self._forget_synchronization(ventilator_start_key(key))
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
        the global impedance waveforms, the rates, the values per breath and
        quality flags to the session's collections. Per-breath results reuse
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
        """Filter the loaded EMG, remove the ECG and compute the envelope.

        Runs `m3resp.emg.processing.preprocess.preprocess_emg_recording`. See
        `preprocess_eit` for what `variant`/`overwrite`/`allow_overwrite`
        do - it persists this result under
        `session.processed_variants["emg"][name]`, raising
        `VariantAlreadyExistsError` if `name` is already populated, and
        mirrors it onto `session.processed["emg"]` only when `name` is
        `"default"`.

        The signals of the result are added to `session.signals`. The ECG R
        peaks found for ECG removal are stored as events under
        `session.events["ecg_peaks"]`, or `session.events["ecg_peaks:<name>"]`
        for a named variant.

        Args:
            variant (str | None): Name to store this result under. None
                stores it as ``"default"``.
            overwrite (bool): Replace a result already stored under the same
                name.
            **kwargs (Any): Passed on to `preprocess_emg_recording` (for
                example ``channel`` or ``remove_ecg``). ``preprocess=``
                replaces the whole step with a function of your own.

        Returns:
            Any: The preprocessing result. The default step gives a
                dictionary with the ``"raw"``, ``"filtered"``,
                ``"ecg_cleaned"`` and ``"envelope"`` signals (`Signal`, or
                None when that step did not run) and the ``"ecg_peaks"``
                (a list of `Event`, or None without ECG removal).
        """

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
        preprocess = kwargs.pop("preprocess", None)
        if preprocess is None:
            result = preprocess_emg_recording(recording, **kwargs)
            self._store_emg_preprocessing(result, variant)
        else:
            # A custom function's output can have any form: store it only.
            result = preprocess(recording, **kwargs)

        self.processed_variants["emg"][name] = result
        if name == "default":
            self.processed["emg"] = result
        self._record("preprocess_emg", "emg", variant=variant, **kwargs)
        return result

    def _store_emg_preprocessing(
        self, result: dict[str, Any], variant: str | None
    ) -> None:
        """Put the Signals and ECG peaks of an EMG preprocessing result into the session.

        Each processed trace has its own name (``<channel>_envelope`` etc.)
        and replaces an EMG signal of that name, as the workflow steps do; a
        named variant adds ``:<variant>`` to the stored copy.
        """
        if result["raw"] is not None:
            self.signals.add(result["raw"])
        for key in ("filtered", "ecg_cleaned", "envelope"):
            if result[key] is not None:
                self._store_emg_signal(result[key], variant)

        event_key = "ecg_peaks" if variant is None else f"ecg_peaks:{variant}"
        if result["ecg_peaks"] is None:
            # A result without ECG removal: earlier peaks no longer describe it.
            self.events.pop(event_key, None)
        else:
            self.add_events(event_key, result["ecg_peaks"])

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
            **kwargs (Any): Options for `m3resp.ventilator.preprocess`, including
                `channels`, explicit channel indices, `fs` in Hz, `lowpass_hz`
                in Hz, and `filter_order`. The default selection is airway_pressure,
                flow and volume. With lowpass_hz=None, values retain their recorded
                units and are copied into the channel arrays. `preprocess` may
                supply a custom function.

        Returns:
            Any: The preprocessing result. The default result contains channel arrays,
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
        result = preprocess_ventilator_recording(recording, **kwargs)
        if target is not None and isinstance(result, dict):
            target.airway_pressure = result.get(
                primary_channel(result, "airway_pressure") or ""
            )
            target.flow = result.get(primary_channel(result, "flow") or "")
            target.volume = result.get(primary_channel(result, "volume") or "")
            target.fs = result.get("fs")
        recording_name = name or primary
        for signal in ventilator_to_signals(result):
            # Which loaded recording this came from, so its synchronization
            # can be looked up later (e.g. by the data model recorder). The
            # channel name alone cannot tell: a `__pod` suffix may mean a second
            # recording or a pod channel inside the first one.
            if recording_name is not None:
                signal.metadata.setdefault("recording", recording_name)
            self.signals.add(signal)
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
        start times are stored in `session.start_times` and are added to
        breath times only when modalities are compared
        (`synchronize_multimodal_breaths`, `link_breaths`), so each
        modality's own results stay on its own clock. Calling this again
        replaces the start times rather than adding to them. See
        `m3resp.synchronization.start_times`.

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
        self.start_times = {
            modality: float(offset) for modality, offset in offsets.items()
        }
        for key in self._synchronizable_keys():
            self.sync_methods[key] = MANUAL

        synchronized: dict[str, Any] = {}
        traces: dict[str, Any] = {}
        for modality in loaded_modalities(self):
            start_time = recording_start_time(self, modality)
            synchronized[modality] = {"start_time_seconds": start_time}
            shift = shared_clock_shift(self, modality)
            for trace_name, before in raw_synchronization_traces(
                self, modality
            ).items():
                traces[trace_name] = {
                    "before": before,
                    "after": shift_trace(before, shift),
                    "start_time_seconds": start_time,
                }
        for key in self.start_times:
            if key.startswith(ventilator_start_key("")):
                synchronized[key] = {"start_time_seconds": self.start_times[key]}

        self.processed["raw_synchronization"] = traces
        self.parameters["raw_alignment"] = {
            "method": method,
            "reference_modality": resolved_reference,
            "requested_reference_modality": reference_modality,
            "offset_seconds": offsets,
            "configured_offset_seconds": configured_offsets,
            "start_time_seconds": dict(self.start_times),
            "synchronized_modalities": sorted(synchronized),
        }
        self._record(
            "synchronize_raw_modalities",
            parameters={
                "method": method,
                "reference_modality": resolved_reference,
                "offset_seconds": offsets,
                "configured_offset_seconds": configured_offsets,
                "start_time_seconds": dict(self.start_times),
            },
        )
        return synchronized

    def slice_emg(
        self, start_seconds: float, end_seconds: float | None = None
    ) -> dict[str, Any]:
        """Keep only the part of the loaded EMG recording between two times.

        Times are in seconds from the start of the recording as it is now
        (after any earlier slicing). ``end_seconds=None`` keeps everything up
        to the end. Ventilator channels recorded in the same file (for
        example airway pressure on a Biopac export) are cut the same way, so
        they stay lined up with the EMG. EMG sample times keep their original
        values, as EIT frame times do in `slice_eit`; the EMG start time in
        `session.start_times` moves later by `start_seconds`, so the EMG stays
        lined up with the other modalities.

        Run this before `preprocess_emg`. The removed samples are gone from
        the loaded recording; reload the file to get them back.

        Args:
            start_seconds (float): Start of the part to keep, in seconds.
            end_seconds (float | None): End of the part to keep, in seconds.
                None keeps everything up to the end.

        Returns:
            dict[str, Any]: The times used and the number of samples removed
                from the start and the end and kept. Also stored in
                `session.parameters["emg_slice"]`.
        """

        recording = self.emg
        if recording is None or not recording.signals:
            msg = "slice_emg needs a loaded EMG recording."
            raise MissingModalityDataError(msg)
        if self.processed_variants["emg"]:
            msg = (
                "slice_emg must run before preprocess_emg: the EMG has already "
                "been preprocessed, and those results would still cover the "
                "whole recording. Reload the file, slice, then preprocess."
            )
            raise ValueError(msg)
        window = emg_sample_window(recording, start_seconds, end_seconds)
        if window.sample_frequency is None:
            msg = "slice_emg: the EMG recording has no sampling rate."
            raise ValueError(msg)
        removed_end_seconds = (
            window.n_samples - window.end_index
        ) / window.sample_frequency

        keep_emg_samples(recording, window.start_index, window.end_index)
        # Ventilator channels from the same file share the EMG's clock, so the
        # same stretch of time is cut off both ends of them, counted at their
        # own sampling rate.
        for item in ventilator_recordings(self):
            if ventilator_clock(item) == "emg":
                cut_seconds_off_ends(item, window.shift_seconds, removed_end_seconds)
        self.start_times["emg"] = (
            self.start_times.get("emg", 0.0) + window.shift_seconds
        )
        summary = {
            "start_seconds": window.start_seconds,
            "end_seconds": window.end_seconds,
            "removed_samples_start": window.start_index,
            "removed_samples_end": window.n_samples - window.end_index,
            "kept_samples": window.end_index - window.start_index,
        }
        self.parameters["emg_slice"] = summary
        self._record("slice_emg", "emg", parameters=summary)
        return summary

    def slice_eit(
        self, start_seconds: float, end_seconds: float | None = None
    ) -> dict[str, Any]:
        """Keep only the part of the loaded EIT recording between two times.

        Times are in seconds from the first frame of the recording as it is
        now (after any earlier slicing), not the time of day stored in the
        file. ``end_seconds=None`` keeps everything up to the end. The kept
        part runs from the first frame at or after `start_seconds` up to,
        but not including, the first frame at or after `end_seconds`.

        m3resp cuts the pixel impedance, waveforms, device marks and breaths
        together. A ventilator recording from the same EIT file is cut at
        those frames too, so it stays lined up with the EIT. EIT frame times keep their original values; the EIT
        start time in `session.start_times` moves later by the part cut off
        the front, so the EIT stays lined up with the other recordings.

        Run this before `preprocess_eit`. The removed frames are gone from
        the loaded recording; reload the file to get them back.

        Args:
            start_seconds (float): Start of the part to keep, in seconds.
            end_seconds (float | None): End of the part to keep, in seconds.
                None keeps everything up to the end.

        Returns:
            dict[str, Any]: The times used, the number of frames removed from
                the start and the end and kept, and how many ventilator
                recordings were cut with the EIT. Also stored in
                `session.parameters["eit_slice"]`.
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

        window = frame_window(recording, start_seconds, end_seconds)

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

        keep_frames(recording, window.start_index, window.end_index)
        for item in on_eit_clock:
            keep_ventilator_samples(item, window.start_index, window.end_index)

        self.start_times["eit"] = (
            self.start_times.get("eit", 0.0) + window.shift_seconds
        )
        summary = {
            "start_seconds": window.start_seconds,
            "end_seconds": window.end_seconds,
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
        start_seconds: float,
        end_seconds: float | None = None,
        *,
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

        Times are in seconds from the start of the recording as it is now
        (after any earlier slicing). ``end_seconds=None`` keeps everything up
        to the end. After slicing, the recording's times count from the new
        start, and its start time moves later by `start_seconds`: it is
        stored under its own ``"ventilator:<name>"`` entry in
        `session.start_times`, so the recording stays lined up with the
        other modalities and no other recording moves.

        Run this before `preprocess_ventilator`. The removed samples are
        gone from the loaded recording; reload the file to get them back.

        Args:
            start_seconds (float): Start of the part to keep, in seconds.
            end_seconds (float | None): End of the part to keep, in seconds.
                None keeps everything up to the end.
            name (str | None): Cut only the recording loaded under this name.
                None cuts every standalone ventilator recording.

        Returns:
            dict[str, Any]: The times used and, under ``"recordings"``, the
                number of samples removed from the start and the end and kept
                for each recording that was cut. Also stored in
                `session.parameters["ventilator_slice"]`.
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

        windows = {
            key: ventilator_sample_window(
                recording, start_seconds, end_seconds, name=key
            )
            for key, recording in standalone.items()
        }
        for key, window in windows.items():
            # Read the start time before storing anything, so a recording that
            # still used the shared "ventilator" entry keeps its value.
            new_start = (
                recording_start_time(self, VENTILATOR, key) + window.shift_seconds
            )
            keep_ventilator_samples(
                standalone[key], window.start_index, window.end_index
            )
            self.start_times[ventilator_start_key(key)] = new_start
        summary = {
            "start_seconds": float(start_seconds),
            "end_seconds": None if end_seconds is None else float(end_seconds),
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
        window_seconds: float = 7.5,
        step_seconds: float = 0.2,
        percentile: float = 33.0,
        variant: str | None = None,
    ) -> Signal:
        """Compute the moving baseline of the EMG envelope (Grasshoff et al. 2021).

        The baseline is the quiet level of the envelope: a percentile of the
        envelope in a moving window. Breath detection measures its threshold
        above this level, so compute it before `detect_emg_breaths` and pass
        it on, with the same ``variant``::

            baseline = session.emg_moving_baseline()
            session.detect_emg_breaths(baseline=baseline)

        The baseline is added to `session.signals` as
        ``<envelope>_moving_baseline`` (``<envelope>_moving_baseline:<variant>``
        for a variant), replacing the one from an earlier call, and the call
        is recorded in `session.provenance`.

        Args:
            window_seconds (float): Window length in seconds.
            step_seconds (float): Time between baseline updates, in seconds.
            percentile (float): Percentile of the envelope in each window,
                0 to 100.
            variant (str | None): Use the `preprocess_emg` result with this
                name; None uses the current processed EMG.

        Returns:
            Signal: One baseline value per envelope sample, in the units of
                the envelope.

        Raises:
            MissingModalityDataError: If there is no processed EMG envelope
                (or no such variant).
            ValueError: If a setting is out of range.
        """

        envelope = self._emg_envelope(variant)
        _require_positive_seconds("window_seconds", window_seconds)
        _require_positive_seconds("step_seconds", step_seconds)
        fs = _require_emg_fs(envelope)
        window_samples = max(1, int(window_seconds * fs))
        step_samples = max(1, int(step_seconds * fs))
        baseline = emg_moving_baseline(
            envelope,
            window_samples=window_samples,
            step_samples=step_samples,
            percentile=percentile,
        )
        parameters = {
            "window_seconds": window_seconds,
            "step_seconds": step_seconds,
            "percentile": percentile,
            "effective_window_samples": window_samples,
            "effective_step_samples": step_samples,
        }
        baseline = self._store_emg_signal(baseline, variant, parameters)
        self._record(
            "emg_moving_baseline", "emg", parameters={"variant": variant, **parameters}
        )
        return baseline

    def emg_slopesum_baseline(
        self,
        *,
        window_seconds: float = 7.5,
        step_seconds: float = 0.2,
        percentile: float = 33.0,
        augmented_percentile: float = 25.0,
        moving_average_seconds: float = 0.5,
        percentile_window_seconds: float = 1.0,
        variant: str | None = None,
    ) -> Signal:
        """Compute the slope-sum baseline of the EMG envelope (ReSurfEMG).

        The slope-sum baseline is the quiet level of the envelope with its
        slope added: in each window it is 1.2 times a percentile of the
        envelope plus its absolute, smoothed slope. Breath detection
        measures its threshold above this level, so pass it on, with the same
        ``variant``::

            baseline = session.emg_slopesum_baseline()
            session.detect_emg_breaths(baseline=baseline)

        Three signals are added to `session.signals`:
        ``<envelope>_slopesum_baseline``, and the running mean and running
        standard deviation of the moving baseline,
        ``<envelope>_slopesum_baseline_running_mean`` and ``..._running_std``
        (each with ``:<variant>`` at the end for a variant). They replace the
        ones from an earlier call. The call is recorded in
        `session.provenance`.

        Args:
            window_seconds (float): Window length in seconds.
            step_seconds (float): Time between updates of the moving
                baseline, in seconds.
            percentile (float): Percentile of the envelope in each window for
                the moving baseline, 0 to 100.
            augmented_percentile (float): Percentile of the envelope plus its
                slope in each window, 0 to 100.
            moving_average_seconds (float): Smoothing window of the envelope
                slope, in seconds.
            percentile_window_seconds (float): Time between updates of the
                slope-sum baseline, in seconds.
            variant (str | None): Use the `preprocess_emg` result with this
                name; None uses the current processed EMG.

        Returns:
            Signal: One baseline value per envelope sample, in the units of
                the envelope.

        Raises:
            MissingModalityDataError: If there is no processed EMG envelope
                (or no such variant).
            ValueError: If a setting is out of range.
        """

        envelope = self._emg_envelope(variant)
        for name, value in (
            ("window_seconds", window_seconds),
            ("step_seconds", step_seconds),
            ("moving_average_seconds", moving_average_seconds),
            ("percentile_window_seconds", percentile_window_seconds),
        ):
            _require_positive_seconds(name, value)
        fs = _require_emg_fs(envelope)
        window_samples = max(1, int(window_seconds * fs))
        step_samples = max(1, int(step_seconds * fs))
        moving_average_samples = max(1, int(moving_average_seconds * fs))
        percentile_window_samples = max(1, int(percentile_window_seconds * fs))
        captures: dict[str, Any] = {}
        baseline = emg_slopesum_baseline(
            envelope,
            window_samples=window_samples,
            step_samples=step_samples,
            percentile=percentile,
            augmented_percentile=augmented_percentile,
            moving_average_samples=moving_average_samples,
            percentile_window_samples=percentile_window_samples,
            captures=captures,
        )
        parameters = {
            "window_seconds": window_seconds,
            "step_seconds": step_seconds,
            "percentile": percentile,
            "augmented_percentile": augmented_percentile,
            "moving_average_seconds": moving_average_seconds,
            "percentile_window_seconds": percentile_window_seconds,
            "effective_window_samples": window_samples,
            "effective_step_samples": step_samples,
            "effective_moving_average_samples": moving_average_samples,
            "effective_percentile_window_samples": percentile_window_samples,
        }
        running = [
            dataclasses.replace(
                baseline,
                values=np.asarray(captures[key], dtype=float),
                name=f"{baseline.name}_{key}",
                metadata=dict(baseline.metadata),
            )
            for key in ("running_mean", "running_std")
        ]
        stored = self._store_emg_signal(baseline, variant, parameters)
        for signal in running:
            self._store_emg_signal(signal, variant, parameters)
        self._record(
            "emg_slopesum_baseline",
            "emg",
            parameters={"variant": variant, **parameters},
        )
        return stored

    def _emg_envelope(self, variant: str | None) -> Signal:
        """The envelope of the `preprocess_emg` result named `variant`."""

        processed = self._processed_emg(variant)
        envelope = None if processed is None else processed.get("envelope")
        if envelope is None:
            msg = "No processed EMG envelope; call preprocess_emg() first."
            raise MissingModalityDataError(msg)
        return envelope

    def _store_emg_signal(
        self,
        signal: Signal,
        variant: str | None,
        settings: Mapping[str, Any] | None = None,
    ) -> Signal:
        """Add an EMG signal to `session.signals`, replacing one with its name.

        For a variant, ``:<variant>`` is added to the name and the variant to
        the metadata. `settings` are added to the metadata.
        """

        metadata = {**signal.metadata, **(settings or {})}
        name = signal.name
        if variant is not None:
            name = f"{name}:{variant}"
            metadata["variant"] = variant
        signal = dataclasses.replace(signal, name=name, metadata=metadata)
        self.signals.items[:] = [
            existing
            for existing in self.signals.items
            if not (existing.modality == "emg" and existing.name == name)
        ]
        self.signals.add(signal)
        return signal

    def detect_emg_breaths(self, *, variant: str | None = None, **kwargs: Any) -> Any:
        """Detect EMG breaths and store normalized events.

        Args:
            variant (str | None): Detect breaths in the `preprocess_emg`
                result with this name, stored under
                `session.events["emg_breaths:<name>"]`. See
                `detect_eit_breaths`.
            **kwargs (Any): Passed on to
                `m3resp.emg.processing.detect_breaths` (for example
                ``baseline=``, a `Signal` from `emg_moving_baseline` or
                `emg_slopesum_baseline`). ``detector=`` replaces the
                detection with a function of your own.

        Returns:
            Any: The detected breaths, a list of `BreathEvent`. Their start
                and end are at the peak until `postprocess_emg` measures them.
        """

        processed = self._processed_emg(variant)
        event_key = "emg_breaths" if variant is None else f"emg_breaths:{variant}"
        detector = kwargs.pop("detector", None)
        if detector is not None:
            data = processed if processed is not None else self._require_raw("emg")
            events = coerce_breath_events(
                detector(data, **kwargs), modality="emg", source="custom_detector"
            )
        else:
            if processed is None or processed.get("envelope") is None:
                msg = "EMG breath detection needs the envelope; call preprocess_emg() first."
                raise MissingModalityDataError(msg)
            kwargs.setdefault("distance_seconds", 0.5)
            events = detect_emg_breaths(processed["envelope"], **kwargs)
        self.add_events(event_key, events)
        recorded = dict(kwargs)
        if "baseline" in recorded:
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
            **kwargs (Any): Passed on to `m3resp.ventilator.detect_breaths`
                (for example ``breath_width_seconds``). ``detector=``
                replaces the detection with a function of your own.

        Returns:
            Any: The detected breaths, a list of `BreathEvent`.
        """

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
                data = preprocess_ventilator_recording(self._require_raw(VENTILATOR))
            event_key = "ventilator_breaths"
        events = detect_ventilator_breath_events(data, **kwargs)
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

    def postprocess_emg(
        self,
        *,
        variant: str | None = None,
        ventilator: str | bool | None = None,
        **kwargs: Any,
    ) -> EMGPostprocessResult:
        """Compute the EMG baseline, breath boundaries, features and quality flags.

        Runs `m3resp.emg.processing.postprocess_emg` on the envelope of the
        `preprocess_emg` result, with the ECG peaks found during
        preprocessing, the breaths in `session.events["emg_breaths"]` and the
        primary ventilator recording. The results go where the other
        modalities' results go:

        - the baselines to `session.signals`
          (``<envelope>_moving_baseline``, ``<envelope>_slopesum_baseline``);
        - the EMG breaths, with the start and end found by onset/offset
          detection, replace `session.events["emg_breaths"]`;
        - the ventilator occlusions to
          `session.events["ventilator_occlusions"]`, and the ventilator
          breaths to `session.events["ventilator_breaths"]` when they were
          detected here;
        - the features and the pseudo SNR (`IntervalData`, one value per
          breath) to `session.interval_data`;
        - the EMG and the ventilator respiratory rate (one `ParameterResult`
          each, in Hz, as the EIT rate) to `session.parameter_results`;
        - the quality flags to `session.quality`, with two flags as EIT has:
          ``respiratory_rate_detected`` and ``breath_intervals_detected``;
        - the functions that ran, those skipped (with the reason) and the
          settings used to `session.parameters["emg_postprocessing"]`.

        The EMG and ventilator breaths are compared on the EMG clock, using
        the start times of `synchronize_raw_modalities` (see
        ``ventilator_time_shift`` of `m3resp.emg.postprocess_emg`).

        Ventilator breaths already in `session.events["ventilator_breaths"]`
        (from `detect_ventilator_breaths` or an earlier call) are used
        instead of detecting them again, when the primary ventilator
        recording is used. Pass ``ventilator_breaths=None`` to detect them
        anyway, or ``ventilator_breaths=[...]`` to use breaths of your own.

        For a variant, the keys and the signal names end in ``:<variant>``.
        Results of an earlier call with the same variant are replaced.

        Args:
            variant (str | None): Use the `preprocess_emg` result and the
                breaths of this variant. None uses the default ones.
            ventilator (str | bool | None): The ventilator recording to use:
                its name, None or True for the primary recording (when one is
                loaded), or False for none. A recording that has not been
                preprocessed is preprocessed first with `preprocess_ventilator`
                and its default settings; that result is stored as usual.
            **kwargs (Any): Passed on to
                `m3resp.emg.processing.postprocess_emg`, for example ``peep``,
                ``baseline_window_seconds``, ``ventilator_breath_width_seconds``
                or ``selected_functions``.

        Returns:
            EMGPostprocessResult: The full result, including what is not
                stored in the session (all baselines, the breaths of each
                onset/offset method and the captured in-between values).

        Raises:
            MissingModalityDataError: If there is no processed EMG envelope
                (or no such variant), or the named ventilator is not loaded.
        """

        envelope = self._emg_envelope(variant)
        processed = self._processed_emg(variant)
        suffix = "" if variant is None else f":{variant}"
        breaths = self.events.get(f"emg_breaths{suffix}")
        ventilator_recording = self._ventilator_for_emg_postprocessing(ventilator)
        # Reuse the breaths of `detect_ventilator_breaths` (stored for the
        # primary recording) instead of detecting them again. Pass
        # `ventilator_breaths=None` to detect them anyway.
        if (
            "ventilator_breaths" not in kwargs
            and ventilator_recording is not None
            and ventilator in (None, True, self.primary_ventilator_name())
        ):
            kwargs["ventilator_breaths"] = self.events.get("ventilator_breaths") or None
        reused_ventilator_breaths = kwargs.get("ventilator_breaths") is not None
        if ventilator_recording is not None:
            # The ventilator breath times on the EMG clock, for the timing
            # check: both recordings' start times, and the first EMG time
            # (later than 0 after `slice_emg`).
            ventilator_name = ventilator if isinstance(ventilator, str) else None
            kwargs.setdefault(
                "ventilator_time_shift",
                shared_clock_shift(self, VENTILATOR, ventilator_name)
                - shared_clock_shift(self, "emg"),
            )

        result = postprocess_emg(
            envelope,
            processed.get("ecg_peaks"),
            ventilator_recording,
            breaths,
            **kwargs,
        )

        key = f"emg_postprocessing{suffix}"
        # Replace what an earlier call with this variant stored.
        self.interval_data.items[:] = [
            item
            for item in self.interval_data.items
            if item.metadata.get("emg_postprocessing") != key
        ]
        self.quality.items[:] = [
            flag
            for flag in self.quality.items
            if flag.metadata.get("emg_postprocessing") != key
        ]
        self.parameter_results.items[:] = [
            parameter
            for parameter in self.parameter_results.items
            if parameter.metadata.get("emg_postprocessing") != key
        ]
        for baseline in result.baselines.values():
            self._store_emg_signal(baseline, variant)
        if result.emg_breaths:
            self.add_events(f"emg_breaths{suffix}", result.emg_breaths)
        if result.ventilator_breaths and not reused_ventilator_breaths:
            self.add_events("ventilator_breaths", result.ventilator_breaths)
        if result.occlusions:
            self.add_events("ventilator_occlusions", result.occlusions)
        for item in result.interval_data():
            item.metadata["emg_postprocessing"] = key
            self.interval_data.add(item)
        for parameter in result.parameters():
            parameter.metadata["emg_postprocessing"] = key
            self.parameter_results.add(parameter)
        for flag in [*result.flags(), *_emg_detection_flags(result)]:
            flag.metadata["emg_postprocessing"] = key
            self.quality.add(flag)
        self.parameters[key] = {
            "computed": {
                "baseline": list(result.baselines),
                "event_detection": [
                    *result.breath_boundaries,
                    *(
                        ["detect_ventilator_breath"]
                        if result.ventilator_breaths and not reused_ventilator_breaths
                        else []
                    ),
                    *(["find_occluded_breaths"] if result.occlusions else []),
                ],
                "features": [
                    *result.features,
                    *(
                        ["respiratory_rate"]
                        if result.respiratory_rate is not None
                        else []
                    ),
                ],
                "quality_assessment": [
                    *(["snr_pseudo"] if result.snr is not None else []),
                    *(
                        ["ventilator_respiratory_rate"]
                        if result.ventilator_respiratory_rate is not None
                        else []
                    ),
                    *result.quality_flags,
                ],
            },
            "skipped": dict(result.skipped),
            "settings": dict(result.settings),
        }

        recorded = {
            k: v
            for k, v in kwargs.items()
            if k not in ("captures", "ventilator_breaths")
        }
        self._record(
            "postprocess_emg",
            "emg",
            variant=variant,
            ventilator=ventilator,
            ventilator_used=ventilator_recording is not None,
            reused_ventilator_breaths=reused_ventilator_breaths,
            **recorded,
        )
        return result

    def _ventilator_for_emg_postprocessing(
        self, ventilator: str | bool | None
    ) -> VentilatorRecording | None:
        """The ventilator recording `postprocess_emg` uses, with its channels split.

        A recording that has not been preprocessed is preprocessed here with
        `preprocess_ventilator` and its default settings, and the result is
        stored in the session as if it had been called directly.
        """

        if ventilator is False:
            return None
        if ventilator is None or ventilator is True:
            if VENTILATOR not in self.raw:
                return None
            recording = self.get_ventilator()
        else:
            recording = self.get_ventilator(ventilator)
        if recording.volume is not None and recording.fs is not None:
            return recording
        name = ventilator if isinstance(ventilator, str) else None
        variant_name = name or "default"
        if variant_name in self.processed_variants[VENTILATOR]:
            # Preprocessed already, but without a volume channel or rate;
            # `postprocess_emg` skips what needs them.
            return recording
        self.preprocess_ventilator(name=name)
        return self.get_ventilator(name)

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
        start_time_shifts = shared_clock_shifts(self)
        total_offsets = {
            modality: offset + start_time_shifts.get(modality, 0.0)
            for modality, offset in offsets.items()
        }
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
            synchronized[name] = align_events_by_modality_offset(events, total_offsets)
            aligned_event_lists.append(name)
        for modality, name in ALIGNMENT_EVENT_LISTS.items():
            if name in aligned_event_lists:
                self.sync_methods[clock_key(self, modality)] = MANUAL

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
        `session.sync_methods`, so steps that compare recordings skip their
        missing-synchronization warning, while the choice stays visible in
        the provenance log and the exported summary. Recordings already synchronized keep their record.
        Breath lists added directly with `add_events`, without a loaded
        recording, are covered too. Recordings loaded later are not.

        Returns:
            list[str]: The recordings marked ``"none"``.
        """

        skipped = [
            key for key in self._synchronizable_keys() if key not in self.sync_methods
        ]
        for key in skipped:
            self.sync_methods[key] = NONE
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
        start_time_shifts = shared_clock_shifts(self)
        warn_if_not_synchronized(
            self,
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
            return align_events_by_modality_offset(breaths, start_time_shifts)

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

        Args:
            output_dir: Destination folder; existing export files are replaced.
            processing_run_id: Optional ProcessingRun identifier, typically from
                WorkflowResult.processing_run_id. When a data-model recorder is
                attached, links written array archives to that run.

        Returns:
            Path: Directory containing the exported files.

        Raises:
            OSError: If the directory or an export file cannot be written.
        """

        output_path = export_session_summary(
            self, output_dir, processing_run_id=processing_run_id
        )
        self._record("export_summary", parameters={"output_dir": str(output_path)})
        return output_path

    def _synchronizable_keys(self) -> list[str]:
        """The `sync_methods` keys a synchronization call covers: every loaded
        recording with a clock of its own, plus the clock of any breath list
        added without a loaded recording (e.g. through `add_events`).
        """

        keys = recording_keys(self)
        for modality, name in ALIGNMENT_EVENT_LISTS.items():
            if self.events.get(name):
                key = clock_key(self, modality)
                if key not in keys:
                    keys.append(key)
        return keys

    def _forget_synchronization(self, key: str) -> None:
        """Clear a recording's start time and synchronization record, for a
        recording that was just (re)loaded.
        """

        self.start_times.pop(key, None)
        self.sync_methods.pop(key, None)

    def _require_raw(self, modality: str) -> Any:
        if modality not in self.raw:
            msg = f"No raw {modality.upper()} data loaded. Call load_{modality} first."
            raise MissingModalityDataError(msg)
        return self.raw[modality]

    def _extend_typed_collections_from_eit(
        self, preprocessed: dict[str, Any], *, event_key: str = "eit_breaths"
    ) -> None:
        """Add EIT signals, rates, values per breath and quality flags to the session.

        Per-breath values reuse matching breaths already stored under
        ``event_key``.
        """

        raw_waveform = preprocessed.get("raw_global_impedance")
        filtered_waveform = preprocessed.get("filtered_global_impedance")
        for signal in (raw_waveform, filtered_waveform):
            if signal is not None:
                self.signals.add(signal)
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
                breath_intervals_to_breath_events(preprocessed["breath_intervals"]),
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


def _emg_detection_flags(result: EMGPostprocessResult) -> list[QualityFlag]:
    """Whether the EMG rate and breaths were found, as the EIT flags of `preprocess_eit`."""

    rate = result.respiratory_rate
    rate_found = rate is not None and math.isfinite(float(rate.value))
    return [
        QualityFlag(
            name=name,
            passed=passed,
            severity="warning",
            modality="emg",
        )
        for name, passed in (
            ("respiratory_rate_detected", rate_found),
            ("breath_intervals_detected", bool(result.emg_breaths)),
        )
    ]


def _require_positive_seconds(name: str, value: float) -> None:
    """Raise ValueError unless `value` is a finite number of seconds above 0."""

    if not np.isfinite(value) or value <= 0:
        msg = f"{name} must be a positive number of seconds; got {value!r}."
        raise ValueError(msg)


def _require_emg_fs(signal: Signal) -> float:
    """The sampling rate of an EMG signal, in Hz."""

    if signal.sample_frequency is None:
        msg = f"EMG signal {signal.name!r} has no sample_frequency."
        raise ValueError(msg)
    return float(signal.sample_frequency)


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
