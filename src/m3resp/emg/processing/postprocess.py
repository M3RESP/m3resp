"""Default EMG preprocessing and postprocessing functions for the ReSurfEMG workflow.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent, Event
from m3resp.data.parameters import ParameterResult
from m3resp.data.quality import QualityFlag
from m3resp.data.signals import Signal
from m3resp.modalities.names import VENTILATOR
from m3resp.modalities.ventilator import VentilatorRecording
from m3resp.processing.captures import capture_value
from m3resp.processing.peaks import (
    detect_occluded_breath_peaks,
    detect_ventilator_breath_peaks,
)
from m3resp.processing.ventilator import estimate_peep
from m3resp.ventilator import primary_channel
from m3resp.ventilator.processing.core import preprocess as split_ventilator

from . import features as emg_features
from .baseline import (
    moving_baseline as compute_moving_baseline,
)
from .baseline import (
    slopesum_baseline as compute_slopesum_baseline,
)
from .breath_detection import detect_breath_boundaries
from .quality import (
    detect_extreme_time_products,
    detect_local_high_aub,
    detect_non_consecutive_manoeuvres,
    evaluate_bell_curve_error,
    evaluate_event_timing,
    evaluate_respiratory_rates,
    interpeak_distance,
    pair_breaths_by_time,
    percentage_under_baseline,
    snr_pseudo,
    unpaired_breaths_flag,
)
from .shared import (
    BASELINE_FUNCTIONS,
    EMG_EVENT_DETECTION_FUNCTIONS,
    EMG_PROCESSING_DEFAULT_PARAMETERS,
    EMG_QUALITY_ASSESSMENT_FUNCTIONS,
    FEATURES_FUNCTIONS,
    MULTIMODAL_QUALITY_ASSESSMENT_FUNCTIONS,
    VENTILATOR_EVENT_DETECTION_FUNCTIONS,
    VENTILATOR_QUALITY_ASSESSMENT_FUNCTIONS,
    _require_integer_valued_sample_frequency,
)

if TYPE_CHECKING:
    from collections.abc import Callable


DEFAULT_BASELINE_WINDOW_SECONDS = EMG_PROCESSING_DEFAULT_PARAMETERS[
    "baseline_window_seconds"
]
DEFAULT_BASELINE_STEP_SECONDS = EMG_PROCESSING_DEFAULT_PARAMETERS[
    "baseline_step_seconds"
]
DEFAULT_BASELINE_PERCENTILE = EMG_PROCESSING_DEFAULT_PARAMETERS["baseline_percentile"]
DEFAULT_VENTILATOR_BREATH_WIDTH_SECONDS = EMG_PROCESSING_DEFAULT_PARAMETERS[
    "ventilator_breath_width_seconds"
]
DEFAULT_AUB_WINDOW_SECONDS = EMG_PROCESSING_DEFAULT_PARAMETERS["aub_window_seconds"]
DEFAULT_SLOPE_WINDOW_SECONDS = EMG_PROCESSING_DEFAULT_PARAMETERS["slope_window_seconds"]


@dataclass(frozen=True)
class EMGPostprocessResult:
    """Everything `postprocess_emg` computed, as typed objects.

    Attributes:
        baseline: The baseline the later steps used (the slope-sum baseline
            when both were computed), or None when no baseline was selected.
        baselines: Every baseline computed, keyed by function name
            (``"moving_baseline"``, ``"slopesum_baseline"``).
        emg_breaths: The EMG breaths, with the start and end of the onset/offset
            detection the later steps used, or the input breaths when none ran.
        breath_boundaries: The breaths of every onset/offset detection that
            ran, keyed by function name.
        ventilator_breaths: The ventilator breaths used: the ones given to
            `postprocess_emg`, or else the detected ones (zero-width, at the
            volume peaks). ``extremum_index`` is in ventilator samples.
        occlusions: Occlusion manoeuvres (zero-width, at the pressure peaks),
            in ventilator samples.
        features: Per-breath features, keyed by function name. Each is an
            `IntervalData` with one value per breath.
        respiratory_rate: Respiratory rate of the EMG breaths, one
            `ParameterResult` in Hz (as the EIT rate), or None.
        snr: Pseudo signal-to-noise ratio per breath, or None.
        ventilator_respiratory_rate: Respiratory rate of the ventilator
            breaths, one `ParameterResult` in Hz, or None.
        quality_flags: Quality flags, keyed by function name. Per-breath
            checks give one flag per breath, linked by ``breath_id``.
        skipped: Selected functions that did not run, keyed by
            ``"category.function"``, with the reason.
        settings: The parameters used, including ``peep`` and whether it was
            estimated (``peep_estimated``).
        captures: In-between values (window lengths in samples, PEEP
            estimate, slope-sum series, ...).
    """

    baseline: Signal | None
    baselines: dict[str, Signal] = field(default_factory=dict)
    emg_breaths: list[BreathEvent] = field(default_factory=list)
    breath_boundaries: dict[str, list[BreathEvent]] = field(default_factory=dict)
    ventilator_breaths: list[BreathEvent] = field(default_factory=list)
    occlusions: list[BreathEvent] = field(default_factory=list)
    features: dict[str, IntervalData] = field(default_factory=dict)
    respiratory_rate: ParameterResult | None = None
    snr: IntervalData | None = None
    ventilator_respiratory_rate: ParameterResult | None = None
    quality_flags: dict[str, list[QualityFlag]] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    captures: dict[str, Any] = field(default_factory=dict)

    def interval_data(self) -> list[IntervalData]:
        """All per-breath results: the features and the SNR."""
        data = list(self.features.values())
        if self.snr is not None:
            data.append(self.snr)
        return data

    def parameters(self) -> list[ParameterResult]:
        """The single-value results: the EMG and the ventilator respiratory rate."""
        return [
            rate
            for rate in (self.respiratory_rate, self.ventilator_respiratory_rate)
            if rate is not None
        ]

    def flags(self) -> list[QualityFlag]:
        """All quality flags in one list, in the order the checks ran."""
        return [flag for flags in self.quality_flags.values() for flag in flags]


def _default_selection() -> dict[str, dict[str, bool]]:
    """Every postprocessing function, selected."""
    return _merge_selections(
        BASELINE_FUNCTIONS,
        EMG_EVENT_DETECTION_FUNCTIONS,
        VENTILATOR_EVENT_DETECTION_FUNCTIONS,
        FEATURES_FUNCTIONS,
        EMG_QUALITY_ASSESSMENT_FUNCTIONS,
        VENTILATOR_QUALITY_ASSESSMENT_FUNCTIONS,
        MULTIMODAL_QUALITY_ASSESSMENT_FUNCTIONS,
    )


def _merge_selections(
    *selections: dict[str, dict[str, bool]],
) -> dict[str, dict[str, bool]]:
    merged: dict[str, dict[str, bool]] = {}
    for selection in selections:
        for category, functions in selection.items():
            merged.setdefault(category, {}).update(functions)
    return merged


def _is_selected(
    selected_functions: dict[str, dict[str, bool | str]], category: str, function: str
) -> bool:
    return bool(selected_functions.get(category, {}).get(function, False))


def _get_enabled_functions(
    functions: dict[str, dict[str, bool]],
    selected_functions: dict[str, dict[str, bool | str]],
) -> Callable[[tuple[str, str]], bool]:
    return lambda key: _is_selected(selected_functions, *key)


def _disable_selected_function(
    selected_functions: dict[str, dict[str, bool | str]],
    category: str,
    function: str,
    reason: str,
) -> None:
    """Disable a selected postprocessing function, recording the reason."""
    if _is_selected(selected_functions, category, function):
        selected_functions[category][function] = False
        selected_functions["skipped"][f"{category}.{function}"] = reason


def _peak_indices_to_breath_events(
    peak_indices: np.ndarray,
    *,
    sample_frequency: float,
    modality: str,
    source: str,
    metadata: dict[str, Any] | None = None,
) -> list[BreathEvent]:
    """Zero-width `BreathEvent`s at the given peak samples.

    Same shape as the EMG breaths of `detect_breaths`: start, end and extremum
    all at the peak, so the quality functions can read `extremum_index`.
    """
    return [
        BreathEvent(
            modality=modality,
            start_time=int(index) / sample_frequency,
            end_time=int(index) / sample_frequency,
            extremum_time=int(index) / sample_frequency,
            start_index=int(index),
            end_index=int(index),
            extremum_index=int(index),
            sample_frequency=sample_frequency,
            source=source,
            metadata={"boundaries_measured": False, **(metadata or {})},
        )
        for index in np.asarray(peak_indices, dtype=int)
    ]


def _compute_baseline_default(
    selected_functions: dict[str, dict[str, bool | str]],
    envelope: Signal,
    baseline_window_seconds: float,
    baseline_step_seconds: float,
    baseline_percentile: float,
    computed: dict[str, Any] | None,
    captures: dict[str, Any] | None = None,
) -> Signal | None:

    if computed is None:
        computed = {"baseline": {}}

    sample_frequency = _require_integer_valued_sample_frequency(
        envelope.sample_frequency
    )
    enabled = _get_enabled_functions(
        BASELINE_FUNCTIONS, selected_functions=selected_functions
    )
    baseline: Signal | None = None
    window_samples = max(1, int(baseline_window_seconds * sample_frequency))
    step_samples = max(1, int(baseline_step_seconds * sample_frequency))
    capture_value(captures, "baseline_window_samples", window_samples)
    capture_value(captures, "baseline_step_samples", step_samples)

    if enabled(("baseline", "moving_baseline")):
        baseline = compute_moving_baseline(
            envelope,
            window_samples=window_samples,
            step_samples=step_samples,
            percentile=baseline_percentile,
        )
        capture_value(computed["baseline"], "moving_baseline", baseline)

    if enabled(("baseline", "slopesum_baseline")):
        moving_average_samples = max(1, int(sample_frequency // 2))
        percentile_window_samples = max(1, int(sample_frequency))
        baseline = compute_slopesum_baseline(
            envelope,
            window_samples=window_samples,
            step_samples=step_samples,
            percentile=baseline_percentile,
            moving_average_samples=moving_average_samples,
            percentile_window_samples=percentile_window_samples,
            captures=captures,
        )
        capture_value(computed["baseline"], "slopesum_baseline", baseline)
    return baseline


def _with_extremum_indices(
    breaths: Sequence[BreathEvent], *, sample_frequency: int
) -> list[BreathEvent]:
    """`breaths` with their start, peak and end as ventilator sample indices.

    A breath without `extremum_index` gets ``metadata["sample_index"]`` (set
    by `m3resp.ventilator` for detected peaks) or, without that, its
    `extremum_time` times `sample_frequency`, which assumes the time is on
    the recording's own clock. A missing `start_index` / `end_index` is
    measured from the peak (``extremum_index`` minus the start-to-peak time in
    samples), so it stays right when the times were moved to a shared clock.
    Breaths that already have all three are kept as they are.

    Raises:
        ValueError: If a breath has no `extremum_index`, ``sample_index`` or
            `extremum_time`.
    """
    result: list[BreathEvent] = []
    for breath in breaths:
        if None not in (breath.start_index, breath.extremum_index, breath.end_index):
            result.append(breath)
            continue
        index = breath.extremum_index
        if index is None:
            index = breath.metadata.get("sample_index")
        if index is None:
            if breath.extremum_time is None:
                msg = (
                    "Ventilator breaths need an extremum_index, a "
                    "metadata['sample_index'] or an extremum_time."
                )
                raise ValueError(msg)
            index = round(breath.extremum_time * sample_frequency)
        index = int(index)
        peak_time = (
            breath.extremum_time
            if breath.extremum_time is not None
            else breath.start_time
        )
        start_index = breath.start_index
        if start_index is None:
            start_index = index - round(
                (peak_time - breath.start_time) * sample_frequency
            )
        end_index = breath.end_index
        if end_index is None:
            end_index = index + round((breath.end_time - peak_time) * sample_frequency)
        result.append(
            replace(
                breath,
                start_index=max(0, int(start_index)),
                extremum_index=index,
                end_index=int(end_index),
                sample_frequency=breath.sample_frequency or sample_frequency,
            )
        )
    return result


def _ventilator_breaths_default(
    selected_functions: dict[str, dict[str, bool | str]],
    ventilator_recording: VentilatorRecording | None,
    ventilator_breath_width_seconds: float,
    computed: dict[str, Any] | None,
    peep: float,
    captures: dict[str, Any] | None = None,
    ventilator_breaths: Sequence[BreathEvent] | None = None,
) -> list[BreathEvent]:
    """Detect (or take) the ventilator breaths and occlusions; run their checks.

    Returns:
        list[BreathEvent]: The ventilator breaths used: `ventilator_breaths`
            when given (with `extremum_index` filled in), otherwise the
            detected ones; empty without a ventilator recording.
    """

    enabled = _get_enabled_functions(
        functions=_merge_selections(
            VENTILATOR_EVENT_DETECTION_FUNCTIONS,
            VENTILATOR_QUALITY_ASSESSMENT_FUNCTIONS,
        ),
        selected_functions=selected_functions,
    )
    if computed is None:
        computed = {"event_detection": {}, "quality_assessment": {}}
    if ventilator_recording is None:
        return []
    ventilator_breath_indices: list[BreathEvent] = []
    sample_frequency = _require_integer_valued_sample_frequency(ventilator_recording.fs)
    if ventilator_breaths is not None:
        ventilator_breath_indices = _with_extremum_indices(
            ventilator_breaths, sample_frequency=sample_frequency
        )
        _disable_selected_function(
            selected_functions,
            "event_detection",
            "detect_ventilator_breath",
            "Used the ventilator breaths that were given.",
        )
    elif enabled(("event_detection", "detect_ventilator_breath")):
        vent_width_samples = max(
            1, int(ventilator_breath_width_seconds * sample_frequency)
        )
        capture_value(captures, "vent_width_samples", vent_width_samples)
        ventilator_breath_indices = _peak_indices_to_breath_events(
            detect_ventilator_breath_peaks(
                volume=ventilator_recording.volume,
                sample_frequency=sample_frequency,
                start_index=0,
                end_index=len(ventilator_recording.volume) - 1,
                width_samples=vent_width_samples,
            ),
            sample_frequency=sample_frequency,
            modality=VENTILATOR,
            # The clock the times are on: the file the waveforms came in.
            metadata={"clock": ventilator_recording.source_modality},
            source="m3resp.processing.peaks.detect_ventilator_breath_peaks",
        )
        capture_value(
            computed["event_detection"],
            "detect_ventilator_breath",
            ventilator_breath_indices,
        )

    pocc_indices: list[BreathEvent] = []
    if enabled(("event_detection", "find_occluded_breaths")):
        pocc_indices = _peak_indices_to_breath_events(
            detect_occluded_breath_peaks(
                volume=ventilator_recording.volume,
                pressure=ventilator_recording.airway_pressure,
                sample_frequency=sample_frequency,
                peep=peep,
            ),
            sample_frequency=sample_frequency,
            modality=VENTILATOR,
            # The clock the times are on: the file the waveforms came in.
            metadata={"clock": ventilator_recording.source_modality},
            source="m3resp.processing.peaks.detect_occluded_breath_peaks",
        )
        capture_value(
            computed["event_detection"], "find_occluded_breaths", pocc_indices
        )

    if len(ventilator_breath_indices) < 2:
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "ventilator_respiratory_rate",
            "Needs at least two ventilator breaths.",
        )
    if len(ventilator_breath_indices) == 0 or len(pocc_indices) == 0:
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "detect_non_consecutive_manoeuvres",
            "Needs ventilator breath and manoeuvre indices.",
        )
    if enabled(("quality_assessment", "ventilator_respiratory_rate")):
        computed["quality_assessment"]["ventilator_respiratory_rate"] = (
            emg_features._breath_to_breath_rate(
                ventilator_breath_indices,
                sample_frequency=sample_frequency,
                modality=VENTILATOR,
                category="volume",
                signal_name="ventilator_volume",
            )
        )

    if enabled(("quality_assessment", "detect_non_consecutive_manoeuvres")):
        nonconsecutive_manoeuvres = detect_non_consecutive_manoeuvres(
            ventilator_breaths=ventilator_breath_indices,
            manoeuvres=pocc_indices,
        )
        capture_value(
            computed["quality_assessment"],
            "detect_non_consecutive_manoeuvres",
            nonconsecutive_manoeuvres,
        )
    return ventilator_breath_indices


def _detect_emg_events_default(
    selected_functions: dict[str, dict[str, bool | str]],
    envelope: Signal,
    baseline: Signal | None,
    emg_breaths: Sequence[BreathEvent] | None,
    computed: dict[str, Any] | None,
    slope_window_seconds: float,
    captures: dict[str, Any] | None = None,
) -> Sequence[BreathEvent] | None:
    enabled = _get_enabled_functions(
        functions=EMG_EVENT_DETECTION_FUNCTIONS, selected_functions=selected_functions
    )
    if computed is None:
        computed = {"event_detection": {}}
    sample_frequency = _require_integer_valued_sample_frequency(
        envelope.sample_frequency
    )
    peak_breaths = list(emg_breaths or [])
    if enabled(("event_detection", "onoffpeak_baseline_crossing")):
        emg_breaths = detect_breath_boundaries(
            envelope,
            peak_breaths,
            # Disabled by `_disable_unavailable_postprocessing` without one.
            baseline=baseline,
            method="baseline_crossing",
        )
        capture_value(
            computed["event_detection"], "onoffpeak_baseline_crossing", emg_breaths
        )

    capture_value(
        captures,
        "slope_window_samples",
        max(1, int(slope_window_seconds * sample_frequency)),
    )
    if enabled(("event_detection", "onoffpeak_slope_extrapolation")):
        emg_breaths = detect_breath_boundaries(
            envelope,
            peak_breaths,
            method="slope_extrapolation",
            slope_window_seconds=slope_window_seconds,
        )
        capture_value(
            computed["event_detection"], "onoffpeak_slope_extrapolation", emg_breaths
        )

    return emg_breaths


_BOUNDS_REASON = (
    "Needs EMG breaths with a start before the end; run onset/offset detection."
)


def _breaths_are_bounded(
    emg_breaths: Sequence[BreathEvent] | None,
) -> bool:
    """Check whether every EMG breath spans at least one sample.

    Breaths from `detect_breaths` have start, extremum and end at the peak
    (zero width) until onset/offset detection measures their boundaries; the
    functions that use the start:end window would get an empty window.
    """
    if emg_breaths is None:
        return False
    for breath in emg_breaths:
        if breath.start_index is None or breath.end_index is None:
            return False
        if breath.end_index <= breath.start_index:
            return False
    return True


def _compute_emg_features_default(
    selected_functions: dict[str, dict[str, bool | str]],
    computed: dict[str, Any] | None,
    envelope: Signal,
    baseline: Signal | None,
    emg_breaths: Sequence[BreathEvent] | None,
    aub_window_seconds: float,
    captures: dict[str, Any] | None = None,
) -> None:
    enabled = _get_enabled_functions(
        FEATURES_FUNCTIONS, selected_functions=selected_functions
    )
    if computed is None:
        computed = {"features": {}}
    emg_breaths = list(emg_breaths or [])

    if enabled(("features", "amplitude")):
        computed["features"]["amplitude"] = emg_features.amplitude(
            envelope, emg_breaths, baseline
        )

    if enabled(("features", "respiratory_rate")):
        # One ParameterResult in Hz; EMGPostprocessResult keeps it apart
        # from the per-breath features.
        computed["features"]["respiratory_rate"] = emg_features.respiratory_rate(
            envelope, emg_breaths
        )
    if not _breaths_are_bounded(emg_breaths):
        for name in (
            "time_to_peak",
            "pseudo_slope",
            "time_product",
            "area_under_baseline",
        ):
            _disable_selected_function(
                selected_functions,
                "features",
                name,
                _BOUNDS_REASON,
            )
        return

    if enabled(("features", "time_to_peak")):
        computed["features"]["time_to_peak"] = emg_features.time_to_peak(
            envelope, emg_breaths
        )
    if enabled(("features", "pseudo_slope")):
        computed["features"]["pseudo_slope"] = emg_features.pseudo_slope(
            envelope, emg_breaths
        )
    if enabled(("features", "time_product")):
        computed["features"]["time_product"] = emg_features.time_product(
            envelope, emg_breaths, baseline
        )
    if enabled(("features", "area_under_baseline")):
        aub_captures: dict[str, Any] = {}
        computed["features"]["area_under_baseline"] = emg_features.area_under_baseline(
            envelope,
            emg_breaths,
            cast(Signal, baseline),  # disabled without a baseline
            aub_window_seconds=aub_window_seconds,
            captures=aub_captures,
        )
        capture_value(
            captures, "aub_window_samples", aub_captures["aub_window_samples"]
        )


def _compute_emg_quality_default(
    selected_functions: dict[str, dict[str, bool | str]],
    computed: dict[str, Any],
    envelope: Signal,
    baseline: Signal | None,
    emg_breaths: Sequence[BreathEvent] | None,
    time_products: IntervalData | None,
    area_under_baseline: IntervalData | None,
    ecg_peaks: Sequence[Event] | None,
    aub_window_seconds: float = DEFAULT_AUB_WINDOW_SECONDS,
) -> None:

    enabled = _get_enabled_functions(
        functions=EMG_QUALITY_ASSESSMENT_FUNCTIONS,
        selected_functions=selected_functions,
    )

    # cast the emg_breaths to a list - if emg_breaths is None, the quality functions
    # will be disabled and the list will not be used
    emg_breaths = list(emg_breaths or [])

    if not _breaths_are_bounded(emg_breaths):
        for name in (
            "snr_pseudo",
            "percentage_under_baseline",
            "evaluate_bell_curve_error",
        ):
            _disable_selected_function(
                selected_functions, "quality_assessment", name, _BOUNDS_REASON
            )
    if time_products is None:
        for name in ("detect_extreme_time_products", "evaluate_bell_curve_error"):
            _disable_selected_function(
                selected_functions,
                "quality_assessment",
                name,
                "Needs computed EMG breath time products.",
            )
    time_products = cast(IntervalData, time_products)
    if area_under_baseline is None:
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "detect_local_high_aub",
            "Needs computed EMG breath area-under-baseline.",
        )

    if ecg_peaks is None:
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "interpeak_distance",
            "Needs ECG peak indices.",
        )
    ecg_peaks = cast(Sequence[Event], ecg_peaks)
    area_under_baseline = cast(IntervalData, area_under_baseline)
    # snr_pseudo and percentage_under_baseline are disabled without a baseline.
    baseline = cast(Signal, baseline)

    if enabled(("quality_assessment", "snr_pseudo")):
        computed["quality_assessment"]["snr_pseudo"] = snr_pseudo(
            envelope=envelope,
            breaths=emg_breaths,
            baseline=baseline,
        )
    if enabled(("quality_assessment", "percentage_under_baseline")):
        computed["quality_assessment"]["percentage_under_baseline"] = (
            percentage_under_baseline(
                signal=envelope,
                breaths=emg_breaths,
                baseline=baseline,
                aub_window_seconds=aub_window_seconds,
            )
        )
    if enabled(("quality_assessment", "detect_local_high_aub")):
        # if the area_under_baseline is None, the function is disabled above, so it's
        # safe to assume it's not None here
        computed["quality_assessment"]["detect_local_high_aub"] = detect_local_high_aub(
            area_under_baseline
        )
    if enabled(("quality_assessment", "detect_extreme_time_products")):
        # if the time_product is None, the function is disabled above, so it's
        # safe to assume it's not None here
        computed["quality_assessment"]["detect_extreme_time_products"] = (
            detect_extreme_time_products(time_products)
        )
    if enabled(("quality_assessment", "evaluate_bell_curve_error")):
        # if the time_products is None, the function is disabled above, so it's
        # safe to assume it's not None here
        computed["quality_assessment"]["evaluate_bell_curve_error"] = (
            evaluate_bell_curve_error(
                signal=envelope,
                breaths=emg_breaths,
                time_products=time_products,
            )
        )
    if enabled(("quality_assessment", "interpeak_distance")):
        computed["quality_assessment"]["interpeak_distance"] = interpeak_distance(
            ecg_peaks=ecg_peaks,
            emg_breaths=emg_breaths,
        )


def _compute_multimodal_quality_default(
    selected_functions: dict[str, dict[str, bool | str]],
    computed: dict[str, dict[str, Any]] | None,
    envelope: Signal,
    emg_breaths: Sequence[BreathEvent] | None,
    ventilator_breaths: Sequence[BreathEvent] | None = None,
    ventilator_respiratory_rate: ParameterResult | None = None,
    ventilator_time_shift: float = 0.0,
) -> None:
    enabled = _get_enabled_functions(
        functions=MULTIMODAL_QUALITY_ASSESSMENT_FUNCTIONS,
        selected_functions=selected_functions,
    )
    if computed is None:
        computed = {"quality_assessment": {}}

    if ventilator_breaths is None:
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "evaluate_event_timing",
            "Needs ventilator breath timing.",
        )
    if emg_breaths is None:
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "evaluate_event_timing",
            "Needs EMG breath timing.",
        )

    if enabled(("quality_assessment", "evaluate_event_timing")):
        # Pair each EMG breath with the nearest ventilator breath, so a missed
        # or extra breath does not shift all later pairs.
        pairing: dict[str, Any] = {}
        # The ventilator breaths on the EMG time axis.
        ventilator_on_emg_clock = [
            replace(
                breath,
                start_time=breath.start_time + ventilator_time_shift,
                end_time=breath.end_time + ventilator_time_shift,
                extremum_time=(
                    None
                    if breath.extremum_time is None
                    else breath.extremum_time + ventilator_time_shift
                ),
            )
            for breath in ventilator_breaths or []
        ]
        paired_emg, paired_ventilator = pair_breaths_by_time(
            emg_breaths or [], ventilator_on_emg_clock, captures=pairing
        )
        timing_flags = evaluate_event_timing(paired_emg, paired_ventilator)
        if pairing["unpaired_first"] or pairing["unpaired_second"]:
            timing_flags.append(
                unpaired_breaths_flag(
                    pairing["unpaired_first"],
                    pairing["unpaired_second"],
                    time_tolerance=pairing["time_tolerance"],
                )
            )
        computed["quality_assessment"]["evaluate_event_timing"] = timing_flags
    if ventilator_respiratory_rate is None:
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "evaluate_respiratory_rates",
            "Needs computed ventilator respiratory rate.",
        )
    if enabled(("quality_assessment", "evaluate_respiratory_rates")):
        ventilator_rate = cast(ParameterResult, ventilator_respiratory_rate)
        sample_frequency = _require_integer_valued_sample_frequency(
            envelope.sample_frequency
        )
        recording_duration_seconds = len(envelope.values) / sample_frequency
        computed["quality_assessment"]["evaluate_respiratory_rates"] = (
            evaluate_respiratory_rates(
                list(emg_breaths or []),
                recording_duration_seconds,
                float(ventilator_rate.value) * 60.0,  # Hz to breaths/min
            )
        )


def postprocess_emg(
    envelope: Signal,
    ecg_peak_indices: Sequence[Event] | None = None,
    ventilator_recording: VentilatorRecording | None = None,
    emg_breaths: Sequence[BreathEvent] | None = None,
    *,
    ventilator_breaths: Sequence[BreathEvent] | None = None,
    peep: float | None = None,
    baseline_window_seconds: float = DEFAULT_BASELINE_WINDOW_SECONDS,
    baseline_step_seconds: float = DEFAULT_BASELINE_STEP_SECONDS,
    baseline_percentile: float = DEFAULT_BASELINE_PERCENTILE,
    ventilator_breath_width_seconds: float = DEFAULT_VENTILATOR_BREATH_WIDTH_SECONDS,
    slope_window_seconds: float = DEFAULT_SLOPE_WINDOW_SECONDS,
    aub_window_seconds: float = DEFAULT_AUB_WINDOW_SECONDS,
    remove_invalid_breaths: bool = False,
    ventilator_time_shift: float = 0.0,
    selected_functions: dict[str, dict[str, bool]] | None = None,
    captures: dict[str, Any] | None = None,
) -> EMGPostprocessResult:
    """Run the default EMG postprocessing pipeline.

    Args:
        envelope: The EMG envelope, e.g. from `preprocess_emg`.
        ecg_peak_indices: ECG R-peaks in envelope samples, e.g. from ECG
            removal. None skips ``interpeak_distance``.
        ventilator_recording: The ventilator recording. One that has not
            been preprocessed (no ``fs`` or ``volume``) is split into channels
            with the default settings, into a copy. None skips the ventilator
            and multimodal functions.
        emg_breaths: Detected EMG breaths, e.g. from `detect_breaths`. Their
            extremum indices are the breath peaks every peak-based step uses.
            If None or fewer than two, the peak-based steps are skipped.
        ventilator_breaths: Ventilator breaths found earlier, e.g. by
            `M3Session.detect_ventilator_breaths`. When given, they are used
            instead of ``detect_ventilator_breath`` (which is then listed in
            ``skipped``). Their ``extremum_index`` (ventilator samples) is
            used; a breath without one gets ``metadata["sample_index"]`` or
            its ``extremum_time`` times the ventilator sampling rate. None
            detects the breaths in the ventilator volume.
        remove_invalid_breaths: Leave out the EMG breaths whose onset or
            offset was not found or overlaps a neighbour
            (``metadata["boundaries_valid"]`` is False) before the features
            and quality checks. They are kept in ``breath_boundaries`` and
            listed in ``captures["removed_invalid_breaths"]``. Default False.
        ventilator_time_shift: Seconds added to the ventilator breath times
            to put them on the EMG time axis, for ``evaluate_event_timing``.
            Only the pairing uses it; the returned ventilator breaths keep
            their own times. `M3Session.postprocess_emg` sets it from the
            start times of the recordings. Default 0.0: both start together.
        captures: If given, filled with the in-between values; they are also
            returned in ``captures`` of the result.

    Returns:
        EMGPostprocessResult: The baselines, breaths, features (as
            `IntervalData`), quality flags (as `QualityFlag`), the functions
            skipped with their reason, and the settings used.

    Without any additional arguments, the function runs every function listed
    below on the EMG envelope. Functions whose inputs are missing (e.g. no
    ventilator recording, fewer than two breaths, no ECG peaks) are skipped
    and listed in ``skipped`` with the reason, instead of raising an error.

    The pipeline runs in this order:
    -- baseline computation
    -- ventilator breath and occlusion detection (if a ventilator is given)
    -- EMG breath onset and offset detection
    -- EMG breath features
    -- EMG quality assessment
    -- multimodal (EMG + ventilator) quality assessment

    # Postprocessing pipeline customization
    ## Function selection
    - ``selected_functions``: nested mapping ``{category: {function: bool}}``
        of the functions to run (default: all functions listed below). The
        mapping is copied, so the caller's dictionary is never modified.

    ## Baseline
    Functions (category "baseline"):
    - ``moving_baseline``: running percentile of the envelope
    - ``slopesum_baseline``: slope-sum baseline; also returns its running
        mean, running standard deviation and slope series
    When both are selected, the slope-sum baseline is the one used by all
    later steps.

    Parameters:
    - ``baseline_window_seconds``: window length in seconds (default: 7.5)
    - ``baseline_step_seconds``: step between windows in seconds (default: 0.2)
    - ``baseline_percentile``: percentile of the envelope used as baseline
        (default: 33.0)

    ## Event detection
    EMG functions (category "event_detection"), which need at least two breath
    peaks and a baseline:
    - ``onoffpeak_baseline_crossing``: breath onsets and offsets where the
        envelope crosses the baseline
    - ``onoffpeak_slope_extrapolation``: breath onsets and offsets
        extrapolated from the slope around each peak
    When both are selected, the slope-extrapolated onsets and offsets are the
    ones used by the features and quality steps.

    Ventilator functions (category "event_detection"):
    - ``detect_ventilator_breath``: breath peaks in the ventilator volume
    - ``find_occluded_breaths``: occlusion manoeuvres in the airway pressure;
        needs ``peep``

    Parameters:
    - ``slope_window_seconds``: window for slope extrapolation in seconds
        (default: 0.5)
    - ``remove_invalid_breaths``: leave out the EMG breaths with invalid
        onsets or offsets before the features and quality checks
        (default: False)
    - ``ventilator_breath_width_seconds``: minimum ventilator breath width in
        seconds (default: 0.1)

    ## Ventilator input
    - ``ventilator_recording``: the ventilator recording (default: None).
        Without it, all ventilator and multimodal functions are skipped. A
        raw recording is split into channels first (``m3resp.ventilator.preprocess``
        defaults); ``settings["ventilator_preprocessed_here"]`` says so.
    - ``peep``: positive end-expiratory pressure, in the pressure channel's
        units (default: None). If None or NaN, it is estimated from the
        ventilator pressure and volume signals; ``settings["peep_estimated"]``
        says which.

    ## Features
    Functions (category "features"):
    - ``amplitude``: envelope amplitude above baseline at each breath peak
    - ``respiratory_rate``: median respiratory rate from the peak
        intervals, one `ParameterResult` in Hz; needs two or more peaks
    - ``time_to_peak``: time from breath onset to peak
    - ``pseudo_slope``: rise of the envelope from onset to peak
    - ``time_product``: envelope integral above baseline between onset and
        offset
    - ``area_under_baseline``: area of the envelope below the baseline
        around each breath
    ``time_to_peak``, ``pseudo_slope``, ``time_product`` and
    ``area_under_baseline`` also need breath onsets and offsets.

    Parameters:
    - ``aub_window_seconds``: window for the area under the baseline in
        seconds (default: 5.0)

    ## Quality assessment
    EMG functions (category "quality_assessment"):
    - ``snr_pseudo``: signal-to-noise ratio of each breath against the baseline
    - ``percentage_under_baseline``: share of each breath below the baseline;
        needs onsets and offsets
    - ``detect_local_high_aub``: breaths with an unusually high area under the
        baseline; needs ``area_under_baseline``
    - ``detect_extreme_time_products``: outlier time products; needs
        ``time_product``
    - ``evaluate_bell_curve_error``: deviation of each breath from a bell
        shape; needs onsets, offsets and ``time_product``
    - ``interpeak_distance``: distance between EMG breath peaks and ECG peaks;
        needs ``ecg_peak_indices``

    Ventilator functions (category "quality_assessment"):
    - ``ventilator_respiratory_rate``: respiratory rate from the ventilator
        breaths, one `ParameterResult` in Hz; needs at least two ventilator
        breaths
    - ``detect_non_consecutive_manoeuvres``: occlusion manoeuvres not
        separated by normal breaths; needs ventilator breaths and occlusions

    Multimodal functions (category "quality_assessment"):
    - ``evaluate_event_timing``: timing difference between EMG and ventilator
        breaths, each EMG breath paired with the nearest ventilator breath
    - ``evaluate_respiratory_rates``: agreement between the EMG and
        ventilator respiratory rates; needs ``ventilator_respiratory_rate``

    Parameters:
    - ``ecg_peak_indices``: ECG R-peak indices in envelope samples, e.g. from
        ECG removal during preprocessing (default: None). At least two are
        needed for ``interpeak_distance``.

    # Additional information
    All indices are in samples of the envelope, except the ventilator
    indices, which are in samples of the ventilator recording. Durations are
    converted to samples with the respective sampling rate.

    ``evaluate_event_timing`` pairs each EMG breath with the nearest unused
    ventilator breath whose peak is within half the median ventilator breath
    period (see ``pair_breaths_by_time``). Breaths without a partner are not
    checked; they give one ``evaluate_event_timing_unpaired`` warning flag.
    It assumes both recordings are synchronized.

    The default parameter values are defined in
    ``EMG_PROCESSING_DEFAULT_PARAMETERS``; the values used are returned in
    "settings".
    """
    computed: dict[str, Any] = {
        "baseline": {},
        "event_detection": {},
        "features": {},
        "quality_assessment": {},
    }
    # Copy, so the caller's mapping is never changed; skipped functions are
    # recorded under "skipped" by `_disable_selected_function`.
    selection: dict[str, dict[str, bool | str]] = {
        category: dict(functions)
        for category, functions in (
            selected_functions
            if selected_functions is not None
            else _default_selection()
        ).items()
    }
    selection["skipped"] = {}
    if captures is None:
        captures = {}
    ventilator_preprocessed_here = False
    if ventilator_recording is not None and not _is_preprocessed(ventilator_recording):
        ventilator_recording = _preprocessed_copy(ventilator_recording)
        ventilator_preprocessed_here = True
    peep_estimated = False
    if ventilator_recording is not None and (peep is None or np.isnan(peep)):
        peep = float(
            estimate_peep(
                pressure=ventilator_recording.airway_pressure,
                volume=ventilator_recording.volume,
            )
        )
        peep_estimated = True
        capture_value(captures, "peep", peep)
    peep = float("nan") if peep is None else float(peep)

    baseline = _compute_baseline_default(
        selected_functions=selection,
        envelope=envelope,
        baseline_window_seconds=baseline_window_seconds,
        baseline_step_seconds=baseline_step_seconds,
        baseline_percentile=baseline_percentile,
        computed=computed,
        captures=captures,
    )
    _disable_unavailable_postprocessing(
        selected_functions=selection,
        ventilator_recording=ventilator_recording,
        ecg_peak_indices=ecg_peak_indices,
        peep=peep,
        baseline=baseline,
        emg_breaths=emg_breaths,
    )

    ventilator_breath_list = _ventilator_breaths_default(
        selected_functions=selection,
        ventilator_recording=ventilator_recording,
        ventilator_breath_width_seconds=ventilator_breath_width_seconds,
        computed=computed,
        peep=peep,
        captures=captures,
        ventilator_breaths=ventilator_breaths,
    )
    emg_breaths = _detect_emg_events_default(
        selected_functions=selection,
        envelope=envelope,
        baseline=baseline,
        emg_breaths=emg_breaths,
        computed=computed,
        slope_window_seconds=slope_window_seconds,
        captures=captures,
    )
    if remove_invalid_breaths and emg_breaths is not None:
        emg_breaths = _without_invalid_boundaries(emg_breaths, captures)
    _compute_emg_features_default(
        selected_functions=selection,
        computed=computed,
        envelope=envelope,
        baseline=baseline,
        emg_breaths=emg_breaths,
        aub_window_seconds=aub_window_seconds,
        captures=captures,
    )
    _compute_emg_quality_default(
        selected_functions=selection,
        computed=computed,
        envelope=envelope,
        baseline=baseline,
        emg_breaths=emg_breaths,
        time_products=computed.get("features", {}).get("time_product"),
        area_under_baseline=computed.get("features", {}).get("area_under_baseline"),
        ecg_peaks=ecg_peak_indices,
        aub_window_seconds=aub_window_seconds,
    )
    _compute_multimodal_quality_default(
        selected_functions=selection,
        computed=computed,
        envelope=envelope,
        emg_breaths=emg_breaths,
        ventilator_breaths=ventilator_breath_list or None,
        ventilator_respiratory_rate=computed.get("quality_assessment", {}).get(
            "ventilator_respiratory_rate"
        ),
        ventilator_time_shift=ventilator_time_shift,
    )
    events = computed["event_detection"]
    quality = computed["quality_assessment"]
    return EMGPostprocessResult(
        baseline=baseline,
        baselines=dict(computed["baseline"]),
        emg_breaths=list(emg_breaths or []),
        breath_boundaries={
            name: list(events[name])
            for name in ("onoffpeak_baseline_crossing", "onoffpeak_slope_extrapolation")
            if name in events
        },
        ventilator_breaths=ventilator_breath_list,
        occlusions=list(events.get("find_occluded_breaths", [])),
        features={
            name: value
            for name, value in computed["features"].items()
            if name != "respiratory_rate"
        },
        respiratory_rate=computed["features"].get("respiratory_rate"),
        snr=quality.get("snr_pseudo"),
        ventilator_respiratory_rate=quality.get("ventilator_respiratory_rate"),
        quality_flags={
            name: [value] if isinstance(value, QualityFlag) else list(value)
            for name, value in quality.items()
            if name not in ("snr_pseudo", "ventilator_respiratory_rate")
        },
        skipped=cast(dict[str, str], dict(selection["skipped"])),
        settings={
            "baseline_window_seconds": baseline_window_seconds,
            "baseline_step_seconds": baseline_step_seconds,
            "baseline_percentile": baseline_percentile,
            "ventilator_breath_width_seconds": ventilator_breath_width_seconds,
            "slope_window_seconds": slope_window_seconds,
            "aub_window_seconds": aub_window_seconds,
            "remove_invalid_breaths": remove_invalid_breaths,
            "ventilator_time_shift": ventilator_time_shift,
            "peep": peep,
            "peep_estimated": peep_estimated,
            "ventilator_preprocessed_here": ventilator_preprocessed_here,
        },
        captures=captures,
    )


def _is_preprocessed(recording: VentilatorRecording) -> bool:
    """Whether the recording's channels were split (`fs` and `volume` set)."""
    return recording.volume is not None and recording.fs is not None


def _preprocessed_copy(recording: VentilatorRecording) -> VentilatorRecording:
    """A copy of a raw ventilator recording with its channels split.

    Uses the `m3resp.ventilator.preprocess` defaults (airway pressure, flow and
    volume, unfiltered); the given recording is not changed.
    """
    split = split_ventilator(recording)
    return replace(
        recording,
        airway_pressure=split.get(primary_channel(split, "airway_pressure") or ""),
        flow=split.get(primary_channel(split, "flow") or ""),
        volume=split.get(primary_channel(split, "volume") or ""),
        fs=split.get("fs"),
    )


def _without_invalid_boundaries(
    breaths: Sequence[BreathEvent], captures: dict[str, Any] | None
) -> list[BreathEvent]:
    """The breaths whose onset/offset detection did not mark them invalid.

    Breaths without ``metadata["boundaries_valid"]`` (no onset/offset
    detection ran) are kept. The removed ones go to
    ``captures["removed_invalid_breaths"]``.
    """
    kept: list[BreathEvent] = []
    removed: list[BreathEvent] = []
    for breath in breaths:
        if breath.metadata.get("boundaries_valid", True):
            kept.append(breath)
        else:
            removed.append(breath)
    capture_value(captures, "removed_invalid_breaths", removed)
    return kept


def _disable_unavailable_postprocessing(
    selected_functions: dict[str, dict[str, bool | str]],
    ventilator_recording: VentilatorRecording | None,
    ecg_peak_indices: Sequence[Event] | None,
    peep: float | None,
    baseline: Signal | None,
    emg_breaths: Sequence[BreathEvent] | None,
) -> None:

    if ventilator_recording is None:
        _disable_selected_function(
            selected_functions,
            "event_detection",
            "detect_ventilator_breath",
            "Needs ventilator volume input.",
        )
        _disable_selected_function(
            selected_functions,
            "event_detection",
            "find_occluded_breaths",
            "Needs ventilator pressure and PEEP inputs.",
        )
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "detect_non_consecutive_manoeuvres",
            "Needs ventilator breath and manoeuvre indices.",
        )
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "ventilator_respiratory_rate",
            "Needs ventilator volume input.",
        )

    if ecg_peak_indices is None or len(ecg_peak_indices) < 2:
        _disable_selected_function(
            selected_functions,
            "quality_assessment",
            "interpeak_distance",
            "Needs detected ECG peaks.",
        )

    if peep is None or np.isnan(peep):
        _disable_selected_function(
            selected_functions,
            "event_detection",
            "find_occluded_breaths",
            "Needs ventilator PEEP input.",
        )

    if baseline is None or emg_breaths is None or len(emg_breaths) < 2:
        # quality assessment:
        for function in [
            "evaluate_event_timing",
            "evaluate_respiratory_rates",
            "interpeak_distance",
            "detect_extreme_time_products",
            "evaluate_bell_curve_error",
            "percentage_under_baseline",
            "snr_pseudo",
        ]:
            _disable_selected_function(
                selected_functions,
                "quality_assessment",
                function,
                "Needs detected EMG breath peaks and baseline.",
            )

        # EVENT DETECTION
        for function in [
            "onoffpeak_baseline_crossing",
            "onoffpeak_slope_extrapolation",
        ]:
            _disable_selected_function(
                selected_functions,
                "event_detection",
                function,
                "Needs detected EMG breath peaks and baseline.",
            )
        # FEATURES
        for function in [
            "time_to_peak",
            "pseudo_slope",
            "time_product",
            "area_under_baseline",
            "amplitude",
        ]:
            _disable_selected_function(
                selected_functions,
                "features",
                function,
                "Needs detected EMG breath peaks and baseline.",
            )
    if emg_breaths is None or len(emg_breaths) < 2:
        _disable_selected_function(
            selected_functions,
            "features",
            "respiratory_rate",
            "Needs detected EMG breath peaks.",
        )
