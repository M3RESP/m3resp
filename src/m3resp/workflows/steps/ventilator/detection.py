"""Registered ventilator breath and Pocc event-detection workflow steps.

The steps read the ``Signal``s of ``ventilator.channels`` and give
``BreathEvent``s: the ventilator breaths (``ventilator_breath_events``) and the
occlusion manoeuvres (``pocc_events``). The Pocc steps then measure each
manoeuvre's start and end, its pressure-time product (an ``IntervalData``) and
its quality (``QualityFlag``s).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

import m3resp.emg.processing as emg_processing
from m3resp.core.exceptions import MissingModalityDataError
from m3resp.core.session import M3Session
from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent
from m3resp.data.signals import Signal
from m3resp.processing.intervals import onoff_from_baseline_crossings
from m3resp.processing.metrics import area_under_baseline, window_integral
from m3resp.processing.peaks import (
    detect_occluded_breath_peaks,
    detect_pressure_dip_breaths,
    detect_ventilator_breath_peaks,
)
from m3resp.processing.ventilator import estimate_peep
from m3resp.ventilator import normalize_ventilator_breath
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _POCC_INPUT,
    _SESSION_ARTIFACT,
    _SIGNALS_INPUT,
    _as_breaths,
    _as_interval_data,
    _as_signal,
    _as_ventilator_signals,
    _channel,
    _duration_seconds,
    _extremum_indices,
    _find_channel,
    _point_breaths,
    _provenance,
    _sample_frequency,
    _store_flags,
    _store_interval_data,
    _tag_flags,
)

_PEAKS = "m3resp.processing.peaks"

_BREATHS_OUTPUT = StepArtifact(
    name="ventilator_breath_events",
    artifact_type="breath_event_list",
    description="The ventilator breaths as BreathEvents, the same objects as in session.events['ventilator_breaths']. extremum_index is the detected sample.",
)

_BREATH_WINDOW = StepParameter(
    name="breath_width_seconds",
    value_type="number",
    default=0.5,
    unit="s",
    minimum=0,
    description="Width of the window stored as each breath, centred on the detected sample. 'ventilator.detect_breaths' also uses it as the minimum peak width.",
)


def _ventilator_breaths(
    indices: np.ndarray, signal: Signal, *, width_seconds: float, source: str
) -> list[BreathEvent]:
    """One ventilator breath per detected sample, a window centred on it.

    The window is clipped to the recording; its start and end samples are
    set too.
    """

    fs = _sample_frequency(signal)
    duration = _duration_seconds(signal)
    breaths = []
    for index in indices:
        breath = normalize_ventilator_breath(
            int(index), fs=fs, width_seconds=width_seconds, duration_seconds=duration
        )
        last = len(signal.values) - 1
        breaths.append(
            replace(
                breath,
                start_index=min(last, round(breath.start_time * fs)),
                end_index=min(last, round(breath.end_time * fs)),
                signal_name=signal.name,
                source=source,
            )
        )
    return breaths


@register_step(
    "ventilator.detect_breaths",
    aliases=("emg.detect_ventilator_breath",),
    reads={"ventilator_signals": "ventilator_signals", "session": "session"},
    writes=("ventilator_breath_events",),
    summary="Detect ventilator breaths from the ventilator volume channel.",
    description="Detect ventilator breaths as the peaks of the volume channel, store them in session.events['ventilator_breaths'] and give them as BreathEvents.",
    category="detection",
    modality="ventilator",
    session_writes=("session.events.ventilator_breaths",),
    input_artifacts=(_SIGNALS_INPUT, _SESSION_ARTIFACT),
    parameters=(_BREATH_WINDOW,),
    output_artifacts=(_BREATHS_OUTPUT,),
)
def detect_breaths(
    ventilator_signals: Any,
    *,
    session: M3Session,
    breath_width_seconds: float = 0.5,
) -> dict[str, Any]:
    """Detect ventilator breaths as the peaks of the volume channel.

    Args:
        ventilator_signals (Any): Channels from ``ventilator.channels``; the
            volume channel is used.
        session (M3Session): Session whose ``events["ventilator_breaths"]``
            receives the breaths.
        breath_width_seconds (float): Minimum peak width, and the width of
            the window stored as each breath. Defaults to 0.5 s.

    Returns:
        dict[str, Any]: ``ventilator_breath_events``, one ``BreathEvent`` per
            volume peak, with ``extremum_index`` at the peak.

    Raises:
        MissingModalityDataError: If no volume channel was split.
    """

    step = "ventilator.detect_breaths"
    volume = _channel(
        _as_ventilator_signals(ventilator_signals, step=step), "volume", step=step
    )
    fs = _sample_frequency(volume)
    indices = detect_ventilator_breath_peaks(
        volume.values,
        start_index=0,
        end_index=len(volume.values) - 1,
        width_samples=max(1, int(breath_width_seconds * fs)),
    )
    breaths = _ventilator_breaths(
        np.asarray(indices, dtype=int),
        volume,
        width_seconds=breath_width_seconds,
        source=f"{_PEAKS}.detect_ventilator_breath_peaks",
    )
    return {
        "ventilator_breath_events": session.add_events("ventilator_breaths", breaths)
    }


@register_step(
    "ventilator.detect_pressure_breaths",
    reads={"ventilator_signals": "ventilator_signals", "session": "session"},
    writes=("ventilator_breath_events",),
    summary="Detect spontaneous breaths from dips in the airway pressure.",
    description="Detect spontaneous breaths as dips in the airway pressure (breathing in through a mouthpiece or mask lowers it), for recordings without a ventilator volume channel. Not for mechanically ventilated breaths. Stores them in session.events['ventilator_breaths'].",
    category="detection",
    modality="ventilator",
    session_writes=("session.events.ventilator_breaths",),
    input_artifacts=(_SIGNALS_INPUT, _SESSION_ARTIFACT),
    parameters=(
        StepParameter(
            name="smoothing_seconds",
            value_type="number",
            default=0.2,
            unit="s",
            minimum=0,
            description="Moving-average window that removes fast noise before dips are found.",
        ),
        StepParameter(
            name="min_depth",
            value_type="number",
            default=0.15,
            minimum=0,
            description="Smallest dip that counts as a breath, in the pressure's own unit (e.g. cmH2O).",
        ),
        StepParameter(
            name="min_interval_seconds",
            value_type="number",
            default=2.0,
            unit="s",
            minimum=0,
            description="Shortest time between two breaths (2 s allows up to 30 breaths/min).",
        ),
        StepParameter(
            name="breath_width_seconds",
            value_type="number",
            default=0.5,
            unit="s",
            minimum=0,
            description="Width of the window stored as each breath, centred on the lowest point of the dip.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="ventilator_breath_events",
            artifact_type="breath_event_list",
            description="One BreathEvent per pressure dip, with extremum_index at its lowest point; the same objects as in session.events['ventilator_breaths'].",
        ),
    ),
)
def detect_pressure_breaths(
    ventilator_signals: Any,
    *,
    session: M3Session,
    smoothing_seconds: float = 0.2,
    min_depth: float = 0.15,
    min_interval_seconds: float = 2.0,
    breath_width_seconds: float = 0.5,
) -> dict[str, Any]:
    """Find spontaneous breaths as dips in airway pressure.

    Args:
        ventilator_signals (Any): Channels from ``ventilator.channels``; the
            main airway pressure is used.
        session (M3Session): Session whose ``events["ventilator_breaths"]``
            receives the breaths.
        smoothing_seconds (float): Moving-average window in seconds. Defaults
            to 0.2.
        min_depth (float): Minimum dip prominence in the pressure's recorded unit.
            Defaults to 0.15.
        min_interval_seconds (float): Minimum separation between detections in
            seconds. Defaults to 2.0.
        breath_width_seconds (float): Width of the window stored as each
            breath. Defaults to 0.5 s.

    Returns:
        dict[str, Any]: ``ventilator_breath_events``, one ``BreathEvent`` per
            pressure minimum of the smoothed signal. Missing samples are
            bridged for smoothing with a warning; detections on missing
            samples are excluded.

    Raises:
        MissingModalityDataError: If airway pressure is unavailable.
        ValueError: If every pressure sample is missing.
    """

    step = "ventilator.detect_pressure_breaths"
    pressure = _channel(
        _as_ventilator_signals(ventilator_signals, step=step),
        "airway_pressure",
        step=step,
    )
    indices = detect_pressure_dip_breaths(
        pressure.values,
        sample_frequency=_sample_frequency(pressure),
        smoothing_seconds=smoothing_seconds,
        min_depth=min_depth,
        min_interval_seconds=min_interval_seconds,
    )
    breaths = _ventilator_breaths(
        np.asarray(indices, dtype=int),
        pressure,
        width_seconds=breath_width_seconds,
        source=f"{_PEAKS}.detect_pressure_dip_breaths",
    )
    return {
        "ventilator_breath_events": session.add_events("ventilator_breaths", breaths)
    }


def _resolve_peep(
    signals: dict[str, Signal], pressure: Signal, peep: float | None
) -> float:
    """PEEP to measure against: the caller's value, else the end-expiratory
    estimate (Warnaar et al. 2024). Never falls back to a whole-trace
    statistic, which would sit above PEEP and bias every derived threshold.
    """

    if peep is not None:
        return float(peep)
    volume = _find_channel(signals, "volume")
    if volume is None:
        msg = (
            "PEEP is estimated from the end-expiratory minima of the "
            "ventilator volume signal, which is not present here. Provide "
            "the volume channel or pass an explicit `peep` value."
        )
        raise MissingModalityDataError(msg)
    return float(estimate_peep(pressure.values, volume.values))


@register_step(
    "ventilator.find_occluded_breaths",
    aliases=("emg.find_occluded_breaths",),
    reads={"ventilator_signals": "ventilator_signals", "session": "session"},
    writes=("pocc_events",),
    summary="Detect occluded (Pocc) breaths from the ventilator pressure channel.",
    description="Detect occlusion (Pocc) manoeuvres as dips in the airway pressure below PEEP, store them in session.events['pocc_breaths'] and give them as BreathEvents that start and end at the dip until 'ventilator.pocc_intervals' measures them.",
    category="detection",
    modality="ventilator",
    session_writes=("session.events.pocc_breaths",),
    input_artifacts=(_SIGNALS_INPUT, _SESSION_ARTIFACT),
    parameters=(
        StepParameter(
            name="peep",
            value_type="number",
            required=False,
            default=None,
            unit="cmH2O",
            description="PEEP baseline. When unset, PEEP is estimated from the airway pressure at the end of each breath out, found from the volume channel (Warnaar et al. 2024), so the volume channel is then needed.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="pocc_events",
            artifact_type="breath_event_list",
            description="One BreathEvent per Pocc manoeuvre, at its pressure minimum (extremum_index); metadata['peep'] is the PEEP used.",
        ),
    ),
)
def find_occluded_breaths(
    ventilator_signals: Any,
    *,
    session: M3Session,
    peep: float | None = None,
) -> dict[str, Any]:
    """Detect occluded inspiratory efforts from airway-pressure dips.

    Args:
        ventilator_signals (Any): Channels from ``ventilator.channels``: the
            airway pressure, and the volume when ``peep`` is None.
        session (M3Session): Session whose ``events["pocc_breaths"]``
            receives the manoeuvres.
        peep (float | None): PEEP in the pressure's recorded unit. None estimates
            PEEP from airway pressure at end-expiratory volume minima.

    Returns:
        dict[str, Any]: ``pocc_events``, one zero-width ``BreathEvent`` per
            manoeuvre at its pressure minimum.

    Raises:
        MissingModalityDataError: If airway pressure is missing, or volume is
            missing when PEEP must be estimated.
    """

    step = "ventilator.find_occluded_breaths"
    signals = _as_ventilator_signals(ventilator_signals, step=step)
    pressure = _channel(signals, "airway_pressure", step=step)
    used_peep = _resolve_peep(signals, pressure, peep)
    indices = detect_occluded_breath_peaks(
        pressure.values,
        sample_frequency=_sample_frequency(pressure),
        peep=used_peep,
    )
    events = _point_breaths(
        indices,
        pressure,
        source=f"{_PEAKS}.detect_occluded_breath_peaks",
        metadata={
            "event_type": "pocc",
            "peep": used_peep,
            "peep_estimated": peep is None,
        },
    )
    return {"pocc_events": session.add_events("pocc_breaths", events)}


@register_step(
    "ventilator.pocc_intervals",
    aliases=("emg.pocc_intervals",),
    reads={
        "ventilator_signals": "ventilator_signals",
        "pocc_events": "pocc_events",
        "session": "session",
    },
    writes=("pocc_events", "pressure_baseline"),
    # Measures the start and end of the manoeuvres of find_occluded_breaths.
    replaces=("pocc_events",),
    summary="Find the start and end of each Pocc manoeuvre from the pressure channel.",
    description="Find the start and end of each Pocc manoeuvre where the pressure crosses its moving baseline, around the pressure minimum. Replaces the manoeuvres in session.events['pocc_breaths'] and gives the pressure baseline as a Signal.",
    category="detection",
    modality="ventilator",
    session_writes=("session.events.pocc_breaths",),
    input_artifacts=(_SIGNALS_INPUT, _POCC_INPUT, _SESSION_ARTIFACT),
    parameters=(
        StepParameter(
            name="baseline_window_seconds",
            value_type="number",
            default=7.5,
            unit="s",
            minimum=0,
            description="Moving-baseline window length on the airway pressure.",
        ),
        StepParameter(
            name="baseline_step_seconds",
            value_type="number",
            default=0.2,
            unit="s",
            minimum=0,
            description="Step between successive moving-baseline windows.",
        ),
        StepParameter(
            name="baseline_percentile",
            value_type="number",
            default=33.0,
            minimum=0,
            maximum=100,
            description="Percentile of the airway pressure taken within each window.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="pocc_events",
            artifact_type="breath_event_list",
            description="The same manoeuvres, in the same order, with start and end set. metadata['valid'] is False when a crossing was not found or overlaps a neighbour (details in 'valid_start'/'valid_end').",
        ),
        StepArtifact(
            name="pressure_baseline",
            artifact_type="signal",
            unit="cmH2O",
            description="Moving baseline of the airway pressure, a Signal in the pressure's unit.",
        ),
    ),
    record=True,
)
def pocc_intervals(
    ventilator_signals: Any,
    pocc_events: Any,
    *,
    session: M3Session,
    baseline_window_seconds: float = 7.5,
    baseline_step_seconds: float = 0.2,
    baseline_percentile: float = 33.0,
) -> dict[str, Any]:
    """Find the start and end of each occluded breath from airway-pressure crossings.

    The start and end are where the pressure crosses its moving baseline
    (the same moving percentile as the EMG baseline, run on the pressure, as
    ReSurfEMG does for Pocc on/offsets), using the signal edges when a
    crossing is missing. Every manoeuvre is kept, with validity details in
    its metadata.

    Args:
        ventilator_signals (Any): Channels from ``ventilator.channels``; the
            main airway pressure is used.
        pocc_events (Any): Manoeuvres from ``ventilator.find_occluded_breaths``.
        session (M3Session): Session whose ``events["pocc_breaths"]`` is
            replaced with the measured manoeuvres.
        baseline_window_seconds (float): Moving-baseline window length in
            seconds. Defaults to 7.5.
        baseline_step_seconds (float): Step between baseline windows in
            seconds. Defaults to 0.2.
        baseline_percentile (float): Pressure percentile within each window,
            from 0 to 100. Defaults to 33.0.

    Returns:
        dict[str, Any]: ``pocc_events`` with start and end set, and
            ``pressure_baseline``, a ``Signal``.

    Raises:
        MissingModalityDataError: If airway pressure is unavailable.
        TypeError: If an input has the wrong type.
    """

    step = "ventilator.pocc_intervals"
    pressure = _channel(
        _as_ventilator_signals(ventilator_signals, step=step),
        "airway_pressure",
        step=step,
    )
    manoeuvres = _as_breaths(pocc_events, name="pocc_events", step=step)
    peaks = _extremum_indices(manoeuvres, step=step)
    fs = _sample_frequency(pressure)
    parameters = {
        "baseline_window_seconds": baseline_window_seconds,
        "baseline_step_seconds": baseline_step_seconds,
        "baseline_percentile": baseline_percentile,
    }
    provenance = _provenance(
        step,
        "onoff_from_baseline_crossings",
        parameters,
        module="m3resp.processing.intervals",
    )
    baseline = emg_processing.moving_baseline(
        pressure,
        window_samples=max(1, int(baseline_window_seconds * fs)),
        step_samples=max(1, int(baseline_step_seconds * fs)),
        percentile=baseline_percentile,
    )
    baseline = replace(
        baseline,
        name=f"{pressure.name}_moving_baseline",
        unit=pressure.unit,
        metadata={**baseline.metadata, **provenance},
    )
    starts, ends, valid_starts, valid_ends, valid = onoff_from_baseline_crossings(
        pressure.values, baseline.values, peaks
    )
    bounded = [
        replace(
            manoeuvre,
            start_time=int(start) / fs,
            end_time=int(end) / fs,
            start_index=int(start),
            end_index=int(end),
            metadata={
                **manoeuvre.metadata,
                "event_type": "pocc",
                "boundaries_measured": True,
                "valid": bool(is_valid),
                "valid_start": bool(valid_start),
                "valid_end": bool(valid_end),
            },
        )
        for manoeuvre, start, end, valid_start, valid_end, is_valid in zip(
            manoeuvres, starts, ends, valid_starts, valid_ends, valid, strict=True
        )
    ]
    return {
        "pocc_events": session.add_events("pocc_breaths", bounded),
        "pressure_baseline": baseline,
        "_provenance": provenance,
    }


def _require_bounded(manoeuvres: list[BreathEvent], *, step: str) -> None:
    """Raise ValueError unless every manoeuvre has a start and an end."""

    for manoeuvre in manoeuvres:
        if (
            manoeuvre.start_index is None
            or manoeuvre.end_index is None
            or not (manoeuvre.metadata.get("boundaries_measured", True))
        ):
            msg = (
                f"{step} needs Pocc manoeuvres with a start and an end; run "
                "'ventilator.pocc_intervals' after 'ventilator.find_occluded_breaths'."
            )
            raise ValueError(msg)


@register_step(
    "ventilator.pocc_time_product",
    aliases=("emg.pocc_time_product",),
    reads={
        "ventilator_signals": "ventilator_signals",
        "pocc_events": "pocc_events",
        "pressure_baseline": "pressure_baseline",
        "session": "session",
    },
    writes=("pocc_time_products",),
    summary="Compute the pressure-time product for each Pocc manoeuvre.",
    description="Integrate pressure against its moving baseline over each Pocc manoeuvre's start/end window, plus the area under the baseline (ReSurfEMG PTPocc). Adds the result to session.interval_data.",
    category="parameters",
    modality="ventilator",
    session_writes=("session.interval_data",),
    input_artifacts=(
        _SIGNALS_INPUT,
        StepArtifact(
            name="pocc_events",
            artifact_type="breath_event_list",
            default_context_key="pocc_events",
            description="Pocc manoeuvres with their start and end, from 'ventilator.pocc_intervals'.",
        ),
        StepArtifact(
            name="pressure_baseline",
            artifact_type="signal",
            default_context_key="pressure_baseline",
            unit="cmH2O",
            description="Moving pressure baseline from 'ventilator.pocc_intervals', so both steps measure against the same baseline.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="include_aub",
            value_type="boolean",
            default=True,
            description="Add the area under the baseline to the time product, as ReSurfEMG's PTPocc does.",
        ),
        StepParameter(
            name="aub_window_seconds",
            value_type="number",
            default=5.0,
            unit="s",
            minimum=0,
            description="Half-width of the window around each Pocc peak in which the highest baseline value is taken as the reference for the area under the baseline.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="pocc_time_products",
            artifact_type="interval_data",
            unit="cmH2O*s",
            description="Pressure-time product per Pocc manoeuvre (IntervalData), including manoeuvres marked invalid by 'ventilator.pocc_intervals' (their window may overlap a neighbour). metadata['area_under_baseline'] holds the added areas.",
        ),
    ),
    record=True,
)
def pocc_time_product(
    ventilator_signals: Any,
    pocc_events: Any,
    pressure_baseline: Any,
    *,
    session: M3Session,
    include_aub: bool = True,
    aub_window_seconds: float = 5.0,
) -> dict[str, Any]:
    """Compute the pressure-time product for each occlusion window.

    Takes the absolute integral of airway pressure minus the baseline,
    including both boundary samples, and optionally adds the area under that
    baseline, following ReSurfEMG's PTPocc calculation. Every manoeuvre is
    evaluated, including those marked invalid by ``ventilator.pocc_intervals``.

    Args:
        ventilator_signals (Any): Channels from ``ventilator.channels``; the
            main airway pressure is used.
        pocc_events (Any): Manoeuvres with start and end, from
            ``ventilator.pocc_intervals``.
        pressure_baseline (Any): The pressure baseline ``Signal`` from
            ``ventilator.pocc_intervals``.
        session (M3Session): Session that receives the result.
        include_aub (bool): Add the area under the baseline. Defaults to True.
        aub_window_seconds (float): Half-width in seconds around each pressure
            minimum for finding the highest baseline reference. Defaults to 5.0.

    Returns:
        dict[str, Any]: ``pocc_time_products``, an ``IntervalData`` with one
            value per manoeuvre in the pressure unit times seconds (e.g.
            "cmH2O*s").

    Raises:
        MissingModalityDataError: If airway pressure is unavailable.
        TypeError: If an input has the wrong type.
        ValueError: If a manoeuvre has no start or end.
    """

    step = "ventilator.pocc_time_product"
    pressure = _channel(
        _as_ventilator_signals(ventilator_signals, step=step),
        "airway_pressure",
        step=step,
    )
    baseline = _as_signal(pressure_baseline, name="pressure_baseline", step=step)
    manoeuvres = _as_breaths(pocc_events, name="pocc_events", step=step)
    _require_bounded(manoeuvres, step=step)
    fs = _sample_frequency(pressure)
    starts = np.asarray([m.start_index for m in manoeuvres], dtype=int)
    ends = np.asarray([m.end_index for m in manoeuvres], dtype=int)
    baseline_values = np.asarray(baseline.values, dtype=float)

    time_products = window_integral(pressure.values, fs, starts, ends, baseline_values)
    aub = None
    if include_aub:
        # ReSurfEMG PTPocc (calculate_time_products with the pressure
        # baseline as reference): adds the area between the baseline and its
        # highest value near the occlusion, so a baseline that dips during
        # the manoeuvre does not shrink the product.
        aub, _ = area_under_baseline(
            pressure.values,
            fs,
            _extremum_indices(manoeuvres, step=step),
            starts,
            ends,
            window=int(aub_window_seconds * fs),
            baseline=baseline_values,
            reference_values=baseline_values,
        )
        time_products = time_products + aub

    parameters = {"include_aub": include_aub, "aub_window_seconds": aub_window_seconds}
    data = IntervalData(
        name="pocc_time_product",
        modality="ventilator",
        intervals=list(manoeuvres),
        values=np.asarray(time_products, dtype=float),
        unit=f"{pressure.unit or 'cmH2O'}*s",
        category="airway_pressure",
        method="m3resp.processing.metrics.window_integral",
        metadata={
            **parameters,
            "signal_name": pressure.name,
            "area_under_baseline": None if aub is None else np.asarray(aub).tolist(),
        },
    )
    return _store_interval_data(
        session,
        data,
        output="pocc_time_products",
        provenance=_provenance(
            step, "window_integral", parameters, module="m3resp.processing.metrics"
        ),
    )


@register_step(
    "ventilator.pocc_quality",
    aliases=("emg.pocc_quality",),
    reads={
        "ventilator_signals": "ventilator_signals",
        "pocc_events": "pocc_events",
        "pocc_time_products": "pocc_time_products",
        "session": "session",
    },
    writes=("pocc_quality_flags",),
    summary="Evaluate Pocc manoeuvre quality from the pressure upslope (Warnaar et al. 2024).",
    description="Evaluate Pocc manoeuvre validity from the pressure upslope shape against three configurable thresholds (Warnaar et al. 2024), giving one QualityFlag per manoeuvre with the three criteria in its metadata (m3resp.emg.processing.pocc_quality).",
    category="quality",
    modality="ventilator",
    session_writes=("session.quality",),
    input_artifacts=(
        _SIGNALS_INPUT,
        StepArtifact(
            name="pocc_events",
            artifact_type="breath_event_list",
            default_context_key="pocc_events",
            description="Pocc manoeuvres with their end, from 'ventilator.pocc_intervals'.",
        ),
        StepArtifact(
            name="pocc_time_products",
            artifact_type="interval_data",
            default_context_key="pocc_time_products",
            description="Pocc time products from 'ventilator.pocc_time_product'.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="dp_up_10_threshold",
            value_type="number",
            default=0.0,
            description="Minimum acceptable dP at 10% of the upslope, in the pressure's own unit (the default is for cmH2O).",
        ),
        StepParameter(
            name="dp_up_90_threshold",
            value_type="number",
            default=2.0,
            description="Minimum acceptable dP at 90% of the upslope, in the pressure's own unit (the default is for cmH2O).",
        ),
        StepParameter(
            name="dp_up_90_norm_threshold",
            value_type="number",
            default=0.8,
            description="Minimum acceptable normalized dP at 90% of the upslope.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="pocc_quality_flags",
            artifact_type="quality_flag_list",
            description="One QualityFlag per manoeuvre; metadata holds 'dp_up_10', 'dp_up_90', 'dp_up_90_norm' and their thresholds.",
        ),
    ),
    record=True,
)
def pocc_quality(
    ventilator_signals: Any,
    pocc_events: Any,
    pocc_time_products: Any,
    *,
    session: M3Session,
    dp_up_10_threshold: float = 0.0,
    dp_up_90_threshold: float = 2.0,
    dp_up_90_norm_threshold: float = 0.8,
) -> dict[str, Any]:
    """Assess occlusion quality from airway-pressure recovery after each dip.

    Args:
        ventilator_signals (Any): Channels from ``ventilator.channels``; the
            main airway pressure is used.
        pocc_events (Any): Manoeuvres with start and end, from
            ``ventilator.pocc_intervals``.
        pocc_time_products (Any): The ``IntervalData`` of
            ``ventilator.pocc_time_product``.
        session (M3Session): Session that receives the flags.
        dp_up_10_threshold (float): Threshold at 10% of the pressure upslope, in
            the pressure's unit. Defaults to 0.0.
        dp_up_90_threshold (float): Threshold at 90% of the pressure upslope, in
            the pressure's unit. Defaults to 2.0, chosen for cmH2O recordings.
        dp_up_90_norm_threshold (float): Normalized upslope threshold.
            Defaults to 0.8.

    Returns:
        dict[str, Any]: ``pocc_quality_flags``, one ``QualityFlag`` per
            manoeuvre.

    Raises:
        MissingModalityDataError: If airway pressure is unavailable.
        TypeError: If an input has the wrong type.
        ValueError: If a manoeuvre has no start or end.
    """

    step = "ventilator.pocc_quality"
    pressure = _channel(
        _as_ventilator_signals(ventilator_signals, step=step),
        "airway_pressure",
        step=step,
    )
    manoeuvres = _as_breaths(pocc_events, name="pocc_events", step=step)
    _require_bounded(manoeuvres, step=step)
    parameters: dict[str, Any] = {
        "dp_up_10_threshold": dp_up_10_threshold,
        "dp_up_90_threshold": dp_up_90_threshold,
        "dp_up_90_norm_threshold": dp_up_90_norm_threshold,
    }
    provenance = _provenance(
        step, "pocc_quality", parameters, module="m3resp.emg.processing.quality"
    )
    flags = _tag_flags(
        emg_processing.pocc_quality(
            pressure,
            manoeuvres,
            _as_interval_data(pocc_time_products, name="pocc_time_products", step=step),
            **parameters,
        ),
        provenance,
    )
    _store_flags(session, flags)
    return {"pocc_quality_flags": flags, "_provenance": provenance}
