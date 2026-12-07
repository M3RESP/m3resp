"""Registered EIT filtering workflow steps.

Rate detection lives in `rates.py`; the rates it produces are inputs to the
MDN filter below. The MDN filter is ``m3resp.eit.processing.mdn_filter``.
"""

from __future__ import annotations

import dataclasses
from typing import Annotated, Any

from m3resp.core.session import M3Session
from m3resp.eit import processing as eit_processing
from m3resp.eit.processing.mdn_filter import METHOD as MDN_FUNCTION
from m3resp.eit.processing.mdn_filter import (
    NOISE_FREQUENCY_LIMIT,
    NOTCH_DISTANCE,
    ORDER,
)
from m3resp.processing import filters
from m3resp.processing.filters import ButterworthFilterType
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from ._shared import (
    _SESSION_ARTIFACT,
    _as_signal,
    _step_provenance,
)


@register_step(
    "eit.mdn_filter",
    reads={
        "signal": None,
        "respiratory_rate_hz": "respiratory_rate_hz",
        "heart_rate_hz": "heart_rate_hz",
        "session": "session",
    },
    summary="Remove the heart signal from the pixel impedance with the MDN filter.",
    description=(
        "Remove the heart signal from the pixel impedance with the MDN (multiple digital "
        "notch) filter: a band-stop filter around the heart rate and each of its "
        "harmonics up to the noise frequency limit, then a low-pass filter at "
        "that limit."
    ),
    category="preprocessing",
    modality="eit",
    session_writes=("session.signals",),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type="eit_pixel_signal",
            quantity="impedance",
            description="Pixel impedance to filter.",
        ),
        StepArtifact(
            name="respiratory_rate_hz",
            artifact_type="scalar_metric",
            quantity="respiratory_rate",
            unit="Hz",
            description="Breathing rate; the first removed band starts at least halfway between it and the heart rate.",
        ),
        StepArtifact(
            name="heart_rate_hz",
            artifact_type="scalar_metric",
            quantity="heart_rate",
            unit="Hz",
            description="Heart rate to remove, with its harmonics.",
        ),
        _SESSION_ARTIFACT,
    ),
    output_artifacts=(
        StepArtifact(
            name="filtered_eit",
            artifact_type="eit_pixel_signal",
            quantity="impedance",
            description="MDN-filtered pixel impedance as a Signal.",
        ),
        StepArtifact(
            name="filter_captures",
            artifact_type="diagnostic_summary",
            description=(
                "In-between results: low_pass_frequency, n_harmonics, "
                "frequency_bands (Hz), and the pixel impedance before and after the "
                "filter as Signals (unfiltered_data, filtered_data)."
            ),
        ),
    ),
    record=True,
)
def mdn_filter(
    signal: Any,
    *,
    respiratory_rate_hz: float,
    heart_rate_hz: float,
    session: M3Session,
    noise_frequency_limit_hz: Annotated[
        float, Setting(unit="Hz", minimum=0)
    ] = NOISE_FREQUENCY_LIMIT,
    notch_distance_hz: Annotated[float, Setting(unit="Hz", minimum=0)] = NOTCH_DISTANCE,
    order: Annotated[int, Setting(minimum=1, maximum=10)] = ORDER,
    label: str = "filtered",
) -> dict[str, Any]:
    """Remove the heart signal from the pixel impedance with the MDN filter.

    The filter is ``m3resp.eit.processing.mdn_filter``. The filtered pixel
    impedance is named ``"MDN-filtered EIT data (<label>)"`` and keeps ``label`` in
    ``metadata["label"]``.

    Args:
        signal (Any): Pixel impedance as a ``Signal``, time in seconds.
        respiratory_rate_hz (float): Breathing rate, in Hz.
        heart_rate_hz (float): Heart rate to remove, in Hz.
        session (M3Session): Session that receives the filtered Signal.
        noise_frequency_limit_hz (float): Low-pass edge (default 220 per minute).
            Harmonics of the heart rate are removed up to this frequency, and everything
            above it.
        notch_distance_hz (float): Half the width of each removed band (default 10 per
            minute).
        order (int): Butterworth order of each band-stop and low-pass filter.
        label (str): Short name of the filtered pixel impedance, in its name and in the
            name of its global impedance.

    Returns:
        dict[str, Any]: ``filtered_eit``, the filtered pixel impedance as a
            ``Signal``, and ``filter_captures``, the in-between results of the
            filter.

    Raises:
        TypeError: If ``signal`` is not a ``Signal``.
        ValueError: If a rate is not a finite number above 0, if the
            breathing rate is not below the heart rate, or if a band edge is
            at or above half the frames per second.
    """

    captures: dict[str, Any] = {}
    filtered_eit = eit_processing.mdn_filter(
        _as_signal(signal, name="signal", step="eit.mdn_filter"),
        respiratory_rate=respiratory_rate_hz,
        heart_rate=heart_rate_hz,
        noise_frequency_limit=noise_frequency_limit_hz,
        notch_distance=notch_distance_hz,
        order=order,
        name=f"MDN-filtered EIT data ({label})",
        captures=captures,
    )
    filtered_eit.metadata["label"] = label

    metadata = _step_provenance(
        source_package="m3resp",
        source_function=MDN_FUNCTION,
        implementation="m3resp.eit.processing.mdn_filter",
        operation="eit.mdn_filter",
        parameters={
            "respiratory_rate_hz": respiratory_rate_hz,
            "heart_rate_hz": heart_rate_hz,
            "noise_frequency_limit_hz": noise_frequency_limit_hz,
            "notch_distance_hz": notch_distance_hz,
            "order": order,
            "label": label,
        },
    )
    filtered_eit.metadata.update(metadata)
    session.signals.add(filtered_eit)

    return {
        "filtered_eit": filtered_eit,
        "filter_captures": captures,
        "_provenance": metadata,
    }


@register_step(
    "eit.butterworth_filter",
    reads={"signal": None, "session": "session"},
    summary="Apply a Butterworth filter to EIT pixel data.",
    description="Apply a lowpass, highpass, bandpass or bandstop Butterworth filter to EIT pixel impedance (m3resp.processing.filters.butterworth_filter), as an alternative to eit.mdn_filter.",
    category="preprocessing",
    modality="eit",
    alternatives=("eit.mdn_filter",),
    session_writes=("session.signals",),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type="eit_pixel_signal",
            quantity="impedance",
            description="Pixel impedance to filter.",
        ),
        _SESSION_ARTIFACT,
    ),
    output_artifacts=(
        StepArtifact(
            name="filtered_eit",
            artifact_type="eit_pixel_signal",
            quantity="impedance",
            description="Butterworth-filtered pixel impedance as a Signal.",
        ),
        StepArtifact(
            name="filter_captures",
            artifact_type="diagnostic_summary",
            description=(
                "In-between results: sample_frequency, the cutoffs "
                "(low_pass_frequency, high_pass_frequency or frequency_bands, "
                "in Hz), and the pixel impedance before and after the filter as Signals "
                "(unfiltered_data, filtered_data)."
            ),
        ),
    ),
    record=True,
)
def butterworth_filter(
    signal: Any,
    *,
    session: M3Session,
    mode: ButterworthFilterType = "lowpass",
    lowpass_hz: Annotated[float, Setting(unit="Hz", minimum=0)] = 1.0,
    highpass_hz: Annotated[float, Setting(unit="Hz", minimum=0)] = 0.05,
    order: Annotated[int, Setting(minimum=1)] = 4,
    label: str = "filtered",
) -> dict[str, Any]:
    """Apply a zero-phase Butterworth filter to EIT pixel signals.

    The filter is ``m3resp.processing.filters.butterworth_filter``, run on each
    pixel along time. The filtered pixel impedance keeps ``label`` in
    ``metadata["label"]``.

    Args:
        signal (Any): Pixel impedance as a ``Signal``, with the frames per second
            in Hz and time along the first axis.
        session (M3Session): Session receiving the filtered Signal and provenance.
        mode (ButterworthFilterType): Filter type. 'lowpass' keeps the frequencies below
            'lowpass_hz', 'highpass' keeps those above 'highpass_hz'. 'bandpass' keeps
            and 'bandstop' removes the band from 'highpass_hz' (lower edge) to
            'lowpass_hz' (upper edge).
        lowpass_hz (float): Cutoff of 'lowpass', and the upper edge of the band of
            'bandpass' and 'bandstop'.
        highpass_hz (float): Cutoff of 'highpass', and the lower edge of the band of
            'bandpass' and 'bandstop'.
        order (int): Butterworth filter order, 1 or more. An order above 10 gives a
            warning.
        label (str): Short name of the filtered pixel impedance, in the name of its
            global impedance.

    Returns:
        dict[str, Any]: ``filtered_eit``, the filtered pixel impedance as a
            ``Signal``, and ``filter_captures``, the filter
            diagnostics (the pixel impedance before and after the filter as
            ``Signal``s in ``unfiltered_data`` and ``filtered_data``). Values
            keep their shape, units and time. Pixels with only missing
            samples stay missing.

    Raises:
        TypeError: If ``signal`` is not a ``Signal``.
        ValueError: If a pixel has gaps among otherwise present samples, if
            the order is below 1, or if the other filter parameters are
            invalid.
    """

    # One cutoff for lowpass and highpass. For bandpass and bandstop the band
    # is (lower edge, upper edge) = (highpass_hz, lowpass_hz) in both modes.
    single_sided = {"lowpass": lowpass_hz, "highpass": highpass_hz}
    captures: dict[str, Any] = {}
    filtered_eit = filters.butterworth_filter(
        _as_signal(signal, name="signal", step="eit.butterworth_filter"),
        filter_type=mode,
        cutoff_frequency=single_sided.get(mode, (highpass_hz, lowpass_hz)),
        order=order,
        name=f"{mode.title()}-filtered EIT data",
        captures=captures,
    )
    filtered_eit = dataclasses.replace(
        filtered_eit,
        metadata={**filtered_eit.metadata, "label": label},
    )
    captures["filtered_data"] = filtered_eit

    metadata = _step_provenance(
        source_package="m3resp",
        source_function="m3resp.processing.filters.butterworth_filter",
        implementation="m3resp.processing.filters",
        operation="eit.butterworth_filter",
        parameters={
            "mode": mode,
            "lowpass_hz": lowpass_hz,
            "highpass_hz": highpass_hz,
            "order": order,
            "label": label,
        },
    )
    filtered_eit.metadata.update(metadata)
    session.signals.add(filtered_eit)

    return {
        "filtered_eit": filtered_eit,
        "filter_captures": captures,
        "_provenance": metadata,
    }
