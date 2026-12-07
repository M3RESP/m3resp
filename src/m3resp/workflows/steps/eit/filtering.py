"""Registered EIT filtering workflow steps.

Rate detection lives in `rates.py`; the rates it produces are inputs to the
MDN filter below. The MDN filter is ``m3resp.eit.processing.mdn_filter``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, get_args

from m3resp.core.session import M3Session
from m3resp.eit import processing as eit_processing
from m3resp.eit.processing.butterworth import METHOD as BUTTERWORTH_FUNCTION
from m3resp.eit.processing.butterworth import butterworth_filter_pixels
from m3resp.eit.processing.mdn_filter import METHOD as MDN_FUNCTION
from m3resp.eit.processing.mdn_filter import (
    NOISE_FREQUENCY_LIMIT,
    NOTCH_DISTANCE,
    ORDER,
)
from m3resp.processing.filters import ButterworthFilterType
from m3resp.workflows.registry import (
    StepArtifact,
    StepParameter,
    register_step,
)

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
    writes=("filtered_eit", "filter_captures"),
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
    parameters=(
        StepParameter(
            name="noise_frequency_limit_hz",
            value_type="number",
            default=NOISE_FREQUENCY_LIMIT,
            unit="Hz",
            minimum=0,
            description=(
                "Low-pass edge (default 220 per minute). Harmonics of the heart "
                "rate are removed up to this frequency, and everything above it."
            ),
        ),
        StepParameter(
            name="notch_distance_hz",
            value_type="number",
            default=NOTCH_DISTANCE,
            unit="Hz",
            minimum=0,
            description="Half the width of each removed band (default 10 per minute).",
        ),
        StepParameter(
            name="order",
            value_type="integer",
            default=ORDER,
            minimum=1,
            maximum=10,
            description="Butterworth order of each band-stop and low-pass filter.",
        ),
        StepParameter(
            name="label",
            value_type="string",
            default="filtered",
            description="Short name of the filtered pixel impedance, in its name and in the name of its global impedance.",
        ),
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
    noise_frequency_limit_hz: float = NOISE_FREQUENCY_LIMIT,
    notch_distance_hz: float = NOTCH_DISTANCE,
    order: int = ORDER,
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
        noise_frequency_limit_hz (float): Low-pass edge in Hz. Defaults to
            220 per minute.
        notch_distance_hz (float): Half the width of each removed band, in
            Hz. Defaults to 10 per minute.
        order (int): Butterworth order of each filter, 1 to 10. Defaults to
            10.
        label (str): Short name of the filtered pixel impedance.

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
    writes=("filtered_eit", "filter_captures"),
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
    parameters=(
        StepParameter(
            name="mode",
            value_type="choice",
            default="lowpass",
            choices=get_args(ButterworthFilterType),
            description=(
                "Filter type. 'lowpass' keeps the frequencies below "
                "'lowpass_hz', 'highpass' keeps those above 'highpass_hz'. "
                "'bandpass' keeps and 'bandstop' removes the band from "
                "'highpass_hz' (lower edge) to 'lowpass_hz' (upper edge)."
            ),
        ),
        StepParameter(
            name="lowpass_hz",
            value_type="number",
            default=1.0,
            unit="Hz",
            minimum=0,
            description="Cutoff of 'lowpass', and the upper edge of the band of 'bandpass' and 'bandstop'.",
        ),
        StepParameter(
            name="highpass_hz",
            value_type="number",
            default=0.05,
            unit="Hz",
            minimum=0,
            description="Cutoff of 'highpass', and the lower edge of the band of 'bandpass' and 'bandstop'.",
        ),
        StepParameter(
            name="order",
            value_type="integer",
            default=4,
            minimum=1,
            description="Butterworth filter order, 1 or more. An order above 10 gives a warning.",
        ),
        StepParameter(
            name="label",
            value_type="string",
            default="filtered",
            description="Short name of the filtered pixel impedance, in the name of its global impedance.",
        ),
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
    lowpass_hz: float = 1.0,
    highpass_hz: float = 0.05,
    order: int = 4,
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
        mode (ButterworthFilterType): "lowpass", "highpass", "bandpass", or
            "bandstop". Defaults to "lowpass".
        lowpass_hz (float): Cutoff of the lowpass mode, and the upper edge
            of the band of the bandpass and bandstop modes, in Hz. Defaults
            to 1.0.
        highpass_hz (float): Cutoff of the highpass mode, and the lower edge
            of the band of the bandpass and bandstop modes, in Hz. Defaults
            to 0.05. Both band edges must be positive, ``highpass_hz`` below
            ``lowpass_hz``, and below half the sampling rate.
        order (int): Butterworth order, 1 or more. Defaults to 4. An order
            above 10 gives a warning.
        label (str): Short name of the filtered pixel impedance. Defaults to
            "filtered".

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
    filtered_eit = butterworth_filter_pixels(
        _as_signal(signal, name="signal", step="eit.butterworth_filter"),
        mode=mode,
        cutoff_frequency=single_sided.get(mode, (highpass_hz, lowpass_hz)),
        order=order,
        operation="eit.butterworth_filter",
        captures=captures,
    )
    filtered_eit = dataclasses.replace(
        filtered_eit,
        metadata={**filtered_eit.metadata, "label": label},
    )
    captures["filtered_data"] = filtered_eit

    metadata = _step_provenance(
        source_package="m3resp",
        source_function=BUTTERWORTH_FUNCTION,
        implementation="m3resp.eit.processing.butterworth",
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
