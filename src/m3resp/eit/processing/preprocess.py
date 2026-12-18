"""Preprocess a loaded EIT recording in one call.

``preprocess_eit_recording`` runs the EIT calculations of
``m3resp.eit.processing`` in a fixed order: the breathing rate and the heart
rate, a filter of the pixel impedance (MDN, Butterworth low-pass or band-pass, or
none), the global impedance of the filtered pixel impedance, the breaths, the TIV
and the EELI of each breath, for the whole waveform and for each pixel, and
optionally the functional lung space and the functional impedance.
``M3Session.preprocess_eit`` calls it.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Protocol, cast

from m3resp.data import BreathEvent, PixelMask, Signal
from m3resp.data.breaths import breaths_to_interval_data
from m3resp.eit.processing.breath_detection import (
    METHOD as BREATH_DETECTION_METHOD,
)
from m3resp.eit.processing.breath_detection import (
    BreathDetectionSettings,
    find_breaths,
)
from m3resp.eit.processing.eeli import (
    end_expiratory_lung_impedance,
    pixel_end_expiratory_lung_impedance,
)
from m3resp.eit.processing.impedance import functional_impedance, global_impedance
from m3resp.eit.processing.mdn_filter import mdn_filter
from m3resp.eit.processing.rate_detection import (
    RateDetectionSettings,
    SubjectType,
    detect_rates,
)
from m3resp.eit.processing.tidal_impedance_variation import (
    pixel_tidal_impedance_variation,
    tidal_impedance_variation,
)
from m3resp.processing.filters import butterworth_filter

#: The filters of ``preprocess_eit_recording``.
FILTER_MODES = ("mdn", "lowpass", "bandpass", "none")

#: The methods of the functional lung space of ``preprocess_eit_recording``.
LUNG_SPACE_METHODS = ("tiv", "amplitude", "watershed", "none")

#: The keys of the per-breath results, in the order they are stored.
PER_BREATH_KEYS = ("continuous_tiv", "eeli", "pixel_tiv", "pixel_eeli")


class _Recording(Protocol):
    """The parts of a loaded EIT recording that preprocessing reads."""

    @property
    def pixel_impedance(self) -> Signal: ...

    @property
    def raw_global_impedance(self) -> Signal: ...


def preprocess_eit_recording(
    recording: _Recording,
    *,
    subject_type: SubjectType | None = "adult",
    welch_window_seconds: float = 30.0,
    min_respiratory_rate_hz: float | None = None,
    max_respiratory_rate_hz: float | None = None,
    min_heart_rate_hz: float | None = None,
    max_heart_rate_hz: float | None = None,
    respiratory_rate_hz: float | None = None,
    heart_rate_hz: float | None = None,
    filter_mode: str = "mdn",
    filter_enabled: bool = True,
    lowpass_hz: float = 1.0,
    highpass_hz: float = 0.05,
    filter_order: int = 4,
    breath_min_duration_seconds: float = 2 / 3,
    compute_rates: bool = True,
    detect_breaths: bool = True,
    compute_continuous_tiv: bool = True,
    compute_eeli: bool = True,
    compute_pixel_tiv: bool = True,
    compute_pixel_eeli: bool = False,
    include_filtered_data: bool = True,
    include_global_impedance: bool = True,
    lung_space: str = "none",
    lung_space_threshold: float = 0.15,
) -> dict[str, Any]:
    """Filter the pixel impedance of a recording and compute the breath results.

    The MDN filter needs the breathing rate and the heart rate, so the rates
    are found for ``filter_mode="mdn"`` even when ``compute_rates`` is False.
    A rate given as ``respiratory_rate_hz`` or ``heart_rate_hz`` is used as it
    is, for example the rate found on the whole recording when this
    recording is a short part of it. The rate detection needs at least 30 s
    of data, so for a shorter part give both rates.
    The breaths are found on the global impedance of the filtered pixel
    impedance (the sum of all filtered pixels of each image). Without a
    filter, this is the sum of the raw pixels.

    Args:
        recording (_Recording): The loaded recording, an ``EITRecording``
            (``session.eit``), with the raw pixel impedance in
            ``pixel_impedance`` and the sum of its pixels in
            ``raw_global_impedance``.
        subject_type (SubjectType | None): ``"adult"`` or ``"neonate"`` sets
            the default rate ranges of the rate detection. With None, give
            all four rate limits.
        welch_window_seconds (float): Length of one Welch window of the rate
            detection, in seconds.
        min_respiratory_rate_hz (float | None): Lowest breathing rate in Hz.
            None gives the default of ``subject_type``.
        max_respiratory_rate_hz (float | None): Highest breathing rate in Hz.
            None gives the default of ``subject_type``.
        min_heart_rate_hz (float | None): Lowest heart rate in Hz. None gives
            the default of ``subject_type``.
        max_heart_rate_hz (float | None): Highest heart rate in Hz. None
            gives the default of ``subject_type``.
        respiratory_rate_hz (float | None): The breathing rate in Hz, used
            in place of the rate found by the rate detection. None finds it.
        heart_rate_hz (float | None): The heart rate in Hz, used in place of
            the rate found by the rate detection. None finds it.
        filter_mode (str): ``"mdn"``, ``"lowpass"``, ``"bandpass"`` or
            ``"none"`` (upper or lower case).
        filter_enabled (bool): False gives ``filter_mode="none"``.
        lowpass_hz (float): Low-pass cutoff, or upper band-pass cutoff, in Hz.
        highpass_hz (float): Lower band-pass cutoff, in Hz.
        filter_order (int): Butterworth order of the low-pass and band-pass
            filters, 1 or more. An order above 10 gives a warning.
        breath_min_duration_seconds (float): Shortest expected breath, in
            seconds.
        compute_rates (bool): Find the breathing rate and the heart rate.
        detect_breaths (bool): Find the breaths.
        compute_continuous_tiv (bool): Compute the TIV of each breath.
        compute_eeli (bool): Compute the EELI of each breath.
        compute_pixel_tiv (bool): Compute one map of TIV per breath.
        compute_pixel_eeli (bool): Compute one map of EELI per breath.
        include_filtered_data (bool): Return the filtered pixel impedance under
            ``filtered_eit``.
        include_global_impedance (bool): Return the sum of the raw pixels
            and the global impedance of the filtered pixel impedance. The breath
            calculations use the global impedance also when this is False.
        lung_space (str): The method of the functional lung space:
            ``"tiv"`` (``tiv_lungspace``), ``"amplitude"``
            (``amplitude_lungspace``), ``"watershed"``
            (``watershed_lungspace``) or ``"none"`` (upper or lower case).
            The mask comes from the filtered pixel impedance and the breaths;
            the amplitude and watershed methods also use the global impedance
            of the filtered pixel impedance.
        lung_space_threshold (float): The threshold of the lung space method,
            a fraction of the largest mean value between 0 and 1:
            ``threshold`` of the TIV and amplitude methods,
            ``threshold_fraction`` of the watershed method.

    Returns:
        dict[str, Any]: ``raw_eit`` (the raw pixel impedance, a ``Signal``),
            ``raw_global_impedance`` (the sum of the raw pixels, for plots)
            and ``filtered_global_impedance`` (``Signal`` objects, times in
            seconds), ``filtered_eit`` (the filtered
            pixel impedance, with the label of the filter in ``metadata["label"]``),
            ``lung_space_mask`` (``PixelMask``) and ``functional_impedance``
            (``Signal``, the sum of the filtered pixels in the mask),
            ``filter_mode``, ``filter_captures`` (the in-between results of
            the filter), ``rate_detector`` (``RateDetectionSettings``),
            ``rate_captures`` (the spectra), ``respiratory_rate_hz`` and
            ``heart_rate_hz`` (in Hz), ``rate_sources`` (``"given"``,
            ``"measured"`` or None for each of the two rates),
            ``breath_intervals`` (an
            ``IntervalData`` of ``BreathEvent`` objects), ``continuous_tiv`` and
            ``eeli`` (one value per breath), and ``pixel_tiv`` and
            ``pixel_eeli`` (one ``PixelMap`` per breath, with the timing of
            the global breaths). A result that is switched off is None; the
            captures of a skipped calculation are empty.

    Raises:
        ValueError: If the filter mode or the lung space method is unknown,
            if the Butterworth order is below 1, if TIV, EELI, pixel TIV,
            pixel EELI or a lung space is asked for without the breaths, or if
            ``subject_type`` is None and a rate limit is missing, or if a given
            rate is not a finite number above 0. The lung
            space functions raise more errors, for example for a threshold
            outside 0 to 1.

    Warns:
        RateRangeEdgeWarning: When a rate is at the edge of its range. Such a
            rate is usually wrong.
        ShortDataWarning: When the data is shorter than the Welch window of
            the rate detection.
    """

    lung_space = lung_space.lower()
    if lung_space not in LUNG_SPACE_METHODS:
        raise ValueError(
            "lung_space must be one of: 'tiv', 'amplitude', 'watershed', "
            f"'none'; got {lung_space!r}."
        )
    if not detect_breaths and (
        compute_continuous_tiv
        or compute_eeli
        or compute_pixel_tiv
        or compute_pixel_eeli
        or lung_space != "none"
    ):
        raise ValueError(
            "TIV, EELI, pixel TIV, pixel EELI and the lung space need the "
            "breaths. Set detect_breaths=True, or set compute_continuous_tiv, "
            "compute_eeli, compute_pixel_tiv and compute_pixel_eeli to False "
            "and lung_space to 'none'."
        )
    filter_mode = "none" if not filter_enabled else filter_mode.lower()
    if filter_mode not in FILTER_MODES:
        raise ValueError(
            "filter_mode must be one of: 'mdn', 'lowpass', 'bandpass', 'none'."
        )

    raw_eit = recording.pixel_impedance
    raw_global_impedance = (
        recording.raw_global_impedance if include_global_impedance else None
    )

    given_rates = {
        "respiratory_rate_hz": _given_rate("respiratory_rate_hz", respiratory_rate_hz),
        "heart_rate_hz": _given_rate("heart_rate_hz", heart_rate_hz),
    }
    rate_detector = None
    rate_captures: dict[str, Any] = {}
    rates: dict[str, float | None] = {
        "respiratory_rate_hz": None,
        "heart_rate_hz": None,
    }
    rate_sources: dict[str, str | None] = dict.fromkeys(rates)
    needs_rates = compute_rates or filter_mode == "mdn"
    if needs_rates and None in given_rates.values():
        rate_detector = RateDetectionSettings(
            subject_type,
            welch_window=welch_window_seconds,
            min_respiratory_rate=min_respiratory_rate_hz,
            max_respiratory_rate=max_respiratory_rate_hz,
            min_heart_rate=min_heart_rate_hz,
            max_heart_rate=max_heart_rate_hz,
        )
        measured = detect_rates(raw_eit, settings=rate_detector, captures=rate_captures)
        rates = dict(zip(rates, measured, strict=True))
        rate_sources = dict.fromkeys(rates, "measured")
    for key, value in given_rates.items():
        if value is not None:
            rates[key] = value
            rate_sources[key] = "given"
    respiratory_rate_hz = rates["respiratory_rate_hz"]
    heart_rate_hz = rates["heart_rate_hz"]

    filtered_eit, filter_captures = _filter_pixels(
        raw_eit,
        filter_mode,
        respiratory_rate_hz=respiratory_rate_hz,
        heart_rate_hz=heart_rate_hz,
        lowpass_hz=lowpass_hz,
        highpass_hz=highpass_hz,
        order=filter_order,
    )

    filtered_global_impedance = raw_global_impedance
    if filtered_eit is not raw_eit and include_global_impedance:
        filtered_global_impedance = global_impedance(filtered_eit)

    breath_intervals = None
    continuous_tiv = None
    eeli = None
    pixel_tiv = None
    pixel_eeli = None
    lung_space_mask = None
    functional = None
    if detect_breaths:
        if filtered_global_impedance is None:
            filtered_global_impedance = (
                recording.raw_global_impedance
                if filtered_eit is raw_eit
                else global_impedance(filtered_eit)
            )
        breaths = find_breaths(
            filtered_global_impedance,
            settings=BreathDetectionSettings(
                minimum_duration=breath_min_duration_seconds
            ),
        )
        breath_intervals = breaths_to_interval_data(
            breaths, modality="eit", method=BREATH_DETECTION_METHOD
        )
        if compute_continuous_tiv:
            continuous_tiv = tidal_impedance_variation(
                filtered_global_impedance, breaths=breaths, name="continuous_tivs"
            )
        if compute_eeli:
            eeli = end_expiratory_lung_impedance(
                filtered_global_impedance, breaths=breaths, name="continuous_eelis"
            )
        if compute_pixel_tiv:
            pixel_tiv = pixel_tidal_impedance_variation(
                filtered_eit, breaths=breaths, name="pixel_tivs"
            )
        if compute_pixel_eeli:
            pixel_eeli = pixel_end_expiratory_lung_impedance(
                filtered_eit, breaths=breaths, name="pixel_eelis"
            )
        if lung_space != "none":
            lung_space_mask = _lung_space_mask(
                lung_space,
                filtered_eit,
                breaths=breaths,
                signal=filtered_global_impedance,
                threshold=lung_space_threshold,
            )
            functional = functional_impedance(filtered_eit, lung_space=lung_space_mask)

    return {
        "raw_eit": raw_eit,
        "raw_global_impedance": raw_global_impedance,
        "filtered_eit": filtered_eit if include_filtered_data else None,
        "filtered_global_impedance": filtered_global_impedance,
        "filter_mode": filter_mode,
        "filter_captures": filter_captures,
        "rate_detector": rate_detector,
        "rate_captures": rate_captures,
        "respiratory_rate_hz": respiratory_rate_hz,
        "heart_rate_hz": heart_rate_hz,
        "rate_sources": rate_sources,
        "breath_intervals": breath_intervals,
        "continuous_tiv": continuous_tiv,
        "eeli": eeli,
        "pixel_tiv": pixel_tiv,
        "pixel_eeli": pixel_eeli,
        "lung_space_mask": lung_space_mask,
        "functional_impedance": functional,
    }


def _given_rate(name: str, value: float | None) -> float | None:
    """Return a given rate as a float, or None when no rate is given.

    Args:
        name (str): The argument name, for the error message.
        value (float | None): The rate in Hz, or None.

    Returns:
        float | None: The rate in Hz, or None.

    Raises:
        ValueError: If the rate is not a finite number above 0.
    """

    if value is None:
        return None
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        msg = f"{name} must be a finite number above 0 (in Hz); got {value!r}."
        raise ValueError(msg)
    return rate


def _lung_space_mask(
    method: str,
    pixels: Signal,
    *,
    breaths: list[BreathEvent],
    signal: Signal,
    threshold: float,
) -> PixelMask:
    """Return the functional lung space of one method.

    Args:
        method (str): ``"tiv"``, ``"amplitude"`` or ``"watershed"``.
        pixels (Signal): The filtered pixel impedance.
        breaths (list[BreathEvent]): The global breaths of ``signal``.
        signal (Signal): The global impedance of ``pixels``.
        threshold (float): The threshold of the method, between 0 and 1.

    Returns:
        PixelMask: 1 for the pixels of the lung space, NaN elsewhere.
    """

    # m3resp.eit.roi imports m3resp.eit.processing, so it is imported here.
    from m3resp.eit.roi import (
        amplitude_lungspace,
        tiv_lungspace,
        watershed_lungspace,
    )

    if method == "tiv":
        return tiv_lungspace(pixels, breaths=breaths, threshold=threshold)
    if method == "amplitude":
        return amplitude_lungspace(
            pixels, breaths=breaths, signal=signal, threshold=threshold
        )
    return watershed_lungspace(
        pixels, breaths=breaths, signal=signal, threshold_fraction=threshold
    )


def _filter_pixels(
    pixel_impedance: Signal,
    filter_mode: str,
    *,
    respiratory_rate_hz: float | None,
    heart_rate_hz: float | None,
    lowpass_hz: float,
    highpass_hz: float,
    order: int,
) -> tuple[Signal, dict[str, Any]]:
    """Return the pixel impedance after the filter of ``filter_mode``, and the captures.

    Args:
        pixel_impedance (Signal): The raw pixel impedance.
        filter_mode (str): ``"mdn"``, ``"lowpass"``, ``"bandpass"`` or ``"none"``.
        respiratory_rate_hz (float | None): Breathing rate in Hz, for MDN.
        heart_rate_hz (float | None): Heart rate in Hz, for MDN.
        lowpass_hz (float): Low-pass cutoff, or upper band-pass cutoff, in Hz.
        highpass_hz (float): Lower band-pass cutoff, in Hz.
        order (int): Butterworth order of the low-pass and band-pass filters.

    Returns:
        tuple[Signal, dict[str, Any]]: The filtered pixel impedance, with
            ``metadata["label"]`` set to ``"<filter_mode>_filtered"``, and the
            captures of the filter. For ``"none"``, ``pixel_impedance``
            itself and an empty dict.
    """

    captures: dict[str, Any] = {}
    if filter_mode == "mdn":
        assert respiratory_rate_hz is not None
        assert heart_rate_hz is not None
        filtered = mdn_filter(
            pixel_impedance,
            respiratory_rate=respiratory_rate_hz,
            heart_rate=heart_rate_hz,
            name="MDN-filtered EIT data",
            captures=captures,
        )
    elif filter_mode in ("lowpass", "bandpass"):
        filtered = butterworth_filter(
            pixel_impedance,
            filter_type=cast(Literal["lowpass", "bandpass"], filter_mode),
            cutoff_frequency=lowpass_hz
            if filter_mode == "lowpass"
            else (highpass_hz, lowpass_hz),
            order=order,
            name=f"{filter_mode.title()}-filtered EIT data",
            captures=captures,
        )
    else:
        return pixel_impedance, captures
    filtered.metadata["label"] = f"{filter_mode}_filtered"
    return filtered, captures
