"""Preprocess a loaded EIT recording in one call.

``preprocess_eit_recording`` runs the EIT calculations of
``m3resp.eit.processing`` in a fixed order: the breathing rate and the heart
rate, a filter of the pixel impedance (MDN, Butterworth low-pass or band-pass, or
none), the global impedance of the filtered pixel impedance, the breaths, the TIV
and the EELI of each breath, for the whole waveform and for each pixel, and
optionally the functional lung space and the functional impedance.
``M3Session.preprocess_eit`` calls it. A ``RateSection`` gives one time range
of the recording its own breathing and heart rate for the MDN filter.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, Literal, Protocol, cast

import numpy as np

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
from m3resp.processing.slicing import slice_by_index, time_slice_indices

#: The filters of ``preprocess_eit_recording``.
FILTER_MODES = ("mdn", "lowpass", "bandpass", "none")

#: The methods of the functional lung space of ``preprocess_eit_recording``.
LUNG_SPACE_METHODS = ("tiv", "amplitude", "watershed", "none")

#: The keys of the per-breath results, in the order they are stored.
PER_BREATH_KEYS = ("continuous_tiv", "eeli", "pixel_tiv", "pixel_eeli")

#: The two rates of the MDN filter.
_RATE_KEYS = ("respiratory_rate_hz", "heart_rate_hz")


@dataclasses.dataclass(frozen=True)
class RateSection:
    """A time range of an EIT recording with its own breathing and heart rate.

    The MDN filter of ``preprocess_eit_recording`` filters each section on its
    own, with the rates of the section, and puts the filtered sections one
    after the other into one filtered signal of the whole recording. Use it
    when the rates change during the recording, for example a heart rate of
    60 per minute in the first half and 90 per minute in the second half.

    Args:
        start (float): Start of the section, in seconds, on the time axis of
            the pixel impedance.
        end (float): End of the section, in seconds. The section holds the
            samples with ``start <= t < end``, so two sections that meet
            share no sample. The MDN filter needs at least 64 samples in
            each filtered part (3.2 s at 20 images per second), also in a
            time range between two sections.
        respiratory_rate_hz (float | None): Breathing rate of the section, in
            Hz. None uses the breathing rate of the whole recording.
        heart_rate_hz (float | None): Heart rate of the section, in Hz. None
            uses the heart rate of the whole recording.

    Raises:
        ValueError: If a time is not finite, the start is at or after the
            end, or a rate is not a finite number above 0.
    """

    start: float
    end: float
    respiratory_rate_hz: float | None = None
    heart_rate_hz: float | None = None

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                msg = f"RateSection {name} must be a finite time in seconds; got {value!r}."
                raise ValueError(msg)
            object.__setattr__(self, name, value)
        if self.start >= self.end:
            msg = (
                f"RateSection start ({self.start} s) must be before its end "
                f"({self.end} s)."
            )
            raise ValueError(msg)
        for name in _RATE_KEYS:
            object.__setattr__(self, name, _given_rate(name, getattr(self, name)))


@dataclasses.dataclass(frozen=True)
class _Piece:
    """Samples ``first`` up to (not including) ``stop`` and their own rates."""

    first: int
    stop: int
    rates: dict[str, float | None]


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
    rate_sections: Sequence[RateSection | Mapping[str, Any]] | None = None,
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
    With ``rate_sections``, the MDN filter runs on each section with the
    rates of that section, and on each time range outside the sections with
    the rates of the whole recording. The filtered parts are put one after
    the other, so the filtered pixel impedance covers the whole recording
    and the breaths are found over the whole recording. Each part is
    filtered on its own, so the filtered signal can show a short edge effect
    at each section edge.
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
        rate_sections (Sequence[RateSection | Mapping[str, Any]] | None):
            Time ranges with their own rates for the MDN filter, in time
            order and without overlap. A mapping holds the fields of
            ``RateSection``, for example ``{"start": 0, "end": 240,
            "heart_rate_hz": 1.0}``. None filters the whole recording with
            one pair of rates.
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
            the filter; with ``rate_sections``, a dict with one dict of
            in-between results for each filtered part under ``"sections"``), ``rate_detector`` (``RateDetectionSettings``),
            ``rate_captures`` (the spectra), ``respiratory_rate_hz`` and
            ``heart_rate_hz`` (in Hz, of the whole recording),
            ``rate_sources`` (``"given"``, ``"measured"`` or None for each
            of the two rates), ``rate_sections`` (None without sections;
            else one dict for each filtered part, in time order, with
            ``start`` and ``end`` in seconds, the two rates in Hz, and
            ``rate_sources`` with ``"section"`` for a rate of the section),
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
            ``subject_type`` is None and a rate limit is missing, if a given
            rate is not a finite number above 0, or if ``rate_sections`` is
            empty, has sections out of time order, overlapping or without a
            sample of the recording, or is given with a filter other than
            MDN. The lung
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
    pieces = None
    if rate_sections is not None:
        if filter_mode != "mdn":
            msg = (
                "rate_sections sets the rates of the MDN filter; use it with "
                f"filter_mode='mdn', not {filter_mode!r}."
            )
            raise ValueError(msg)
        pieces = _section_pieces(raw_eit.time, _parse_rate_sections(rate_sections))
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
    needs_rates = compute_rates or (
        filter_mode == "mdn"
        and (pieces is None or any(None in piece.rates.values() for piece in pieces))
    )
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

    section_results = None
    if pieces is not None:
        filtered_eit, filter_captures, section_results = _filter_sections(
            raw_eit, pieces, rates=rates, rate_sources=rate_sources
        )
    else:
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
        "rate_sections": section_results,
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


def _parse_rate_sections(
    sections: Sequence[RateSection | Mapping[str, Any]],
) -> tuple[RateSection, ...]:
    """Return the sections as ``RateSection`` objects and check their order.

    Args:
        sections (Sequence[RateSection | Mapping[str, Any]]): The sections,
            each a ``RateSection`` or a mapping of its fields.

    Returns:
        tuple[RateSection, ...]: The sections, in the given order.

    Raises:
        ValueError: If there is no section, a mapping has an unknown or a
            missing field, or the sections are out of time order or overlap.
    """

    parsed = []
    fields = [field.name for field in dataclasses.fields(RateSection)]
    for section in sections:
        if isinstance(section, RateSection):
            parsed.append(section)
            continue
        unknown = sorted(set(section) - set(fields))
        missing = [name for name in ("start", "end") if name not in section]
        if unknown or missing:
            msg = (
                f"A rate section holds the fields {fields}; got unknown "
                f"{unknown} and missing {missing} in {dict(section)!r}."
            )
            raise ValueError(msg)
        parsed.append(RateSection(**section))
    if not parsed:
        msg = "rate_sections is empty; give one or more sections, or None."
        raise ValueError(msg)
    for previous, current in pairwise(parsed):
        if current.start < previous.end:
            msg = (
                "rate_sections must be in time order and must not overlap; "
                f"the section from {current.start} s starts before the end of "
                f"the section before it ({previous.end} s)."
            )
            raise ValueError(msg)
    return tuple(parsed)


def _section_pieces(
    time: np.ndarray, sections: tuple[RateSection, ...]
) -> list[_Piece]:
    """Split the samples into the sections and the time ranges between them.

    Args:
        time (numpy.ndarray): Sample times of the pixel impedance, in seconds.
        sections (tuple[RateSection, ...]): The sections, in time order.

    Returns:
        list[_Piece]: The parts of the recording, in time order, together
            holding every sample once. A part outside the sections has no
            rates of its own (None).

    Raises:
        ValueError: If a section holds no sample of the recording.
    """

    if not len(time):
        msg = "rate_sections needs a recording with one or more samples."
        raise ValueError(msg)
    no_rates: dict[str, float | None] = dict.fromkeys(_RATE_KEYS)
    pieces = []
    cursor = 0
    for section in sections:
        first, stop = time_slice_indices(
            time, start_time=section.start, end_time=section.end
        )
        if first == stop:
            msg = (
                f"The rate section from {section.start} s to {section.end} s "
                "holds no sample of the recording (times "
                f"{float(time[0])} s to {float(time[-1])} s)."
            )
            raise ValueError(msg)
        if first > cursor:
            pieces.append(_Piece(cursor, first, no_rates))
        own = {name: getattr(section, name) for name in _RATE_KEYS}
        pieces.append(_Piece(first, stop, own))
        cursor = stop
    if cursor < len(time):
        pieces.append(_Piece(cursor, len(time), no_rates))
    return pieces


def _filter_sections(
    pixel_impedance: Signal,
    pieces: list[_Piece],
    *,
    rates: dict[str, float | None],
    rate_sources: dict[str, str | None],
) -> tuple[Signal, dict[str, Any], list[dict[str, Any]]]:
    """Filter each part of the recording with its own rates and join the parts.

    Args:
        pixel_impedance (Signal): The raw pixel impedance.
        pieces (list[_Piece]): The parts of the recording, from
            ``_section_pieces``.
        rates (dict[str, float | None]): The rates of the whole recording,
            in Hz, for a part without a rate of its own.
        rate_sources (dict[str, str | None]): ``"given"`` or ``"measured"``
            for each rate of the whole recording.

    Returns:
        tuple[Signal, dict[str, Any], list[dict[str, Any]]]: The filtered
            pixel impedance of the whole recording, with
            ``metadata["label"]`` set to ``"mdn_filtered"``; the captures,
            with the captures of each part under ``"sections"``; and one dict
            for each part with ``start`` and ``end`` (seconds), the two rates
            (Hz) and ``rate_sources``.

    Raises:
        ValueError: If a part is too short for the MDN filter, or the MDN
            filter refuses its rates.
    """

    time = np.asarray(pixel_impedance.time)
    step = float(np.median(np.diff(time))) if len(time) > 1 else 0.0
    filtered_parts = []
    part_captures = []
    results = []
    for piece in pieces:
        used = {
            name: rates[name] if own is None else own
            for name, own in piece.rates.items()
        }
        sources = {
            name: rate_sources[name] if own is None else "section"
            for name, own in piece.rates.items()
        }
        start = float(time[piece.first])
        end = (
            float(time[piece.stop])
            if piece.stop < len(time)
            else float(time[-1]) + step
        )
        captures: dict[str, Any] = {}
        part = slice_by_index(
            pixel_impedance, start_index=piece.first, end_index=piece.stop
        )
        try:
            filtered = mdn_filter(
                part,
                respiratory_rate=cast(float, used["respiratory_rate_hz"]),
                heart_rate=cast(float, used["heart_rate_hz"]),
                name="MDN-filtered EIT data",
                captures=captures,
            )
        except ValueError as error:
            msg = (
                f"The MDN filter of the part from {start} s to {end} s "
                f"({piece.stop - piece.first} samples) failed: {error} A part "
                "needs at least 64 samples; move a section edge to make it longer."
            )
            raise ValueError(msg) from error
        filtered_parts.append(np.asarray(filtered.values))
        part_captures.append(captures)
        results.append({"start": start, "end": end, **used, "rate_sources": sources})
    joined = dataclasses.replace(
        filtered,
        values=np.concatenate(filtered_parts, axis=0),
        time=np.copy(time),
        metadata={**pixel_impedance.metadata, "label": "mdn_filtered"},
    )
    return joined, {"sections": part_captures}, results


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
