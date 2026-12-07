"""Registered EIT steps on impedance waveforms (global, regional and functional impedance, breaths, TIV, EELI)."""

from __future__ import annotations

from typing import Any

import numpy as np

from m3resp.core.exceptions import UnsupportedWorkflowError
from m3resp.core.session import M3Session
from m3resp.data import PixelMask
from m3resp.data.breaths import as_breath_events, breaths_to_interval_data
from m3resp.eit import processing as eit_processing
from m3resp.eit.processing import (
    TIV_METHODS,
    BreathDetectionSettings,
    end_expiratory_lung_impedance,
    find_breaths,
    tidal_impedance_variation,
)
from m3resp.eit.processing.breath_detection import METHOD as BREATH_DETECTION_METHOD
from m3resp.eit.processing.eeli import METHOD as EELI_FUNCTION
from m3resp.eit.processing.impedance import GLOBAL_METHOD as GLOBAL_IMPEDANCE_FUNCTION
from m3resp.eit.processing.impedance import (
    REGIONAL_METHOD as REGIONAL_IMPEDANCE_FUNCTION,
)
from m3resp.eit.processing.tidal_impedance_variation import METHOD as TIV_FUNCTION
from m3resp.eit.processing.tidal_impedance_variation import TivMethod
from m3resp.workflows.registry import (
    ANY_ARTIFACT_TYPE,
    StepArtifact,
    StepParameter,
    register_step,
)

from ._shared import (
    _BREATHS_ARTIFACT,
    _SESSION_ARTIFACT,
    _as_signal,
    _per_breath_values,
    _step_provenance,
)


@register_step(
    "eit.global_impedance",
    reads={"signal": "filtered_eit"},
    writes=("global_impedance",),
    summary="Compute and store the global impedance (sum of all pixels) of an EIT signal.",
    description="Sum the pixel impedance of each image into the global impedance waveform used for breath detection.",
    category="preprocessing",
    modality="eit",
    parameters_reviewed=True,
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type="eit_pixel_signal",
            quantity="impedance",
            default_context_key="filtered_eit",
            description="Filtered pixel impedance to sum.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="global_impedance",
            artifact_type="eit_impedance_waveform",
            quantity="impedance",
            description="Global impedance: the sum of all pixels, with no mask, as a Signal.",
        ),
    ),
)
def global_impedance(signal: Any) -> dict[str, Any]:
    """Sum the pixels of each image into one waveform.

    The sum is ``m3resp.eit.processing.global_impedance``. The waveform is
    named ``"Global impedance (<label>)"``, where ``<label>`` is
    ``metadata["label"]`` of the pixel impedance (the ``label`` of the filter
    steps), else its name.

    Args:
        signal: Pixel impedance as a ``Signal``, with time, row and column axes.

    Returns:
        dict[str, Any]: ``global_impedance``, the waveform as a ``Signal``
            with the time axis of ``signal``, in arbitrary units (AU). Its
            metadata names the function that computed it.

    Raises:
        TypeError: If ``signal`` is not a ``Signal``.
    """

    pixels = _as_signal(signal, name="signal", step="eit.global_impedance")
    summed = eit_processing.global_impedance(pixels)
    summed.metadata.update(
        _step_provenance(
            source_function=GLOBAL_IMPEDANCE_FUNCTION,
            operation="eit.global_impedance",
            parameters={},
            source_package="m3resp",
            implementation="m3resp.eit.processing.impedance",
        )
    )
    return {"global_impedance": summed}


def _as_mask(mask: Any) -> PixelMask:
    """Return ``mask`` as an m3resp ``PixelMask``.

    A plain grid runs the checks of ``PixelMask``, so a 0 becomes NaN.

    Args:
        mask (Any): An m3resp ``PixelMask``, or a 2D grid of numbers with
            NaN for pixels outside the region.

    Returns:
        PixelMask: The mask.

    Raises:
        UnsupportedWorkflowError: If ``mask`` is of another type or is not a
            2D grid of numbers.
    """

    if isinstance(mask, PixelMask):
        return mask
    if not isinstance(mask, (np.ndarray, list, tuple)):
        raise UnsupportedWorkflowError(
            "An ROI mask must be an m3resp PixelMask or a 2D array of pixels; "
            f"got {type(mask).__name__}."
        )
    try:
        grid = np.asarray(mask)
    except (TypeError, ValueError) as error:
        raise UnsupportedWorkflowError(
            "An ROI mask must be a 2D (row, column) array of numbers."
        ) from error
    if grid.ndim != 2:
        raise UnsupportedWorkflowError(
            "An ROI mask must be a 2D (row, column) array of pixels; got "
            f"shape {grid.shape}."
        )
    try:
        return PixelMask(name="mask", values=grid)
    except TypeError as error:
        raise UnsupportedWorkflowError(
            "An ROI mask must be a 2D (row, column) array of numbers "
            "that can be stored as floats without changing their values."
        ) from error


def _impedance_in_mask(
    signal: Any,
    mask: Any,
    *,
    session: M3Session,
    step: str,
    output: str,
) -> dict[str, Any]:
    """Sum pixel impedance inside a mask and store the waveform.

    ``m3resp.eit.processing.regional_impedance`` computes the sum. The
    waveform goes into ``session.signals`` as a ``Signal`` with channel
    ``output``. The returned ``"_provenance"``
    details go into the calling step's provenance record.
    """

    pixels = _as_signal(signal, name="signal", step=step)
    region = _as_mask(mask)
    native = eit_processing.regional_impedance(
        pixels, mask=region, name=output, channel=output
    )
    metadata = _step_provenance(
        source_function=REGIONAL_IMPEDANCE_FUNCTION,
        operation=step,
        parameters={"mask": mask.name if isinstance(mask, PixelMask) else None},
        source_package="m3resp",
        implementation="m3resp.eit.processing.impedance",
    )
    native.metadata.update(metadata)
    session.signals.add(native)
    return {output: native, "_provenance": metadata}


_PIXEL_SIGNAL_TO_SUM = StepArtifact(
    name="signal",
    artifact_type="eit_pixel_signal",
    quantity="impedance",
    default_context_key="filtered_eit",
    description="Filtered pixel impedance to sum.",
)


@register_step(
    "eit.regional_impedance",
    reads={
        "signal": "filtered_eit",
        "mask": None,
        "session": "session",
    },
    writes=("regional_impedance",),
    summary="Sum pixel impedance inside a mask into a regional impedance waveform.",
    description="Multiply each pixel by its mask value and sum the pixels per frame, giving the regional impedance waveform of any region (a layer, a quadrant, the lung space).",
    category="preprocessing",
    modality="eit",
    session_writes=("session.signals",),
    parameters_reviewed=True,
    input_artifacts=(
        _PIXEL_SIGNAL_TO_SUM,
        StepArtifact(
            name="mask",
            artifact_type=ANY_ARTIFACT_TYPE,
            description=(
                "Mask of the region: an m3resp PixelMask (e.g. "
                "'watershed_lungspace_result') or a 2D grid with NaN for "
                "pixels outside the region."
            ),
        ),
        _SESSION_ARTIFACT,
    ),
    output_artifacts=(
        StepArtifact(
            name="regional_impedance",
            artifact_type="eit_impedance_waveform",
            quantity="impedance",
            description="Regional impedance: the sum of the pixels inside the mask, as a Signal.",
        ),
    ),
    record=True,
)
def regional_impedance(
    signal: Any,
    *,
    mask: Any,
    session: M3Session,
) -> dict[str, Any]:
    """Sum pixel impedance inside a mask into one waveform.

    Each pixel is multiplied by its mask value (NaN leaves it out, a weight
    counts it partly) and the pixels are summed per frame. The waveform is
    added to ``session.signals``, and the step is recorded in the session's
    history.

    Args:
        signal: Pixel impedance as a ``Signal``, with time, row and column axes.
        mask: An m3resp ``PixelMask``, or a 2D grid with NaN for pixels
            outside the region; its shape must match the image.
        session: Session that stores the waveform and processing history.

    Returns:
        dict[str, Any]: ``regional_impedance``, the waveform as a ``Signal``
            with the time axis of ``signal``, in arbitrary units (AU), also
            added to ``session.signals``.
    """

    return _impedance_in_mask(
        signal,
        mask,
        session=session,
        step="eit.regional_impedance",
        output="regional_impedance",
    )


@register_step(
    "eit.functional_impedance",
    reads={
        "signal": "filtered_eit",
        "mask": "tiv_lungspace_result",
        "session": "session",
    },
    writes=("functional_impedance",),
    summary="Sum pixel impedance inside the functional lung space (functional impedance).",
    description="Regional impedance of the functional (ventilated) lung space: each pixel is multiplied by its lung-space mask value and the pixels are summed per frame.",
    category="preprocessing",
    modality="eit",
    session_writes=("session.signals",),
    parameters_reviewed=True,
    input_artifacts=(
        _PIXEL_SIGNAL_TO_SUM,
        StepArtifact(
            name="mask",
            artifact_type=ANY_ARTIFACT_TYPE,
            default_context_key="tiv_lungspace_result",
            description=(
                "Functional lung-space mask, e.g. from eit.roi_tiv_lungspace, "
                "eit.roi_amplitude_lungspace or eit.roi_watershed."
            ),
        ),
        _SESSION_ARTIFACT,
    ),
    output_artifacts=(
        StepArtifact(
            name="functional_impedance",
            artifact_type="eit_impedance_waveform",
            quantity="impedance",
            description="Functional impedance: the sum of the pixels inside the functional lung space, as a Signal.",
        ),
    ),
    record=True,
)
def functional_impedance(
    signal: Any,
    *,
    mask: Any,
    session: M3Session,
) -> dict[str, Any]:
    """Sum pixel impedance inside the functional lung space into one waveform.

    This is the regional impedance waveform of the functional (ventilated)
    lung space, commonly called the functional impedance. The calculation is
    the same as ``eit.regional_impedance``.

    Args:
        signal: Pixel impedance as a ``Signal``, with time, row and column axes.
        mask: Functional lung-space mask (an m3resp ``PixelMask``, or a 2D
            grid with NaN outside the lung space).
        session: Session that stores the waveform and processing history.

    Returns:
        dict[str, Any]: ``functional_impedance``, the waveform as a ``Signal``
            with the time axis of ``signal``, in arbitrary units (AU), also
            added to ``session.signals``.
    """

    return _impedance_in_mask(
        signal,
        mask,
        session=session,
        step="eit.functional_impedance",
        output="functional_impedance",
    )


@register_step(
    "eit.detect_breaths",
    reads={"signal": "detection_signal"},
    writes=("breath_intervals", "breath_detector"),
    summary="Detect breaths on a continuous EIT impedance signal.",
    description="Detect the breaths (start, peak, end) of an impedance waveform (global, or regional from an ROI) from its peaks and valleys (m3resp.eit.processing.find_breaths).",
    category="detection",
    modality="eit",
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type="eit_impedance_waveform",
            quantity="impedance",
            default_context_key="detection_signal",
            description="Impedance waveform (typically the detection-window slice) to detect breaths on.",
        ),
    ),
    parameters=(
        StepParameter(
            name="min_duration_s",
            value_type="number",
            default=2 / 3,
            unit="s",
            minimum=0,
            description="Minimum breath duration accepted by the detector.",
        ),
        StepParameter(
            name="averaging_window_seconds",
            value_type="number",
            required=False,
            default=15.0,
            unit="s",
            minimum=0,
            description="Length of the moving average (Blackman window) that the peaks and valleys are compared with.",
            advanced=True,
        ),
        StepParameter(
            name="amplitude_cutoff_fraction",
            value_type="number",
            required=False,
            default=0.25,
            minimum=0,
            maximum=1,
            description="Breaths with an amplitude below this fraction of the median amplitude are removed. 0 keeps all breaths.",
            advanced=True,
        ),
        StepParameter(
            name="invalid_data_removal_window_seconds",
            value_type="number",
            required=False,
            default=0.5,
            unit="s",
            minimum=0,
            description="Breaths that start or end within this time of invalid data are removed.",
            advanced=True,
        ),
        StepParameter(
            name="invalid_data_removal_percentile",
            value_type="integer",
            required=False,
            default=5,
            minimum=0,
            maximum=100,
            description="Percentile n for the limits of valid data.",
            advanced=True,
        ),
        StepParameter(
            name="invalid_data_removal_multiplier",
            value_type="integer",
            required=False,
            default=4,
            minimum=0,
            description="Multiplier m for the limits of valid data.",
            advanced=True,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="breath_intervals",
            artifact_type="interval_data",
            description="The detected breaths as BreathEvents (IntervalData without values).",
        ),
        StepArtifact(
            name="breath_detector",
            artifact_type="eit_breath_detector",
            description="The settings of the breath detection (BreathDetectionSettings), for the TIV, EELI and pixel steps.",
            public=False,
        ),
    ),
)
def detect_breaths(
    signal: Any,
    *,
    min_duration_s: float = 2 / 3,
    averaging_window_seconds: float = 15.0,
    amplitude_cutoff_fraction: float = 0.25,
    invalid_data_removal_window_seconds: float = 0.5,
    invalid_data_removal_percentile: int = 5,
    invalid_data_removal_multiplier: int = 4,
) -> dict[str, Any]:
    """Detect the breaths of an impedance waveform.

    Args:
        signal: Global or regional impedance waveform as a ``Signal``,
            times in seconds.
        min_duration_s: Shortest expected breath, in seconds.
        averaging_window_seconds: Length of the moving average, in seconds.
        amplitude_cutoff_fraction: Breaths below this fraction of the median
            amplitude are removed; 0 keeps all breaths.
        invalid_data_removal_window_seconds: Breaths that start or end
            within this time of invalid data are removed, in seconds.
        invalid_data_removal_percentile: Percentile n for the limits of
            valid data.
        invalid_data_removal_multiplier: Multiplier m for the limits of
            valid data.

    Returns:
        dict[str, Any]: ``breath_intervals``, an ``IntervalData`` whose
            intervals are the breaths as ``BreathEvent``s (start, peak in
            ``extremum_time``, end) on the time axis of the waveform, and
            ``breath_detector``, the ``BreathDetectionSettings`` for later
            steps.
    """

    settings = BreathDetectionSettings(
        minimum_duration=min_duration_s,
        averaging_window_duration=averaging_window_seconds,
        amplitude_cutoff_fraction=amplitude_cutoff_fraction,
        invalid_data_removal_window_length=invalid_data_removal_window_seconds,
        invalid_data_removal_percentile=invalid_data_removal_percentile,
        invalid_data_removal_multiplier=invalid_data_removal_multiplier,
    )
    return {
        "breath_intervals": breaths_to_interval_data(
            find_breaths(
                _as_signal(signal, name="signal", step="eit.detect_breaths"),
                settings=settings,
            ),
            modality="eit",
            method=BREATH_DETECTION_METHOD,
        ),
        "breath_detector": settings,
    }


@register_step(
    "eit.normalize_breaths",
    reads={"breath_intervals": "breath_intervals", "session": "session"},
    writes=(),
    summary="Store detected EIT breaths as session events.",
    description="Store the breaths from 'eit.detect_breaths' as BreathEvents on the session under 'eit_breaths'.",
    category="detection",
    modality="eit",
    parameters_reviewed=True,
    session_writes=("session.events.eit_breaths",),
    input_artifacts=(
        StepArtifact(
            name="breath_intervals",
            artifact_type="interval_data",
            default_context_key="breath_intervals",
            description="Breaths from 'eit.detect_breaths' to store.",
        ),
        _SESSION_ARTIFACT,
    ),
)
def normalize_breaths(
    breath_intervals: Any,
    *,
    session: M3Session,
) -> dict[str, Any]:
    """Store the breaths of ``eit.detect_breaths`` under ``session.events["eit_breaths"]``.

    Args:
        breath_intervals: The breaths, an ``IntervalData`` of ``BreathEvent``s
            or a list of them, times in seconds.
        session: Session that stores the breaths.

    Returns:
        dict[str, Any]: An empty dict; the step only writes to the session.

    Raises:
        TypeError: If ``breath_intervals`` is not an ``IntervalData`` or a
            list.
    """

    events = as_breath_events(
        breath_intervals, modality="eit", function="eit.normalize_breaths"
    )
    session.add_events("eit_breaths", events)
    return {}


@register_step(
    "eit.continuous_tiv",
    reads={
        "signal": "global_impedance",
        "breath_detector": "breath_detector",
        "breaths": "breaths",
        "session": "session",
    },
    optional_reads=("breath_detector", "breaths"),
    one_of_reads=(("breaths", "breath_detector"),),
    writes=("continuous_tiv_result",),
    summary="Compute continuous tidal impedance variation (TIV).",
    description="Compute the tidal impedance variation of each breath of an impedance waveform (global, or regional from an ROI), with m3resp.eit.processing.tidal_impedance_variation. The breaths are found on the waveform with the settings of 'eit.detect_breaths', or come from the input 'breaths' (any modality).",
    category="parameters",
    modality="eit",
    parameters_reviewed=True,
    session_writes=("session.interval_data",),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type="eit_impedance_waveform",
            quantity="impedance",
            default_context_key="global_impedance",
            description="Impedance waveform (global, or regional from an ROI) to compute TIV on.",
        ),
        StepArtifact(
            name="breath_detector",
            artifact_type="eit_breath_detector",
            required=False,
            description="Breath detection settings from 'eit.detect_breaths', used when 'breaths' is not connected.",
            public=False,
        ),
        _BREATHS_ARTIFACT,
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="tiv_method",
            value_type="string",
            default="inspiratory",
            choices=TIV_METHODS,
            description="Part of the breath: 'inspiratory' (end of inspiration minus start), 'expiratory' (end of inspiration minus end) or 'mean' (end of inspiration minus the mean of start and end).",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="continuous_tiv_result",
            artifact_type="interval_data",
            description="One TIV value per breath, each stored with its breath (IntervalData).",
        ),
    ),
    record=True,
)
def continuous_tiv(
    signal: Any,
    *,
    session: M3Session,
    breath_detector: Any = None,
    breaths: Any = None,
    tiv_method: TivMethod = "inspiratory",
) -> dict[str, Any]:
    """Compute the tidal impedance variation (TIV) of each breath.

    The breaths come from ``breaths``, or are found on ``signal`` with the
    settings of ``breath_detector``. The result is added to
    ``session.interval_data``, and the step is recorded in the session's
    history.

    Args:
        signal: Global or regional impedance waveform, as a ``Signal``.
        session: Session that stores the per-breath values and history.
        breath_detector: Settings of the breath detection on ``signal``
            (``BreathDetectionSettings``). Used when ``breaths`` is None.
        breaths: Breaths of any modality (a list of ``BreathEvent``s or an
            ``IntervalData`` of breaths), each on the clock of its modality.
            They are moved to the EIT clock with the start times of the
            session.
        tiv_method: ``"inspiratory"``, ``"expiratory"`` or ``"mean"``.

    Returns:
        dict[str, Any]: ``continuous_tiv_result``, an ``IntervalData`` with
            one TIV value per breath, in the unit of ``signal``. Given breaths
            are kept as they are, on the clock of their modality.

    Raises:
        ValueError: If neither ``breaths`` nor ``breath_detector`` is given.
    """

    metadata = _step_provenance(
        source_package="m3resp",
        source_function=TIV_FUNCTION,
        implementation=TIV_FUNCTION,
        operation="eit.continuous_tiv",
        parameters={"tiv_method": tiv_method, **_breath_origin(breaths)},
    )
    result = _per_breath_values(
        lambda waveform, found: tidal_impedance_variation(
            waveform, breaths=found, method=tiv_method
        ),
        signal,
        breaths=breaths,
        breath_detector=breath_detector,
        session=session,
        action="eit.continuous_tiv",
    )
    result.metadata.update(metadata)
    session.interval_data.add(result)
    return {"continuous_tiv_result": result, "_provenance": metadata}


@register_step(
    "eit.eeli",
    reads={
        "signal": "global_impedance",
        "breath_detector": "breath_detector",
        "breaths": "breaths",
        "session": "session",
    },
    optional_reads=("breath_detector", "breaths"),
    one_of_reads=(("breaths", "breath_detector"),),
    writes=("eeli_result",),
    summary="Compute end-expiratory lung impedance (EELI).",
    description="Compute the end-expiratory lung impedance of each breath of an impedance waveform (global, or regional from an ROI), with m3resp.eit.processing.end_expiratory_lung_impedance. The breaths are found on the waveform with the settings of 'eit.detect_breaths', or come from the input 'breaths' (any modality).",
    category="parameters",
    modality="eit",
    session_writes=("session.interval_data",),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type="eit_impedance_waveform",
            quantity="impedance",
            default_context_key="global_impedance",
            description="Impedance waveform (global, or regional from an ROI) to compute EELI on.",
        ),
        StepArtifact(
            name="breath_detector",
            artifact_type="eit_breath_detector",
            required=False,
            description="Breath detection settings from 'eit.detect_breaths', used when 'breaths' is not connected.",
            public=False,
        ),
        _BREATHS_ARTIFACT,
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="result_label",
            value_type="string",
            default="continuous_eelis",
            description="Name of the result.",
            advanced=True,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="eeli_result",
            artifact_type="interval_data",
            description="One EELI value per breath, each stored with its breath (IntervalData).",
        ),
    ),
    record=True,
)
def eeli(
    signal: Any,
    *,
    session: M3Session,
    breath_detector: Any = None,
    breaths: Any = None,
    result_label: str = "continuous_eelis",
) -> dict[str, Any]:
    """Compute the end-expiratory lung impedance (EELI) of each breath.

    The breaths come from ``breaths``, or are found on ``signal`` with the
    settings of ``breath_detector``. The result is added to
    ``session.interval_data``, and the step is recorded in the session's
    history.

    Args:
        signal: Global or regional impedance waveform, as a ``Signal``.
        session: Session that stores the per-breath values and history.
        breath_detector: Settings of the breath detection on ``signal``
            (``BreathDetectionSettings``). Used when ``breaths`` is None.
        breaths: Breaths of any modality (a list of ``BreathEvent``s or an
            ``IntervalData`` of breaths), each on the clock of its modality.
            They are moved to the EIT clock with the start times of the
            session.
        result_label: Name of the result.

    Returns:
        dict[str, Any]: ``eeli_result``, an ``IntervalData`` with one EELI
            value per breath, in the unit of ``signal``. Given breaths are
            kept as they are, on the clock of their modality.

    Raises:
        ValueError: If neither ``breaths`` nor ``breath_detector`` is given.
    """

    metadata = _step_provenance(
        source_package="m3resp",
        source_function=EELI_FUNCTION,
        implementation=EELI_FUNCTION,
        operation="eit.eeli",
        parameters={"result_label": result_label, **_breath_origin(breaths)},
    )
    result = _per_breath_values(
        lambda waveform, found: end_expiratory_lung_impedance(
            waveform, breaths=found, name=result_label
        ),
        signal,
        breaths=breaths,
        breath_detector=breath_detector,
        session=session,
        action="eit.eeli",
    )
    result.metadata.update(metadata)
    session.interval_data.add(result)
    return {"eeli_result": result, "_provenance": metadata}


def _breath_origin(breaths: Any) -> dict[str, str]:
    """Where the breaths of a TIV or EELI step come from, for the provenance."""

    return {"breaths": "breath_detector" if breaths is None else "input"}
