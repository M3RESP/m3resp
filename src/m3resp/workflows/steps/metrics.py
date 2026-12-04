"""Workflow steps that reduce results to summary values."""

from __future__ import annotations

from typing import Any

import numpy as np

from m3resp.workflows.registry import StepArtifact, register_step

#: The percentiles of the durations, by output name.
PERCENTILES = {"p05": 5.0, "q1": 25.0, "median": 50.0, "q3": 75.0, "p95": 95.0}


def _seconds(name: str, description: str) -> StepArtifact:
    """Return the description of one output in seconds.

    Args:
        name (str): The name of the output.
        description (str): What the output is.

    Returns:
        StepArtifact: A ``scalar_metric`` output with the unit ``"s"``.
    """
    return StepArtifact(
        name=name, artifact_type="scalar_metric", unit="s", description=description
    )


@register_step(
    "metric.interval_durations",
    reads={"intervals": "breath_intervals"},
    writes=("cv", "mean", "std", "median", "p05", "q1", "q3", "p95", "n"),
    summary="Statistics of interval durations: mean, SD, CV, median and percentiles.",
    description=(
        "Statistics of the interval durations (end time minus start time): "
        "the mean, the standard deviation, the coefficient of variation "
        "(std / mean), the median, the 5th, 25th, 75th and 95th percentiles "
        "and the number of intervals. Works for the breaths of any modality "
        "and for other intervals."
    ),
    category="reducer",
    parameters_reviewed=True,
    input_artifacts=(
        StepArtifact(
            name="intervals",
            artifact_type="interval_data",
            description=(
                "Intervals or breaths with a `.intervals` list: m3resp "
                "Intervals or BreathEvents, or (start, end) time pairs."
            ),
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="cv",
            artifact_type="scalar_metric",
            description="Coefficient of variation (std / mean) of the durations.",
        ),
        _seconds("mean", "Mean duration."),
        _seconds("std", "Standard deviation of the durations (population, ddof 0)."),
        _seconds("median", "Median duration."),
        _seconds("p05", "5th percentile of the durations."),
        _seconds("q1", "First quartile (25th percentile) of the durations."),
        _seconds("q3", "Third quartile (75th percentile) of the durations."),
        _seconds("p95", "95th percentile of the durations."),
        StepArtifact(
            name="n",
            artifact_type="count",
            description="Number of intervals.",
        ),
    ),
)
def interval_durations(intervals: Any) -> dict[str, Any]:
    """Return statistics of the durations of intervals, such as breaths.

    The duration of an interval is its end time minus its start time. The
    standard deviation is the population value (``ddof=0``), and the
    percentiles use linear interpolation between the sorted durations
    (``numpy.percentile``). The mean, the standard deviation and the CV
    describe a symmetric distribution; the median and the percentiles also
    describe a skewed one.

    Args:
        intervals (Any): An object with ``.intervals``: m3resp ``Interval``s or
            ``BreathEvent``s (an m3resp ``IntervalData``), objects with
            ``start_time`` and ``end_time``, or (start, end) pairs of two
            times. Times in seconds.

    Returns:
        dict[str, Any]: ``cv`` (std / mean; NaN when the mean is 0, for
            example for breaths that start and end at the same time), and in
            seconds ``mean``, ``std``, ``median``, ``p05``, ``q1`` (25th
            percentile), ``q3`` (75th percentile) and ``p95``; ``n``, the
            number of intervals.
            Without intervals, all statistics are NaN and ``n`` is 0.

    Raises:
        ValueError: If an item of ``intervals`` has no ``end_time`` and is
            not a pair of exactly two times, or if a pair ends before it
            starts.
    """

    durations = np.asarray(
        [_duration(interval) for interval in intervals.intervals],
        dtype=float,
    )
    if durations.size == 0:
        statistics = dict.fromkeys(("cv", "mean", "std", *PERCENTILES), float("nan"))
        return {**statistics, "n": 0}
    mean = float(durations.mean())
    std = float(durations.std())
    percentiles = np.percentile(durations, list(PERCENTILES.values()))
    return {
        "cv": std / mean if mean else float("nan"),
        "mean": mean,
        "std": std,
        **{
            name: float(value)
            for name, value in zip(PERCENTILES, percentiles, strict=True)
        },
        "n": int(durations.size),
    }


def _duration(interval: Any) -> float:
    """Return ``end - start`` of one interval, in seconds.

    Args:
        interval (Any): An object with ``start_time`` and ``end_time``, such
            as an m3resp ``Interval`` or ``BreathEvent``, or a (start, end)
            pair of two times. Times in seconds.

    Returns:
        float: The duration of the interval, in seconds.

    Raises:
        ValueError: If ``interval`` has no ``end_time`` and is not a pair of
            exactly two times, or if the end of a pair is before its start.
    """

    if hasattr(interval, "end_time"):
        return float(interval.end_time - interval.start_time)
    try:
        start, end = interval
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Each interval must have start_time and end_time, or be a "
            f"(start, end) pair of two times; got {interval!r}"
        ) from error
    if end < start:
        raise ValueError(f"Interval end ({end}) must not be before start ({start})")
    return float(end - start)
