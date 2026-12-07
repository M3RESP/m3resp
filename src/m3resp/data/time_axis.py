"""Checks of a time axis: increasing times, even steps, gaps, sample frequency.

Filters, resampling and rate estimates use the sample frequency, so they
treat the samples as evenly spaced. These checks find a time axis where that
is not true:

- a **gap**: a step longer than ``GAP_FACTOR`` times the median step, for
  example after lost frames or between two files joined with a pause;
- an **uneven step**: a step that differs from the median step by more than
  ``STEP_TOLERANCE`` (0.1 %), and is not a gap;
- a **sample frequency** that differs by more than ``STEP_TOLERANCE`` from
  both 1 / median step and 1 / mean step. The mean step leaves out the gaps.
  When some steps are uneven, the two differ; ``estimate_sample_frequency``
  gives 1 / mean step.

A step error of 0.1 % moves every frequency that a filter sees by 0.1 %, for
example a 50 Hz notch by 0.05 Hz.

``estimate_sample_frequency`` gives the sample frequency of a time axis.
``check_loaded_time_axis`` runs when a file is read: times that do not
increase, or a sample frequency that does not match the times, give an
error; gaps and uneven steps give a warning, so a file with a few late
frames still loads. ``warn_for_uneven_time_axis`` runs before a filter or a
rate estimate and gives one warning.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from m3resp.core.exceptions import TimeAxisWarning

#: Largest relative difference of a step from the median step, and of the
#: sample frequency from 1 / median step or 1 / mean step.
STEP_TOLERANCE = 1e-3

#: A step longer than this many median steps is a gap.
GAP_FACTOR = 1.5

#: ``estimate_sample_frequency`` rounds to this number of significant digits.
SAMPLE_FREQUENCY_DIGITS = 6


@dataclass(frozen=True)
class TimeAxisReport:
    """What ``describe_time_axis`` finds on a time axis.

    Attributes:
        median_step (float): The median step in seconds. NaN with fewer
            than 2 samples.
        mean_step (float): The mean of the steps that are not gaps, in
            seconds. NaN with fewer than 2 samples.
        gaps (list[tuple[float, float]]): For each gap, the time before the
            gap and the time missing in the gap (step minus median step),
            both in seconds.
        uneven_steps (int): The number of steps that differ from the median
            step by more than ``STEP_TOLERANCE`` and are not gaps.
        largest_step_error (float): The largest relative difference of a
            step that is not a gap from the median step.
    """

    median_step: float
    mean_step: float = float("nan")
    gaps: list[tuple[float, float]] = field(default_factory=list)
    uneven_steps: int = 0
    largest_step_error: float = 0.0

    @property
    def is_even(self) -> bool:
        """True when the time axis has no gap and no uneven step."""

        return not self.gaps and self.uneven_steps == 0


def describe_time_axis(time: ArrayLike, *, name: str = "the data") -> TimeAxisReport:
    """Return the median step, the gaps and the uneven steps of a time axis.

    Args:
        time (ArrayLike): The sample times in seconds.
        name (str): The name of the data, for the error message.

    Returns:
        TimeAxisReport: The median step, the gaps and the uneven steps.

    Raises:
        ValueError: If the times do not increase from sample to sample.
    """

    times = np.asarray(time, dtype=float)
    if times.size < 2:
        return TimeAxisReport(median_step=float("nan"), mean_step=float("nan"))
    steps = np.diff(times)
    if not np.all(steps > 0):
        first = int(np.flatnonzero(steps <= 0)[0])
        raise ValueError(
            f"The time axis of {name} does not increase from sample to sample: "
            f"sample {first + 1} at {times[first + 1]:.6f} s comes after "
            f"{times[first]:.6f} s."
        )
    median_step = float(np.median(steps))
    is_gap = steps > GAP_FACTOR * median_step
    error = np.abs(steps - median_step) / median_step
    error[is_gap] = 0.0
    return TimeAxisReport(
        median_step=median_step,
        mean_step=float(np.mean(steps[~is_gap])),
        gaps=[
            (float(times[i]), float(steps[i] - median_step))
            for i in np.flatnonzero(is_gap)
        ],
        uneven_steps=int(np.sum(error > STEP_TOLERANCE)),
        largest_step_error=float(np.max(error)),
    )


def estimate_sample_frequency(time: ArrayLike, *, name: str) -> float:
    """Return 1 / the mean step of a time axis, without the gaps.

    The mean step uses all steps up to ``GAP_FACTOR`` times the median step.
    The result is rounded to ``SAMPLE_FREQUENCY_DIGITS`` (6) significant
    digits: 20 Hz frame times give 20.0 Hz, and time stamps in whole
    microseconds of a 50.8626 Hz device give 50.8626 Hz.

    Args:
        time (ArrayLike): The sample times in seconds.
        name (str): The name of the data, for example the file name, for the
            error messages.

    Returns:
        float: The sample frequency in Hz.

    Raises:
        ValueError: If the time axis has fewer than 2 samples, or the times
            do not increase from sample to sample.
    """

    times = np.asarray(time, dtype=float)
    report = describe_time_axis(times, name=name)
    if np.isnan(report.median_step):
        raise ValueError(
            f"{name} has {times.size} sample(s). The sample frequency comes "
            "from the time axis, which needs at least 2 samples."
        )
    frequency = 1.0 / report.mean_step
    digits = SAMPLE_FREQUENCY_DIGITS - math.ceil(math.log10(frequency))
    return float(round(frequency, digits))


def check_loaded_time_axis(
    time: ArrayLike, sample_frequency: float, *, name: str
) -> TimeAxisReport:
    """Check the time axis and the sample frequency of data that was read.

    Args:
        time (ArrayLike): The sample times in seconds.
        sample_frequency (float): The sample frequency in Hz.
        name (str): The name of the data, for example the file name, for the
            messages.

    Returns:
        TimeAxisReport: What the check found.

    Raises:
        ValueError: If the times do not increase, or if the sample frequency
            differs by more than ``STEP_TOLERANCE`` from both 1 / median step
            and 1 / mean step (gaps left out).

    Warns:
        TimeAxisWarning: If the time axis has gaps, with the number of gaps and
            the first one. If steps are uneven, for example frames with a
            timing error in a Draeger file, with the number of uneven steps
            and the largest difference from the median step.
    """

    report = describe_time_axis(time, name=name)
    if np.isnan(report.median_step):
        return report
    median_frequency = 1.0 / report.median_step
    mean_frequency = 1.0 / report.mean_step
    if all(
        abs(sample_frequency - frequency) > STEP_TOLERANCE * frequency
        for frequency in (median_frequency, mean_frequency)
    ):
        raise ValueError(
            f"The sample frequency of {name} ({sample_frequency:.6g} Hz) does "
            f"not match its time axis: the median step gives "
            f"{median_frequency:.6g} Hz and the mean step "
            f"{mean_frequency:.6g} Hz. It differs from both by more than "
            f"{STEP_TOLERANCE:.1%}."
        )
    if report.gaps:
        warnings.warn(
            f"The time axis of {name} has {_gap_text(report)}. Filters and rate "
            "estimates treat the samples as evenly spaced; cut the recording "
            "around the gaps with slice_eit or eit.slice_recording.",
            TimeAxisWarning,
            stacklevel=3,
        )
    if report.uneven_steps:
        warnings.warn(
            f"The time axis of {name} is not even: {_uneven_text(report)}. "
            "Filters and rate estimates treat the samples as evenly spaced, so "
            "their results near these steps can be a little wrong.",
            TimeAxisWarning,
            stacklevel=3,
        )
    return report


def warn_for_uneven_time_axis(time: ArrayLike, *, function: str) -> None:
    """Warn once when the time axis has gaps or uneven steps.

    Args:
        time (ArrayLike): The sample times in seconds.
        function (str): Name of the calling function, for the message.

    Raises:
        ValueError: If the times do not increase.

    Warns:
        TimeAxisWarning: If the time axis has gaps or uneven steps.
    """

    report = describe_time_axis(time, name=f"the data of {function}")
    if report.is_even:
        return
    parts = []
    if report.gaps:
        parts.append(_gap_text(report))
    if report.uneven_steps:
        parts.append(_uneven_text(report))
    warnings.warn(
        f"{function}: the time axis has {' and '.join(parts)}. This step treats "
        "the samples as evenly spaced, so the result near these places can be "
        "wrong.",
        TimeAxisWarning,
        stacklevel=3,
    )


def _gap_text(report: TimeAxisReport) -> str:
    """Return the number of gaps, and the place and length of the first one."""

    after, length = report.gaps[0]
    first = f"{length:.3f} s after {after:.3f} s"
    if len(report.gaps) == 1:
        return f"a gap of {first}"
    return f"{len(report.gaps)} gaps (the first: {first})"


def _uneven_text(report: TimeAxisReport) -> str:
    """Return the number of uneven steps and the largest step error."""

    return (
        f"{report.uneven_steps} uneven steps (up to "
        f"{report.largest_step_error:.2%} from the median step)"
    )
