"""Shared rolling-window and envelope primitives.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from ReSurfEMG.

    Source:     https://github.com/resurfemg-org/ReSurfEMG
    Revision:   m3resp-integration (c63668689030e4581d5f985e7d09d3a8c01e7a77)
    Original:   resurfemg/preprocessing/envelope.py::full_rolling_rms,
                naive_rolling_rms, full_rolling_arv, rolling_rms_ci, rolling_arv_ci;
                resurfemg/helper_functions/math_operations.py::running_smoother
    Copyright:  Copyright (c) 2022 Netherlands eScience Center and
                University of Twente
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - `full_rolling_rms`/`full_rolling_arv` renamed to `rolling_rms`/`rolling_arv`.
    - Parameters renamed and reorganized as keyword-only arguments.

Portions of this module are derived from eitprocessing.

    Source:     https://github.com/EIT-ALIVE/eitprocessing
    Revision:   m3resp-integration (6d6da6a825a08201ad01c0a7b68f4de07d4501f3),
                version 1.8.7
    Original:   eitprocessing/features/moving_average.py::MovingAverage.apply
    Copyright:  Copyright (c) Netherlands eScience Center and Erasmus MC
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - Extracted from the `MovingAverage` class into the free function
      `moving_average`, taking its window size and padding as keyword-only
      arguments.
    - `rolling_envelope` below is independent M3RESP code, dispatching to the
      named envelope primitive.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
import pandas as pd

from m3resp.core.exceptions import OptionalDependencyError

if TYPE_CHECKING:
    from collections.abc import Callable

PaddingType = Literal[
    "constant",
    "edge",
    "linear_ramp",
    "maximum",
    "mean",
    "median",
    "minimum",
    "reflect",
    "symmetric",
    "wrap",
    "empty",
]


def moving_average(
    values: np.ndarray,
    *,
    window_size: int,
    window_function: Callable[[int], np.ndarray] | None = None,
    padding_type: PaddingType = "edge",
) -> np.ndarray:
    """Apply an EIT-style centered moving average with padded boundaries.

    Args:
        values (np.ndarray): Input data to apply the moving average to.
        window_size (int): The size in samples of the moving average window.
            Must be a positive integer. If the passed value is an even number,
            it will be converted to the next odd integer.
        window_function (Callable[[int], np.ndarray] | None): A function that generates
            the window weights. If None, a uniform window is used.
        padding_type (PaddingType): The type of padding to use at the boundaries.
            Defaults to "edge". See `np.pad` for available options.

    Returns:
        np.ndarray: The moving average of the input data.
    """
    data = np.asarray(values)
    window_size = _normalize_odd_window_size(window_size)
    if window_size > len(data):
        window_size = int((len(data) - 1) / 2) * 2 + 1

    if window_function is not None:
        weights = np.asarray(window_function(window_size))
        weights = weights / np.sum(weights)
    else:
        weights = np.ones(window_size) / window_size

    padding_length = (window_size - 1) // 2
    padded_data = np.pad(data, padding_length, mode=padding_type)
    return np.convolve(padded_data, weights, mode="valid")


def running_smoother(values: np.ndarray) -> np.ndarray:
    """Smooth the rectified signal with ReSurfEMG's running smoother.

    A moving average of the absolute values over a window of one tenth of
    the input length. The last window - 1 samples, which the average cannot
    reach, are filled with zeros, so the output has the input's length.

    Args:
        values (np.ndarray): Input data to smooth.

    Returns:
        np.ndarray: Smoothed, rectified data.

    """
    data = np.asarray(values)
    n_samples = len(data) // 10
    new_values = np.convolve(abs(data), np.ones(n_samples), "valid") / n_samples
    zeros = np.zeros(n_samples - 1)
    return np.hstack((new_values, zeros))


def rolling_rms(
    values: np.ndarray,
    *,
    window_length: int,
    center: bool = True,
    min_periods: int = 1,
) -> np.ndarray:
    """Compute the full rolling root-mean-square envelope.

    Args:
        values (np.ndarray): Input data to compute the RMS envelope for.
        window_length (int): The size in samples of the rolling window.
        center (bool): If True, the window is centered around each point. If False,
            the window is right-aligned. Defaults to True.
        min_periods (int): The minimum number of periods required to compute the rolling
            mean. Defaults to 1.

    Returns:
        np.ndarray: The rolling RMS envelope.
    """
    squared = pd.Series(np.power(values, 2))
    return np.asarray(
        np.sqrt(
            squared.rolling(
                window=window_length,
                min_periods=min_periods,
                center=center,
            ).mean()
        )
    )


def naive_rolling_rms(values: np.ndarray, *, window_length: int) -> np.ndarray:
    """Compute a cumulative-sum RMS envelope without edge padding.

    Args:
        values (np.ndarray): Input data to compute the RMS envelope for.
        window_length (int): The size in samples of the rolling window.

    Returns:
        np.ndarray: The rolling RMS envelope. Without padding it is
            `window_length` samples shorter than `values`.
    """
    cumulative = np.cumsum(np.abs(values) ** 2)
    return np.sqrt(
        (cumulative[window_length:] - cumulative[:-window_length]) / window_length
    )


def rolling_arv(
    values: np.ndarray,
    *,
    window_length: int,
    center: bool = True,
    min_periods: int = 1,
) -> np.ndarray:
    """Compute a rolling average rectified value envelope.

    Args:
        values (np.ndarray): Input data to compute the ARV envelope for.
        window_length (int): The size in samples of the rolling window.
        center (bool): If True, the window is centered around each point. If False,
            the window is right-aligned. Defaults to True.
        min_periods (int): The minimum number of periods required to compute the rolling
            mean. Defaults to 1.

    Returns:
        np.ndarray: The rolling ARV envelope.
    """
    absolute = pd.Series(np.abs(values))
    return np.asarray(
        absolute.rolling(
            window=window_length,
            min_periods=min_periods,
            center=center,
        ).mean()
    )


def rolling_median_absolute(
    values: np.ndarray,
    *,
    window_length: int,
    center: bool = True,
    min_periods: int = 1,
) -> np.ndarray:
    """Rolling median of the absolute signal (median absolute value envelope).

    The median ignores short spikes (for example heartbeat leftovers) that
    would pull an RMS or ARV envelope up, which is why the multidomain results use
    it. Near the start and end the window is shorter (``min_periods``).

    Args:
        values (np.ndarray): Input data to compute the envelope for.
        window_length (int): The size in samples of the rolling window.
        center (bool): If True, the window is centered around each point.
            Defaults to True.
        min_periods (int): The minimum number of samples needed in a window.
            Defaults to 1.

    Returns:
        np.ndarray: The rolling median absolute value envelope.
    """
    absolute = pd.Series(np.abs(values))
    return np.asarray(
        absolute.rolling(
            window=window_length,
            min_periods=min_periods,
            center=center,
        ).median()
    )


#: Envelope methods `rolling_envelope` dispatches over. RMS is the default
#: everywhere an EMG envelope is computed: it is the method respiratory-sEMG
#: literature specifies, and ARV differs from it by more than a constant
#: factor on real, bursty sEMG, so the two are not interchangeable. "median"
#: (median absolute value) resists short spikes such as heartbeat leftovers.
EnvelopeMethod = Literal["rms", "arv", "median"]
ENVELOPE_METHODS = get_args(EnvelopeMethod)


def rolling_envelope(
    values: np.ndarray,
    *,
    window_length: int,
    method: EnvelopeMethod = "rms",
    center: bool = True,
    min_periods: int = 1,
) -> np.ndarray:
    """Compute a rolling envelope by the named method (see `ENVELOPE_METHODS`).

    A single seam for "compute the envelope this way", so that every place
    that (re)computes an envelope - preprocessing and the post-ECG-removal
    recomputation - can be handed one method choice instead of each hard-coding
    its own.

    Args:
        values (np.ndarray): Input data to compute the envelope for.
        window_length (int): The size in samples of the rolling window.
        method (str): The envelope method to use: "rms", "arv" or "median".
            Defaults to "rms".
        center (bool): If True, the window is centered around each point. If False,
            the window is right-aligned. Defaults to True.
        min_periods (int): The minimum number of periods required to compute the rolling
            mean. Defaults to 1.

    Returns:
        np.ndarray: The rolling envelope computed using the specified method.
    """
    normalized = str(method).lower()
    if normalized not in ENVELOPE_METHODS:
        msg = f"method must be one of {ENVELOPE_METHODS}; got {method!r}."
        raise ValueError(msg)
    compute = {
        "rms": rolling_rms,
        "arv": rolling_arv,
        "median": rolling_median_absolute,
    }[normalized]
    return compute(
        values,
        window_length=window_length,
        center=center,
        min_periods=min_periods,
    )


def _t_interval(
    loc: np.ndarray, sem: np.ndarray, alpha: float, window_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Student-t interval around `loc`; zero-width where the standard error is 0.

    `scipy.stats.t.interval` returns NaN for a zero scale, which happens on
    every window of constant input (e.g. zero-filled ECG gates).
    """
    stats = _scipy_stats()
    flat = sem == 0
    lower, upper = stats.t.interval(
        1 - alpha,
        window_length - 1,
        loc=loc,
        scale=np.where(flat, 1.0, sem),
    )
    return np.where(flat, loc, lower), np.where(flat, loc, upper)


def rolling_rms_ci(
    values: np.ndarray,
    *,
    window_length: int,
    alpha: float = 0.05,
    center: bool = True,
    min_periods: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate rolling confidence intervals for RMS values.

    Args:
        values (np.ndarray): Input data to compute the RMS envelope for.
        window_length (int): The size in samples of the rolling window.
        alpha (float): Significance level for the confidence interval. Defaults to 0.05.
        center (bool): If True, the window is centered around each point. If False,
            the window is right-aligned. Defaults to True.
        min_periods (int): The minimum number of periods required to compute the rolling
            mean. Defaults to 1.

    Returns:
        tuple[np.ndarray, np.ndarray]: The lower and upper bounds of the confidence
            interval.
    """
    squared = pd.Series(np.power(values, 2))
    rolling_squared = squared.rolling(
        window=window_length, min_periods=min_periods, center=center
    )
    mean_square = np.asarray(rolling_squared.mean().to_numpy(dtype=float))
    sem = np.asarray(rolling_squared.sem().to_numpy(dtype=float))
    lower, upper = _t_interval(
        loc=mean_square,
        sem=sem,
        alpha=alpha,
        window_length=window_length,
    )
    return np.sqrt(np.clip(lower, 0, None)), np.sqrt(upper)


def rolling_arv_ci(
    values: np.ndarray,
    *,
    window_length: int,
    alpha: float = 0.05,
    center: bool = True,
    min_periods: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate rolling confidence intervals for ARV values.

    Args:
        values (np.ndarray): Input data to compute the ARV envelope for.
        window_length (int): The size in samples of the rolling window.
        alpha (float): Significance level for the confidence interval. Defaults to 0.05.
        center (bool): If True, the window is centered around each point. If False,
            the window is right-aligned. Defaults to True.
        min_periods (int): The minimum number of periods required to compute the rolling
            mean. Defaults to 1.

    Returns:
        tuple[np.ndarray, np.ndarray]: The lower and upper bounds of the confidence
            interval.
    """
    absolute = pd.Series(np.abs(values))
    absolute_rolling = absolute.rolling(
        window=window_length, min_periods=min_periods, center=center
    )
    arv = np.asarray(absolute_rolling.mean().to_numpy(dtype=float))
    sem = np.asarray(absolute_rolling.sem().to_numpy(dtype=float))
    lower, upper = _t_interval(arv, sem, alpha, window_length)
    return np.clip(lower, 0, None), upper


def _normalize_odd_window_size(window_size: int) -> int:
    if not isinstance(window_size, int):
        msg = "window_size must be an int"
        raise TypeError(msg)
    if window_size < 1:
        msg = "window_size must be positive"
        raise ValueError(msg)
    return window_size + 1 if window_size % 2 == 0 else window_size


def _scipy_stats():
    try:
        from scipy import stats
    except ImportError as exc:
        msg = (
            "Rolling confidence intervals require SciPy. Install `scipy` to "
            "use `m3resp.processing.windows` confidence interval helpers."
        )
        raise OptionalDependencyError(msg) from exc
    return stats


def compute_derivative(
    array: np.ndarray, fs: float, window_length_samples: int | None = None
) -> np.ndarray:
    """Calculate the first derivative of a signal.

    If window_length_samples is given, the signal is smoothed before derivative
    calculation.

    Args:
        array (numpy.ndarray): Signal to calculate the derivative over.
        fs (int): Sampling rate.
        window_length_samples (int, optional): Centralised averaging window
            length in samples.

    Returns:
        numpy.ndarray: The 1st derivative of the signal, length len(signal)-1.
    """
    if window_length_samples is not None:
        array_moving_average = (
            pd.Series(array)
            .rolling(window=window_length_samples, center=True)
            .mean()
            .to_numpy(dtype=float)
        )
        derivative = np.diff(array_moving_average) * fs
    else:
        derivative = np.diff(array) * fs
    return derivative
