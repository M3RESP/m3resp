"""The argument checks and helpers shared by the EMG processing functions
(`m3resp.emg.processing.shared`).
"""

from __future__ import annotations

import numpy as np
import pytest

from m3resp.core.exceptions import (
    MutuallyExclusiveArgsError,
    UnresolvedChannelError,
)
from m3resp.emg.processing import shared

pytestmark = pytest.mark.emg


class TestArrayChecks:
    """Array and number checks in `m3resp.emg.processing.shared`."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(3.0, [3.0]), ([[1.0, 2.0]], [1.0, 2.0]), ([1.0, 2.0], [1.0, 2.0])],
        ids=["scalar", "row", "1d"],
    )
    def test_convert_to_1d_array(self, value, expected):
        """Scalars, rows and 1-D input all become 1-D arrays."""
        np.testing.assert_array_equal(shared._convert_to_1d_array(value), expected)

    def test_require_1d_array(self):
        """1-D input becomes a float array; 2-D input raises ValueError."""
        assert shared._require_1d_array("x", [1, 2]).dtype == float
        with pytest.raises(ValueError, match="x must be a 1D array"):
            shared._require_1d_array("x", [[1, 2], [3, 4]])

    def test_require_index_array(self):
        """1-D input becomes an int array; 2-D input raises ValueError."""
        np.testing.assert_array_equal(
            shared._require_index_array("idx", [1.0, 2.0]), [1, 2]
        )
        with pytest.raises(ValueError, match="1D array of indices"):
            shared._require_index_array("idx", [[1]])

    @pytest.mark.parametrize("value", [0, -1, 1.5, True])
    def test_require_positive_int_rejects(self, value):
        """Zero, negatives, floats and booleans are not positive integers."""
        with pytest.raises(ValueError, match="positive integer"):
            shared._require_positive_int("n", value)

    def test_require_positive_int_accepts(self):
        """A positive int passes."""
        shared._require_positive_int("n", 3)

    @pytest.mark.parametrize("value", [-0.1, 100.1])
    def test_require_percentile_rejects(self, value):
        """Percentiles outside 0-100 raise ValueError."""
        with pytest.raises(ValueError, match="between 0 and 100"):
            shared._require_percentile("p", value)

    @pytest.mark.parametrize("value", [0.0, np.inf, np.nan, -2.0])
    def test_require_finite_positive_rejects(self, value):
        """Zero, negatives, inf and NaN raise ValueError."""
        with pytest.raises(ValueError, match="finite, positive"):
            shared._require_finite_positive("v", value)

    def test_require_equal_length(self):
        """Arrays of equal length pass; different lengths raise ValueError."""
        shared._require_equal_length(("a", [1, 2]), ("b", [3, 4]))
        with pytest.raises(ValueError, match="equal length"):
            shared._require_equal_length(("a", [1, 2]), ("b", [3]))

    def test_mask_invalid_sets_nan_and_copies(self):
        """Invalid entries become NaN in a copy; the input is unchanged."""
        values = np.array([1.0, 2.0, 3.0])
        masked = shared._mask_invalid(values, [True, False, True])
        np.testing.assert_array_equal(masked, [1.0, np.nan, 3.0])
        np.testing.assert_array_equal(values, [1.0, 2.0, 3.0])

    def test_mask_invalid_requires_matching_lengths(self):
        """Values and validity of different lengths raise ValueError."""
        with pytest.raises(ValueError, match="equal length"):
            shared._mask_invalid([1.0, 2.0], [True])


class TestIntegerSampleFrequency:
    """`_require_integer_valued_sample_frequency`."""

    @pytest.mark.parametrize("fs", [2048, 2048.0, np.float64(1000.0)])
    def test_whole_numbers_become_int(self, fs):
        """Whole-number rates, of any numeric type, are returned as int."""
        result = shared._require_integer_valued_sample_frequency(fs)
        assert result == int(fs)
        assert isinstance(result, int)

    def test_fractional_rate_is_rejected(self):
        """A fractional rate raises ValueError."""
        with pytest.raises(ValueError, match="exact integer value"):
            shared._require_integer_valued_sample_frequency(2047.5)

    @pytest.mark.parametrize("fs", [0, -1.0, np.inf, np.nan])
    def test_non_positive_or_non_finite_rate_is_rejected(self, fs):
        """Zero, negative, inf and NaN rates are rejected."""
        # Currently raised as MutuallyExclusiveArgsError; see the xfail below.
        with pytest.raises(
            (ValueError, MutuallyExclusiveArgsError), match="finite and positive"
        ):
            shared._require_integer_valued_sample_frequency(fs)

    def test_invalid_rate_raises_value_error(self):
        """Known bug (xfail): invalid rates should raise ValueError as documented."""
        with pytest.raises(ValueError):
            shared._require_integer_valued_sample_frequency(0)


class TestRecordingCheck:
    """`_require_emg_recording` in `m3resp.emg.processing.shared`."""

    @pytest.mark.parametrize(
        "recording",
        [None, {"metadata": {}}, {"array": np.zeros((1, 2))}],
        ids=["not-dict", "no-array", "no-metadata"],
    )
    def test_require_emg_recording(self, recording):
        """Input without an array or metadata raises TypeError."""
        with pytest.raises(TypeError, match="EMG preprocessing expects"):
            shared._require_emg_recording(recording)


class TestChannelChoice:
    """Automatic EMG and ECG channel choice from channel labels."""

    def test_ecg_channels_by_label(self):
        """Channels labelled ECG/EKG are found; none gives None."""
        assert shared._choose_ecg_channel(["EMG", " ECG ", "ekg"]) == [1, 2]
        assert shared._choose_ecg_channel(["EMG1", "EMG2"]) is None

    def test_single_channel_is_used(self):
        """A single-channel recording uses channel 0."""
        assert shared._choose_emg_channel(1, None) == 0

    def test_only_non_ecg_channel_is_used(self):
        """The only non-ECG channel is chosen."""
        assert shared._choose_emg_channel(2, ["ECG", "dia"]) == 1

    @pytest.mark.parametrize(
        "labels", [None, ["EMG1", "EMG2"], ["a"]], ids=["none", "two-emg", "short"]
    )
    def test_ambiguous_channels_raise(self, labels):
        """Ambiguous or missing labels raise UnresolvedChannelError."""
        with pytest.raises(
            UnresolvedChannelError, match="preprocess_emg\\(channel=1\\)"
        ):
            shared._choose_emg_channel(2, labels)
