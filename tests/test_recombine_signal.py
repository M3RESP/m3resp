"""Sample placement and source checks across modalities."""

from dataclasses import replace

import numpy as np
import pytest

from m3resp.data import Signal
from m3resp.processing.slicing import slice_by_index, slice_by_time
from m3resp.synchronization import recombine_signal


def _signal(modality="eit", shape=(2, 2)):
    return Signal(
        values=np.arange(10 * int(np.prod(shape))).reshape(10, *shape),
        time=12 + np.arange(10) / 10,
        sample_frequency=10,
        unit="AU",
        modality=modality,
        name="original",
    )


@pytest.mark.parametrize(
    ("modality", "shape"), [("eit", (2, 2)), ("emg", (3,)), ("ventilator", ())]
)
def test_restore_in_any_order(modality, shape):
    raw = _signal(modality, shape)
    raw.time[6] += 0.003
    a = slice_by_time(raw, start_time=None, end_time=12.45)
    b = slice_by_time(raw, start_time=12.45, end_time=None)
    b.values *= 2
    result = recombine_signal(raw, {"second": b, "first": a})
    np.testing.assert_array_equal(result.time, raw.time)
    np.testing.assert_array_equal(result.values[:5], raw.values[:5])
    np.testing.assert_array_equal(result.values[5:], 2 * raw.values[5:])
    assert not np.shares_memory(result.values, raw.values)
    assert not np.shares_memory(result.values, b.values)
    assert result.metadata["recombination"]["sections"][1]["start_index"] == 5


def test_nested_cuts_and_explicit_fill():
    raw = _signal()
    parent = slice_by_index(raw, start_index=1, end_index=9)
    child = slice_by_index(parent, start_index=2, end_index=5)
    child.values = child.values + 0.25
    with pytest.raises(ValueError, match="Uncovered"):
        recombine_signal(parent, [child])
    result = recombine_signal(parent, [child], fill=parent)
    assert result.metadata["recombination"]["filled_ranges"] == [(0, 2), (5, 8)]
    final = recombine_signal(raw, [result], fill=raw)
    expected = raw.values.astype(float)
    expected[3:6] += 0.25
    np.testing.assert_array_equal(final.values, expected)
    with pytest.raises(ValueError, match="overlap"):
        recombine_signal(raw, [parent, child], fill=raw)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unit", "mV"),
        ("sample_frequency", 20),
        ("category", "pressure"),
        ("channel", "other"),
        ("modality", "emg"),
        ("source", "other"),
        ("time", np.arange(10)),
        ("values", np.ones((10, 2))),
    ],
)
def test_incompatible_section(field, value):
    raw = _signal()
    with pytest.raises(ValueError, match="bad"):
        recombine_signal(raw, {"bad": replace(raw, **{field: value})})


def test_reject_foreign_channels_empty_sections_and_duplicate_times():
    raw = _signal()
    with pytest.raises(ValueError, match="different recording"):
        recombine_signal(raw, [_signal()])
    with pytest.raises(ValueError, match="nonempty"):
        recombine_signal(
            raw, [slice_by_index(raw, start_index=0, end_index=0, allow_empty=True)]
        )
    raw.time[1] = raw.time[0]
    with pytest.raises(ValueError, match="strictly increasing"):
        recombine_signal(raw, [raw])


def test_fill_requires_the_same_recording_and_full_coverage():
    raw = _signal()
    first = slice_by_index(raw, start_index=0, end_index=5)
    with pytest.raises(ValueError, match="different recording"):
        recombine_signal(raw, [first], fill=_signal())
    with pytest.raises(ValueError, match="whole reference"):
        recombine_signal(raw, [first], fill=first)
