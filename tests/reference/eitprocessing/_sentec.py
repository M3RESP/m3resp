"""Read Sentec files with the sample frequency that the file states.

The m3resp Sentec reader takes the sample frequency from the time stamps
(50.8626 Hz for the test file). The golden files use the value that the file
states (50.86 Hz). ``sentec_with_stated_frequency`` makes ``read_sentec`` use
the stated value, so the processing results can be compared with the golden
files at full precision. ``tests/test_eit_sentec_reader.py`` checks the
sample frequency of the reader.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from m3resp.eit.io import sentec


@contextmanager
def sentec_with_stated_frequency() -> Iterator[None]:
    """Make ``read_sentec`` use the sample frequency that the file states."""

    estimate = sentec._sample_frequency

    def stated_frequency(time, stated, *, name):
        if stated is None:
            return estimate(time, None, name=name)
        return float(stated)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sentec, "_sample_frequency", stated_frequency)
        yield
