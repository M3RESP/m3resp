"""`m3resp.emg` re-exports every public function of its subpackages."""

from __future__ import annotations

import pytest

import m3resp.emg
import m3resp.emg.io
import m3resp.emg.processing


@pytest.mark.emg
def test_every_exported_name_resolves():
    for name in m3resp.emg.__all__:
        assert getattr(m3resp.emg, name) is not None, name


@pytest.mark.emg
def test_exports_the_processing_and_public_io_names():
    public_io = {n for n in m3resp.emg.io.__all__ if not n.startswith("_")}
    expected = set(m3resp.emg.processing.__all__) | public_io
    assert set(m3resp.emg.__all__) == expected


@pytest.mark.emg
def test_names_are_the_subpackage_objects():
    assert m3resp.emg.detect_breaths is m3resp.emg.processing.detect_breaths
    assert m3resp.emg.read_emg_file is m3resp.emg.io.read_emg_file


@pytest.mark.emg
def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = m3resp.emg.no_such_function
