"""The example examples/peep_trial_sequences: one PEEP trial cut into ten sequences."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from m3resp.synchronization import read_sequences

EXAMPLE = (
    Path(__file__).parents[1]
    / "examples"
    / "peep_trial_sequences"
    / "peep_trial_sequences.py"
)


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("peep_trial_sequences", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rows(example, tmp_path_factory):
    folder = tmp_path_factory.mktemp("peep_trial")
    return example.main(folder), folder


def test_each_peep_step_is_one_sequence(rows):
    results, folder = rows

    sequences = read_sequences(folder / "peep_trial.sequences.yaml")

    assert [row["sequence"] for row in results] == list(sequences)
    assert next(iter(sequences)) == "PEEP 20"
    assert sequences["PEEP 18"].windows == ((30.0, 60.0),)


def test_each_sequence_holds_the_breaths_of_its_step(rows):
    results, _ = rows

    for row, peep in zip(results, (20, 18, 16, 14, 12, 10, 8, 6, 4, 2), strict=True):
        assert row["peep"] == peep
        assert row["driving_pressure"] == pytest.approx(10.0, abs=0.1)
        assert row["eit_breaths"] >= 6


def test_the_compliance_is_highest_at_the_middle_peep(rows):
    results, _ = rows

    best = max(results, key=lambda row: row["compliance"])

    assert best["sequence"] == "PEEP 12"


def test_ventral_pixels_lose_compliance_at_high_peep_and_dorsal_at_low_peep(rows):
    results, _ = rows
    by_name = {row["sequence"]: row for row in results}

    ventral = {name: row["ventral_pixel_compliance"] for name, row in by_name.items()}
    dorsal = {name: row["dorsal_pixel_compliance"] for name, row in by_name.items()}

    assert ventral["PEEP 20"] < ventral["PEEP 10"]
    assert dorsal["PEEP 2"] < dorsal["PEEP 12"]
