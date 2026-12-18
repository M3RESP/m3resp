"""The example examples/peep_trial_sequences: one PEEP trial cut into sequences."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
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

    steps = results[:10]
    for row, peep in zip(steps, (20, 18, 16, 14, 12, 10, 8, 6, 4, 2), strict=True):
        assert row["peep"] == peep
        assert row["driving_pressure"] == pytest.approx(10.0, abs=0.1)
        assert row["eit_breaths"] >= 6


def test_the_compliance_is_highest_at_the_middle_peep(rows):
    results, _ = rows

    best = max(results[:10], key=lambda row: row["compliance"])

    assert best["sequence"] == "PEEP 12"


def test_ventral_pixels_lose_compliance_at_high_peep_and_dorsal_at_low_peep(rows):
    results, _ = rows
    by_name = {row["sequence"]: row for row in results[:10]}

    ventral = {name: row["ventral_pixel_compliance"] for name, row in by_name.items()}
    dorsal = {name: row["dorsal_pixel_compliance"] for name, row in by_name.items()}

    assert ventral["PEEP 20"] < ventral["PEEP 10"]
    assert dorsal["PEEP 2"] < dorsal["PEEP 12"]


def test_both_peep_12_periods_are_one_sequence_with_two_windows(rows):
    results, folder = rows
    sequences = read_sequences(folder / "peep_trial.sequences.yaml")

    repeated = results[-1]
    in_trial = next(row for row in results if row["sequence"] == "PEEP 12")

    assert sequences[repeated["sequence"]].windows == ((120.0, 150.0), (300.0, 330.0))
    assert repeated["window_breaths"] == [6, 6]
    assert repeated["eit_breaths"] == 12
    # The synthetic lung has the same state at PEEP 12 in and after the trial.
    assert repeated["window_mean_tiv"][1] == pytest.approx(
        repeated["window_mean_tiv"][0], rel=1e-6
    )
    assert repeated["mean_tiv"] == pytest.approx(in_trial["mean_tiv"], rel=1e-6)


def test_one_export_and_one_table_hold_every_part(rows):
    results, folder = rows

    parts = folder / "results" / "sequences"
    table = pd.read_csv(folder / "tiv_per_breath.csv")

    assert list(read_sequences(parts / "sequences.yaml")) == [
        row["sequence"] for row in results
    ]
    for row in results:
        assert (parts / row["sequence"] / "interval_data.csv").exists()
    breaths = table.groupby("sequence", sort=False).size()
    assert list(breaths.index) == [row["sequence"] for row in results]
    assert list(breaths) == [row["eit_breaths"] for row in results]


def test_filter_sections_then_compare_the_whole_recording(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE.parent))
    from whole_recording import compare

    means = compare(tmp_path)
    assert len(means) == 10
    assert means["compliance_mL_per_cmH2O"].idxmax() == "PEEP 12"
    table = pd.read_csv(tmp_path / "breaths.csv")
    assert len(table) == 74
    assert table.loc[table.sequence == "PEEP 12"].groupby("window").size().tolist() == [
        7,
        6,
    ]
    saved = pd.read_csv(tmp_path / "results" / "sequences" / "continuous_tivs.csv")
    assert saved["value"].tolist() == pytest.approx(table["value"].tolist())
