"""Whole-recording calculations and analysis of individual sequences."""

from __future__ import annotations

import dataclasses
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from m3resp import M3Session, RecordingSequence
from m3resp.core.exceptions import WorkflowSpecError
from m3resp.synchronization import save_sequences
from m3resp.workflows.engine import run_workflow
from m3resp.workflows.lifecycle import CancellationToken, WorkflowExecutionError
from m3resp.workflows.registry import STEP_REGISTRY, register_step

SENTEC_FILE = (
    Path(__file__).parent / "data" / "sentec_healthy_volunteer_1b.zri"
).resolve()


@pytest.fixture(scope="module")
def recording_time() -> np.ndarray:
    recording = M3Session().load_eit(SENTEC_FILE, vendor="sentec")
    return np.asarray(recording.pixel_impedance.time)


@pytest.fixture(scope="module")
def first_time(recording_time: np.ndarray) -> float:
    return float(recording_time[0])


def _sequences(
    first_time: float, *, two_windows: bool = False
) -> list[RecordingSequence]:
    sequences = [
        RecordingSequence(
            name=f"part {k}",
            windows=((first_time + 20.0 * k, first_time + 20.0 * k + 20.0),),
            modalities=("eit",),
            clock="own",
        )
        for k in range(3)
    ]
    if two_windows:
        sequences[2] = dataclasses.replace(
            sequences[2],
            windows=(
                (first_time + 40.0, first_time + 55.0),
                (first_time + 60.0, first_time + 78.0),
            ),
        )
    return sequences


def _spec(sequence_file: Path, *, cut_signal: str = "raw_eit") -> dict:
    """Rates on the whole recording, then MDN, breaths and TIV for each sequence.

    With ``cut_signal="filtered_eit"`` the MDN filter runs once on the whole
    recording, and the filtered pixel impedance is cut.
    """

    whole_filter = cut_signal == "filtered_eit"
    filter_step = {
        "id": "mdn",
        "uses": "eit.mdn_filter",
        "in": {
            "signal": "raw_eit" if whole_filter else "part_eit",
            "respiratory_rate_hz": "whole_rr",
            "heart_rate_hz": "whole_hr",
        },
    }
    cut_step = {
        "id": "cut",
        "uses": "sync.cut_to_sequence",
        "in": {"signal": cut_signal, "sequence": "sequences"},
        "out": {"result": "part_eit"},
    }
    steps = [
        {
            "id": "load",
            "uses": "eit.load",
            "with": {"file_path": "@eit_file", "vendor": "sentec"},
        },
        {
            "id": "rates",
            "uses": "eit.detect_rates",
            "in": {"signal": "raw_eit"},
            "out": {"respiratory_rate_hz": "whole_rr", "heart_rate_hz": "whole_hr"},
        },
        {
            "id": "sequences",
            "uses": "sync.read_sequences",
            "with": {"file_path": "@sequence_file"},
        },
        *([filter_step, cut_step] if whole_filter else [cut_step, filter_step]),
        {
            "id": "global_impedance",
            "uses": "eit.global_impedance",
            "in": {"signal": "part_eit" if whole_filter else "filtered_eit"},
        },
        {
            "id": "breaths",
            "uses": "eit.detect_breaths",
            "in": {"signal": "global_impedance"},
        },
        {
            "id": "tiv",
            "uses": "eit.continuous_tiv",
            "in": {"signal": "global_impedance"},
        },
        {
            "id": "table",
            "uses": "sync.sequence_table",
            "with": {"name": "continuous_tivs"},
        },
    ]
    return {
        "schema_version": 1,
        "name": "sequence-loop",
        "inputs": {"eit_file": str(SENTEC_FILE), "sequence_file": str(sequence_file)},
        "steps": steps,
    }


@pytest.fixture
def sequence_file(tmp_path: Path, first_time: float) -> Path:
    path = tmp_path / "sequences.yaml"
    save_sequences(_sequences(first_time), path)
    return path


def test_each_sequence_becomes_a_part(sequence_file: Path) -> None:
    result = run_workflow(_spec(sequence_file), session=M3Session())

    session = result.context.session
    assert result.status == "succeeded"
    assert list(session.parts) == ["part 0", "part 1", "part 2"]
    for name, part in session.parts.items():
        assert part.parameters["sequence"]["name"] == name
        assert [item.name for item in part.interval_data] == ["continuous_tivs"]
    assert [item.action for item in session.provenance].count("add_part") == 3
    # No step of the sequences loaded or cut a recording, so the parts hold
    # no copy of the whole recording.
    assert all(part.eit is None for part in session.parts.values())


def test_the_rates_of_the_whole_recording_are_used_in_each_sequence(
    sequence_file: Path,
) -> None:
    result = run_workflow(_spec(sequence_file), session=M3Session())

    whole_hr = result.outputs["whole_hr"]
    assert isinstance(whole_hr, float)
    for part in result.context.session.parts.values():
        mdn = [
            step for step in part.processing_history if step.name == "eit.mdn_filter"
        ]
        assert len(mdn) == 1
        assert "whole_hr" in mdn[0].input_keys


def test_the_steps_before_the_sequences_run_once(sequence_file: Path) -> None:
    result = run_workflow(_spec(sequence_file), session=M3Session())

    runs = [(record.step_id, record.sequence) for record in result.step_records]
    assert runs[:3] == [("load", None), ("rates", None), ("sequences", None)]
    assert [name for step, name in runs if step == "tiv"] == [
        "part 0",
        "part 1",
        "part 2",
    ]
    assert runs[-1] == ("table", None)


def test_the_outputs_of_the_sequences_are_kept_by_name(sequence_file: Path) -> None:
    result = run_workflow(_spec(sequence_file), session=M3Session())

    assert sorted(result.outputs["part_eit"]) == ["part 0", "part 1", "part 2"]
    first_part = result.outputs["part_eit"]["part 0"]
    assert first_part.time[0] >= result.outputs["raw_eit"].time[0]
    assert first_part.time[-1] < result.outputs["raw_eit"].time[0] + 20.0


def test_the_table_has_one_row_per_breath_of_every_part(sequence_file: Path) -> None:
    result = run_workflow(_spec(sequence_file), session=M3Session())

    table = result.outputs["table"]
    session = result.context.session
    expected = [
        len(part.interval_data.for_name("continuous_tivs")[0].intervals)
        for part in session.parts.values()
    ]
    assert table.groupby("sequence", sort=False).size().tolist() == expected
    assert all(count >= 7 for count in expected)


def test_the_whole_recording_can_be_filtered_before_the_cut(
    sequence_file: Path,
) -> None:
    cut_first = run_workflow(_spec(sequence_file), session=M3Session())
    filter_first = run_workflow(
        _spec(sequence_file, cut_signal="filtered_eit"), session=M3Session()
    )

    # The filter ran once, on the whole recording.
    assert not isinstance(filter_first.outputs["filtered_eit"], dict)
    assert isinstance(cut_first.outputs["filtered_eit"], dict)
    counts_cut_first = [
        len(part.interval_data.for_name("continuous_tivs")[0].intervals)
        for part in cut_first.context.session.parts.values()
    ]
    counts_filter_first = [
        len(part.interval_data.for_name("continuous_tivs")[0].intervals)
        for part in filter_first.context.session.parts.values()
    ]
    assert sum(counts_filter_first) >= sum(counts_cut_first)


def test_a_sequence_with_two_windows_joins_its_windows(
    tmp_path: Path, first_time: float
) -> None:
    path = tmp_path / "sequences.yaml"
    sequences = _sequences(first_time, two_windows=True)
    save_sequences(sequences, path)

    result = run_workflow(_spec(path), session=M3Session())

    raw = result.outputs["raw_eit"]
    pixels = result.outputs["part_eit"]["part 2"]
    keep = np.logical_or.reduce(
        [(raw.time >= start) & (raw.time < end) for start, end in sequences[2].windows]
    )
    np.testing.assert_array_equal(pixels.time, raw.time[keep])
    np.testing.assert_array_equal(pixels.values, raw.values[keep])
    assert pixels.metadata["for_plots_only"] is True
    assert [
        record.window
        for record in result.step_records
        if record.sequence == "part 2" and record.step_id == "cut"
    ] == [1, 2]

    part = result.context.session.parts["part 2"]
    windows = {
        interval.metadata.get("window")
        for item in part.interval_data.for_name("continuous_tivs")
        for interval in item.intervals
    }
    assert windows == {1, 2}
    assert {
        record.window for record in result.step_records if record.sequence == "part 2"
    } == {1, 2}


def test_a_load_step_can_take_the_sequences(sequence_file: Path) -> None:
    spec = {
        "schema_version": 1,
        "name": "load-per-sequence",
        "inputs": {"eit_file": str(SENTEC_FILE), "sequence_file": str(sequence_file)},
        "steps": [
            {
                "id": "sequences",
                "uses": "sync.read_sequences",
                "with": {"file_path": "@sequence_file"},
            },
            {
                "id": "load",
                "uses": "eit.load",
                "in": {"sequence": "sequences"},
                "with": {"file_path": "@eit_file", "vendor": "sentec"},
            },
        ],
    }

    result = run_workflow(spec, session=M3Session())

    session = result.context.session
    assert list(session.parts) == ["part 0", "part 1", "part 2"]
    for part in session.parts.values():
        assert part.eit is not None
        assert 19.0 < np.ptp(part.eit.pixel_impedance.time) < 20.0


def test_a_failing_step_names_the_sequence(tmp_path: Path, first_time: float) -> None:
    path = tmp_path / "sequences.yaml"
    sequences = _sequences(first_time)
    sequences[1] = dataclasses.replace(
        sequences[1], windows=((first_time + 500.0, first_time + 520.0),)
    )
    save_sequences(sequences, path)

    with pytest.raises(WorkflowExecutionError, match="sequence part 1") as error:
        run_workflow(_spec(path), session=M3Session())

    assert error.value.step_id == "cut"
    assert error.value.step_records[-1].sequence == "part 1"


def test_a_cancelled_run_keeps_the_finished_sequences(sequence_file: Path) -> None:
    token = CancellationToken()
    seen: list[str] = []

    def sink(event: dict) -> None:
        if event.get("event") == "step_completed" and event.get("step_id") == "tiv":
            seen.append(event["sequence"])
            token.cancel()

    result = run_workflow(
        _spec(sequence_file),
        session=M3Session(),
        event_sink=sink,
        cancellation_token=token,
    )

    assert result.status == "cancelled"
    assert seen == ["part 0"]
    assert list(result.context.session.parts) == ["part 0"]
    assert "table" not in result.outputs


def test_read_sequences_takes_a_choice_of_names(
    tmp_path: Path, first_time: float
) -> None:
    from m3resp.workflows.steps.sync import read_sequences

    path = tmp_path / "sequences.yaml"
    save_sequences(_sequences(first_time), path)

    chosen = read_sequences(file_path=str(path), names=["part 2", "part 0"])

    assert chosen is not None
    assert list(chosen["sequences"]) == ["part 2", "part 0"]
    with pytest.raises(ValueError, match=r"\['part 9'\] are not in"):
        read_sequences(file_path=str(path), names=["part 9"])


def test_cut_to_sequence_refuses_another_modality(first_time: float) -> None:
    from m3resp.workflows.steps.sync import cut_to_sequence

    session = M3Session()
    recording = session.load_eit(SENTEC_FILE, vendor="sentec")
    sequence = dataclasses.replace(_sequences(first_time)[0], modalities=("emg",))

    with pytest.raises(ValueError, match="covers \\['emg'\\]"):
        cut_to_sequence(recording.pixel_impedance, sequence, session)


def test_an_export_of_a_value_of_each_sequence_is_refused(sequence_file: Path) -> None:
    spec = _spec(sequence_file)
    spec["steps"] = [
        step for step in spec["steps"] if step["id"] in {"load", "sequences", "cut"}
    ]
    spec["steps"].append(
        {
            "id": "rates",
            "uses": "eit.detect_rates",
            "in": {"signal": "part_eit"},
            "out": {"heart_rate_hz": "section_hr"},
        }
    )
    spec["steps"].append(
        {
            "id": "save",
            "uses": "export.scalar_file",
            "in": {"value": "section_hr"},
            "with": {"path": str(sequence_file.with_suffix(".txt"))},
        }
    )
    with pytest.raises(WorkflowSpecError, match="per-sequence"):
        run_workflow(spec)


def test_an_existing_part_with_the_name_of_a_sequence_stops_the_run(
    sequence_file: Path,
) -> None:
    session = M3Session()
    session.parts["part 1"] = M3Session()

    with pytest.raises(WorkflowSpecError, match="parts named \\['part 1'\\]"):
        run_workflow(_spec(sequence_file), session=session)

    session.allow_overwrite = True
    result = run_workflow(_spec(sequence_file), session=session)
    assert list(result.context.session.parts) == ["part 1", "part 0", "part 2"]


@pytest.mark.parametrize("after", ["sequences", "cut", "tiv", "table"])
def test_whole_recording_calculation_runs_once(sequence_file: Path, after: str) -> None:
    spec = _spec(sequence_file)
    steps = spec["steps"]
    position = next(i for i, step in enumerate(steps) if step["id"] == after)
    steps.insert(
        position + 1,
        {
            "id": "whole",
            "uses": "eit.global_impedance",
            "in": {"signal": "raw_eit"},
            "out": {"global_impedance": "whole_impedance"},
        },
    )

    result = run_workflow(spec)
    runs = [r.sequence for r in result.step_records if r.step_id == "whole"]
    assert runs == [None], "expected one whole-recording run"
    raw = result.outputs["raw_eit"]
    whole = result.outputs["whole_impedance"]
    np.testing.assert_array_equal(whole.time, raw.time)
    np.testing.assert_array_equal(whole.values, np.nansum(raw.values, axis=(1, 2)))


def test_whole_rates_measured_after_cut_feed_each_filter(sequence_file: Path) -> None:
    spec = _spec(sequence_file)
    steps = spec["steps"]
    rates = next(step for step in steps if step["id"] == "rates")
    steps.remove(rates)
    steps.insert(next(i for i, step in enumerate(steps) if step["id"] == "mdn"), rates)

    result = run_workflow(spec)
    runs = [r.sequence for r in result.step_records if r.step_id == "rates"]
    assert runs == [None], "expected one whole-recording run"
    expected = run_workflow(_spec(sequence_file))
    for key in ("whole_rr", "whole_hr"):
        assert result.outputs[key] == expected.outputs[key]
    for name, pixels in expected.outputs["filtered_eit"].items():
        np.testing.assert_array_equal(
            result.outputs["filtered_eit"][name].values, pixels.values
        )


def test_section_signals_can_be_used_again_after_a_table(sequence_file: Path) -> None:
    spec = _spec(sequence_file)
    spec["steps"].append(
        {
            "id": "reuse",
            "uses": "eit.global_impedance",
            "in": {"signal": "part_eit"},
            "out": {"global_impedance": "section_impedance"},
        }
    )

    result = run_workflow(spec)
    sections = result.outputs["part_eit"]
    assert [r.sequence for r in result.step_records if r.step_id == "reuse"] == list(
        sections
    )
    for name, pixels in sections.items():
        waveform = result.outputs["section_impedance"][name]
        np.testing.assert_array_equal(waveform.time, pixels.time)
        np.testing.assert_array_equal(
            waveform.values, np.nansum(pixels.values, axis=(1, 2))
        )


@pytest.mark.parametrize("source", ["raw_eit", "part_eit", "combined"])
def test_cut_again_on_the_original_halves_or_recombined_signal(
    tmp_path: Path, recording_time: np.ndarray, source: str
) -> None:
    time = recording_time
    first_time = float(time[0])
    middle = float(time[len(time) // 2])
    end = float(time[-1]) + 1.0

    def section(name: str, start: float, stop: float) -> RecordingSequence:
        return RecordingSequence(
            name=name, windows=((start, stop),), modalities=("eit",), clock="own"
        )

    halves = tmp_path / "halves.yaml"
    save_sequences(
        [section("first", first_time, middle), section("second", middle, end)], halves
    )
    smaller = [
        section("early", first_time + 2, first_time + 9),
        section("late", middle + 2, middle + 9),
    ]
    windows = tmp_path / "windows.yaml"
    save_sequences(smaller, windows)
    spec = _spec(halves)
    steps = {step["id"]: step for step in spec["steps"]}
    spec["steps"] = [steps[key] for key in ("load", "rates", "sequences", "cut")]
    if source == "combined":
        spec["steps"].extend(
            [
                steps["mdn"],
                {
                    "id": "combine",
                    "uses": "sync.recombine_signal",
                    "in": {"reference": "raw_eit", "signals": "filtered_eit"},
                    "out": {"result": "combined"},
                },
            ]
        )
    spec["steps"].extend(
        [
            {
                "id": "windows",
                "uses": "sync.read_sequences",
                "with": {"file_path": str(windows)},
                "out": {"sequences": "smaller"},
            },
            {
                "id": "recut",
                "uses": "sync.cut_to_sequence",
                "in": {"signal": source, "sequence": "smaller"},
                "out": {"result": "selected"},
            },
        ]
    )

    result = run_workflow(spec)
    assert sum(r.step_id == "recut" for r in result.step_records) == 2
    reference = result.outputs["combined" if source == "combined" else "raw_eit"]
    np.testing.assert_array_equal(reference.time, time)
    for parent, window in zip(("first", "second"), smaller, strict=True):
        selected = result.outputs["selected"]
        if source == "part_eit":
            selected = selected[parent]
        pixels = selected[window.name]
        start, stop = window.window
        keep = (time >= start) & (time < stop)
        np.testing.assert_array_equal(pixels.time, time[keep])
        np.testing.assert_array_equal(pixels.values, reference.values[keep])


def test_two_filters_then_whole_breaths_then_four_windows(
    tmp_path: Path, recording_time: np.ndarray
) -> None:
    from m3resp.eit.processing import find_breaths, global_impedance, mdn_filter
    from m3resp.processing.slicing import slice_by_index

    time = recording_time

    def selections(count: int) -> Path:
        boundaries = [float(time[i * len(time) // count]) for i in range(count)] + [
            float(time[-1]) + 1
        ]
        return save_sequences(
            [
                RecordingSequence(
                    name=f"set{count}-{i}",
                    windows=((start, end),),
                    modalities=("eit",),
                    clock="own",
                )
                for i, (start, end) in enumerate(pairwise(boundaries))
            ],
            tmp_path / f"set{count}.yaml",
        )

    spec = _spec(selections(2))
    steps = {s["id"]: s for s in spec["steps"]}
    steps["rates"]["in"] = {"signal": "part_eit"}
    steps["mdn"]["out"] = {"filtered_eit": "halves"}
    spec["steps"] = [
        steps["load"],
        steps["sequences"],
        steps["cut"],
        steps["rates"],
        steps["mdn"],
        {
            "id": "restore",
            "uses": "sync.recombine_signal",
            "in": {"reference": "raw_eit", "signals": "halves"},
            "out": {"result": "filtered_eit"},
        },
        steps["global_impedance"],
        steps["breaths"],
        {
            "id": "quarters",
            "uses": "sync.read_sequences",
            "with": {"file_path": str(selections(4))},
            "out": {"sequences": "quarters"},
        },
        {
            "id": "again",
            "uses": "sync.cut_to_sequence",
            "in": {"signal": "filtered_eit", "sequence": "quarters"},
            "out": {"result": "quarter_pixels"},
        },
        {
            "id": "select",
            "uses": "sync.cut_intervals",
            "in": {
                "intervals": "breath_intervals",
                "signal": "global_impedance",
                "sequence": "quarters",
            },
            "out": {"result": "quarter_breaths"},
        },
    ]
    run = run_workflow(spec)
    raw = run.outputs["raw_eit"]
    expected = []
    for i, name in enumerate(("set2-0", "set2-1")):
        half = slice_by_index(
            raw, start_index=i * len(time) // 2, end_index=(i + 1) * len(time) // 2
        )
        filtered = mdn_filter(
            half,
            respiratory_rate=run.outputs["whole_rr"][name],
            heart_rate=run.outputs["whole_hr"][name],
        )
        expected.append(filtered.values)
    pixels = run.outputs["filtered_eit"]
    direct = dataclasses.replace(raw, values=np.concatenate(expected))
    np.testing.assert_array_equal(pixels.time, time)
    np.testing.assert_array_equal(pixels.values, direct.values)
    np.testing.assert_array_equal(
        np.concatenate([s.values for s in run.outputs["quarter_pixels"].values()]),
        direct.values,
    )
    breaths = run.outputs["breath_intervals"].intervals
    assert len(breaths) == 36
    assert [(b.start_time, b.extremum_time, b.end_time) for b in breaths] == [
        (b.start_time, b.extremum_time, b.end_time)
        for b in find_breaths(global_impedance(direct))
    ]
    for name, piece in run.outputs["quarter_pixels"].items():
        for breath in run.outputs["quarter_breaths"][name].intervals:
            assert piece.time[breath.extremum_index] == breath.extremum_time
    assert [r.sequence for r in run.step_records if r.step_id == "breaths"] == [None]
    assert run.session.parts is run.session.sequence_results
    assert len(pixels.metadata["recombination"]["sections"]) == 2


def test_graph_and_compiler_distinguish_selections(sequence_file: Path):
    from m3resp.workflows.compiler import compile_workflow
    from m3resp.workflows.graph import spec_to_graph
    from m3resp.workflows.spec import load_spec

    spec = load_spec(_spec(sequence_file))
    graph = spec_to_graph(spec)
    compiled = compile_workflow(spec)
    assert [step.scope for step in compiled.steps] == [
        node.scope for node in graph.nodes
    ]
    assert {
        s.id: s.scope
        for s in compiled.steps
        if s.id in {"rates", "cut", "mdn", "table"}
    } == {"rates": (), "cut": ("sequences",), "mdn": ("sequences",), "table": ()}


def test_cannot_mix_independent_selections(sequence_file: Path):
    spec = _spec(sequence_file)
    steps = {s["id"]: s for s in spec["steps"]}
    steps["rates"]["in"] = {"signal": "other_pixels"}
    spec["steps"] = [
        steps["load"],
        steps["sequences"],
        steps["cut"],
        {**steps["sequences"], "id": "other", "out": {"sequences": "other"}},
        {
            **steps["cut"],
            "id": "another_cut",
            "in": {"signal": "raw_eit", "sequence": "other"},
            "out": {"result": "other_pixels"},
        },
        steps["rates"],
        steps["mdn"],
    ]
    with pytest.raises(WorkflowSpecError, match="mdn.*unrelated selections"):
        run_workflow(spec)


def test_computed_sequences_and_cancellation_before_recombination(first_time: float):
    from m3resp.workflows.registry import SEQUENCE_SET_ARTIFACT_TYPE, StepArtifact

    @register_step(
        "test.choose",
        output_artifacts=(
            StepArtifact(name="sections", artifact_type=SEQUENCE_SET_ARTIFACT_TYPE),
        ),
    )
    def choose():
        return {"sections": {s.name: s for s in _sequences(first_time)}}

    spec = {
        "name": "generated",
        "steps": [
            {
                "id": "load",
                "uses": "eit.load",
                "with": {"file_path": str(SENTEC_FILE), "vendor": "sentec"},
            },
            {"id": "choose", "uses": "test.choose"},
            {
                "id": "cut",
                "uses": "sync.cut_to_sequence",
                "in": {"signal": "raw_eit", "sequence": "sections"},
                "out": {"result": "pieces"},
            },
            {
                "id": "restore",
                "uses": "sync.recombine_signal",
                "in": {"reference": "raw_eit", "signals": "pieces", "fill": "raw_eit"},
            },
        ],
    }
    token = CancellationToken()

    def cancel(event):
        if event["event"] == "step_completed" and event.get("sequence") == "part 2":
            token.cancel()

    try:
        cancelled = run_workflow(spec, event_sink=cancel, cancellation_token=token)
        assert cancelled.status == "cancelled"
        assert len(cancelled.session.parts) == 3
        assert "result" not in cancelled.outputs
        run = run_workflow(spec)
        np.testing.assert_array_equal(
            run.outputs["result"].values, run.outputs["raw_eit"].values
        )
        assert (
            len(run.outputs["result"].metadata["recombination"]["filled_ranges"]) == 1
        )
    finally:
        STEP_REGISTRY.pop("test.choose")


def test_multiwindow_recombination_and_automatic_export(
    tmp_path: Path, recording_time: np.ndarray
):
    import json

    import yaml

    from m3resp.workflows.engine import run_spec

    time = recording_time
    a, b, c = (float(time[len(time) * k // 3]) for k in range(3))
    sections = [
        RecordingSequence(
            "outer", ((a, b), (c, float(time[-1]) + 1)), ("eit",), clock="own"
        ),
        RecordingSequence("middle", ((b, c),), ("eit",), clock="own"),
    ]
    path = save_sequences(sections, tmp_path / "outer.yaml")
    spec = _spec(path)
    steps = {step["id"]: step for step in spec["steps"]}
    spec["steps"] = [
        steps["load"],
        steps["sequences"],
        steps["cut"],
        {
            "id": "restore",
            "uses": "sync.recombine_signal",
            "in": {"reference": "raw_eit", "signals": "part_eit"},
            "out": {"result": "filtered_eit"},
        },
    ]
    output = tmp_path / "results"
    spec["outputs"] = {"dir": str(output), "mode": "automatic", "timestamped": False}
    file = tmp_path / "example.yaml"
    file.write_text(yaml.safe_dump(spec), encoding="utf-8")
    result = run_spec(file)
    restored = result.session.processed["eit"]["filtered_eit"]
    np.testing.assert_array_equal(restored.values, result.outputs["raw_eit"].values)
    assert [s["name"] for s in restored.metadata["recombination"]["sections"]] == [
        "outer [1]",
        "middle",
        "outer [2]",
    ]
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    cuts = [step for step in manifest["step_records"] if step["step_id"] == "cut"]
    assert [s["selection_path"] for s in cuts] == [["sequences"]] * 3
    assert (output / "sequences" / "outer" / "summary.json").is_file()
    assert len(result.session.parts) == 2


def test_cancel_before_final_per_section_calculations(sequence_file: Path):
    spec = _spec(sequence_file)
    steps = spec["steps"]
    rates = next(s for s in steps if s["id"] == "rates")
    steps.remove(rates)
    steps.insert(next(i for i, s in enumerate(steps) if s["id"] == "mdn"), rates)
    token = CancellationToken()

    def cancel(event):
        if event["event"] == "step_completed" and event.get("step_id") == "rates":
            token.cancel()

    result = run_workflow(spec, event_sink=cancel, cancellation_token=token)
    assert result.status == "cancelled"
    assert not result.session.parts
    assert "table" not in result.outputs


def test_identical_names_in_independent_sets_need_a_table_selection(
    tmp_path: Path, sequence_file: Path
):
    spec = _spec(sequence_file)
    spec["steps"].extend(
        [
            {
                "id": "second",
                "uses": "sync.read_sequences",
                "with": {"file_path": str(sequence_file)},
                "out": {"sequences": "repeat"},
            },
            {
                "id": "again",
                "uses": "sync.cut_to_sequence",
                "in": {"signal": "raw_eit", "sequence": "repeat"},
                "out": {"result": "other_pixels"},
            },
            {
                "id": "sum",
                "uses": "eit.global_impedance",
                "in": {"signal": "other_pixels"},
                "out": {"global_impedance": "other_waveform"},
            },
            {
                "id": "detect",
                "uses": "eit.detect_breaths",
                "in": {"signal": "other_waveform"},
                "out": {
                    "breath_intervals": "new_breaths",
                    "breath_detector": "new_detector",
                },
            },
            {
                "id": "more_tiv",
                "uses": "eit.continuous_tiv",
                "in": {
                    "signal": "other_waveform",
                    "breaths": "new_breaths",
                    "breath_detector": "new_detector",
                },
                "out": {"continuous_tiv_result": "other_tiv"},
            },
            {
                "id": "compare",
                "uses": "sync.sequence_table",
                "with": {"name": "continuous_tivs", "selection": "repeat"},
                "out": {"table": "second_table"},
            },
        ]
    )
    result = run_workflow(spec)
    with pytest.raises(ValueError, match="Several selections"):
        result.session.sequence_table("continuous_tivs")
    assert set(result.outputs["second_table"].sequence) == {
        f"repeat/part {i}" for i in range(3)
    }
    target = result.session.export_summary(tmp_path / "compare")
    assert (target / "sequences" / "repeat_continuous_tivs.csv").is_file()
    assert (target / "sequences" / "sequences_continuous_tivs.csv").is_file()
