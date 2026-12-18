"""A workflow that runs its steps once for each sequence of ``sync.read_sequences``.

The steps before the first step that gets the sequences run once, on the
whole recording; their outputs (here the rates) are inputs of the steps of
each sequence. Each sequence becomes a part of the session, and
``sync.sequence_table`` collects one table after all sequences.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from m3resp import M3Session, RecordingSequence
from m3resp.core.exceptions import WorkflowSpecError
from m3resp.synchronization import save_sequences
from m3resp.workflows.engine import run_workflow
from m3resp.workflows.lifecycle import CancellationToken, WorkflowExecutionError

SENTEC_FILE = (
    Path(__file__).parent / "data" / "sentec_healthy_volunteer_1b.zri"
).resolve()


@pytest.fixture(scope="module")
def first_time() -> float:
    session = M3Session()
    session.load_eit(SENTEC_FILE, vendor="sentec")
    return float(session.eit.pixel_impedance.time[0])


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
    save_sequences(_sequences(first_time, two_windows=True), path)

    result = run_workflow(_spec(path), session=M3Session())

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
    durations = [
        float(np.ptp(part.eit.pixel_impedance.time)) for part in session.parts.values()
    ]
    assert all(19.0 < duration < 20.0 for duration in durations)


def test_a_failing_step_names_the_sequence(tmp_path: Path, first_time: float) -> None:
    path = tmp_path / "sequences.yaml"
    sequences = _sequences(first_time)
    sequences[1] = dataclasses.replace(
        sequences[1], windows=((first_time + 500.0, first_time + 520.0),)
    )
    save_sequences(sequences, path)

    with pytest.raises(WorkflowExecutionError, match="sequence part 1"):
        run_workflow(_spec(path), session=M3Session())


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

    assert list(chosen["sequences"]) == ["part 2", "part 0"]
    with pytest.raises(ValueError, match=r"\['part 9'\] are not in"):
        read_sequences(file_path=str(path), names=["part 9"])


def test_cut_to_sequence_refuses_another_modality(first_time: float) -> None:
    from m3resp.workflows.steps.sync import cut_to_sequence

    session = M3Session()
    session.load_eit(SENTEC_FILE, vendor="sentec")
    sequence = dataclasses.replace(_sequences(first_time)[0], modalities=("emg",))

    with pytest.raises(ValueError, match="covers \\['emg'\\]"):
        cut_to_sequence(session.eit.pixel_impedance, sequence, session)


def test_steps_from_the_first_collect_step_on_run_after_the_sequences() -> None:
    from types import SimpleNamespace

    from m3resp.workflows.engine.execution import _split_after_sequences

    steps = [
        SimpleNamespace(id=name, operation_id=operation)
        for name, operation in (
            ("cut", "sync.cut_to_sequence"),
            ("save", "export.session_summary"),
            ("mdn", "eit.mdn_filter"),
            ("table", "sync.sequence_table"),
            ("global_impedance", "eit.global_impedance"),
        )
    ]

    sequence_steps, after_steps = _split_after_sequences(steps)

    assert [item.id for item in sequence_steps] == ["cut", "mdn"]
    assert [item.id for item in after_steps] == ["save", "table", "global_impedance"]


def test_an_export_of_a_value_of_each_sequence_is_refused(first_time: float) -> None:
    from types import SimpleNamespace

    from m3resp.workflows.engine.execution import _check_sequence_run

    tiv = SimpleNamespace(
        id="tiv",
        operation_id="eit.continuous_tiv",
        input_bindings={"signal": "global_impedance"},
        output_bindings={"result": "continuous_tiv_result"},
    )
    save = SimpleNamespace(
        id="save",
        operation_id="export.scalar_file",
        input_bindings={"value": "continuous_tiv_result"},
        output_bindings={},
    )
    sequences = {item.name: item for item in _sequences(first_time)}

    with pytest.raises(WorkflowSpecError, match="reads \\['continuous_tiv_result'\\]"):
        _check_sequence_run([tiv], [save], M3Session(), sequences)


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
