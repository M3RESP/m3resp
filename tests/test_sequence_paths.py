"""Small workflows using selections supplied by a caller."""

import numpy as np
import pytest

from m3resp import RecordingSequence
from m3resp.core.exceptions import WorkflowSpecError
from m3resp.data import Interval, IntervalData, Signal
from m3resp.workflows.engine import run_workflow
from m3resp.workflows.lifecycle import CancellationToken


def _sections(**bounds: tuple[float, float]) -> dict[str, RecordingSequence]:
    return {
        name: RecordingSequence(name, (window,), ("eit",), clock="own")
        for name, window in bounds.items()
    }


@pytest.fixture
def signal() -> Signal:
    return Signal(
        values=np.arange(20),
        time=np.arange(20.0),
        sample_frequency=1,
        unit="AU",
        modality="eit",
        name="raw",
    )


def _cut(signal: str, selection: str, output: str) -> dict:
    return {
        "id": output,
        "uses": "sync.cut_to_sequence",
        "in": {"signal": signal, "sequence": selection},
        "out": {"result": output},
    }


def _restore(reference: str, sections: str, output: str) -> dict:
    return {
        "id": output,
        "uses": "sync.recombine_signal",
        "in": {"reference": reference, "signals": sections},
        "out": {"result": output},
    }


def test_recombine_children_then_parents(signal: Signal) -> None:
    steps = [
        _cut("raw", "parents", "halves"),
        _cut("halves", "children", "quarters"),
        _restore("halves", "quarters", "restored_halves"),
        _restore("raw", "restored_halves", "restored"),
    ]
    context = {
        "raw": signal,
        "parents": _sections(a=(0, 10), b=(10, 20)),
        "children": _sections(c=(0, 5), d=(5, 10), e=(10, 15), f=(15, 20)),
    }
    result = run_workflow({"name": "nested", "steps": steps}, extra_context=context)
    assert result.compiled_workflow is not None
    assert [s.scope for s in result.compiled_workflow.steps] == [
        ("parents",),
        ("parents", "children"),
        ("parents",),
        (),
    ]
    restored = result.outputs["restored"]
    np.testing.assert_array_equal(restored.values, signal.values)
    np.testing.assert_array_equal(restored.time, signal.time)
    parents = restored.metadata["recombination"]["sections"]
    assert [[s["name"] for s in p["recombination"]["sections"]] for p in parents] == [
        ["c", "d"],
        ["e", "f"],
    ]
    assert set(result.session.parts["b"].parts) == {"e", "f"}


@pytest.mark.parametrize(
    ("end", "error"), [(10, "must each fit"), (15, "fits several")]
)
def test_child_requires_one_parent(signal: Signal, end: int, error: str) -> None:
    steps = [_cut("raw", "parents", "halves"), _cut("halves", "children", "pieces")]
    context = {
        "raw": signal,
        "parents": _sections(a=(0, end), b=(10, 20)),
        "children": _sections(child=(11, 13) if end == 15 else (9, 11)),
    }
    with pytest.raises(WorkflowSpecError, match=error):
        run_workflow({"name": "nested", "steps": steps}, extra_context=context)


def test_clip_context_interval_and_its_indices(signal: Signal) -> None:
    interval = Interval(
        "eit", 1, 18, name="setting", signal_name="raw", start_index=1, end_index=18
    )
    data = IntervalData(
        "setting",
        "eit",
        [interval],
        values=[5.0],
        unit="cmH2O",
        metadata={"partial": "cut"},
    )
    step = {
        "id": "select",
        "uses": "sync.cut_intervals",
        "in": {"signal": "raw", "intervals": "data", "sequence": "windows"},
    }
    result = run_workflow(
        {"name": "clip", "steps": [step]},
        extra_context={
            "raw": signal,
            "data": data,
            "windows": _sections(middle=(5, 15)),
        },
    )
    selection = result.outputs["result"]["middle"]
    (kept,) = selection.intervals
    assert (kept.start_time, kept.end_time) == (5, 15)
    assert (kept.start_index, kept.end_index) == (0, 10)
    assert selection.values == data.values and selection.unit == data.unit
    assert (interval.start_index, interval.end_index) == (1, 18)


def test_cancel_inside_second_window(signal: Signal) -> None:
    token = CancellationToken()

    def cancel(event):
        if event["event"] == "step_completed" and event.get("window") == 2:
            token.cancel()

    steps = [
        _cut("raw", "selection", "first"),
        _cut("first", "selection", "second"),
        _restore("raw", "second", "combined"),
    ]
    selection = RecordingSequence("trial", ((0, 10), (10, 20)), ("eit",), clock="own")
    result = run_workflow(
        {"name": "cancel", "steps": steps},
        extra_context={"raw": signal, "selection": selection},
        cancellation_token=token,
        event_sink=cancel,
    )
    assert result.status == "cancelled"
    assert len(result.window_sessions) == 1
    np.testing.assert_array_equal(result.outputs["second"].values, signal.values[:10])
    assert "combined" not in result.outputs
