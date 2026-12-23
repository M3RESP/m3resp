"""Changes of a workflow graph: steps, links, settings and the run order.

The ready-made workflows are the main test data. A change must give the
workflow that was asked for, and it must leave the data of all other steps
as they were or be refused.
"""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from m3resp.core.exceptions import (
    UnknownStepError,
    WorkflowEditError,
    WorkflowSpecError,
)
from m3resp.workflows import run_workflow
from m3resp.workflows.compiler import compile_workflow, validate_workflow
from m3resp.workflows.graph import WorkflowGraph, graph_to_spec, spec_to_graph
from m3resp.workflows.graph_edit import (
    add_step,
    changed_links,
    link,
    remove_steps,
    rename_step,
    set_parameters,
    set_workflow,
    unlink,
)
from m3resp.workflows.registry import get_step
from m3resp.workflows.spec import (
    SpecOutputsConfig,
    dump_spec,
    load_spec,
    spec_to_dict,
)
from m3resp.workflows.templates import template_files

TEMPLATES = sorted(template_files())
EMG_EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples/emg_full_preprocessing/emg-full.workflow.yaml"
)


def _template(template_id: str) -> WorkflowGraph:
    return spec_to_graph(load_spec(template_files()[template_id]))


def _graph(*steps: dict) -> WorkflowGraph:
    return spec_to_graph(load_spec({"schema_version": 1, "steps": list(steps)}))


def _ids(graph: WorkflowGraph) -> list[str]:
    return [node.id for node in graph.nodes]


def _step(graph: WorkflowGraph, step_id: str):
    return next(node for node in graph.nodes if node.id == step_id)


def _source(graph: WorkflowGraph, step_id: str, name: str) -> str | None:
    """Return the step that gives an input, or session data, its data."""

    return next(
        (
            edge.source_node
            for edge in graph.edges
            if (edge.target_node, edge.target_handle) == (step_id, name)
        ),
        None,
    )


def _data_sources(graph: WorkflowGraph) -> dict:
    """Return what each step reads, without data that collects entries."""

    return {
        (edge.target_node, edge.target_handle): (edge.source_node, edge.source_handle)
        for edge in graph.edges
        if edge.kind != "session" or edge.target_handle == "session.processed.emg"
    }


def _error_codes(graph: WorkflowGraph) -> list[str]:
    report = validate_workflow(graph_to_spec(graph))
    return [problem.code for problem in report.structural]


# --------------------------------------------------------------------------- #
# Whole workflows                                                             #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("template_id", TEMPLATES)
def test_a_workflow_built_in_any_order_equals_the_ready_made_one(template_id, seed):
    """Add all steps in a random order, then make the links along the data flow."""

    template = _template(template_id)
    rng = random.Random(seed)
    steps = rng.sample(template.nodes, len(template.nodes))
    built = replace(template, nodes=(), edges=())
    new_ids = {}
    for step in steps:
        before = set(_ids(built))
        built = add_step(built, step.operation_id)
        (new_ids[step.id],) = set(_ids(built)) - before

    wanted = [edge for edge in template.edges if edge.kind == "artifact"]
    linked = {(new_ids[edge.target_node], edge.target_handle) for edge in wanted}
    for edge in built.edges:
        if (
            edge.kind == "artifact"
            and (edge.target_node, edge.target_handle) not in linked
        ):
            built = unlink(built, edge.target_node, edge.target_handle)
    for edge in wanted:
        built = link(
            built,
            new_ids[edge.source_node],
            edge.source_handle,
            new_ids[edge.target_node],
            edge.target_handle,
        )

    expected = {
        (new_ids[target], name): (new_ids[source], output)
        for (target, name), (source, output) in _data_sources(template).items()
    }
    assert _data_sources(built) == expected
    assert _error_codes(built).count("duplicate_output") == 0


@pytest.mark.parametrize("template_id", TEMPLATES)
def test_a_second_copy_of_any_step_changes_no_other_step(template_id):
    template = _template(template_id)

    for step in template.nodes:
        edited = add_step(template, step.operation_id)

        assert len(edited.nodes) == len(template.nodes) + 1
        assert changed_links(template, edited) == [], step.id
        assert "duplicate_output" not in _error_codes(edited), step.id


# --------------------------------------------------------------------------- #
# add_step and remove_steps                                                   #
# --------------------------------------------------------------------------- #


def test_removed_baseline_step_comes_back_with_its_links():
    template = _template("multimodal")

    without = remove_steps(template, ["slopesum_baseline"])
    assert _source(without, "time_product", "baseline") is None
    assert "unproduced_context_key" in _error_codes(without)

    again = add_step(without, "emg.slopesum_baseline")
    assert _ids(again) == _ids(template)
    assert _data_sources(again) == _data_sources(template)


def test_second_baseline_gets_new_output_names():
    edited = add_step(_template("multimodal"), "emg.moving_baseline")

    new = _step(edited, "moving_baseline")
    assert new.outputs == {
        "baseline": "baseline_2",
        "baseline_signal": "baseline_signal_2",
    }
    assert _source(edited, "time_product", "baseline") == "slopesum_baseline"
    linked = link(edited, "moving_baseline", "baseline", "time_product", "baseline")
    assert _step(linked, "time_product").inputs == {"baseline": "baseline_2"}


def test_step_ids_stay_unique():
    graph = _graph({"id": "detect_breaths", "uses": "eit.detect_breaths"})

    graph = add_step(graph, "emg.detect_breaths")
    graph = add_step(graph, "emg.detect_breaths")

    assert set(_ids(graph)) == {
        "detect_breaths",
        "emg_detect_breaths",
        "emg_detect_breaths_2",
    }


def test_loader_goes_in_front_of_the_steps_that_wait_for_the_recording():
    graph = _graph({"id": "preprocess", "uses": "emg.preprocess"})

    assert _ids(add_step(graph, "emg.load")) == ["load", "preprocess"]


def test_slice_step_cuts_the_recording_for_the_steps_behind_it():
    template = _template("eit")

    edited = add_step(template, "eit.slice_recording")

    assert _ids(edited)[:2] == ["load", "slice_recording"]
    changes = changed_links(template, edited)
    assert {(c.before, c.after) for c in changes} == {("load", "slice_recording")}
    assert ("mdn_filter", "signal") in {(c.step_id, c.input) for c in changes}
    removed = remove_steps(edited, ["slice_recording"])
    assert _source(removed, "mdn_filter", "signal") == "load"
    assert graph_to_spec(removed) == graph_to_spec(template)


def test_new_filter_step_does_not_change_the_signal_of_the_breath_detection():
    template = _template("emg")

    edited = add_step(template, "emg.notch_filter")
    assert _source(edited, "detect_breaths", "session.processed.emg") == "envelope"

    with pytest.raises(WorkflowEditError, match="'detect_breaths' would read"):
        add_step(template, "emg.notch_filter", after="envelope")


def test_add_step_refuses_unknown_names():
    template = _template("eit")

    with pytest.raises(UnknownStepError):
        add_step(template, "eit.no_such_step")
    with pytest.raises(WorkflowEditError, match="no step 'nothing'"):
        add_step(template, "eit.eeli", after="nothing")
    with pytest.raises(WorkflowEditError, match="no step 'nothing'"):
        remove_steps(template, ["nothing"])


def test_workflow_without_steps_is_a_problem():
    empty = remove_steps(_template("eit"), _ids(_template("eit")))

    assert empty.nodes == ()
    assert _error_codes(empty) == ["empty_workflow"]
    with pytest.raises(WorkflowSpecError, match="has no steps"):
        compile_workflow(graph_to_spec(empty))


# --------------------------------------------------------------------------- #
# link and unlink                                                             #
# --------------------------------------------------------------------------- #


def test_link_to_a_later_step_moves_the_reader_and_the_steps_that_need_it():
    graph = _graph(
        {"id": "load", "uses": "eit.load"},
        {"id": "impedance", "uses": "eit.global_impedance", "in": {"signal": None}},
        {
            "id": "breaths",
            "uses": "eit.detect_breaths",
            "in": {"signal": "global_impedance"},
        },
        {"id": "rates", "uses": "eit.detect_rates", "in": {"signal": "raw_eit"}},
        {"id": "filter", "uses": "eit.mdn_filter", "in": {"signal": "raw_eit"}},
    )

    edited = link(graph, "filter", "filtered_eit", "impedance", "signal")

    assert _ids(edited) == ["load", "rates", "filter", "impedance", "breaths"]
    assert _source(edited, "impedance", "signal") == "filter"
    assert _source(edited, "breaths", "signal") == "impedance"


def test_link_refuses_data_that_does_not_fit():
    with pytest.raises(WorkflowEditError, match="does not fit") as error:
        link(
            _template("eit"), "load", "raw_eit", "normalize_breaths", "breath_intervals"
        )
    assert error.value.step_id == "normalize_breaths"


def test_link_refuses_a_circle():
    with pytest.raises(WorkflowEditError, match="needs the result of"):
        link(
            _template("emg"),
            "envelope",
            "processed_emg_with_envelope",
            "ecg_gating",
            "processed_emg",
        )


def test_link_refuses_data_that_a_step_in_between_replaces():
    sliced = add_step(_template("eit"), "eit.slice_recording")

    with pytest.raises(WorkflowEditError, match="Link from 'slice_recording'"):
        link(sliced, "load", "raw_eit", "mdn_filter", "signal")


def _emg_graph(*last_steps: dict) -> WorkflowGraph:
    """Return a workflow that loads and filters EMG, with these steps behind it."""

    return _graph(
        {"id": "load", "uses": "emg.load", "with": {"file_path": "a.poly5"}},
        {"id": "preprocess", "uses": "emg.preprocess"},
        *last_steps,
    )


def test_link_refuses_an_order_that_gives_a_step_other_session_data():
    graph = _emg_graph(
        {"id": "envelope", "uses": "emg.envelope"},
        {"id": "breaths", "uses": "emg.detect_breaths", "in": {"baseline": None}},
        {"id": "notch", "uses": "emg.notch_filter"},
        {
            "id": "baseline",
            "uses": "emg.moving_baseline",
            "in": {"processed_emg": "processed_emg_after_notch"},
        },
    )

    with pytest.raises(WorkflowEditError, match="must run after 'baseline'") as error:
        link(graph, "baseline", "baseline", "breaths", "baseline")
    assert "would read from 'notch' and no longer from 'envelope'" in str(error.value)
    assert error.value.step_id == "breaths"


def test_changed_links_lists_the_session_data_that_a_link_changes():
    graph = _emg_graph(
        {"id": "envelope", "uses": "emg.envelope"},
        {"id": "notch", "uses": "emg.notch_filter"},
        {"id": "breaths", "uses": "emg.detect_breaths", "in": {"baseline": None}},
    )

    edited = link(
        graph, "notch", "processed_emg_after_notch", "envelope", "processed_emg"
    )

    assert _ids(edited) == ["load", "preprocess", "notch", "envelope", "breaths"]
    changes = {(c.step_id, c.input): c for c in changed_links(graph, edited)}
    assert changes["breaths", "session.processed.emg"].as_dict() == {
        "step_id": "breaths",
        "input": "session.processed.emg",
        "before": "notch",
        "after": "envelope",
    }


@pytest.mark.parametrize(
    ("source", "output", "target", "name"),
    [
        ("load", "raw_eit", "mdn_filter", "session"),
        ("load", "raw_eit", "mdn_filter", "nothing"),
        ("load", "nothing", "mdn_filter", "signal"),
        ("nothing", "raw_eit", "mdn_filter", "signal"),
    ],
)
def test_link_refuses_unknown_names(source, output, target, name):
    with pytest.raises(WorkflowEditError):
        link(_template("eit"), source, output, target, name)


def test_unlinked_input_stays_without_data_in_a_saved_file(tmp_path):
    edited = unlink(_template("emg"), "detect_breaths", "baseline")

    assert _source(edited, "detect_breaths", "baseline") is None
    assert _error_codes(edited) == []
    path = dump_spec(graph_to_spec(edited), tmp_path / "saved.workflow.yaml")
    assert load_spec(path).steps == graph_to_spec(edited).steps
    step = next(
        s for s in compile_workflow(load_spec(path)).steps if s.id == "detect_breaths"
    )
    assert "baseline" not in step.input_bindings


def test_no_data_is_the_same_without_a_schema_version():
    content = spec_to_dict(
        graph_to_spec(unlink(_template("emg"), "detect_breaths", "baseline"))
    )
    del content["schema_version"]

    step = next(s for s in load_spec(content).steps if s.id == "detect_breaths")
    assert step.inputs == {"baseline": None}


def test_unlinked_required_input_is_a_problem_until_it_has_a_link_again():
    template = _template("emg")

    edited = unlink(template, "time_product", "baseline")
    assert _error_codes(edited) == ["missing_binding"]

    source = _source(template, "time_product", "baseline")
    again = link(edited, source, "baseline", "time_product", "baseline")
    assert graph_to_spec(again) == graph_to_spec(template)


def test_breath_detection_without_a_baseline_equals_a_workflow_without_one():
    """A baseline input without data gives the breaths of a run with no baseline step."""

    template = load_spec(EMG_EXAMPLE)
    graph = replace(spec_to_graph(template), outputs=SpecOutputsConfig())
    first_steps = ("load", "preprocess", "ecg_detect_peaks", "ecg_gating", "envelope")

    def breaths(baseline: str | None, *steps: str) -> list[tuple[float, float]]:
        kept = {*first_steps, *steps, "detect_breaths"}
        edited = remove_steps(graph, set(_ids(graph)) - kept)
        if baseline is None:
            edited = unlink(edited, "detect_breaths", "baseline")
        result = run_workflow(graph_to_spec(edited))
        return [
            (event.start_time, event.end_time)
            for event in result.value("emg_breath_events")
        ]

    without_step = breaths("default")
    assert len(without_step) > 0
    assert breaths(None, "moving_baseline") == without_step
    assert breaths("default", "moving_baseline") != without_step


# --------------------------------------------------------------------------- #
# Settings                                                                    #
# --------------------------------------------------------------------------- #


def test_set_and_reset_a_setting():
    template = _template("emg")

    edited = set_parameters(template, "envelope", {"window_seconds": 0.5})
    assert _step(edited, "envelope").parameters["window_seconds"] == 0.5
    assert _step(template, "envelope").parameters["window_seconds"] == 0.25

    edited = set_parameters(edited, "envelope", {}, reset=["window_seconds"])
    assert "window_seconds" not in _step(edited, "envelope").parameters


@pytest.mark.parametrize(
    ("step_id", "values"),
    [
        ("envelope", {"no_such_setting": 1}),
        ("envelope", {"window_seconds": "long"}),
        ("envelope", {"window_seconds": float("nan")}),
        ("envelope", {"window_seconds": float("inf")}),
        ("preprocess", {"high_pass_hz": -1}),
        ("envelope", {"method": "no_such_method"}),
        ("load", {"file_path": "@no_such_input"}),
        ("ecg_gating", {"gate_width_seconds": 0.1, "gate_width_samples": 100}),
    ],
)
def test_set_parameters_refuses_a_value_that_is_not_allowed(step_id, values):
    with pytest.raises(WorkflowEditError) as error:
        set_parameters(_template("emg"), step_id, values)
    assert error.value.step_id == step_id


def test_settings_that_exclude_each_other_can_change_places():
    graph = set_parameters(_template("emg"), "ecg_gating", {"gate_width_seconds": 0.1})

    with pytest.raises(WorkflowEditError, match="only one of the settings"):
        set_parameters(graph, "ecg_gating", {"gate_width_samples": 100})
    edited = set_parameters(
        graph, "ecg_gating", {"gate_width_samples": 100}, reset=["gate_width_seconds"]
    )

    parameters = _step(edited, "ecg_gating").parameters
    assert parameters["gate_width_samples"] == 100
    assert "gate_width_seconds" not in parameters


def test_a_setting_cannot_be_set_and_reset_in_one_change():
    with pytest.raises(WorkflowEditError, match="Choose one of the two"):
        set_parameters(
            _template("emg"),
            "envelope",
            {"window_seconds": 0.5},
            reset=["window_seconds"],
        )


def test_unknown_settings_and_inputs_of_a_file_can_be_removed():
    graph = _graph(
        {
            "id": "filter",
            "uses": "eit.mdn_filter",
            "in": {"nothing": "raw_eit"},
            "with": {"no_such_setting": 1},
        }
    )

    graph = set_parameters(graph, "filter", {}, reset=["no_such_setting"])
    graph = unlink(graph, "filter", "nothing")

    assert _step(graph, "filter").parameters == {}
    assert _step(graph, "filter").inputs == {}


def test_rename_a_step():
    edited = rename_step(_template("eit"), "load", " load_patient ")

    assert _ids(edited)[0] == "load_patient"
    assert _source(edited, "mdn_filter", "signal") == "load_patient"
    for new_id in ("mdn_filter", " ", "spec_input:x"):
        with pytest.raises(WorkflowEditError):
            rename_step(_template("eit"), "load", new_id)


def test_set_workflow_changes_only_the_given_parts(tmp_path):
    template = _template("eit")
    inputs = {**template.inputs, "eit_file": "/data/patient.bin"}

    edited = set_workflow(template, name="Patient 1", inputs=inputs, seed=3)

    assert (edited.name, edited.inputs, edited.execution.seed) == (
        "Patient 1",
        inputs,
        3,
    )
    assert edited.outputs == template.outputs
    assert edited.nodes == template.nodes
    assert set_workflow(edited, seed=None).execution.seed is None


@pytest.mark.parametrize(
    "changes",
    [
        {"name": " "},
        {"name": None},
        {"seed": 1.5},
        {"seed": "a"},
        {"inputs": None},
        {"outputs": SpecOutputsConfig(mode="no_such_mode")},
        {"inputs": {}},
        {"outputs": SpecOutputsConfig(mode="automatic")},
    ],
)
def test_set_workflow_refuses_settings_that_cannot_run(changes):
    with pytest.raises(WorkflowEditError):
        set_workflow(_template("eit"), **changes)


def test_new_workflow_input_cannot_have_the_name_of_an_output():
    template = _template("eit")

    with pytest.raises(WorkflowEditError, match="'raw_eit' is already the name"):
        set_workflow(template, inputs={**template.inputs, "raw_eit": 1})


def test_every_change_leaves_the_given_graph_as_it_was():
    template = _template("emg")
    copy = deepcopy(template.as_dict())

    add_step(template, "emg.notch_filter")
    link(template, "preprocess", "processed_emg", "envelope", "processed_emg")
    rename_step(template, "envelope", "smooth")
    set_workflow(template, name="Other", inputs={**template.inputs, "extra": 1})
    unlink(template, "detect_breaths", "baseline")
    set_parameters(template, "envelope", {"window_seconds": 0.5})
    remove_steps(template, ["envelope"])

    assert template.as_dict() == copy


def test_preprocessing_reads_the_raw_recording_of_the_session():
    assert get_step("emg.preprocess").session_reads == ("session.raw.emg",)
