"""Calls of 2 · Design: the steps of the engine and workflow graphs.

A graph that the service gives must come back to the same workflow: the
checks of the graph must give the same answer as the engine gives for the
workflow file.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from m3resp.gui.routes import workflows
from m3resp.workflows.registry import describe_steps
from m3resp.workflows.service import WorkflowService

pytest.importorskip("fastapi")

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "examples" / "multimodal_full" / "multimodal-full.workflow.yaml"


def _as_json(value):
    """Return ``value`` as the interface reads it: tuples become lists."""

    return json.loads(json.dumps(value))


@pytest.fixture
def graph(client):
    """The graph of the full multimodal example, as the service gives it."""

    answer = client.post("/api/graph/import", json={"path": str(EXAMPLE)})
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_capabilities_list_every_step_of_the_engine(client):
    answer = client.get("/api/capabilities")

    assert answer.status_code == 200
    names = [step["name"] for step in answer.json()]
    assert names == [step.name for step in describe_steps()]
    assert answer.json() == _as_json(WorkflowService().list_capabilities())


def test_capabilities_with_a_prefix(client):
    answer = client.get("/api/capabilities", params={"prefix": "eit."})

    names = [step["name"] for step in answer.json()]
    assert names
    assert all(name.startswith("eit.") for name in names)


def test_one_capability(client):
    answer = client.get("/api/capabilities/eit.load")

    assert answer.status_code == 200
    assert answer.json() == _as_json(WorkflowService().describe_capability("eit.load"))


def test_unknown_capability_is_not_found(client):
    answer = client.get("/api/capabilities/eit.no_such_step")

    assert answer.status_code == 404
    assert answer.json()["code"] == "unknown_step"
    assert "eit.no_such_step" in answer.json()["message"]


def test_artifact_type_rules(client):
    answer = client.get("/api/artifact-types")

    assert answer.status_code == 200
    rules = answer.json()
    assert rules["any_type"] == "any"
    assert "eit_pixel_signal" in rules["accepted"]["signal"]
    assert "breath_event_list" in rules["accepted"]["breaths"]


def test_calls_need_the_access_key(client):
    client.headers.clear()

    assert client.get("/api/capabilities").status_code == 401
    answer = client.post("/api/graph/import", json={"path": str(EXAMPLE)})
    assert answer.status_code == 401
    assert client.post("/api/graph/edit", json={}).status_code == 401


def test_import_gives_every_step_and_link(graph):
    assert len(graph["nodes"]) == 48
    assert [node["position"] for node in graph["nodes"]] == list(range(48))
    assert graph["nodes"][0]["operation_id"] == "eit.load"
    assert graph["root"] == str(EXAMPLE.parent)
    # Relative paths stay as the file writes them.
    assert graph["inputs"]["eit_file"].startswith("../../tests/data/")
    kinds = {edge["kind"] for edge in graph["edges"]}
    assert kinds == {"artifact", "session"}
    node_ids = {node["id"] for node in graph["nodes"]}
    for edge in graph["edges"]:
        assert edge["source_node"] in node_ids
        assert edge["target_node"] in node_ids


@pytest.mark.parametrize("name", ["none.workflow.yaml", ""], ids=["missing", "folder"])
def test_import_of_a_missing_file(client, tmp_path, name):
    answer = client.post("/api/graph/import", json={"path": str(tmp_path / name)})

    assert answer.status_code == 404
    assert answer.json()["code"] == "file_not_found"


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs file permissions that apply to the user",
)
def test_import_of_a_file_without_read_permission(client, tmp_path):
    path = tmp_path / "locked.workflow.yaml"
    path.write_text("schema_version: 1\n", encoding="utf-8")
    path.chmod(0)
    try:
        answer = client.post("/api/graph/import", json={"path": str(path)})
    finally:
        path.chmod(0o600)

    assert answer.status_code == 400
    assert answer.json()["code"] == "file_unreadable"


def test_import_of_a_file_that_is_too_large(client, tmp_path, monkeypatch):
    monkeypatch.setattr(workflows, "MAX_WORKFLOW_FILE_BYTES", 100)
    path = tmp_path / "recording.workflow.yaml"
    path.write_text("#" * 101, encoding="utf-8")

    answer = client.post("/api/graph/import", json={"path": str(path)})

    assert answer.status_code == 400
    assert answer.json()["code"] == "invalid_workflow"


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("steps: [unclosed", "invalid_workflow"),
        ("- a list\n- of items\n", "invalid_workflow"),
        (
            "schema_version: 1\nname: x\nsteps:\n  - uses: eit.no_such_step\n",
            "unknown_step",
        ),
    ],
    ids=["not yaml", "not a mapping", "unknown step"],
)
def test_import_of_a_file_that_is_not_a_workflow(client, tmp_path, text, code):
    path = tmp_path / "bad.workflow.yaml"
    path.write_text(text, encoding="utf-8")

    answer = client.post("/api/graph/import", json={"path": str(path)})

    assert answer.status_code == 400
    assert answer.json()["code"] == code


def test_import_of_a_binary_file(client, tmp_path):
    path = tmp_path / "recording.bin"
    path.write_bytes(bytes(range(256)))

    answer = client.post("/api/graph/import", json={"path": str(path)})

    assert answer.status_code == 400
    assert answer.json()["code"] == "invalid_workflow"


def test_validate_gives_the_answer_of_the_workflow_file(client, graph):
    answer = client.post(
        "/api/graph/validate", json={"graph": graph, "readiness": True}
    )

    assert answer.status_code == 200, answer.text
    expected = WorkflowService().validate_workflow(EXAMPLE, readiness=True)
    assert answer.json() == _as_json(expected)
    assert answer.json()["is_valid"] is True


def test_validate_names_the_step_of_a_problem(client, graph):
    changed = copy.deepcopy(graph)
    step = changed["nodes"][5]
    capability = client.get(f"/api/capabilities/{step['operation_id']}").json()
    first_input = next(
        artifact["name"]
        for artifact in capability["input_artifacts"]
        if artifact["artifact_type"] != "m3session"
    )
    step["inputs"][first_input] = "no_step_writes_this"

    answer = client.post("/api/graph/validate", json={"graph": changed})

    assert answer.status_code == 200
    report = answer.json()
    assert report["is_valid"] is False
    assert step["id"] in {problem["step_id"] for problem in report["structural"]}
    assert report["readiness"] == []


def test_compile_gives_the_plan_of_the_workflow_file(client, graph):
    answer = client.post("/api/graph/compile", json={"graph": graph})

    assert answer.status_code == 200, answer.text
    assert answer.json() == _as_json(WorkflowService().compile_workflow(EXAMPLE))


def test_compile_keeps_the_place_of_the_nodes(client, graph):
    changed = copy.deepcopy(graph)
    for index, node in enumerate(changed["nodes"]):
        node["ui"] = {"x": 10.5 * index, "y": 20}

    answer = client.post("/api/graph/compile", json={"graph": changed})

    assert answer.status_code == 200
    assert answer.json() == _as_json(WorkflowService().compile_workflow(EXAMPLE))


def test_compile_of_a_graph_without_steps(client, graph):
    empty = {**graph, "nodes": [], "edges": []}

    answer = client.post("/api/graph/compile", json={"graph": empty})

    assert answer.status_code == 400
    assert answer.json()["code"] == "invalid_workflow"


def test_graph_with_an_unknown_field_is_refused(client, graph):
    changed = copy.deepcopy(graph)
    changed["nodes"][0]["colour"] = "red"

    answer = client.post("/api/graph/validate", json={"graph": changed})

    assert answer.status_code == 422
    assert answer.json()["code"] == "invalid_request"


def test_an_unknown_step_is_a_problem_for_validate_and_an_error_for_compile(
    client, graph
):
    changed = copy.deepcopy(graph)
    changed["nodes"][0]["operation_id"] = "eit.no_such_step"
    step_id = changed["nodes"][0]["id"]

    checked = client.post("/api/graph/validate", json={"graph": changed})
    compiled = client.post("/api/graph/compile", json={"graph": changed})

    assert checked.status_code == 200
    assert checked.json()["is_valid"] is False
    assert step_id in {item["step_id"] for item in checked.json()["structural"]}
    assert compiled.status_code == 400
    assert compiled.json()["code"] == "unknown_step"


def test_workflow_templates_list_the_ready_made_workflows(client):
    answer = client.get("/api/workflows/templates")

    assert answer.status_code == 200
    templates = {template["id"]: template for template in answer.json()}
    assert list(templates) == ["eit", "emg", "multimodal"]
    assert templates["eit"]["modalities"] == ["eit"]
    assert templates["emg"]["modalities"] == ["emg", "ventilator"]
    assert templates["multimodal"]["modalities"] == ["eit", "emg", "ventilator"]
    assert templates["multimodal"]["name"] == "multimodal-full"
    assert templates["multimodal"]["step_count"] == 48
    assert all(template["description"] for template in templates.values())


def test_open_workflow_template_reads_paths_in_the_data_folder(client, data_dir):
    answer = client.get("/api/workflows/templates/eit")

    assert answer.status_code == 200, answer.text
    graph = answer.json()
    assert Path(graph["root"]) == data_dir.resolve()
    assert Path(graph["outputs"]["dir"]) == data_dir.resolve() / "results" / "eit-full"
    assert graph["inputs"] == {"eit_file": None, "eit_vendor": None}
    multimodal = client.get("/api/workflows/templates/multimodal").json()
    assert multimodal["inputs"]["clock_offsets"] == {
        "eit": 0.0,
        "emg": 0.0,
        "vent": 0.0,
    }
    assert len(graph["nodes"]) == 14


def test_opened_workflow_template_passes_the_check(client):
    for template_id in ("eit", "emg", "multimodal"):
        graph = client.get(f"/api/workflows/templates/{template_id}").json()

        answer = client.post("/api/graph/validate", json={"graph": graph})

        assert answer.status_code == 200, template_id
        assert answer.json()["is_valid"] is True, template_id
        assert answer.json()["structural"] == [], template_id


def test_unknown_workflow_template_is_not_found(client):
    answer = client.get("/api/workflows/templates/no_such_workflow")

    assert answer.status_code == 404
    assert answer.json()["code"] == "unknown_template"
    assert "no_such_workflow" in answer.json()["message"]


def test_workflow_templates_need_the_access_key(client):
    for path in ("/api/workflows/templates", "/api/workflows/templates/eit"):
        answer = client.get(path, headers={"X-M3Resp-Token": "wrong"})
        assert answer.status_code == 401, path


# --------------------------------------------------------------------------- #
# Changes of a graph                                                          #
# --------------------------------------------------------------------------- #


def _edit(client, graph, **edit):
    return client.post("/api/graph/edit", json={"graph": graph, "edit": edit})


def test_edit_builds_a_workflow_from_an_empty_canvas(client, graph):
    empty = {**graph, "nodes": [], "edges": [], "inputs": {}}

    answer = _edit(
        client, empty, kind="add_step", operation_id="eit.load", ui={"x": 5, "y": 7}
    )
    assert answer.status_code == 200, answer.text
    first = answer.json()
    assert first["new_step_id"] == "load"
    assert first["graph"]["nodes"][0]["ui"] == {"x": 5, "y": 7}
    codes = {problem["code"] for problem in first["validation"]["structural"]}
    assert codes == {"missing_required_parameter"}

    second = _edit(
        client, first["graph"], kind="add_step", operation_id="eit.mdn_filter"
    ).json()
    linked = _edit(
        client,
        second["graph"],
        kind="link",
        source="load",
        output="raw_eit",
        target=second["new_step_id"],
        input="signal",
    ).json()
    assert linked["changed_links"] == [
        {"step_id": "mdn_filter", "input": "signal", "before": None, "after": "load"}
    ]


def test_edit_that_removes_all_steps_reports_an_empty_workflow(client, graph):
    ids = [node["id"] for node in graph["nodes"]]

    answer = _edit(client, graph, kind="remove_steps", step_ids=ids)

    assert answer.status_code == 200, answer.text
    assert answer.json()["graph"]["nodes"] == []
    assert answer.json()["validation"]["is_valid"] is False


def test_edit_of_links_settings_and_names(client, graph):
    unlinked = _edit(
        client, graph, kind="unlink", target="detect_breaths_emg", input="baseline"
    ).json()
    step = next(
        node
        for node in unlinked["graph"]["nodes"]
        if node["id"] == "detect_breaths_emg"
    )
    assert step["inputs"]["baseline"] is None
    assert unlinked["validation"]["is_valid"] is True

    changed = _edit(
        client,
        unlinked["graph"],
        kind="set_parameters",
        step_id="envelope",
        values={"window_seconds": 0.5},
        reset=["method"],
    ).json()
    renamed = _edit(
        client, changed["graph"], kind="rename_step", step_id="envelope", new_id="rms"
    ).json()
    step = next(node for node in renamed["graph"]["nodes"] if node["id"] == "rms")
    assert step["parameters"] == {"window_seconds": 0.5}
    assert renamed["changed_links"] == []


def test_edit_of_the_workflow_settings(client, graph):
    outputs = {**graph["outputs"], "dir": "my_results", "figures": False}

    answer = _edit(
        client,
        graph,
        kind="set_workflow",
        name="Patient 1",
        execution={"error_policy": "fail_fast", "seed": 4},
        outputs=outputs,
    )

    assert answer.status_code == 200, answer.text
    changed = answer.json()["graph"]
    assert changed["name"] == "Patient 1"
    assert changed["execution"]["seed"] == 4
    assert changed["outputs"]["dir"] == str(Path(graph["root"]) / "my_results")
    assert changed["inputs"] == graph["inputs"]
    assert changed["experiment"] == graph["experiment"]


def test_refused_edit_names_the_step(client, graph):
    answer = _edit(
        client,
        graph,
        kind="link",
        source="load_eit",
        output="raw_eit",
        target="time_product",
        input="baseline",
    )

    assert answer.status_code == 409
    assert answer.json()["code"] == "edit_refused"
    assert answer.json()["step_id"] == "time_product"
    assert "does not fit" in answer.json()["message"]


def test_edit_of_an_unknown_kind_is_not_valid(client, graph):
    assert _edit(client, graph, kind="explode").status_code == 422


def test_edit_keeps_everything_that_it_does_not_change(client, graph):
    """Places, notes, inputs without data and relative paths come back as sent."""

    graph["metadata"] = {**graph["metadata"], "author": "A. Researcher"}
    graph["nodes"][0]["ui"] = {"x": 1.5, "y": -2}
    sent = _edit(
        client, graph, kind="unlink", target="detect_breaths_emg", input="baseline"
    ).json()["graph"]

    answer = _edit(client, sent, kind="set_workflow")
    assert answer.status_code == 200, answer.text
    assert answer.json()["graph"] == sent

    settings = {
        "description": "One patient",
        "inputs": {**sent["inputs"], "extra": 1},
        "experiment": {**sent["experiment"], "subject_id": "P01"},
    }
    changed = _edit(client, sent, kind="set_workflow", **settings).json()["graph"]
    assert changed == {**sent, **settings}


def test_edit_adds_a_step_after_a_chosen_step_and_removes_it_again(client, graph):
    added = _edit(
        client, graph, kind="add_step", operation_id="eit.eeli", after="load_eit"
    ).json()
    order = [node["id"] for node in added["graph"]["nodes"]]
    assert order.index(added["new_step_id"]) == order.index("load_eit") + 1

    removed = _edit(
        client, added["graph"], kind="remove_steps", step_ids=[added["new_step_id"]]
    ).json()
    assert removed["graph"] == graph


def test_edit_with_an_unknown_step_type(client, graph):
    answer = _edit(client, graph, kind="add_step", operation_id="eit.no_such_step")

    assert answer.status_code == 400
    assert answer.json()["code"] == "unknown_step"


@pytest.mark.parametrize("name", ["~no_such_user/results", "a\0b"])
def test_a_folder_name_that_cannot_exist_is_refused(client, graph, name):
    bad_root = {**graph, "root": name}
    bad_outputs = {**graph["outputs"], "dir": name}

    answers = [
        _edit(client, graph, kind="set_workflow", outputs=bad_outputs),
        _edit(client, bad_root, kind="set_workflow"),
        client.post("/api/graph/validate", json={"graph": bad_root}),
        client.post("/api/graph/compile", json={"graph": bad_root}),
        client.post("/api/graph/import", json={"path": name}),
    ]

    assert {(a.status_code, a.json()["code"]) for a in answers} == {
        (400, "invalid_path")
    }


def test_edit_refuses_text_that_cannot_be_saved(client, graph):
    edit = {"kind": "rename_step", "step_id": "envelope", "new_id": "\ud800"}

    answer = client.post(
        "/api/graph/edit",
        content=json.dumps({"graph": graph, "edit": edit}),
        headers={"Content-Type": "application/json"},
    )

    assert answer.status_code == 422
    assert answer.json()["code"] == "invalid_request"


def test_settings_of_an_empty_canvas_are_checked(client, graph):
    outputs = {**graph["outputs"], "mode": "automatic", "dir": None}
    empty = {**graph, "nodes": [], "edges": [], "outputs": outputs}

    answer = _edit(client, empty, kind="add_step", operation_id="eit.load")

    assert answer.status_code == 400
    assert "outputs.dir" in answer.json()["message"]


def test_place_of_a_step_with_other_content_is_left_out(client, graph):
    for node in graph["nodes"]:
        node["ui"] = {}
    graph["metadata"] = {"ui": {"nodes": {"load_eit": 5}}}

    answer = _edit(client, graph, kind="set_workflow")

    assert answer.status_code == 200, answer.text
    assert all(node["ui"] == {} for node in answer.json()["graph"]["nodes"])


def test_an_edit_keeps_the_notes_and_boxes(client, graph):
    graph["ui"] = {"notes": [{"id": "n", "text": "Check"}], "groups": []}

    answer = _edit(client, graph, kind="add_step", operation_id="eit.load")

    assert answer.status_code == 200, answer.text
    assert answer.json()["graph"]["ui"] == graph["ui"]


def test_new_workflow_has_no_steps_and_takes_the_first_one(client, data_dir):
    answer = client.get("/api/graph/new")

    assert answer.status_code == 200, answer.text
    new = answer.json()
    assert new["nodes"] == []
    assert new["root"] == str(data_dir)
    assert new["schema_version"] == 1
    added = _edit(client, new, kind="add_step", operation_id="emg.load")
    assert added.status_code == 200, added.text
    assert [node["id"] for node in added.json()["graph"]["nodes"]] == ["load"]
    assert added.json()["graph"]["name"] == new["name"]
