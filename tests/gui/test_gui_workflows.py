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
