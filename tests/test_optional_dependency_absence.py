"""Capability discovery and structural validation with upstream packages absent.

``test_registry_coverage.py::test_no_step_module_eagerly_imports_an_optional_package``
checks that no step module imports an optional package at module scope.
These tests check that discovery, validation and dry runs keep working when
``resurfemg`` and ``eitprocessing`` cannot be imported. No built-in step
needs an optional package any more (the EMG and EIT steps are native), so
the tests register ``optional_test.needs_resurfemg``, a step that declares
``resurfemg``.

``importlib.util.find_spec(name)`` - what ``step_capability_state`` uses -
treats ``sys.modules[name] is None`` as the standard "known absent, do not
attempt to import" sentinel (see the CPython docs for
``importlib.util.find_spec``), so setting that is a faithful simulation of
"not installed" without needing a second virtualenv.
"""

from __future__ import annotations

import json
import sys

import pytest

import m3resp.workflows.steps  # noqa: F401 - ensure built-in steps are registered
from m3resp.__main__ import EXIT_SUCCESS, main
from m3resp.workflows.compiler import compile_workflow, validate_workflow
from m3resp.workflows.registry import (
    STEP_REGISTRY,
    describe_step,
    describe_steps,
    register_step,
    step_capability_state,
)
from m3resp.workflows.spec import load_spec

pytestmark = pytest.mark.usefixtures(
    "_absent_optional_packages", "_step_needing_resurfemg"
)

#: A step that declares an optional package, registered for these tests.
NEEDS_RESURFEMG = "optional_test.needs_resurfemg"


@pytest.fixture
def _step_needing_resurfemg():
    @register_step(
        NEEDS_RESURFEMG,
        writes=("x",),
        description="A test step that needs resurfemg.",
        optional_packages=("resurfemg",),
    )
    def _needs_resurfemg() -> dict:
        return {"x": 1}

    yield
    STEP_REGISTRY.pop(NEEDS_RESURFEMG, None)


@pytest.fixture
def _absent_optional_packages(monkeypatch):
    monkeypatch.setitem(sys.modules, "eitprocessing", None)
    monkeypatch.setitem(sys.modules, "resurfemg", None)


def _eit_emg_spec() -> dict:
    return {
        "name": "p",
        "inputs": {"emg_file": "does-not-need-to-exist.Poly5"},
        "steps": [
            {"uses": "emg.load", "with": {"file_path": "@emg_file"}},
            {"uses": NEEDS_RESURFEMG},
        ],
    }


@pytest.mark.eit
def test_step_capability_state_reports_available_for_an_eit_step():
    assert step_capability_state("eit.load") == "available"


@pytest.mark.emg
def test_step_capability_state_reports_missing_for_a_step_needing_resurfemg():
    assert step_capability_state(NEEDS_RESURFEMG) == "missing_optional_dependency"


@pytest.mark.emg
def test_the_native_emg_steps_need_no_optional_package():
    assert step_capability_state("emg.preprocess") == "available"


def test_step_capability_state_is_unaffected_for_a_native_step():
    """Only steps that actually declare the (now-absent) optional package
    are affected - a purely native step (no ``optional_packages``) stays
    ``"available"``."""

    assert step_capability_state("metric.interval_cv") == "available"


@pytest.mark.emg
@pytest.mark.eit
def test_describe_steps_still_returns_every_step_with_no_import_error():
    descriptions = describe_steps()
    names = {d.name for d in descriptions}
    assert "eit.load" in names
    assert "emg.preprocess" in names
    # JSON-safe, exactly like `m3resp steps --json` would print.
    json.dumps([d.as_dict() for d in descriptions])


@pytest.mark.emg
def test_describe_step_reports_capability_state_for_a_single_operation():
    description = describe_step(NEEDS_RESURFEMG)
    assert description.capability == "missing_optional_dependency"


@pytest.mark.emg
@pytest.mark.eit
def test_compile_workflow_succeeds_without_the_optional_package():
    spec = load_spec(_eit_emg_spec())
    compiled = compile_workflow(spec)
    assert compiled.steps


@pytest.mark.emg
@pytest.mark.eit
def test_validate_readiness_reports_a_warning_not_a_hard_failure():
    """A missing optional dependency is a *readiness* warning, not a
    structural error - the spec is still valid, just not runnable here."""

    spec = load_spec(_eit_emg_spec())
    report = validate_workflow(spec, readiness=True)
    assert report.is_valid
    codes = {d.code for d in report.readiness}
    assert "capability_missing_optional_dependency" in codes
    assert all(
        d.severity != "error"
        for d in report.readiness
        if d.code == "capability_missing_optional_dependency"
    )


@pytest.mark.eit
def test_cli_steps_json_works_without_the_optional_packages(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["steps", "--json"])
    assert excinfo.value.code == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    names = {entry["name"] for entry in payload}
    assert "eit.load" in names


@pytest.mark.emg
def test_cli_describe_reports_missing_dependency_capability(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["describe", NEEDS_RESURFEMG])
    assert excinfo.value.code == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert payload["capability"] == "missing_optional_dependency"


@pytest.mark.emg
@pytest.mark.eit
def test_cli_validate_readiness_succeeds_with_a_warning_diagnostic(tmp_path, capsys):
    import yaml

    # An existing (if empty) fixture file, so the only readiness diagnostic
    # is the missing-optional-dependency warning this test is about, not
    # also an unrelated missing_file error from a dummy path.
    (tmp_path / "does-not-need-to-exist.Poly5").write_bytes(b"")
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(_eit_emg_spec()), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        main(["validate", str(spec_path), "--readiness", "--json"])
    assert excinfo.value.code == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    codes = {d["code"] for d in payload["readiness"]}
    assert "capability_missing_optional_dependency" in codes


@pytest.mark.emg
@pytest.mark.eit
def test_cli_dry_run_succeeds_without_the_optional_packages(tmp_path, capsys):
    import yaml

    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(_eit_emg_spec()), encoding="utf-8")

    with pytest.raises(SystemExit) as excinfo:
        main(["run", str(spec_path), "--dry-run"])
    assert excinfo.value.code == EXIT_SUCCESS
    payload = json.loads(capsys.readouterr().out)
    assert [step["operation_id"] for step in payload["steps"]] == [
        "emg.load",
        NEEDS_RESURFEMG,
    ]
