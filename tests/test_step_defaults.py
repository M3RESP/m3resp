"""Changed default settings of workflow steps (``m3resp.workflows.defaults``).

A setting takes, from high to low priority: the ``with:`` block of the step,
the ``defaults`` section of the workflow, its defaults file, the defaults of
the session, and the built-in default.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from m3resp import M3Session
from m3resp.__main__ import main
from m3resp.core.exceptions import WorkflowSpecError
from m3resp.workflows.compiler import compile_workflow, validate_workflow
from m3resp.workflows.defaults import (
    builtin_step_defaults,
    check_step_defaults,
    format_step_defaults,
    merge_step_defaults,
    read_step_defaults,
    session_method_defaults,
)
from m3resp.workflows.spec import load_spec, spec_to_dict

AVAILABLE = {"processed_emg", "ecg_peak_indices"}


def _workflow(**extra: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "defaults test",
        "steps": [
            {"id": "baseline", "uses": "emg.moving_baseline"},
            {"id": "gating", "uses": "emg.ecg_gating"},
        ],
        **extra,
    }


def _settings(spec: Any, step_id: str, **kwargs: Any) -> dict[str, Any]:
    compiled = compile_workflow(spec, available=AVAILABLE, **kwargs)
    return next(step.parameters for step in compiled.steps if step.id == step_id)


def _write(path: Path, content: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# The defaults file                                                          #
# --------------------------------------------------------------------------- #


def test_the_written_built_in_defaults_read_back(tmp_path: Path) -> None:
    builtin = builtin_step_defaults()
    path = tmp_path / "all.yaml"
    path.write_text(format_step_defaults(builtin), encoding="utf-8")

    assert read_step_defaults(path) == builtin
    assert builtin["emg.moving_baseline"] == {
        "window_seconds": 7.5,
        "step_seconds": 0.2,
        "percentile": 33.0,
    }
    # Settings that the user must give, such as file paths, are left out.
    assert "file_path" not in builtin["eit.load"]
    assert "base_frequency" not in builtin["emg.notch_filter"]


def test_the_built_in_defaults_can_be_limited_to_some_steps() -> None:
    assert set(builtin_step_defaults("ventilator.pocc")) == {
        "ventilator.pocc_intervals",
        "ventilator.pocc_quality",
        "ventilator.pocc_time_product",
    }


def test_an_empty_file_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")

    assert read_step_defaults(path) == {}


def test_a_json_file_is_read(tmp_path: Path) -> None:
    path = tmp_path / "group.json"
    path.write_text(json.dumps({"emg.envelope": {"window_seconds": 0.2}}))

    assert read_step_defaults(path) == {"emg.envelope": {"window_seconds": 0.2}}


@pytest.mark.parametrize(
    ("defaults", "message"),
    [
        (["emg.envelope"], "must map step names to their settings"),
        ({"emg.no_such_step": {}}, "unknown step 'emg.no_such_step'"),
        ({"emg.envelope": 0.2}, "must give a mapping of settings"),
        ({"emg.envelope": {"width": 0.2}}, "has no setting 'width'"),
        ({"emg.envelope": {"window_seconds": "wide"}}, "must be of type 'number'"),
        ({"emg.envelope": {"method": "mean"}}, "is not one of"),
        ({"eit.mdn_filter": {"order": 11}}, "is above its maximum"),
        ({"emg.envelope": {"window_seconds": "@window"}}, "refers to a workflow input"),
        (
            {
                "emg.ecg_gating": {
                    "gate_width_seconds": 0.1,
                    "gate_width_samples": 200,
                }
            },
            "more than one of the mutually exclusive settings",
        ),
    ],
)
def test_a_wrong_default_is_refused(defaults: Any, message: str) -> None:
    with pytest.raises(WorkflowSpecError, match=message):
        check_step_defaults(defaults)


def test_all_problems_are_listed_at_once() -> None:
    with pytest.raises(WorkflowSpecError) as error:
        check_step_defaults(
            {"emg.envelope": {"width": 1}, "emg.moving_baseline": {"step": 1}}
        )

    assert "'width'" in str(error.value)
    assert "'step'" in str(error.value)


def test_a_file_that_is_not_yaml_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("emg.envelope: [unclosed", encoding="utf-8")

    with pytest.raises(WorkflowSpecError, match="cannot be read"):
        read_step_defaults(path)


def test_a_later_list_wins_and_drops_an_excluded_setting() -> None:
    merged = merge_step_defaults(
        {"emg.ecg_gating": {"gate_width_samples": 200, "fill_method": 3}},
        None,
        {"emg.ecg_gating": {"gate_width_seconds": 0.1}},
    )

    assert merged == {"emg.ecg_gating": {"fill_method": 3, "gate_width_seconds": 0.1}}


# --------------------------------------------------------------------------- #
# Workflows                                                                  #
# --------------------------------------------------------------------------- #


def test_without_changed_defaults_the_built_in_values_apply() -> None:
    assert _settings(load_spec(_workflow()), "baseline") == {
        "window_seconds": 7.5,
        "step_seconds": 0.2,
        "percentile": 33.0,
    }


def test_each_place_has_its_priority(tmp_path: Path) -> None:
    _write(
        tmp_path / "group.yaml",
        {"emg.moving_baseline": {"window_seconds": 5.0, "step_seconds": 0.5}},
    )
    workflow = _workflow(
        defaults_file="group.yaml",
        defaults={"emg.moving_baseline": {"step_seconds": 0.4, "percentile": 40.0}},
    )
    workflow["steps"][0]["with"] = {"percentile": 50.0}
    spec_path = _write(tmp_path / "workflow.yaml", workflow)

    settings = _settings(
        load_spec(spec_path),
        "baseline",
        defaults={"emg.moving_baseline": {"window_seconds": 6.0, "step_seconds": 0.3}},
    )

    # window: file over session; step: section over file; percentile: step.
    assert settings == {"window_seconds": 5.0, "step_seconds": 0.4, "percentile": 50.0}


def test_the_run_option_replaces_the_defaults_file(tmp_path: Path) -> None:
    _write(tmp_path / "group.yaml", {"emg.moving_baseline": {"percentile": 40.0}})
    other = _write(
        tmp_path / "other.yaml", {"emg.moving_baseline": {"percentile": 20.0}}
    )
    spec_path = _write(
        tmp_path / "workflow.yaml", _workflow(defaults_file="group.yaml")
    )

    settings = _settings(load_spec(spec_path, defaults_file=other), "baseline")

    assert settings["percentile"] == 20.0


def test_a_step_setting_drops_the_default_it_excludes() -> None:
    workflow = _workflow(defaults={"emg.ecg_gating": {"gate_width_seconds": 0.1}})
    workflow["steps"][1]["with"] = {"gate_width_samples": 300}

    settings = _settings(load_spec(workflow), "gating")

    assert settings["gate_width_samples"] == 300
    assert settings["gate_width_seconds"] is None


def test_a_default_can_give_a_required_setting() -> None:
    workflow = {
        "schema_version": 1,
        "name": "notch",
        "defaults": {"emg.notch_filter": {"base_frequency": 50.0}},
        "steps": [{"id": "notch", "uses": "emg.notch_filter"}],
    }

    assert _settings(load_spec(workflow), "notch")["base_frequency"] == 50.0


def test_a_wrong_default_section_stops_the_compilation() -> None:
    spec = load_spec(_workflow(defaults={"emg.moving_baseline": {"width": 1}}))

    with pytest.raises(WorkflowSpecError, match="has no setting 'width'"):
        compile_workflow(spec, available=AVAILABLE)
    codes = [d.code for d in validate_workflow(spec).structural]
    assert "unknown_default_setting" in codes


def test_a_missing_defaults_file_is_reported(tmp_path: Path) -> None:
    spec = load_spec(_workflow(defaults_file="missing.yaml"), root=tmp_path)

    codes = [d.code for d in validate_workflow(spec).structural]

    assert "invalid_defaults_file" in codes


def test_the_defaults_are_saved_with_the_workflow(tmp_path: Path) -> None:
    _write(tmp_path / "group.yaml", {})
    spec = load_spec(
        _workflow(
            defaults_file="group.yaml",
            defaults={"emg.moving_baseline": {"percentile": 40.0}},
        ),
        root=tmp_path,
    )

    saved = spec_to_dict(spec)

    assert saved["defaults_file"] == "group.yaml"
    assert saved["defaults"] == {"emg.moving_baseline": {"percentile": 40.0}}
    assert load_spec(saved, root=tmp_path) == spec


def test_an_unversioned_workflow_reads_the_defaults() -> None:
    workflow = _workflow(defaults={"emg.moving_baseline": {"percentile": 40.0}})
    del workflow["schema_version"]

    assert _settings(load_spec(workflow), "baseline")["percentile"] == 40.0


# --------------------------------------------------------------------------- #
# Command line                                                               #
# --------------------------------------------------------------------------- #


def test_the_defaults_command_writes_a_file(tmp_path: Path) -> None:
    path = tmp_path / "defaults.yaml"

    with pytest.raises(SystemExit) as exit_info:
        main(["defaults", "--steps", "emg.moving", "--output", str(path)])

    assert exit_info.value.code == 0
    assert read_step_defaults(path) == builtin_step_defaults("emg.moving")


def test_a_dry_run_shows_the_values_of_the_defaults_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    group = _write(
        tmp_path / "group.yaml", {"emg.moving_baseline": {"percentile": 40.0}}
    )
    workflow = {
        "schema_version": 1,
        "name": "dry run",
        "steps": [
            {"id": "load", "uses": "emg.load", "with": {"file_path": "emg.Poly5"}},
            {"id": "preprocess", "uses": "emg.preprocess"},
            {"id": "baseline", "uses": "emg.moving_baseline"},
        ],
    }
    spec_path = _write(tmp_path / "workflow.yaml", workflow)

    with pytest.raises(SystemExit) as exit_info:
        main(["run", str(spec_path), "--dry-run", "--defaults", str(group)])

    assert exit_info.value.code == 0
    plan = json.loads(capsys.readouterr().out)
    baseline = next(step for step in plan["steps"] if step["id"] == "baseline")
    assert baseline["parameters"]["percentile"] == 40.0


# --------------------------------------------------------------------------- #
# Session methods                                                            #
# --------------------------------------------------------------------------- #


def test_session_methods_take_the_settings_of_their_step() -> None:
    defaults = {
        "emg.preprocess": {"high_pass_hz": 30.0, "variant": "wide"},
        "eit.butterworth_filter": {"order": 6},
        "emg.moving_baseline": {"window_seconds": 5.0},
    }

    assert session_method_defaults(defaults, "preprocess_emg") == {"high_pass_hz": 30.0}
    assert session_method_defaults(defaults, "preprocess_eit") == {"filter_order": 6}
    assert session_method_defaults(defaults, "postprocess_emg") == {
        "baseline_window_seconds": 5.0
    }
    assert session_method_defaults(defaults, "summary") == {}


class _SpyAdapter:
    """EMG adapter that records the settings of each preprocessing call."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def preprocess(self, recording: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"fs": 1000.0}

    def to_signals(self, result: Any) -> list[Any]:
        return []


def _session_with_spy(defaults: Any) -> tuple[M3Session, _SpyAdapter]:
    adapter = _SpyAdapter()
    session = M3Session(emg_adapter=adapter, defaults=defaults)  # type: ignore[arg-type]
    session.raw["emg"] = SimpleNamespace(data={})
    return session, adapter


def test_a_session_method_uses_the_changed_defaults() -> None:
    session, adapter = _session_with_spy({"emg.preprocess": {"high_pass_hz": 30.0}})

    session.preprocess_emg(low_pass_hz=400.0)
    session.preprocess_emg(high_pass_hz=10.0, overwrite=True)

    assert adapter.calls == [
        {"high_pass_hz": 30.0, "low_pass_hz": 400.0},
        {"high_pass_hz": 10.0},
    ]


def test_a_function_of_the_user_gets_no_changed_defaults() -> None:
    session, adapter = _session_with_spy({"emg.preprocess": {"high_pass_hz": 30.0}})

    def own(recording: Any, **kwargs: Any) -> dict[str, Any]:
        return {"fs": 1000.0}

    session.preprocess_emg(preprocess=own, low_pass_hz=400.0)

    assert adapter.calls == [{"preprocess": own, "low_pass_hz": 400.0}]


def test_the_baseline_methods_fill_the_settings_left_out() -> None:
    session = M3Session(defaults={"emg.moving_baseline": {"window_seconds": 5.0}})

    settings = session._baseline_settings(
        "emg_moving_baseline",
        {"window_seconds": 7.5, "step_seconds": 0.2, "percentile": 33.0},
        window_seconds=None,
        step_seconds=0.3,
        percentile=None,
    )

    assert settings == {"window_seconds": 5.0, "step_seconds": 0.3, "percentile": 33.0}


def test_a_session_reads_a_defaults_file(tmp_path: Path) -> None:
    path = _write(tmp_path / "group.yaml", {"emg.envelope": {"window_seconds": 0.2}})

    assert M3Session(defaults=path).defaults == {
        "emg.envelope": {"window_seconds": 0.2}
    }


def test_a_session_refuses_wrong_defaults() -> None:
    with pytest.raises(WorkflowSpecError, match="session defaults"):
        M3Session(defaults={"emg.envelope": {"width": 0.2}})


def test_a_workflow_run_on_a_session_uses_its_defaults() -> None:
    session = M3Session(defaults={"emg.moving_baseline": {"percentile": 40.0}})
    spec = load_spec(_workflow())

    settings = _settings(spec, "baseline", defaults=session.defaults)

    assert settings["percentile"] == 40.0
