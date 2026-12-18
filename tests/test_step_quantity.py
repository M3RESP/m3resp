"""The ``quantity`` of a step input or output, and the two checks that use it.

``validate_workflow`` (the GUI Validate button) gives a ``quantity_mismatch``
warning when a connected output holds another quantity than the input needs.
Before a step runs, the engine reads the category of the real input value and
gives a ``QuantityWarning``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from m3resp.core.exceptions import QuantityWarning, StepMetadataError
from m3resp.data import Signal
from m3resp.workflows.compiler import validate_workflow
from m3resp.workflows.engine import collect_diagnostics, run_workflow
from m3resp.workflows.registry import STEP_REGISTRY, StepArtifact, register_step
from m3resp.workflows.spec import load_spec

_STEPS = ("make_airway_pressure", "make_impedance", "make_unknown", "needs_pressure")


def _signal(category: str) -> Signal:
    return Signal(
        values=np.zeros(4), time=np.arange(4.0), name=category, category=category
    )


def _make_step(name: str, category: str, quantity: str | None) -> None:
    @register_step(
        f"quantity_test.{name}",
        writes=("signal",),
        output_artifacts=(
            StepArtifact(name="signal", artifact_type="signal", quantity=quantity),
        ),
    )
    def _make() -> dict[str, Any]:
        return {"signal": _signal(category)}


@pytest.fixture
def _quantity_steps():
    _make_step("make_airway_pressure", "airway_pressure", "airway_pressure")
    _make_step("make_impedance", "impedance", "impedance")
    _make_step("make_unknown", "jet_driving_pressure", None)

    @register_step(
        "quantity_test.needs_pressure",
        reads={"signal": "signal"},
        writes=("done",),
        input_artifacts=(
            StepArtifact(name="signal", artifact_type="signal", quantity="pressure"),
        ),
    )
    def _needs_pressure(signal: Signal) -> dict[str, Any]:
        return {"done": True}

    yield
    for name in _STEPS:
        STEP_REGISTRY.pop(f"quantity_test.{name}", None)


def _spec(producer: str) -> Any:
    return load_spec(
        {
            "name": "quantity",
            "steps": [
                {"uses": f"quantity_test.{producer}"},
                {"uses": "quantity_test.needs_pressure"},
            ],
        }
    )


def test_a_category_under_the_needed_quantity_gives_no_diagnostic(_quantity_steps):
    assert collect_diagnostics(_spec("make_airway_pressure")) == []


def test_another_quantity_gives_a_quantity_mismatch_warning(_quantity_steps):
    report = validate_workflow(_spec("make_impedance"))

    assert report.is_valid
    assert [d.code for d in report.structural] == ["quantity_mismatch"]
    diagnostic = report.structural[0]
    assert diagnostic.severity == "warning"
    assert "needs pressure data" in diagnostic.message
    assert "holds impedance data" in diagnostic.message


def test_an_output_without_a_quantity_is_not_checked(_quantity_steps):
    assert collect_diagnostics(_spec("make_unknown")) == []


def test_the_run_warns_for_a_value_of_another_quantity(_quantity_steps):
    with pytest.warns(QuantityWarning, match="needs pressure data"):
        result = run_workflow(_spec("make_impedance"))

    assert [w.category for w in result.warnings] == ["QuantityWarning"]


def test_the_run_gives_no_warning_for_a_category_under_the_quantity(_quantity_steps):
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantityWarning)
        result = run_workflow(_spec("make_airway_pressure"))

    assert result.warnings == ()


def test_the_run_gives_no_warning_for_a_category_outside_the_tree(_quantity_steps):
    with warnings.catch_warnings():
        warnings.simplefilter("error", QuantityWarning)
        result = run_workflow(_spec("make_unknown"))

    assert result.warnings == ()


def test_an_unknown_quantity_is_refused_at_registration():
    with pytest.raises(StepMetadataError, match="not a category name"):

        @register_step(
            "quantity_test.bad",
            writes=("signal",),
            output_artifacts=(
                StepArtifact(name="signal", artifact_type="signal", quantity="presure"),
            ),
        )
        def _bad() -> dict[str, Any]:
            return {}

    STEP_REGISTRY.pop("quantity_test.bad", None)


def test_the_step_description_holds_the_quantity():
    artifact = StepArtifact(name="signal", artifact_type="signal", quantity="pressure")
    assert artifact.as_dict()["quantity"] == "pressure"
