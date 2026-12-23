"""The ready-made workflows must stay the same analysis as the full examples.

Each ready-made workflow in ``m3resp.workflows.templates`` holds the steps of
one full example in ``examples/``, with the same step names, steps, links and
settings. Only the settings in ``RECORDING_SETTINGS`` differ: the paths and
device maker of the recordings, channel numbers, clock offsets, and widths
tuned to the synthetic test files of the examples.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from m3resp.workflows.service import WorkflowService
from m3resp.workflows.spec import load_spec
from m3resp.workflows.templates import template_files

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"

EXAMPLE_OF_TEMPLATE = {
    "eit": EXAMPLES_DIR / "eit_full_preprocessing" / "eit-full.workflow.yaml",
    "emg": EXAMPLES_DIR / "emg_full_preprocessing" / "emg-full.workflow.yaml",
    "multimodal": EXAMPLES_DIR / "multimodal_full" / "multimodal-full.workflow.yaml",
}


# Settings of each step that the ready-made workflow takes from its inputs or
# leaves at the default value, because they belong to one recording.
RECORDING_SETTINGS = {
    ("eit", "load"): {"vendor"},
    ("emg", "ventilator_channels"): {
        "airway_pressure_channel",
        "flow_channel",
        "volume_channel",
    },
    ("emg", "preprocess"): {"channel"},
    ("emg", "ecg_detect_peaks"): {"ecg_channel"},
    ("emg", "detect_breaths"): {"min_breath_width_seconds"},
    ("emg", "detect_ventilator_breath"): {"breath_width_seconds"},
    ("multimodal", "load_eit"): {"vendor"},
    ("multimodal", "sync_raw"): {"offset_seconds"},
    ("multimodal", "preprocess"): {"channel"},
    ("multimodal", "ventilator_channels"): {
        "airway_pressure_channel",
        "flow_channel",
        "volume_channel",
    },
}


def test_each_template_has_an_example():
    assert set(template_files()) == set(EXAMPLE_OF_TEMPLATE)


@pytest.mark.parametrize("template_id", sorted(EXAMPLE_OF_TEMPLATE))
def test_template_has_the_steps_and_links_of_its_example(template_id, tmp_path):
    template = load_spec(template_files()[template_id], root=tmp_path)
    example = load_spec(EXAMPLE_OF_TEMPLATE[template_id])

    def chain(spec):
        return [(step.id, step.uses, step.inputs, step.outputs) for step in spec.steps]

    assert chain(template) == chain(example)


@pytest.mark.parametrize("template_id", sorted(EXAMPLE_OF_TEMPLATE))
def test_template_has_the_settings_of_its_example(template_id, tmp_path):
    template = load_spec(template_files()[template_id], root=tmp_path)
    example = load_spec(EXAMPLE_OF_TEMPLATE[template_id])

    for ours, theirs in zip(template.steps, example.steps, strict=True):
        skipped = RECORDING_SETTINGS.get((template_id, ours.id), set())
        kept = {key: value for key, value in ours.params.items() if key not in skipped}
        expected = {
            key: value for key, value in theirs.params.items() if key not in skipped
        }
        assert kept == expected, ours.id


@pytest.mark.parametrize("template_id", sorted(EXAMPLE_OF_TEMPLATE))
def test_template_has_empty_recordings_and_passes_the_check(template_id, tmp_path):
    template = load_spec(template_files()[template_id], root=tmp_path)

    recordings = {
        name: value
        for name, value in template.inputs.items()
        if name.endswith(("_file", "_vendor"))
    }
    assert recordings
    assert all(value is None for value in recordings.values())
    assert template.outputs.dir == tmp_path.resolve() / "results" / template.name
    assert template.description
    report = WorkflowService().validate_workflow(template)
    assert report["is_valid"], report["structural"]


@pytest.mark.parametrize("template_id", sorted(EXAMPLE_OF_TEMPLATE))
def test_the_boxes_of_a_template_hold_its_steps(template_id, tmp_path):
    template = load_spec(template_files()[template_id], root=tmp_path)

    picture = template.metadata["ui"]
    boxes = {box["id"]: box for box in picture["groups"]}
    assert len(boxes) == len(picture["groups"])
    assert all(box["name"] and box["closed"] is True for box in boxes.values())

    box_of_step = {name: node["group"] for name, node in picture["nodes"].items()}
    assert set(box_of_step) <= {step.id for step in template.steps}
    assert set(box_of_step.values()) == set(boxes)
