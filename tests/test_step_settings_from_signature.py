"""Step settings read from the step function: name, type, default and
``Setting`` marker from the signature, description from the docstring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

import pytest

from m3resp.core.exceptions import StepMetadataError
from m3resp.workflows import Setting, register_step
from m3resp.workflows.registry import STEP_REGISTRY, StepArtifact, StepParameter
from m3resp.workflows.step_settings import docstring_arguments

SubjectType = Literal["adult", "neonate"]

#: Names used by the string types of the test below.
_TYPES_IN_TEXT = (Any, Annotated)


@pytest.fixture
def registered():
    """Register test steps under ``sig_test.*`` and remove them afterwards."""

    names: list[str] = []

    def register(name: str, func, **kwargs):
        names.append(name)
        register_step(name, **kwargs)(func)
        return STEP_REGISTRY[name]

    yield register
    for name in names:
        STEP_REGISTRY.pop(name, None)


def _settings(definition) -> dict[str, StepParameter]:
    return {parameter.name: parameter for parameter in definition.parameters}


def _typed_step(
    signal,
    session=None,
    *,
    flag: bool = False,
    count: int = 3,
    window_seconds: Annotated[float, Setting(unit="s", minimum=0, maximum=60)] = 7.5,
    label: str = "result",
    method: Literal["rms", "arv"] = "rms",
    order: Literal[1, 2] = 1,
    subject: SubjectType | None = None,
    cutoff_hz: float | None = None,
    options: Mapping[str, Any] | None = None,
    channels: Sequence[str] = ("flow",),
    offset_seconds: float | Mapping[str, float] = 0.0,
    file_path: Annotated[str | list[str], Setting(path="file")],
    output_dir: Annotated[str, Setting(path="directory", advanced=True)] = "out",
    any_path: Annotated[str, Setting(path=True)] = "x",
):
    """Test step.

    Args:
        signal (Signal): Input signal.
        session (M3Session | None): The session.
        flag (bool): A switch.
        count (int): How many.
        window_seconds (float): Length of the moving window. The text goes on
            over a second line
            and a third line.
        label: Name without a type.
        method (str): How.
        order (int): Filter order.
        subject (str | None): Kind of subject.
        cutoff_hz (float | None): Cutoff.
        options (Mapping[str, Any] | None): Options.
        channels (Sequence[str]): Channels.
        offset_seconds (float | Mapping[str, float]): Offset.
        file_path (str | list[str]): File.
        output_dir (str): Folder.
        any_path (str): Path.

    Returns:
        dict: No values.
    """

    return {}


def _register_typed(registered):
    return registered(
        "sig_test.typed", _typed_step, reads={"signal": "s", "session": "session"}
    )


def test_every_argument_that_is_not_an_input_is_a_setting(registered):
    definition = _register_typed(registered)

    assert [p.name for p in definition.parameters] == [
        "flag",
        "count",
        "window_seconds",
        "label",
        "method",
        "order",
        "subject",
        "cutoff_hz",
        "options",
        "channels",
        "offset_seconds",
        "file_path",
        "output_dir",
        "any_path",
    ]


@pytest.mark.parametrize(
    ("name", "value_type", "choices"),
    [
        ("flag", "boolean", None),
        ("count", "integer", None),
        ("window_seconds", "number", None),
        ("label", "string", None),
        ("method", "choice", ("rms", "arv")),
        ("order", "integer", (1, 2)),
        ("subject", "choice", ("adult", "neonate")),
        ("cutoff_hz", "number", None),
        ("options", "mapping", None),
        ("channels", "list", None),
        ("offset_seconds", "number", None),
        ("file_path", "path", None),
        ("output_dir", "path", None),
        ("any_path", "path", None),
    ],
)
def test_value_type_from_the_type(registered, name, value_type, choices):
    setting = _settings(_register_typed(registered))[name]

    assert setting.value_type == value_type
    assert setting.choices == choices


def test_default_and_required_from_the_signature(registered):
    settings = _settings(_register_typed(registered))

    assert settings["count"].default == 3
    assert not settings["count"].required
    assert settings["channels"].default == ("flow",)
    assert settings["file_path"].required
    assert settings["file_path"].default is None


def test_marker_fields(registered):
    settings = _settings(_register_typed(registered))

    window = settings["window_seconds"]
    assert (window.unit, window.minimum, window.maximum) == ("s", 0, 60)
    assert not window.advanced
    assert settings["file_path"].path_kind == "file"
    assert settings["file_path"].allow_list
    assert settings["output_dir"].path_kind == "directory"
    assert settings["output_dir"].advanced
    assert not settings["output_dir"].allow_list
    assert settings["any_path"].path_kind is None


def test_description_from_the_docstring(registered):
    settings = _settings(_register_typed(registered))

    assert settings["window_seconds"].description == (
        "Length of the moving window. The text goes on over a second line "
        "and a third line."
    )
    assert settings["label"].description == "Name without a type."
    assert settings["any_path"].description == "Path."


def test_a_setting_without_a_docstring_entry_has_no_description(registered):
    def step(*, factor: float = 2.0):
        """Test step without an Args section."""

    [setting] = registered("sig_test.no_args", step).parameters

    assert setting.description == ""


def test_writes_from_the_output_artifacts(registered):
    def step(*, factor: float = 2.0):
        return {"a": 1, "b": 2}

    definition = registered(
        "sig_test.outputs",
        step,
        output_artifacts=(
            StepArtifact("a", artifact_type="scalar"),
            StepArtifact("b", artifact_type="scalar"),
        ),
    )

    assert definition.writes == ("a", "b")


def test_given_writes_are_kept(registered):
    def step():
        return {"a": 1}

    assert registered("sig_test.writes", step, writes=("a",)).writes == ("a",)


def test_given_parameters_are_used_and_checked(registered):
    def step(*, factor=2.0):
        return {}

    definition = registered(
        "sig_test.given",
        step,
        parameters=(StepParameter("factor", "number", default=2.0, unit="s"),),
    )

    assert definition.parameters == (
        StepParameter("factor", "number", default=2.0, unit="s"),
    )
    with pytest.raises(StepMetadataError, match="not a keyword argument"):
        registered(
            "sig_test.given_wrong",
            step,
            parameters=(StepParameter("other", "number"),),
        )


@pytest.mark.parametrize(
    ("annotation", "message"),
    [
        (None, "has no type"),
        ("Any", "has the type typing.Any"),
        ("NoSuchName", "cannot be read in the module"),
        ("Annotated[float, Setting(), Setting()]", "more than one Setting marker"),
    ],
)
def test_a_setting_type_that_cannot_be_described_is_an_error(
    registered, annotation, message
):
    def step(*, factor=2.0):
        return {}

    if annotation is not None:
        step.__annotations__["factor"] = annotation

    with pytest.raises(StepMetadataError, match=message):
        registered("sig_test.bad_type", step)


def test_equal_markers_keep_their_own_values(registered):
    def first(*, value: Annotated[float, Setting(minimum=0.0)] = 1.0):
        return {}

    def second(*, value: Annotated[float, Setting(minimum=0)] = 1.0):
        return {}

    [first_setting] = registered("sig_test.first", first).parameters
    [second_setting] = registered("sig_test.second", second).parameters

    assert type(first_setting.minimum) is float
    assert type(second_setting.minimum) is int


def test_a_marker_path_kind_must_be_known():
    with pytest.raises(StepMetadataError, match="path must be"):
        Setting(path="folder")


def test_a_default_outside_the_choices_is_an_error(registered):
    def step(*, method: Literal["a", "b"] = "c"):
        return {}

    with pytest.raises(StepMetadataError, match="not one of its declared choices"):
        registered("sig_test.bad_default", step)


def test_a_minimum_above_the_maximum_is_an_error(registered):
    def step(*, value: Annotated[float, Setting(minimum=2, maximum=1)] = 1.5):
        return {}

    with pytest.raises(StepMetadataError, match="greater than maximum"):
        registered("sig_test.bad_limits", step)


def test_docstring_reader_reads_entries_with_and_without_a_type():
    def func():
        """Summary.

        Args:
            first (int): One line.
            second: Two
                lines.
            *args: Extra values.
            **kwargs: Extra settings.

        Returns:
            int: The result.
        """

    assert docstring_arguments(func) == {
        "first": "One line.",
        "second": "Two lines.",
        "args": "Extra values.",
        "kwargs": "Extra settings.",
    }


def test_docstring_reader_without_args_section():
    def func():
        """Summary only."""

    assert docstring_arguments(func) == {}
