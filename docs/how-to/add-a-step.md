# How to add a step of your own

You can add a calculation of your own as a workflow {term}`step`. Then you can use it in a workflow file as the built-in steps.

## Write the step

Write a Python function and register it with `@register_step`. Give the name of the step, the results that it reads (`reads`) and the names of its results (`writes`):

```python
from m3resp.workflows import register_step


@register_step(
    "my.threshold",
    reads={"signal": "global_impedance"},  # argument name: name of the result to read
    writes=("above",),                     # names of the results that it returns
)
def my_threshold(signal, *, threshold: float = 0.5) -> dict:
    """Mark the samples above a threshold.

    Args:
        signal (Signal): The global impedance.
        threshold (float): Smallest value of a marked sample.
    """
    return {"above": signal.values > threshold}
```

- The function gets the results as keyword arguments, and returns a dictionary with one entry per name in `writes`.
- A step with no results returns `{}` or `None`.
- Import `resurfemg` inside the function, so M3Resp also works without it.

## Describe the settings

Each argument that is not in `reads` and is not `session` is a {term}`setting` of the step (here `threshold`). M3Resp reads the description of a setting from the function:

| What | Where |
|---|---|
| Name, default value | The argument. An argument without a default value is a required setting. |
| Type | The type of the argument: `bool`, `int`, `float`, `str`, a `Literal` of fixed values, a mapping or a list, each with or without `None`. |
| Description | The entry of the argument in the `Args:` section of the docstring. |
| Unit, limits, path | A `Setting` marker on the type. |

The workflow checks each value against the type, the fixed values and the limits before the step runs. A GUI shows the description, the unit and the limits next to the setting.

Put the unit, the limits and the "advanced" flag in a `Setting` marker with `Annotated`. {py:class}`~m3resp.workflows.Setting` has five fields: `unit`, `minimum`, `maximum`, `advanced` and `path`:

```python
from typing import Annotated, Literal

from m3resp.workflows import Setting, register_step


@register_step("my.moving_average", reads={"signal": "global_impedance"}, writes=("smoothed",))
def my_moving_average(
    signal,
    *,
    window_seconds: Annotated[float, Setting(unit="s", minimum=0)] = 1.0,
    method: Literal["mean", "median"] = "mean",
    table_path: Annotated[str, Setting(path="file", advanced=True)] = "rates.csv",
) -> dict:
    """Smooth the global impedance.

    Args:
        signal (Signal): The global impedance.
        window_seconds (float): Length of the moving window.
        method (str): Mean or median of the window.
        table_path (str): File with the rates.
    """
```

- `Setting(path="file")` or `Setting(path="directory")` marks a path. With the type `str | list[str]`, the setting also takes a list of paths.
- `advanced=True` marks a setting that most users keep at its default. A GUI can hide it.
- A setting of any type (`Any`) gives an error, because the workflow cannot check its value. To skip the checks, give `parameters=()` to `register_step`.

With `output_artifacts`, a list of descriptions of the results, you can leave out `writes`: M3Resp takes the names of the results from `output_artifacts`.

## Use the step

Import the Python file with the step, then run the workflow from Python:

```python
from m3resp.workflows import run_workflow

import my_steps  # the file with my_threshold

result = run_workflow("my-analysis.workflow.yaml")
print(result.value("above"))
```

In the workflow file:

```yaml
  - uses: my.threshold
    with: { threshold: 100.0 }
```

## Work with selected windows

A step that reads a cut signal receives one window at a time. A step that
reads the original signal runs once for the recording. Declare the inputs
in `reads`. If a step also uses data stored on the session, list the resources
it reads in `session_reads` and the ones it changes in `session_writes`.
For example, use `session_reads=("session.clock",)` when converting times.

To supply a sequence set, declare an output with
`StepArtifact(name="sections", artifact_type=SEQUENCE_SET_ARTIFACT_TYPE)`
from `m3resp.workflows.registry`. Return a dictionary of
`RecordingSequence` objects keyed by name under `sections`. Connect that
output to the `sequence` input of a cut or load step.

Use `category="collect"` for a step that takes a set of results together.
It runs once in the parent session. Each named result can include several
windows. Use `sync.recombine_signal` when you need the individual windows
placed back on the recording's timeline.

## Write files to the results folder

To write files, read the results folder of the run from `_resolved_output_dir`. It is `None` if the workflow file has no `outputs.dir`. With `outputs.timestamped: true`, it is the subfolder of this run, so all files of one run go to one folder:

```python
@register_step(
    "export.my_table",
    reads={"session": "session", "output_dir": "_resolved_output_dir"},
    writes=("result_path",),
)
def my_table(session, output_dir, **kwargs) -> dict:
    if output_dir is None:
        raise ValueError("export.my_table needs 'outputs.dir' in the workflow file.")
    ...
```

## Record each call in the provenance

To add a record to `session.provenance` at each call, register the step with `record=True`. The step must read `session`. It returns its own details, for example its settings, under the result name `"_provenance"`:

```python
@register_step(
    "my.smooth",
    reads={"session": "session", "signal": "global_impedance"},
    writes=("smoothed",),
    modality="eit",
    record=True,
)
def my_smooth(session, signal, *, window_seconds: float = 1.0) -> dict:
    smoothed = ...
    return {
        "smoothed": smoothed,
        "_provenance": {"parameters": {"window_seconds": window_seconds}},
    }
```

- After each call, M3Resp adds one record with the name and the modality of the step, its `reads` and `writes`, and the details from `"_provenance"`.
- The record also has `upstream_version`: the installed version of the first package in `optional_packages`, or `None` for a step without one.
- M3Resp removes `"_provenance"` from the results.
- This works in the same way when you call the function directly and when a workflow runs it.
