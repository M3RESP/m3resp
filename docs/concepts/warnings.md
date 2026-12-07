# Warnings

M3Resp gives a warning when a function or a workflow step gives a result that needs a check. This page lists the warning classes, says what each one means for the result, and shows how to turn a warning off.

A warning and an error are different: an error (`M3RespError` or a Python error such as `ValueError`) stops the step, and a warning lets the step finish.

## What a warning looks like

Python prints the file and line of your code, the class of the warning and the message:

```text
analysis.py:12: PixelMapWarning: PixelMap 'mean amplitude' of kind 'amplitude' holds negative values; values of this kind are normally 0 or more.
```

The class (here `PixelMapWarning`) says what kind of problem it is. The message gives the numbers and, where there is one, what to do.

## Turn a warning off

Use the warning filter of Python with the class of the warning. All classes are in `m3resp.core.exceptions`.

```python
import warnings

from m3resp.core.exceptions import DataWarning, M3RespWarning, PixelMapWarning

# One kind of warning
warnings.filterwarnings("ignore", category=PixelMapWarning)

# A group: every warning about the input data
warnings.filterwarnings("ignore", category=DataWarning)

# Every m3resp warning
warnings.filterwarnings("ignore", category=M3RespWarning)
```

To turn a warning off for a few lines only, put them in a `warnings.catch_warnings()` block:

```python
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=PixelMapWarning)
    amplitude_map = mean_amplitude * 2
```

Turn off a warning only after you have checked what it says about your data. Each class below says what to check.

## Warnings in a workflow run

A workflow run keeps every warning of a step, also a warning that your filter turns off:

- The step record (`StepExecutionRecord.warnings`) and `WorkflowResult.warnings` hold the message and the class name of each warning.
- The `event_sink` of the run gets a `step_warning` event for each warning (see {doc}`../workflows`).
- Your filter decides only whether Python prints the warning.

So the record of a run shows all that happened, and a program that shows the run (for example the GUI) can choose which classes to show.

## The warning classes

The classes form a tree. A filter on a class also turns off the classes under it.

```text
M3RespWarning
├── DataWarning
│   ├── DeviceFileWarning
│   │   └── TimingErrorWarning
│   ├── TimeAxisWarning
│   ├── MissingValueWarning
│   ├── OutsideDataWarning
│   ├── UnsynchronizedDataWarning
│   └── QuantityWarning
├── ProcessingWarning
│   ├── FilterSettingWarning
│   ├── ShortDataWarning
│   ├── RateRangeWarning
│   │   └── RateRangeEdgeWarning
│   ├── BreathWarning
│   ├── PixelMapWarning
│   └── UnfinishedMethodWarning
└── OldNameWarning
```

`DataWarning` is about the input data: check the recording. `ProcessingWarning` is about a method and its result: check the settings and the result.

### Warnings about the input data

| Class | When | What it means for the result |
|---|---|---|
| `DeviceFileWarning` | A device file has fewer frames than requested, unknown marker values, unknown column names, or EMG channels with different sample rates | The reader continues; the message says what it did with these values |
| `TimingErrorWarning` | Frames of a Draeger file have a timing error | Their times are in the events `timing_errors_(draeger)`; leave these frames out if they matter |
| `TimeAxisWarning` | The time axis has gaps or uneven steps, or there is a pause between joined EIT files | Filters and rate estimates treat the samples as evenly spaced, so the result near these places can be wrong; cut the recording around them |
| `MissingValueWarning` | The input has NaN or Inf values, a breath has no `extremum_time`, or a `PixelMask` is NaN everywhere | The result is NaN where the values are missing |
| `OutsideDataWarning` | Breaths or time points lie partly outside the data or in a gap of the time axis | Their values are NaN |
| `UnsynchronizedDataWarning` | A step compares recordings that are not on one shared clock | The times of the recordings do not match; call `M3Session.synchronize_raw_modalities`, or `M3Session.skip_synchronization` if they started at the same moment |
| `QuantityWarning` | A step input gets data of another physical quantity than the step needs, for example impedance at an input for pressure (see {ref}`category-groups`) | The method of the step may not fit the data; check that the right signal is connected |

### Warnings about a method and its result

| Class | When | What it means for the result |
|---|---|---|
| `FilterSettingWarning` | A Butterworth order is above 10, or a notch filter goes above the Nyquist frequency | The filter can be unstable, or removes less than asked; check the filtered signal |
| `ShortDataWarning` | The data is shorter than the Welch window of the rate detection, or there are fewer than 2 breaths for a respiratory rate | The window is shortened, or the rate is NaN |
| `RateRangeWarning` | A breathing rate or heart rate is above its limit | The rate may be given per minute; the functions need Hz |
| `RateRangeEdgeWarning` | The highest power of a rate spectrum is at the edge of the rate range | The rate is probably wrong; check the data or widen the range |
| `BreathWarning` | Breath detection found no breaths, breaths have the same start and end time, or pixels or peaks are left out | The message gives the number and the reason; the left-out parts are NaN |
| `PixelMapWarning` | A pixel map has negative values of a kind that is normally 0 or more, a mask has zeros that become NaN, a division by 0, or a normalization by a negative number | The values are kept, or are NaN for a division by 0 |
| `UnfinishedMethodWarning` | A part of a method is unfinished, for example the watershed lung space near pixels without a mean amplitude | The result can change in a later version |
| `ProcessingWarning` | Other cases, for example an EMG breath search without a baseline, or a curve that crosses its baseline | The message says what to check |

### Other warnings

| Class | When | What to do |
|---|---|---|
| `OldNameWarning` | An old name or an old form of a value is read, for example the channel `"pressure"` or the breath field `peak_time` | Use the new name that the message gives. `OldNameWarning` is also a `FutureWarning`. |
| `M3RespWarning` | Other cases, for example a time series with another axis of the same length as the time axis | The message says what to check |
