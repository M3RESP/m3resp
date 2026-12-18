# Slicing data to a time window

M3Resp can slice your data to a {term}`time window`, for example to analyse one ventilator setting of a protocol, or to leave out a period with interference from another device. This page gives the rules that every slice follows and lists all ways to slice.

## Slice a recording, a signal or a sequence

First decide what you want to slice:

- A {term}`recording` is all data from one file: for an EIT `.bin` file, the pixel data, the global impedance, the other channels in the file (airway pressure, flow, CO2, pod pressures), the markers and the breaths. A recording has its own clock and a {term}`start time` in `session.clock.start_times` (see {doc}`synchronization`). The slice removes the samples outside the time window from the loaded recording, and M3Resp moves the start time, so the recording stays in line with the other recordings. To get the removed samples back, load the file again.
- A {term}`signal` is one quantity over time, for example the global impedance or an EMG envelope. One recording can give many signals. A slice of a signal is a copy of the selected segment, available to the next workflow steps. The signal and the recording stay as they are.
- A {term}`sequence` is a named time window of several recordings on the shared clock, for example one PEEP step of a PEEP trial. `session.cut_sequence(sequence)` cuts the recordings to the window and stores the result as a part of the session, in `session.parts`; the recordings of the session stay whole. So the session holds one part for each sequence. A sequence with several windows gives one session for each window (`session.cut_windows(sequence)`), and `session.join_windows` joins their results into one part. See {doc}`../how-to/cut-into-sequences`.

The step names show this: `*.slice_recording` slices a recording, `*.slice_signal` slices one signal, and the load steps take a `sequence` input.

## The rules of every slice

### Which samples a window keeps

A window keeps the samples with `start_time <= t < end_time`: the sample at the start time, and every sample before the end time. With `end_inclusive=True` it also keeps a sample at the end time. A time between two samples keeps the samples inside the window.

So two windows that meet at one time share no sample and miss no sample, for every sampling rate. The windows 10 s to 20 s and 20 s to 30 s together hold every sample from 10 s to 30 s, and the sample at 20 s is in the second window.

M3Resp compares the times with a small margin (one millionth of the sample interval), so a time stored as 19.999999999 s counts as 20 s.

### On which clock the times are

Every slice takes the setting `clock`:

| `clock` | The times are on | Example |
|---|---|---|
| `"own"` (default) | The clock of the recording: the time values of its samples | A Dräger file stores the time of day, so its first frame can be at 36528.6 s. An EMG file starts at 0 s. |
| `"shared"` | The shared clock of the session, after the synchronization (see {doc}`synchronization`) | 600 s on the shared clock is the same moment in the EIT, the EMG and the ventilator data. |

With `"shared"`, M3Resp converts the times to the clock of each recording with its start time. So one pair of times cuts every recording at the same moment. The meaning of a number stays the same when you add a synchronization step to a workflow, because the setting `clock` says which clock you mean.

### Breaths partly inside the window

The breaths and other intervals in an EIT file can lie partly inside the window. The setting `partial` says what happens to them:

| `partial` | A breath partly inside the window |
|---|---|
| `"drop"` (default) | is left out. Only the breaths that lie completely inside the window stay. |
| `"keep"` | stays whole, also the part outside the window. |
| `"cut"` | is cut at the edges of the window. |

A list of intervals can store its own choice in `metadata["partial"]`. Without a `partial` setting, the slice uses that choice, and `"drop"` when there is none. A device mark stays when its time is at or after the first kept frame and before the first frame after the window, so a mark between the last kept frame and the next frame stays too.

### The times after a slice

The kept samples keep their times. For an EMG recording that starts at 0 s, a slice from 10 s to 20 s keeps samples whose times run from 10 s up to 20 s, and its breaths and signals have these times too. The recording stores the time of its first sample in `metadata["first_time"]`. A ventilator recording from its own file without times from the reader gets them in `"time"`, next to `"array"`, when its first samples are removed.

The start time of the recording moves later by the time removed at the start. So each kept sample has the same time on the shared clock before and after the slice.

### A window outside the recording

A window that lies partly outside a recording keeps the samples that are inside. A window without any sample of the recording gives an error that shows the time range of the recording on its own clock.

## All ways to slice

| # | Call | What it slices | Settings |
|---|---|---|---|
| 1 | `session.slice_emg(...)`, step `emg.slice_recording` | The EMG recording, and the ventilator channels in the same file (for example the airway pressure in a Biopac export) | `start_time`, `end_time`, `clock`, `end_inclusive` |
| 2 | `session.slice_eit(...)`, step `eit.slice_recording` | The EIT recording (pixel data, global impedance, other channels, markers, breaths), and the ventilator data in the same `.bin` file | `start_time`, `end_time`, `clock`, `end_inclusive`, `partial` |
| 3 | `session.slice_ventilator(...)`, step `ventilator.slice_recording` | The separate ventilator recordings (loaded with `source="ventilator"`): the one with this `name`, or all | `start_time`, `end_time`, `clock`, `end_inclusive`, `name` |
| 4 | Step `eit.slice_signal` | One M3Resp `Signal` in a workflow. The loaded recording stays as it is. | `start`, `end`, `mode` (`"index"` or `"time"`), and in time mode `clock` and `end_inclusive` |
| 5 | `session.cut_sequence(sequence)`, or the `sequence` input of `eit.load`, `emg.load` and `ventilator.load` | All recordings of the sequence, cut at the same moment | The window and the start times in the sequence |
| 6 | `session.load_eit(..., first_frame=, max_n_frames=)`, step `eit.load` | Reads only a part of the EIT file | The number of the first frame and the number of frames |

- The session methods take the settings by name: `session.slice_eit(start_time=600.0, end_time=900.0)`.
- Ways 1 to 3 keep everything from the first sample when you leave out `start_time`, and everything up to the last sample when you leave out `end_time`.
- `eit.slice_signal` with `mode: index` keeps the samples from the index `start` up to the sample before the index `end`. With `mode: time` it uses the window rule above. With `clock: shared` it needs the session, which a workflow gives.
- The helper `m3resp.processing.slicing.slice_by_time` uses the same window rule, and `allow_empty=True` lets it give an empty result. `slice_intervals` and `slice_interval_list` in the same module cut a list of breaths with the `partial` rule.

## Slice ventilator data

The file of the ventilator data gives its clock, so it also gives the way to slice it:

| Ventilator data from | Slice it with |
|---|---|
| The EMG file, for example the airway pressure in a Biopac export | 1, `emg.slice_recording`, together with the EMG. The ventilator data keeps its own samples in the same window. |
| The EIT `.bin` file | 2, `eit.slice_recording`, together with the EIT, at the same frames |
| Its own file, loaded with `source="ventilator"` | 3, `ventilator.slice_recording` |

`slice_ventilator` refuses ventilator data from the EIT or EMG file, because a separate slice would move it out of line with its recording. Each separate ventilator recording can have its own start time (`"ventilator:<name>"`), so `slice_ventilator` can slice one of them and leave the others.

## Rules for the order of the steps

- Slice the recordings before the preprocessing. `slice_eit` and `slice_ventilator` refuse to run after the preprocessing of that modality, because the preprocessed results cover the whole recording. `slice_emg` runs, but it slices only the loaded EMG: the filtered EMG and the envelope in `session.signals` keep their full length.
- In a workflow, the steps after a slice use the sliced recording. `eit.slice_recording` gives it under the name of `eit.load` (`raw_eit`, the raw pixel impedance). `emg.slice_recording` gives it under the names of `emg.load` (`emg_recording`, `raw_emg_signals`). The raw signals of the sliced recording replace the full ones in `session.signals`.
- `slice_eit` selects the frames by their times. The times of a device can be a little uneven, so 100 s can hold a slightly different number of frames than the frame rate × 100 s.
- The older step names still work: `emg.slice` runs `emg.slice_recording`, and `eit.slice` runs `eit.slice_signal`.

## Example: slice two recordings at the same moment

Put an EIT recording and a separate ventilator file on the shared clock, then slice both from 600 s to 900 s on the shared clock:

```python
session.load_eit("recording.bin", vendor="draeger")
session.load_ventilator("ventilator.txt", source="ventilator")

# The ventilator started 40 s before the EIT.
session.synchronize_raw_modalities(
    offset_seconds={"eit": 0.0, "ventilator": -40.0}, reference_modality="eit"
)

session.slice_eit(start_time=600.0, end_time=900.0, clock="shared")
session.slice_ventilator(start_time=600.0, end_time=900.0, clock="shared")
```

The same in a {term}`workflow` file:

```yaml
- uses: eit.load
  with: { file_path: "@eit_file", vendor: draeger }
- uses: ventilator.load
  with: { file_path: "@ventilator_file", source: ventilator }
- uses: sync.raw_modalities
  with:
    offset_seconds: { eit: 0.0, ventilator: -40.0 }
    reference_modality: eit
- uses: eit.slice_recording
  with: { start_time: 600.0, end_time: 900.0, clock: shared }
- uses: ventilator.slice_recording
  with: { start_time: 600.0, end_time: 900.0, clock: shared }
```

## Example: slice one signal

Slice the global impedance for a breath detection window, and keep the recording whole:

```yaml
- id: detection_window
  uses: eit.slice_signal
  in: { signal: global_impedance }
  with: { start: 0, end: 1550, mode: index }
  out: { result: detection_signal }
```

## Where the code is

| What | File |
|---|---|
| The session methods `slice_emg`, `slice_eit`, `slice_ventilator`, `cut_sequence`, `cut_windows`, `join_windows` and `apply_sequence` | `src/m3resp/core/session.py` |
| The window rule, `partial` and the clock names | `src/m3resp/processing/slicing.py` (`time_slice_indices`, `slice_by_time`, `slice_by_index`, `slice_intervals`, `slice_interval_list`) |
| The slice of one recording | `src/m3resp/modalities/emg.py`, `eit.py`, `ventilator.py` (`sample_window`, `frame_window`, `keep_samples`, `keep_frames`), and `TimeWindow` in `modalities/time_window.py` |
| Pixel impedance, waveforms, device marks and breaths | `src/m3resp/eit/processing/slicing.py` (`slice_file_data`) |
| Sequences | `src/m3resp/synchronization/sequences.py` (`RecordingSequence`, `read_sequence`, `save_sequences`) |
| The join of the results of several windows | `src/m3resp/synchronization/window_join.py` (`join_window_sessions`, `join_window_values`), and the window runs of a workflow in `src/m3resp/workflows/engine/execution.py` |
| The workflow steps | `src/m3resp/workflows/steps/emg/slicing.py`, `eit/slicing.py`, `ventilator/slicing.py`, `sync.py` (`sync.read_sequence`) |
| Start times | `src/m3resp/synchronization/clock.py` (`SessionClock.move_start`, `shared_clock_shift`) |

Continue with {doc}`provenance`.
