# How to cut a session into sequences

This guide cuts the recordings of one session into named parts, for example one part for each PEEP step of a PEEP trial, and analyses each part on its own.

A {term}`sequence` names one or more time windows of a recording. For example, PEEP 12 can occur twice in a trial. A part holds the data and results for a sequence. You can access it through `session.sequence_results[name]` or `session.parts[name]`. A cut leaves the original recording available. See {doc}`../concepts/slicing` for the rules of each cut.

## Put the recordings on one clock

Load the recordings and give each one its {term}`start time` (see {doc}`synchronize-recordings`). A sequence stores these start times, so it is complete without the session.

```python
from m3resp import M3Session

session = M3Session()
session.load_eit("peep_trial.bin", vendor="draeger")
session.load_ventilator("peep_trial.bin", source="eit")
session.skip_synchronization()
```

Here the ventilator data comes from the EIT file, so both recordings have one clock. The first EIT frame is at 0 s on the shared clock.

## Make one sequence for each part

Give each sequence a name and its window as (start, end) in seconds on the shared clock. A window keeps the samples from the start up to the sample before the end, so neighbouring windows share no sample.

```python
from m3resp import RecordingSequence

peep_steps = (20, 18, 16, 14, 12, 10, 8, 6, 4, 2)
sequences = [
    RecordingSequence.from_session(
        session, f"PEEP {peep}", [(30.0 * index, 30.0 * (index + 1))]
    )
    for index, peep in enumerate(peep_steps)
]
```

`from_session` copies the start times and the synchronization methods of the session, and takes every loaded modality. Give `modalities=["eit"]` to cut only some of them.

## Save and read the sequences

Save the sequences to one YAML or JSON file, and read them back later or in another script:

```python
from m3resp.synchronization import read_sequences, save_sequences

save_sequences(sequences, "peep_trial.sequences.yaml")
sequences = read_sequences("peep_trial.sequences.yaml")  # a dict by name
```

The file holds, for each sequence, its name, windows, modalities, clock, start times and synchronization methods:

```yaml
sequences:
- name: PEEP 20
  windows:
  - [0.0, 30.0]
  modalities: [eit, ventilator]
  clock: shared
  start_times: {}
  sync_methods: {eit: none}
```

## Analyse each sequence

`cut_sequence` gives the part of a sequence and stores it in `session.parts` under the name of the sequence. Run the processing on the part:

```python
for name, sequence in sequences.items():
    part = session.cut_sequence(sequence)
    part.preprocess_eit(filter_mode="lowpass")
    tiv = part.interval_data.for_name("continuous_tivs")[0]
    print(name, len(tiv.values), "breaths")
```

The part has the loaders and the changed default settings of the session, and none of its results. `part.parameters["sequence"]` holds the sequence. The records of the part (`part.provenance`) start with the records of the session that describe the recordings: the loaded files, the synchronization and earlier cuts. A second cut with the same name stops with an error; give `overwrite=True` to replace the part.

Process each part on its own when the recording changes between the sequences, as at each step of a PEEP trial. A filter on the whole recording runs across those changes: a band-pass filter spreads each PEEP change into the breaths next to it and changes their TIV. A short part has its own problems; the next section shows how to use the results of the whole recording.

The example `examples/peep_trial_sequences/peep_trial_sequences.py` does this for a synthetic PEEP trial. For each PEEP step it finds the TIV and the pixel TIV, and the tidal volume, the driving pressure and the compliance from the ventilator data. Part of its output:

```text
 sequence breaths      TIV Pdrive     VT     C C ventral C dorsal
  PEEP 20       6   1728.4   10.0    346  34.6      0.27     0.38
  PEEP 12       6   2147.6   10.0    430  43.0      0.39     0.42
   PEEP 2       6   1351.9   10.0    270  27.0      0.34     0.17
```

After the trial the synthetic PEEP is 12 cmH2O again for 30 s. The example analyses both PEEP 12 periods as one sequence with two windows (see the next section):

```text
PEEP 12, in and after the trial: 12 breaths, mean TIV 2147.6 (window 1: 6 breaths, TIV 2147.6, window 2: 6 breaths, TIV 2147.6).
```

## Use the results of the whole recording

A short part gives less reliable results than the whole recording. The MDN filter measures the breathing rate and the heart rate on the part, with a 30 s Welch window, and the filters settle at the edges of the part. On the Sentec test recording (80 s, heart rate 56/min), four parts of 20 s processed on their own gave heart rates of 57, 97, 47 and 85/min, and a mean TIV up to 11 % lower than on the whole recording. Between 0 and 2 breaths per part were lost at the edges with the band-pass filter.

There are two ways to use the whole recording. The first keeps the processing of each part, with the rates of the whole recording:

```python
whole = session.preprocess_eit()
for sequence in sequences.values():
    part = session.cut_sequence(sequence)
    part.preprocess_eit(
        respiratory_rate_hz=whole["respiratory_rate_hz"],
        heart_rate_hz=whole["heart_rate_hz"],
    )
```

`part.processed["eit"]["rate_sources"]` says which rates were given and which were measured. Each rate that is not given is measured on the part.

The second processes the whole recording once and cuts the results:

```python
session.preprocess_eit()
for sequence in sequences.values():
    part = session.cut_sequence(sequence, keep_results=True)
```

With `keep_results=True` the part gets the results of the session inside its window: the signals (for example the filtered global impedance and the EMG envelope), the values per breath, the breaths and the pixel masks. A value per breath follows the `partial` rule stored with it (see {doc}`../concepts/slicing`); a breath in `session.events` is kept when it lies completely inside the window. The sample positions of the breaths (`start_index`, `extremum_index` and others) count from the first sample of the cut signal. `part.parameters["kept_results"]` names the kept results, and the records of the part include the processing of the session. `cut_windows` takes `keep_results=True` too.

| Order | Use it when |
|---|---|
| Cut, then process each part (the default) | a setting changes between the sequences, for example the PEEP, and a filter must not run across the change |
| Cut, then process with the rates of the whole recording | as above, with parts shorter than about 30 s |
| Process the whole recording, then cut with `keep_results=True` | the sequences are short and nothing changes that a filter would spread, for example several periods with the same setting |
| Process the whole recording with `rate_sections`, then cut with `keep_results=True` | the heart rate or the breathing rate changes during the recording, and the breaths are found over the whole recording (see {doc}`eit-processing-settings`) |

## Join several windows

A sequence can hold several windows, for example two periods with PEEP 12 in one trial, or one period with a cough left out. `session.cut_windows(sequence)` gives one new session for each window. Process each window session on its own, so no filter, moving baseline or breath detection runs across the time between two windows. Then join them with `session.join_windows`, which stores the joined results as one part under the name of the sequence:

```python
from m3resp import RecordingSequence

peep_12 = RecordingSequence.from_session(
    session, "PEEP 12", [(120.0, 150.0), (330.0, 360.0)]
)
windows = session.cut_windows(peep_12)
for part in windows:
    part.preprocess_eit(filter_mode="lowpass")
joined = session.join_windows(windows)  # also session.parts["PEEP 12"]
tiv = joined.interval_data.for_name("continuous_tivs")[0]
print(len(tiv.values), "breaths, mean TIV", tiv.values.mean())
```

The joined part holds:

| Result | In the joined part |
|---|---|
| Breaths and other events, values per breath (`IntervalData`) and values per event (`EventData`) | one list, in window order |
| A `ParameterResult` with one value per breath (a 1-D array), for example the EMG amplitude per breath | one result with the values of all windows |
| Other parameter results (for example the respiratory rate), quality flags, linked breaths and pixel masks | one item for each window |
| Signals | one signal with a gap in the time axis, for plots only |

Each joined item has its window number (1 for the first window) in `metadata["window"]`, and a joined result has the number of values of each window in `metadata["window_lengths"]`. A mean or median of the joined values uses all breaths of all windows. `joined.parameters["windows"]` holds the start time, the end time and the parameters of each window. `joined.processing_history` and `joined.provenance` hold the entries of each window, with the window number in their `parameters`. A window without values per breath gets NaN (or None) values, so the joined values keep one value per breath.

The breaths at the edges of each window follow the `partial` rule of a slice (see {doc}`../concepts/slicing`). Make each window long enough for the processing:

| Processing | Shortest useful window |
|---|---|
| EMG band-pass filter, gating ECG removal, RMS envelope | no limit; the results differ from those of the whole recording only in the first and last 0.15 s |
| EMG moving baseline | the baseline window, 7.5 s by default |
| EMG wavelet ECG removal | 15 s: its noise estimate uses a 15 s window, and the values in the first and last 7.5 s differ from those of the whole recording |
| EIT MDN filter and low-pass filter | 15 s; in a 10 s window the breath detection can miss breaths, and the rate detection uses a 30 s Welch window |
| EIT band-pass filter (0.05 Hz high-pass) | 40 s or more; the high-pass filter needs about 20 s to settle. Use the MDN or the low-pass filter for short windows |
| Ventilator breath detection | one breath |

## Export the parts and make one table

`session.export_summary(folder)` writes the files of the session, then a folder `sequences` with the file `sequences.yaml` (the sequence of each part), one file `<result>.csv` for each result with one number per breath (the table of `sequence_table`, for example `continuous_tivs.csv`), and one folder for each part with the same files. The folder of a part has the name of its sequence, with `_` for each of the characters `/ \ : * ? " < > |` and without dots and spaces at the end.

`session.sequence_table(name)` gives one table (a `pandas.DataFrame`) with a row for each breath of every part: the column `sequence`, the column `window` (the window number of a breath in a joined part), then the columns of `interval_data.csv`, for example `start_time`, `end_time` and `value`. The mean TIV of each PEEP step:

```python
table = session.sequence_table("continuous_tivs")
print(table.groupby("sequence", sort=False)["value"].mean())
```

## Use a sequence in a workflow

`sync.read_sequence` reads one sequence from a file. The load steps take it as their `sequence` input: each recording takes the start time from the sequence and keeps only its window.

```yaml
steps:
  - uses: sync.read_sequence
    with: { file_path: peep_trial.sequences.yaml, name: PEEP 12 }
  - uses: eit.load
    with: { file_path: "@eit_file", vendor: draeger }
  - uses: ventilator.load
    with: { file_path: "@eit_file", source: eit }
  - uses: eit.global_impedance
    in: { signal: raw_eit }
```

The sequence holds the start times, so the workflow needs no synchronization step. Load the EIT or EMG file before the ventilator data that comes from that file.

### Run the steps once for each sequence

`sync.read_sequences` reads the named selections from a file. Each step that uses a cut signal runs once per window. A step using only the original signal runs once even when it follows the cut. In this example the whole recording supplies the rates, and the MDN filter, breath detection and TIV calculation use each window separately.

```yaml
steps:
  - id: load
    uses: eit.load
    with: { file_path: "@eit_file", vendor: draeger }
  - id: rates
    uses: eit.detect_rates
    in:  { signal: raw_eit }
    out: { respiratory_rate_hz: whole_rr, heart_rate_hz: whole_hr }
  - id: sequences
    uses: sync.read_sequences
    with: { file_path: peep_trial.sequences.yaml }
  # Steps using step_eit run once per window.
  - id: cut
    uses: sync.cut_to_sequence
    in:  { signal: raw_eit, sequence: sequences }
    out: { result: step_eit }
  - id: mdn
    uses: eit.mdn_filter
    in:  { signal: step_eit, respiratory_rate_hz: whole_rr, heart_rate_hz: whole_hr }
  - id: global_impedance
    uses: eit.global_impedance
    in:  { signal: filtered_eit }
  - id: breaths
    uses: eit.detect_breaths
    in:  { signal: global_impedance }
  - id: tiv
    uses: eit.continuous_tiv
    in:  { signal: global_impedance }
  # Runs once, after all sequences.
  - id: table
    uses: sync.sequence_table
    with: { name: continuous_tivs }
```

To filter once, connect the filter to `raw_eit` and cut the filtered output. To estimate rates separately, connect `eit.detect_rates` to `step_eit`. Steps run in file order within each path. The file order also determines which results are available to later steps.

### Filter sections and detect breaths on the whole recording

Load the signal once. In the example above, replace the steps after `mdn` with the following steps. Use a sequence file whose windows cover the recording exactly once.

```yaml
  - id: restore
    uses: sync.recombine_signal
    in: {reference: raw_eit, signals: filtered_eit}
    out: {result: restored}
  - id: global
    uses: eit.global_impedance
    in: {signal: restored}
  - id: breaths
    uses: eit.detect_breaths
    in: {signal: global_impedance}
  - id: conditions
    uses: sync.read_sequences
    with: {file_path: conditions.yaml}
    out: {sequences: conditions}
  - id: select
    uses: sync.cut_intervals
    in: {intervals: breath_intervals, signal: global_impedance, sequence: conditions}
    out: {result: selected_breaths}
```

The two cuts can use different boundaries. Another calculation can still use `raw_eit`, `step_eit` or `restored`. To subdivide each section directly, connect the second cut to the first cut's output. Each child sequence must fit in one parent window on the same clock. Recombine the children against each parent, then recombine the parents against the original.

In Python, call `m3resp.synchronization.recombine_signal(reference, signals)` with a list or dictionary of sections cut from the same signal. Slicing and filtering preserve the source identity. Use the same loaded recording throughout. A new load has a separate identity. Each section must keep the original times, sampling rate, units and channel order. Overlaps raise an error. For incomplete coverage, explicitly supply a compatible full-length signal as `fill`. The output records the section boundaries and filled ranges in `metadata["recombination"]`.

Recombination keeps the original sampling times. A filter may still introduce errors near the two ends of each section. If a single filter is appropriate, filtering before cutting avoids additional filter boundaries. A joined trace from `join_windows` can contain gaps and is for plots only.

### Compare PEEP levels

Run `python examples/peep_trial_sequences/whole_recording.py` from the repository root. The script runs `whole_recording.yaml` on a synthetic trial. It filters each plateau, restores the recording and detects breaths once. It then selects complete breaths for each PEEP level and checks their TIV, tidal volume, driving pressure and compliance against direct Python calculations.

The two PEEP 12 windows contribute seven and six breaths. In the example with separate breath detection, each contributes six. The detector sees different neighbouring samples at the window boundaries. The examples illustrate two choices of processing order.

### Read and export results

- `result.outputs["step_eit"]["PEEP 12"]` gives the signal for a named sequence. For a sequence with several windows the workflow processes each window separately. The public result pools breaths and marks concatenated signals for plotting. Recombination uses the separate windows.
- `sync.sequence_table` collects one row per breath. When several sets contain the same result, give the output key of the intended set, for example `with: {name: continuous_tivs, selection: conditions}`. A later calculation can still use the sections.
- Session exports include the parts under `sequences/`. Step records identify the selection path, sequence and window. Cancellation skips pending exports and retains completed work.
- When migrating a workflow, check the `whole_recording_step` diagnostic. Connect the cut signal to any step that should run separately. Combine results across unrelated sets only after collecting each set.

## Limits

- `cut_sequence` and `apply_sequence` take a sequence with one window. Use `cut_windows` or a workflow for several windows.
- Ventilator data from the EIT or EMG file shares the clock of that file. Include the corresponding modality when cutting the session.
- The workflow retains intermediate results for reuse. Memory use depends on the number, duration and overlap of the selected windows.
