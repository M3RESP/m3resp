# Workflows

A {term}`workflow` file is a YAML or JSON file with a list of {term}`steps <step>`. M3Resp runs the steps in order. Each step reads {term}`results <result>` by name, does one calculation and writes its results under a name. Before the run, M3Resp checks that each input of a step comes from an earlier step.

This page describes all parts of a workflow file. For the tasks, see {doc}`how-to/write-a-workflow`, {doc}`how-to/check-a-workflow` and {doc}`how-to/add-a-step`. A {term}`preset` (`session.run_preset("eit")`) is a short, built-in alternative to a workflow file (see {doc}`developer/preset-contracts`).

## Run a workflow

From the command line:

::::{tab-set}
:sync-group: installer

:::{tab-item} pip
:sync: pip

```bash
m3resp run examples/multimodal_example/multimodal.workflow.yaml
```
:::

:::{tab-item} uv
:sync: uv

```bash
uv run m3resp run examples/multimodal_example/multimodal.workflow.yaml
```
:::
::::

From Python:

```python
from m3resp import run_spec, run_workflow

result = run_spec("examples/multimodal_example/multimodal.workflow.yaml")
print(result.status)  # succeeded
print(result.resolved_output_dir)  # the folder with the result files
```

| Function | What it runs |
|---|---|
| `run_spec(path)` | The steps, then the `outputs` section: the result files, the figures and the run manifest |
| `run_workflow(spec)` | Only the steps. `spec` is a path, a dictionary or a `WorkflowSpec`. |

Both return a `WorkflowResult`:

| Field or method | Contents |
|---|---|
| `status` | `"succeeded"`, `"failed"` or `"cancelled"` |
| `value(name)` | One result of the run, by name, for example `result.value("breath_intervals")` |
| `outputs` | All results of the run, by name |
| `session` | The {term}`session` with all recordings and results |
| `warnings` | The Python warnings of the steps |
| `step_records` | One record per step, with its status and time |
| `resolved_output_dir`, `manifest_path` | The results folder and the run manifest |
| `run_id`, `processing_run_id`, `started_at`, `finished_at`, `duration_seconds` | The identifiers and the times of the run |

## An example workflow file

```yaml
name: my-workflow

inputs:
  eit_file: ../data/subject.bin   # use it in a step as "@eit_file"
  vendor: draeger

outputs:
  dir: ../output/results
  mode: automatic
  timestamped: true

steps:
  - uses: eit.load
    with: { file_path: "@eit_file", vendor: "@vendor" }

  - uses: eit.detect_rates
    in: { signal: raw_eit }
    with: { subject_type: adult }

  - uses: eit.mdn_filter
    in: { signal: raw_eit }

  - uses: eit.global_impedance
    in: { signal: filtered_eit }

  - uses: eit.detect_breaths
    in: { signal: global_impedance }

  - uses: metric.interval_cv
    in: { intervals: breath_intervals }
    out: { cv: breath_duration_cv }
```

## The keys of a step

| Key | Contents |
|---|---|
| `uses` | The name of the step, for example `eit.detect_breaths` |
| `id` | An optional fixed name of this step in the file (see {ref}`workflow-step-ids`) |
| `in` | Which result each input of the step reads: `{input name: result name}`. Without `in`, the step reads its default result. |
| `with` | The {term}`settings <setting>` of the step |
| `out` | New names for the results of the step: `{result name: new name}`. Use it to run the same step twice and keep both results. |

In `with`, a text that starts with `@` is a value from `inputs`, also inside lists and dictionaries: `with: {paths: ["@a", "@b"]}`. Write `@@text` for the text `@text`.

M3Resp reads a relative file path in a step (for example `file_path` of `eit.load`) and in `outputs.dir` from the folder of the workflow file.

## The sections of a workflow file

| Section | Contents |
|---|---|
| `name` | The name of the workflow, for the log |
| `schema_version` | `1` for strict checks (see {ref}`workflow-strict`) |
| `description` | A short text about the workflow |
| `inputs` | Values that the steps use with `@name`, for example file paths |
| `outputs` | The results folder and the result files (see {ref}`workflow-outputs`) |
| `experiment` | Study details for the file names of `export.rotarc_result`: `subject_id`, `mode`, `timepoint`, `run_identifier`, `selection` (default `"selected"`) |
| `metadata` | Free notes about the study, the site or the session, as a dictionary |
| `execution` | `error_policy` (only `fail_fast`) and `seed`. M3Resp records the seed, but no step uses it. |
| `steps` | The list of steps |

(workflow-outputs)=
## The outputs section

| Setting | Default | Meaning |
|---|---|---|
| `dir` | None | The results folder. Without `dir`, M3Resp writes no files. |
| `mode` | Set by M3Resp | What happens after the steps (see the next table) |
| `timestamped` | `true` | Each run writes to its own subfolder `<dir>/YYYYMMDD_HHMMSS` |
| `summary_json` | `true` | Write `summary.json` |
| `event_csvs` | `true` | Write one CSV file per list of events |
| `parameters_csv` | `false` | Write `parameters.csv` |
| `postprocessing` | `false` | Add the EMG results of `postprocess_emg` |
| `structured_export` | `false` | Write the other result files (see {doc}`how-to/export-results`) |
| `figures` | `false` | Save the figures |
| `checksums` | `false` | Add a SHA-256 checksum of each input file to the run manifest |

| `mode` | What happens after the steps |
|---|---|
| `automatic` | M3Resp writes the result files after a successful run. Use it for a workflow without an `export.*` step. |
| `explicit` | The `export.*` steps write the files. M3Resp writes the run manifest and the figures. |
| `none` | M3Resp writes no result files, figures or run manifest. The `export.*` steps still run. |

- With `schema_version: 1`, set `mode` when you set `dir`. Without `schema_version`, M3Resp selects `explicit` if the file has an `export.*` step, else `automatic`, and gives a `FutureWarning`.
- M3Resp saves the figures only after a successful run. After a failed or cancelled run, the files of the finished steps stay.
- All export paths of one run use the same results folder, also with `timestamped: true`. A step of your own can read this folder from `_resolved_output_dir` (see {doc}`how-to/add-a-step`).

(workflow-strict)=
## Strict and lenient files

| | Without `schema_version` | `schema_version: 1` |
|---|---|---|
| Unknown key | Ignored | Error (`WorkflowSpecError`) |
| A setting that must be true or false, given as text (`"yes"`) | Converted, with a `FutureWarning` | Error |
| `outputs.mode` with `outputs.dir` | Optional | Required |

With `schema_version: 1`, true and false are the YAML words `true` and `false` (also `yes`, `no`, `on` and `off` without quotes), or `true` and `false` in JSON. Both kinds of files give the same steps and the same results. Use `schema_version: 1` for new files.

(workflow-step-ids)=
## Step identifiers

Each step has an `id`. If you do not give one, M3Resp makes `step_<position>_<name>`, for example `step_003_eit.detect_breaths`. This identifier changes when you add or move steps. Give an `id` to a step that other tools must find again, for example in `run_manifest.json`:

```yaml
steps:
  - id: detect_breaths
    uses: eit.detect_breaths
    in: { signal: global_impedance }
```

The `id` of each step must be different from the others.

(workflow-command-line)=
## The command line

| Command | What it does |
|---|---|
| `m3resp run file.yaml` | Runs the workflow. `--dry-run` shows the steps and runs nothing. `--debug` shows the full Python error. Ctrl-C stops the run after the current step. |
| `m3resp validate file.yaml` | Checks the file (see {doc}`how-to/check-a-workflow`). `--readiness` also checks the input files and the packages. `--json` gives the report as JSON. |
| `m3resp steps` | Lists all steps. A step that needs a package that is not installed is marked `[missing_optional_dependency]`. `--details` adds the settings and the results of each step. `--json` gives JSON. |
| `m3resp describe <step>` | Shows all details of one step, for example `m3resp describe eit.detect_rates` |

If you installed M3Resp with uv, put `uv run` in front of each command, for example `uv run m3resp steps`.

| Exit code | Meaning |
|---:|---|
| 0 | Success |
| 1 | A wrong command or option |
| 2 | The workflow file has an error, or M3Resp cannot read it |
| 3 | Readiness error, for example a missing input file |
| 4 | A step failed during the run |
| 5 | The run was cancelled |

## Built-in steps

Run `m3resp steps` for the list of all steps. The groups are:

| Group | Steps for |
|---|---|
| `eit.*` | Load and slice EIT data, filter, find the rates and the breaths, calculate TIV, EELI, pixel breaths, pixel TIV, pixel EELI and lung regions |
| `emg.*` | Load and slice EMG data, filter, remove the ECG, find the baseline and the breaths, calculate the parameters and the quality checks |
| `ventilator.*` | Load and slice ventilator data, select the channels, find the breaths and the occlusions (Pocc) |
| `sync.*` | Put the recordings on the shared clock: `sync.raw_modalities`, `sync.skip`, `sync.estimate_offset`, `sync.apply_estimated_offset` (see {doc}`concepts/synchronization-overview`) |
| `metric.*` | Calculations on lists, for example the coefficient of variation of the breath durations |
| `export.*` | Write results to files: values, JSON, the session summary and the ROTARC result |

The steps that slice data (see {doc}`concepts/slicing`):

| Step | What it slices |
|---|---|
| `emg.slice_recording`, `eit.slice_recording` | The loaded recording, with all data in the same file. The start time of the recording moves, so it stays in line with the other recordings. Times in seconds from the first sample. |
| `ventilator.slice_recording` | Each separate ventilator recording (loaded with `source: ventilator`) |
| `eit.slice_signal` | One signal in the workflow. The loaded recording does not change. |

The older names `emg.slice` and `eit.slice` still work.

### Load EIT data

Two steps load EIT data:

| Step | Reads |
|---|---|
| `eit.load` | A Dräger, Sentec or Timpel file, with the M3Resp readers of `m3resp.eit.io`. `vendor` is required. `sample_frequency`, `first_frame` and `max_frames` are optional. |
| `eit.load_custom` | Any other file, with a loader that you write in Python. M3Resp calls it as `loader(file_path, vendor=None, **loader_options)`, and it returns an `m3resp.eit.io.EITFileData`. Any other return value gives a `TypeError`. |

Both steps give the same results (`raw_eit` and `raw_global_impedance`), so the next steps work with both. Give the loader to the run, or to the session as `M3Session(eit_loader=my_loader)`:

```python
from m3resp.workflows import run_workflow

result = run_workflow("my-workflow.yaml", eit_loader=my_loader)
```

Without a loader, `eit.load_custom` stops with an error.

A device can split one recording into several files. The `file_path` of both steps also takes a list of these files, in the order of the recording:

```yaml
- uses: eit.load
  with: { file_path: [part_1.bin, part_2.bin], vendor: draeger }
```

- `eit.load` reads each file and joins them into one recording, in the order of the list.
- Each file must start after the end of the file before it. If the files are in the wrong order or overlap, the workflow stops with an error that names the two files.
- A pause between two files stays in the time axis and gives a warning with its length, because the filters and the breath detection run across the pause.
- The files must come from the same device, with the same image size and sampling rate.
- `first_frame` and `max_frames` work only with one file, because the reader would apply them to each file. To slice the joined recording, use `eit.slice_recording`.
- `eit.load_custom` gives the list to the loader as it is.

### Ventilator channels

`ventilator.channels` selects `airway_pressure`, `flow` and `volume` by default. For a recording with only pressure, set `channels: [airway_pressure]`.

- M3Resp selects the channels by their names. If no name is known, it uses the positions 0, 1 and 2. An unknown name gives a warning.
- A channel number (for example `airway_pressure_channel: 0`, counted from 0) replaces the selection by name.
- The channels keep their recorded units. The Pocc pressure limits use the pressure unit, and the pressure time products use the pressure unit × s.
- With more than one pressure channel, the steps use the main airway pressure channel, also with names such as `airway_pressure__pod`.

## EMG and ventilator steps

The EMG and ventilator calculations are part of M3Resp (`m3resp.emg.processing`, `m3resp.processing`); many are ported from `resurfemg`, which is not needed to run them. Reading `.Poly5` files needs the `emg` extra (`python -m pip install -e ".[emg]"`, or `uv sync --extra emg`).

The steps pass M3Resp data to each other, as the EIT steps do:

- a `Signal` for each trace: `raw_emg`, `filtered_emg`, `ecg_cleaned_emg`, `emg_envelope`, `baseline`, `pressure_baseline`, and `ventilator_signals` (a mapping of channel name to `Signal`);
- a list of `Event`s for the ECG R peaks (`ecg_peaks`);
- a list of `BreathEvent`s for the breaths: `emg_breath_events`, `ventilator_breath_events` and `pocc_events` (the occlusions);
- an `IntervalData` for each value per breath, with the breaths as its intervals;
- a list of `QualityFlag`s for each check.

The steps also add their results to the session: the EMG traces to `session.signals`, the breaths to `session.events`, the values per breath to `session.interval_data` and the flags to `session.quality`.

| Step | Reads (besides the session) | Main settings | Results |
|---|---|---|---|
| `emg.load` | | `file_path`, `loader_options` | `emg_recording`, `raw_emg_signals` (one `Signal` per channel) |
| `emg.slice_recording` | | `start_seconds`, `end_seconds` (default: to the end) | `emg_slice`, `emg_recording`, `raw_emg_signals`. Also slices the ventilator channels from the same file. |
| `emg.preprocess` | | `channel`, `high_pass_hz` (20), `low_pass_hz` (500, at most 95% of the Nyquist frequency), `notch_base_frequency`, `notch_max_frequency`, `notch_quality_factor` (30), `notch_before_bandpass` (`false`) | `raw_emg`, `filtered_emg`. `emg.select_channel`, `emg.notch_filter` and `emg.bandpass_filter` in one step. |
| `emg.select_channel` | | `channel` | `raw_emg` |
| `emg.notch_filter` | `filtered_emg` | `base_frequency` (Hz, required), `max_frequency` (the Nyquist frequency), `quality_factor` (30) | `filtered_emg` |
| `emg.bandpass_filter` | `raw_emg` | `high_pass_hz` (20), `low_pass_hz` (500, at most 95% of the Nyquist frequency) | `filtered_emg` |
| `emg.ecg_detect_peaks` | `filtered_emg` | `ecg_channel`, `peak_fraction` (0.4), `peak_width_seconds`, `peak_distance_seconds`, `bandpass_filter` (`true`) | `ecg_peaks` |
| `emg.ecg_gating` | `filtered_emg`, `ecg_peaks` | `gate_width_seconds` or `gate_width_samples`, `fill_method` (0 to 3, default 3) | `ecg_cleaned_emg`, `ecg_gating_captures` (the gate mask and gate edges) |
| `emg.ecg_wavelet_denoising` | `filtered_emg`, `ecg_peaks` | `hard_thresholding` (`true`), `levels` (4), `wavelet_type` (`"db2"`), `fixed_threshold` (4.5) | `ecg_cleaned_emg`, `ecg_wavelet_captures` (the wavelet coefficients, thresholds and gates) |
| `emg.envelope` | `ecg_cleaned_emg`, else `filtered_emg` | `window_seconds` (0.25), `method` (`"rms"`, `"arv"` or `"median"`) | `emg_envelope` |
| `emg.moving_baseline` | `emg_envelope` | `window_seconds` (7.5), `step_seconds` (0.2), `percentile` (33) | `baseline` |
| `emg.slopesum_baseline` | `emg_envelope` | `window_seconds`, `step_seconds`, `percentile`, `augmented_percentile` (25), `moving_average_seconds` (0.5), `percentile_window_seconds` (1.0) | `baseline`, `baseline_captures` (the running mean and standard deviation, among others) |
| `emg.detect_breaths` | `emg_envelope`, `baseline` (optional) | `min_breath_width_seconds` (0.2), `distance_seconds` (0.5: closer peaks are one breath), `prominence_factor` (0.5) | `emg_breath_events`, start and end at the peak |
| `emg.onoffpeak_baseline_crossing` | `emg_envelope`, `emg_breath_events`, `baseline` | | `emg_breath_events` with start and end, `start_end_validity_flags` |
| `emg.onoffpeak_slope_extrapolation` | `emg_envelope`, `emg_breath_events` | `slope_window_seconds` | `emg_breath_events` with start and end, `start_end_validity_flags` |
| `emg.time_to_peak`, `emg.pseudo_slope`, `emg.amplitude`, `emg.time_product`, `emg.area_under_baseline` | `emg_envelope`, `emg_breath_events`, `baseline` (where needed) | see `m3resp describe <step>` | one `IntervalData` each, under the step name |
| `emg.respiratory_rate` | `emg_envelope`, `emg_breath_events` | `outlier_percentile` (33), `outlier_factor` (3) | `respiratory_rate`: one `ParameterResult` in Hz, the median breath-to-breath rate, as the EIT rate |
| `emg.snr_pseudo` | `emg_envelope`, `emg_breath_events`, `baseline` | | `snr_pseudo` (an `IntervalData`) |
| `emg.percentage_under_baseline` | `emg_envelope`, `emg_breath_events`, `baseline` | `aub_window_seconds` (5), `aub_threshold` (40) | `percentage_under_baseline_flags` |
| `emg.detect_local_high_aub` | `area_under_baseline` | `threshold_percentile`, `threshold_factor` | `detect_local_high_aub_flags` |
| `emg.detect_extreme_time_products` | `time_product` | `upper_percentile`, `upper_factor`, `lower_percentile`, `lower_factor` | `detect_extreme_time_products_flags` |
| `emg.evaluate_bell_curve_error` | `emg_envelope`, `emg_breath_events`, `time_product` | `bell_window_seconds`, `bell_threshold` | `evaluate_bell_curve_error_flags` |
| `emg.evaluate_event_timing` | `emg_breath_events`, `ventilator_breath_events` | `min_delta`, `max_delta`, `pairing_tolerance_seconds` | `evaluate_event_timing_flags` |
| `emg.evaluate_respiratory_rates` | `emg_envelope`, `emg_breath_events`, `ventilator_respiratory_rate` | `minimum_fraction` | `evaluate_respiratory_rates_flag` |
| `emg.interpeak_dist` | `ecg_peaks`, `emg_breath_events` | `threshold` (1.1) | `interpeak_dist_flag` |
| `emg.remove_invalid_breaths` | `emg_breath_events`, and the values per breath to filter | `flag_names` (`["start_end_validity"]`) | `valid_emg_breath_events`, `valid_breaths` |
| `ventilator.load` | | `file_path`, `source`, `name` | `ventilator_recording` |
| `ventilator.slice_recording` | | `start_seconds`, `end_seconds` (default: to the end), `name` | `ventilator_slice`. Refuses ventilator data from the EIT or EMG file. |
| `ventilator.channels` | `ventilator_recording` | `channels`, `airway_pressure_channel`, `flow_channel`, `volume_channel`, `fs` | `ventilator_signals` |
| `ventilator.detect_breaths` | `ventilator_signals` (with `volume`) | `breath_width_seconds` (0.5: the shortest peak, and the width of each breath) | `ventilator_breath_events` |
| `ventilator.detect_pressure_breaths` | `ventilator_signals` (with `airway_pressure`) | `smoothing_seconds` (0.2), `min_depth` (0.15, pressure unit), `min_interval_seconds` (2.0), `breath_width_seconds` (0.5) | `ventilator_breath_events` (one breath per pressure dip, at its lowest point; for spontaneous breathing only) |
| `ventilator.respiratory_rate` | `ventilator_breath_events`, `ventilator_signals` | `outlier_percentile`, `outlier_factor` | `ventilator_respiratory_rate`: one `ParameterResult` in Hz, as `emg.respiratory_rate` |
| `ventilator.find_occluded_breaths` | `ventilator_signals` | `peep` (default: estimated from the volume channel) | `pocc_events`, start and end at the pressure minimum |
| `ventilator.pocc_intervals` | `ventilator_signals`, `pocc_events` | `baseline_window_seconds` (7.5), `baseline_step_seconds` (0.2), `baseline_percentile` (33): a moving baseline of the airway pressure | `pocc_events` with start and end, `pressure_baseline` |
| `ventilator.pocc_time_product` | `ventilator_signals`, `pocc_events`, `pressure_baseline` | `include_aub` (`true`: adds the area under the baseline, as the PTPocc of resurfemg), `aub_window_seconds` (5) | `pocc_time_products` (an `IntervalData`, pressure unit × s) |
| `ventilator.pocc_quality` | `ventilator_signals`, `pocc_events`, `pocc_time_products` | `dp_up_10_threshold`, `dp_up_90_threshold`, `dp_up_90_norm_threshold` | `pocc_quality_flags` (one per occlusion, with `dp_up_10`, `dp_up_90` and `dp_up_90_norm` in its metadata) |
| `ventilator.detect_non_consecutive_manoeuvres` | `ventilator_breath_events`, `pocc_events` | | `detect_non_consecutive_manoeuvres_flags` |

`m3resp describe <step>` gives all settings of a step, with their units and defaults.

### Channels and sampling rates

- The `channel` of `emg.preprocess` and `emg.select_channel` is a channel number of the loaded file, counted from 0. It is not a channel name.
- `emg.ecg_detect_peaks` finds the R peaks in `filtered_emg`. To use another trace, connect it with `in`, for example `in: { signal: raw_emg }`. `ecg_channel` selects a separate ECG channel of the file instead. On EMG that is high-pass filtered above 20 Hz, a heartbeat can give two peaks; compare the number of peaks with the heart rate.
- The EMG and the ventilator data can have different sampling rates. Each breath carries its own sampling rate, and the timing steps compare times in seconds.
- The default `min_breath_width_seconds` of `emg.detect_breaths` is 0.2 s. For noisy recordings, raise `min_breath_width_seconds` or `prominence_factor`.

### The order of the EMG steps and the envelope

The EMG steps run in this order:

```text
emg.select_channel -> emg.notch_filter (optional) -> emg.bandpass_filter
  -> ECG removal (emg.ecg_detect_peaks, then emg.ecg_gating or emg.ecg_wavelet_denoising)
  -> emg.envelope -> baseline -> emg.detect_breaths -> start and end of the breaths
```

- The notch filter can also come before the band-pass filter (`notch_before_bandpass` of `emg.preprocess`).
- `emg.preprocess` runs the first three steps as one step, with all their settings. To change the order, or to add a step of your own between them, use the separate steps.
- Each step reads and writes fixed names (see the table), so the steps connect without `in` and `out`. A new trace replaces the traces that were computed from the old one in `session.processed["emg"]`: for example a new `filtered_emg` removes the old ECG-cleaned trace and envelope.

Only `emg.envelope` calculates the envelope. It uses `ecg_cleaned_emg` if there is one, else `filtered_emg`.

```yaml
- uses: emg.select_channel
  with: { channel: 1 }

- uses: emg.bandpass_filter
  with: { high_pass_hz: 20.0, low_pass_hz: 500.0 }

- uses: emg.notch_filter
  with: { base_frequency: 50.0 }

- uses: emg.ecg_detect_peaks
  with: { peak_fraction: 0.2 }

- uses: emg.ecg_wavelet_denoising

- uses: emg.envelope
  with: { window_seconds: 0.25, method: rms }
```

(workflow-ecg-removal)=
### Remove the ECG: gating or wavelet denoising

`emg.ecg_gating` and `emg.ecg_wavelet_denoising` both write `ecg_cleaned_emg`. Use one of them:

```yaml
- uses: emg.preprocess
  with: { channel: 1 }

- uses: emg.ecg_detect_peaks

- uses: emg.ecg_gating  # or emg.ecg_wavelet_denoising

- uses: emg.envelope
```

- The `fill_method` of gating: 0 fills the gap with zeros, 1 interpolates between its edges, 2 uses the mean of a segment before the gap, 3 uses a running RMS (default).
- Wavelet denoising makes the signal longer with zeros, to a multiple of `2**levels`, for its calculation. It cuts the cleaned signal and the thresholds back to the original length; the wavelet coefficients in `ecg_wavelet_captures["decomposition"]` keep the longer length.

### Baseline: moving or slope sum

`emg.moving_baseline` and `emg.slopesum_baseline` both write `baseline`. Use one of them. The slope-sum baseline also gives its in-between results (the running mean and standard deviation, among others) in `baseline_captures`.

### Quality flags

- Each check gives a `QualityFlag` that passed or failed, one per breath or per occlusion, or one for the whole recording (`emg.evaluate_respiratory_rates`, `emg.interpeak_dist`).
- `emg.snr_pseudo` is a measurement, not a check: it gives an `IntervalData` with the SNR of each breath and no flags.
- A check whose inputs are missing does not run and gives no flag: if a flag exists, the check was performed.
- A flag per breath has `breath_id` = the position of the breath in the list, counted from 0, and the start and end time of the breath. `emg.remove_invalid_breaths` finds the breaths of the flags by these.

### Pocc steps

`ventilator.pocc_quality` needs the end of each occlusion and the pressure time products. Run these steps first:

```text
ventilator.find_occluded_breaths  ->  pocc_events (at the pressure minimum)
ventilator.pocc_intervals         ->  pocc_events (with start and end), pressure_baseline
ventilator.pocc_time_product      ->  pocc_time_products
ventilator.pocc_quality              (needs all of the above)
```

The default limits of `ventilator.pocc_quality` (`dp_up_10_threshold=0.0`, `dp_up_90_threshold=2.0`, `dp_up_90_norm_threshold=0.8`) are the limits of `resurfemg` for the pressure rise after the release of the occlusion (Warnaar et al. 2024).

### Pairing EMG and ventilator breaths

`emg.evaluate_event_timing` pairs each EMG breath with the nearest ventilator breath whose peak is within `pairing_tolerance_seconds` (default: half the median ventilator breath period). A missed or extra breath does not shift the later pairs. The breaths without a partner are not checked; together they give one warning flag, `evaluate_event_timing_unpaired`. Both recordings must be synchronized.

### Values per breath

The values per breath (`IntervalData`) go to the interval data files of `session.export_summary` (see {doc}`how-to/export-results`). In-between arrays such as gate masks and wavelet coefficients stay in the `*_captures` results of the workflow and are not exported.

## Example workflow files

The `examples` folder has these workflow files. Run them from the M3Resp source folder.

| File | What it does |
|---|---|
| `examples/multimodal_example/multimodal.workflow.yaml` | A short EIT, EMG and ventilator workflow, easy to read from start to end |
| `examples/eit_full_preprocessing/eit-full.workflow.yaml` | All EIT steps: loading, rates, MDN filter, breaths, TIV, EELI, pixel breaths, pixel TIV and the four lung region steps |
| `examples/emg_full_preprocessing/emg-full.workflow.yaml` | All EMG and ventilator steps: loading, ECG removal, baseline, breaths, start and end of breaths, parameters, Pocc and the ten quality checks |
| `examples/multimodal_full/multimodal-full.workflow.yaml` | All steps of the three modalities, with `sync.raw_modalities` before the processing |
| `examples/ROTARC_example/breath-duration.workflow.yaml` | The coefficient of variation of the EIT breath durations, written as a ROTARC result file |
| `examples/multidomain_recording1/recording1_a2.workflow.yaml` | The EMG analysis of one time window of a real diaphragm recording: notch filter, band-pass filter, wavelet ECG removal, median envelope and breaths. It needs `tests/data/TestPS3.txt`, which is not in the repository. |

All examples except the last one use the synthetic recordings in `tests/data`. The examples `eit-full`, `emg-full`, `multimodal-full` and `breath-duration` use `schema_version: 1`, a fixed `id` for each step and an explicit `outputs.mode`.

::::{tab-set}
:sync-group: installer

:::{tab-item} pip
:sync: pip

```bash
m3resp run examples/eit_full_preprocessing/eit-full.workflow.yaml
```
:::

:::{tab-item} uv
:sync: uv

```bash
uv run m3resp run examples/eit_full_preprocessing/eit-full.workflow.yaml
```
:::
::::

## Run events, cancellation and errors

`run_spec` and `run_workflow` accept two optional arguments, `event_sink` and `cancellation_token`:

- `event_sink` is a function that M3Resp calls at each event of the run: `workflow_started`, `step_started`, `step_completed`, `step_failed`, `step_warning`, `workflow_completed`, `workflow_failed` and `workflow_cancelled`. Use it, for example, for a progress bar.
- A `CancellationToken` stops the run: after `token.cancel()`, the current step finishes and the next step does not start. The status is then `"cancelled"`, and the finished results and the manifest stay. Ctrl-C in `m3resp run` does the same. A step that hangs does not stop with Ctrl-C. Stop it with Ctrl-\ or `kill`.
- M3Resp collects the Python warnings of each step in its step record and in `WorkflowResult.warnings`.
- If a step fails, M3Resp raises `WorkflowExecutionError`. It has the step (`step_id`, `position`, `operation_id`), the run (`run_id`, `started_at`), the step records up to the error, and the original error as its cause.

## The run manifest

With `outputs.dir` and a `mode` other than `none`, `run_spec` writes `run_manifest.json` to the results folder. It writes the file with `status: "running"` before the first step, and replaces it with the final status at the end, also after a failure or a cancellation. So a stopped run always leaves a manifest with its status.

The manifest has the run identifier, the status, the name of the workflow, the times, the `inputs`, each step record, the warnings, and an error block after a failure. M3Resp hides the values of `inputs` with `password`, `secret`, `token`, `credential` or `api_key` in their name. With `outputs.checksums: true`, it also has a SHA-256 checksum of each input file.

## Results in two forms

Some steps write the same result in two forms: an M3Resp object (`Signal`, `Event`, `ParameterResult` or `QualityFlag`) with its method and source, and the form of the outside package, for example a `pandas.Series`. Use the M3Resp object in new code. `m3resp steps --details` and `m3resp describe <step>` show the results of each step.

## For applications: WorkflowService

`m3resp.workflows.WorkflowService` is for an application, for example a graphical interface, that uses M3Resp. Each method takes a workflow (a path, a dictionary or a `WorkflowSpec`) and returns only JSON data:

```python
from m3resp.workflows import WorkflowService

service = WorkflowService()
service.list_capabilities(prefix="eit.")  # all eit.* steps
service.describe_capability("eit.detect_rates")  # one step
service.validate_workflow(spec, readiness=True)  # the check report
service.compile_workflow(spec)  # the steps that will run
service.run_workflow(spec, event_sink=..., cancellation_token=...)
```

For each step, `describe_capability` gives `"available"`, `"missing_optional_dependency"` or `"deprecated"`, without an import of the outside package. So an application can show the steps and their settings, and disable a step whose package is not installed.

## Where the code is

| File | Contents |
|---|---|
| `workflows/registry.py` | `@register_step` and the list of steps |
| `workflows/spec.py` | Reads and checks a YAML or JSON workflow file |
| `workflows/context.py` | `WorkflowContext`: the results of a run, with the session |
| `workflows/engine/` | `run_workflow` (`execution.py`), `run_spec` (`spec_runner.py`) and the checks (`diagnostics.py`) |
| `workflows/steps/` | The built-in steps |
| `workflows/utils.py` | Shared functions, for example `resolve_output_dir` for the results folder |
| `workflows/summaries.py` | The short summary of a session in the log after a run |

Continue with {doc}`how-to/write-a-workflow`.
