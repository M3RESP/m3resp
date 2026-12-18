# Changelog

## Added

- **`test_emg_processing_helpers.py`** (65 tests): module-level functions in `emg/processing/core.py`, plus the argument checks, postprocessing helpers and channel choice in `emg/processing/shared.py`. One known bug is marked `xfail(strict=True)`: an invalid sampling rate raises `MutuallyExclusiveArgsError` instead of `ValueError`.
- **`test_utilities.py`**: `_validate_incompatible_kwargs` (both copies), `capture_value` and `_require_sampling_frequency`. One known bug is marked `xfail(strict=True)`: a value of `0` is treated as "not set".
- **`test_processing_filters_validation.py`**: filter argument checks, captures, band-stop, harmonic notch, power loss and the missing-SciPy error. One known bug is marked `xfail(strict=True)`: a band reaching Nyquist crashes the harmonic notch.
- **`test_unit_and_metric_aliases.py`**: unit and metric alias normalization, registration, reset and save/load round trips in JSON and YAML.
- **`test_workflow_summaries.py`**: `summarize_eit`, `summarize_emg`, `summarize_multimodal`, output paths, result filenames, `write_json` and summary logging.
- **`test_export_steps.py`**: the `export.scalar_file`, `export.json_file`, `export.session_summary` and `export.rotarc_result` steps, including their required-field errors.
- **`test_emg_defaults.py`** (36 tests): the native default EMG pipeline in `emg/processing/defaults.py`, covering preprocessing, breath detection and postprocessing.
- **`test_resurfemg_porting.py`** (19 tests): mostly a copy of the tests in `test_emg.py`, using the older "pipeline" naming.
- **`regression/test_emg_native_port_equivalence.py`** (34 tests): the native EMG port must give exactly the same output as upstream ReSurfEMG.
- **`regression/test_gating_equivalence.py`** (15 tests): each `gate_ecg` helper compared against ReSurfEMG's `gating`.
- **`known_divergences.py`**: shared `xfail(strict=True)` markers for known native-vs-upstream differences, such as gating edges, wavelet thresholds, slope-sum baseline and event-timing defaults. It also defines `MISSING_TEST_DATA_FILE`.

## Removed

- **`test_emg.py::test_run_postprocessing_function_exposes_resurfemg_functions`**. `run_postprocessing_function` is now covered in `test_emg_processing_helpers.py`.

## Changed

- **The `ReSurfEMGAdapter` → `ReSurfEMG` migration** now applies across:
  - `test_emg.py`, `test_emg_slice.py`, `test_emg_native_outputs.py`, `test_emg_step_metadata.py`
  - `test_datamodel_recorder.py`, `test_session.py`, `test_structured_session.py`
  - `test_ventilator_modality.py`, `test_ventilator_multiple_recordings.py`, `test_ventilator_session_methods.py`
  - `test_multidomain_chain_options.py`, `test_biopac_txt_loader.py`, `regression/test_emg_equivalence.py`

  The imports now come from `m3resp.emg` and `m3resp.emg.io.loaders`.
- **`test_presets.py`, EMG preset:** the tests follow the new contract, where ECG detection, ECG removal and the envelope run inside `preprocess_emg` and take their options from `config["preprocess"]`.
  - **Removed:** the tests for calling the ECG steps separately, for supplied ECG peaks, and for the `ecg_removal` option checks.
  - **Added:** tests for moving-baseline defaults and overrides, skipping the baseline when there is no envelope, the unknown-baseline-key error, and rejecting moved or unknown config groups.
- **`test_emg_ecg_removal.py`:** `_build_gate_mask` is now a local copy in the test file, because it was removed from the source. The expected mask at the start of the record changed from `[0, 1]` to `[0, 1, 2]`.
- **`test_emg_granular_workflow.py`:** the reference run sets `remove_ecg=False` and states its baseline settings explicitly. The test now also compares the envelope.
- **`regression/test_emg_equivalence.py`:** preprocessing comparisons use `remove_ecg=False`. Fill method 3 is compared with `rtol=1e-15` instead of exact equality. The `GATE_CLIP_TO_0` marker is commented out.
- **`regression/test_processing_peak_interval_equivalence.py`:** comparisons of array-valued results now use `np.all(...)`.
- **`snapshots/workflow_specs/multimodal_full.json`:** `min_breath_width_seconds` changed from 1.0 to 0.85.
- **`test_emg_native_outputs.py`:** one test is skipped when the session recordings aren't on disk.
- **`test_example_specs.py`:** the `pytest.importorskip("resurfemg")` line is removed. In `test_ventilator_multiple_recordings.py` the same line is commented out.
- **All `test_emg*.py` files:** a docstring was added to every test and test class that lacked one, plus a module docstring for `test_emg.py`. The test code itself is unchanged.

## Unreleased

### Method text in the function docstrings

The API pages show the docstrings of functions and classes. The steps of a method, its settings, its limits and its reference are in the docstring of the function or class that does the work, for example `find_breaths`, `mdn_filter`, `detect_rates`, `find_pixel_breaths`, `watershed_lungspace`, the EIT readers and `SessionClock`. Each module docstring has one line on what the module holds, and the provenance block. Background for developers is on the docs pages: the order of the impedance steps on the "Pixel maps and masks" page, and the pixel map colours on the "Architecture" page. Closes #184.

### One naming style for signal names

Signal names and the keys of loaded EIT data use one style: lower case, the words joined by `_`, and the processing label or the device maker at the end. Closes #185.

- `global_impedance(...)` names its result `"global_impedance_<label>"`, for example `"global_impedance_mdn_filtered"`, and `EITRecording.raw_global_impedance` is `"global_impedance_raw"`. Before, the names were `"Global impedance (<label>)"` and `"Global impedance (raw)"`. The `eit_waveform` option of the synchronization plots is `"global_impedance_raw"`.
- The Draeger and Timpel readers give their waveforms, marks and events without brackets: `"minvalues_draeger"`, `"maxvalues_draeger"`, `"events_draeger"`, `"timing_errors_draeger"`, `"airway_pressure_timpel"`, `"flow_timpel"`, `"volume_timpel"`, `"minvalues_timpel"`, `"maxvalues_timpel"` and `"qrscomplexes_timpel"`.
- The ventilator channels of an EIT file are found with both forms: `normalize_channel_label` removes the device maker at the end of a label in brackets or as the last word.
- `docs/developer/coding_guidelines.md` gives the rule, and also the `:<name>` ending for the name of a variant result.

### EIT rates in double precision

`m3resp.eit.processing.detect_rates` and the step `eit.detect_rates` change the pixels to float64 before they make the spectra. For the float64 pixels of the EIT readers, the sum of the pixels is the global impedance. Before, the pixels were changed to float32. The rates change by less than 1e-6 of their value on the EIT test files, and the three captured spectra are float64. Closes #192.

- `scripts/make_eit_golden_files.py` runs the eitprocessing rate detection in float64, and `manifest.json` states this in `rate_detection_precision`. The golden files of the rates, the MDN filter, the global impedance, TIV and EELI, the pixel results and the lung space are made again. The reader, slicing and breath files have the same values.

### One rule for every slice

Every slice of a recording or a signal keeps the samples with `start_time <= t < end_time`. The slice times can be on the clock of the recording or on the shared clock of the session. See the concept page "Slicing data to a time window". Refs #165.

- `slice_eit`, `slice_emg` and `slice_ventilator` take their settings by name: `start_time`, `end_time`, `clock` (`"own"` or `"shared"`) and `end_inclusive`. `slice_eit` also takes `partial`, and `slice_ventilator` takes `name`. The steps `eit.slice_recording`, `emg.slice_recording` and `ventilator.slice_recording` take the same settings. They replace `start_seconds` and `end_seconds`, which counted from the first sample of the recording. With `clock="own"`, the times are the time values of the recording: for a Dräger file the time of day of the frames.
- `eit.slice_signal` takes `clock` and reads the session. `start_inclusive` is removed. `end_inclusive=True` keeps a sample at the end time.
- The EMG and ventilator slices use the same rule as the EIT slice. Before, they kept the sample nearest to each time.
- The kept samples keep their times. The EMG recording stores the time of its first sample in `metadata["first_time"]`, and the EMG signals, breaths, ECG peaks and values per breath use it. A ventilator recording from its own file gets its times in `metadata["time"]` when its first samples are removed. Ventilator data in the EMG file keeps its own samples in the window of the EMG.
- A window partly outside a recording keeps the samples inside. A window without samples gives an error that shows the time range of the recording.
- Breaths and other intervals partly inside the window: the setting `partial` is `"drop"` (default), `"keep"` or `"cut"`. A list of intervals can store its own choice in `metadata["partial"]`, which replaces `metadata["default_partial_inclusion"]`. A bound at exactly 0 s is a bound like any other.
- A device mark at the last kept frame stays.
- New functions `slice_intervals`, `slice_interval_list` and `interval_indices` in `m3resp.processing.slicing`.
- `peak_indices_from_events` takes `first_time`, so the step `emg.peak_indices` gives the right samples after a slice.
- Ventilator signals record their recording in `metadata["recording"]`, and `session.clock.signal_clock_shift(signal)` gives the shift of a signal to the shared clock.

### Sequences

A sequence is a named time window of the recordings of one session on the shared clock, for example one PEEP step of a PEEP trial. See the how-to "How to cut a session into sequences". Refs #194.

- New class `RecordingSequence` with the name, the windows, the modalities, the clock, and the start times and synchronization methods of the session. `RecordingSequence.from_session` makes one from a session. `save`, `save_sequences`, `read_sequence` and `read_sequences` write and read YAML and JSON files. A sequence can store several windows.
- `M3Session.cut_sequence(sequence)` cuts copies of the recordings to the window and stores the result as a part of the session, in `session.parts` under the name of the sequence. The part has the start times of the session, and those the sequence holds replace them. Its records start with the records of the session that describe the recordings (loaded files, synchronization, earlier cuts). The recordings of the session stay whole. A second part with the same name needs `overwrite=True`.
- `M3Session.sequence_table(name)` gives one table with a result per breath (for example `"continuous_tivs"`) of every part, with the columns `sequence` and `window`.
- `M3Session.export_summary` also writes a folder `sequences` with `sequences.yaml` and one folder for each part.
- `M3Session.apply_sequence(sequence, modality)` gives a loaded recording the start time of the sequence and cuts it to the window.
- New step `sync.read_sequence`. The steps `eit.load`, `eit.load_custom`, `emg.load` and `ventilator.load` take an optional `sequence` input.
- New example `examples/peep_trial_sequences/peep_trial_sequences.py`: a synthetic PEEP trial cut into ten sequences, with the TIV, the compliance and the pixel compliance of each PEEP step.

### Several windows in one sequence

A sequence with several windows, for example two periods with the same PEEP, is processed window by window, and the results are joined. No filter, moving baseline or breath detection runs across the time between two windows. See the section "Join several windows" of the how-to "How to cut a session into sequences".

- `M3Session.cut_windows(sequence)` gives one new session for each window. `parameters["sequence_window"]` holds the window number and its times. `M3Session.join_windows(windows)` joins the processed windows and stores them as one part of the session.
- New module `m3resp.synchronization.window_join`: `join_window_sessions` joins the results of the window sessions, and `join_window_values` joins one result. Breaths, values per breath and per-breath parameter results are put one after the other; other parameter results, quality flags, linked breaths and pixel masks are kept once for each window; signals get a gap in the time axis and are for plots only. Each item has its window number in `metadata["window"]`. The processing history and the provenance of each window are added with the window number in their `parameters`. A window without values per breath gets NaN or None values, so the joined values keep one value per breath.
- A workflow whose step gets a sequence with several windows runs the steps from that step on once for each window, then joins the outputs. The export steps run once, after the join, so they write the joined results. A cancelled run keeps the joined outputs of the windows that finished. `WorkflowResult.window_sessions` holds the session of each window, and `StepExecutionRecord.window` the window number. A window shorter than the longest window setting of the steps gives a `ShortDataWarning`.
- New constant `WAVELET_NOISE_WINDOW_SECONDS` (15 s) in `m3resp.emg.processing.ecg`: the window of the noise estimate of the wavelet ECG removal.
- The example `examples/peep_trial_sequences/peep_trial_sequences.py` also analyses PEEP 12 at the start and at the end of the trial as one sequence with two windows.

### Results of the whole recording for each sequence

A short part of a recording gives unreliable rates and loses breaths at its edges. The analysis of a sequence can use the results of the whole recording. See the section "Use the results of the whole recording" of the how-to "How to cut a session into sequences".

- `preprocess_eit_recording` and `M3Session.preprocess_eit` take `respiratory_rate_hz` and `heart_rate_hz`. A given rate replaces the measured one, for example the rate of the whole recording for a short part. Each rate that is not given is measured. The result holds `rate_sources` (`"given"` or `"measured"` for each rate).
- New `rate_sections` setting of `preprocess_eit_recording` and `M3Session.preprocess_eit`, with the new class `m3resp.eit.processing.RateSection`: the MDN filter runs on each section of the recording with the rates of that section, and the filtered sections form one filtered signal of the whole recording. Use it when the heart rate or the breathing rate changes during the recording. The result holds `rate_sections`, with the times, rates and rate sources of each filtered part. See the how-to "How to change the EIT processing settings".
- `M3Session.cut_sequence(sequence, keep_results=True)` and `cut_windows(sequence, keep_results=True)` also give the part the results of the session inside its window: signals, values per breath, breaths and pixel masks, with their sample positions counted from the start of the cut signals. `part.parameters["kept_results"]` names them, and the records of the part include the processing of the session. New module `m3resp.synchronization.result_cut`.
- `M3Session.export_summary` writes `sequences/<result>.csv` for each result with one number per breath (`sequence_table`, for example `continuous_tivs.csv`).
- New method `M3Session.add_part(part)`: stores a processed session as a part, under the name of the sequence in `part.parameters["sequence"]`.
- New step `sync.read_sequences`: reads all sequences of a file. The first step that gets them as its `sequence` input, and every step after it, run once for each sequence on a copy of the session, and each result is stored as a part of the session. The steps before it run once, on the whole recording, so their outputs (for example the rates of `eit.detect_rates`) can be inputs of the steps of each sequence. The first step of category `"collect"`, every step after it and the export steps run once, after all sequences. A part keeps a recording only when a step of its sequence loaded or cut it. Each output of the steps of the sequences is a dictionary of the value of each sequence. `StepExecutionRecord.sequence` holds the name of the sequence. Closes #217.
- New step `sync.cut_to_sequence`: cuts a raw or processed signal of any modality to the window of a sequence, for example the filtered pixel impedance of the whole recording.
- New step `sync.sequence_table` (category `"collect"`): one table of a result per breath of every part.

### Step settings in the step function

The settings of a step come from its function. The argument gives the name, the type and the default. The `Args:` entry of the docstring gives the description. The new `m3resp.workflows.Setting` marker gives the unit, the limits, the path kind and the "advanced" flag. See the how-to "How to add a step of your own".

- `register_step` reads the settings from the function when `parameters` is not given, and takes `writes` from the names of `output_artifacts` when `writes` is not given. A setting without a type, or of type `Any`, gives an error.
- `register_step(parameters_reviewed=...)` and `StepInfo.parameters_reviewed` are removed.
- `eit.continuous_tiv`: `tiv_method` is a setting with choices (`"choice"`) in the step description, as in `eit.pixel_tiv`.
- `emg.detect_breaths` has its own `variant` argument.
- Two defaults of the step functions now match the workflow default: `ventilator.detect_breaths(breath_width_seconds=0.5)` (was 0.25 s in a direct Python call) and `emg.ecg_detect_peaks(peak_distance_seconds=None)` (was 0.33 s).
- New type `GeometricRegion` in `m3resp.eit.roi`, with the 12 region names of `GEOMETRIC_REGIONS`.

### Changed default settings for a group of analyses

A defaults file lists the step settings that get another default value, for example for all analyses of one study group. Every other setting keeps the default of M3Resp. See the how-to "How to change the default settings".

- A workflow file gives a defaults file with the new key `defaults_file:` and can change defaults for its own steps in the new section `defaults:`. `m3resp run --defaults FILE` and `m3resp validate --defaults FILE` use another defaults file for one run.
- A setting takes its value from, in this order: the `with:` block of the step, the `defaults` section, the defaults file, the defaults of the session, and the default of M3Resp.
- `M3Session(defaults=...)` takes a defaults file or a dictionary of the same form. The session methods that run a step use its changed settings, for example `preprocess_emg` those of `emg.preprocess`. A workflow run on the session uses them too.
- `emg_moving_baseline` and `emg_slopesum_baseline` take None for a setting that the call leaves out. The `"emg"` preset passes only the baseline settings of its configuration.
- The new command `m3resp defaults` writes the default of every step setting in the form of a defaults file. `--steps PREFIX` limits it to some steps.
- New functions `m3resp.workflows.read_step_defaults`, `builtin_step_defaults` and `format_step_defaults`. `compile_workflow`, `collect_diagnostics`, `load_spec` and `run_spec` take the new arguments `defaults` or `defaults_file`.
- A defaults file or section with an unknown step or setting, a value that the setting does not accept, or a reference to a workflow input gives an error. `validate_workflow` reports it with the codes `invalid_defaults`, `invalid_defaults_file`, `unknown_default_step`, `unknown_default_setting` and `default_input_reference`.

### New step settings for fixed values

Values that were fixed in the code are now step settings. Their defaults are the old values, so the results do not change.

- `emg.detect_breaths`: `min_breath_width_seconds` (0.2 s), `distance_seconds` (0.5 s) and `prominence_factor` (0.5).
- `emg.preprocess`: `bandpass_order` (3). `emg.bandpass_filter`: `order` (3).
- `emg.ecg_detect_peaks`: `bandpass_high_pass_hz` (1.0 Hz), `bandpass_low_pass_hz` (the lower of 500 Hz and 0.95 × half the sampling rate) and `bandpass_order` (3) of the band-pass before the detection. The ECG events record these values.
- `emg.evaluate_bell_curve_error`: `bell_threshold` (40 %). `emg.evaluate_event_timing`: `min_delta_seconds` (0 s) and `max_delta_seconds` (no limit).
- `emg.respiratory_rate` and `ventilator.respiratory_rate`: `outlier_percentile` (33) and `outlier_factor` (3).
- `ventilator.detect_breaths`: `threshold_fraction` (0.25), `prominence_fraction` (0.10), `threshold_refined_fraction` (0.5) and `prominence_refined_fraction` (0.5). `detect_ventilator_breath_peaks` takes the same arguments.
- `ventilator.find_occluded_breaths`: `prominence_factor` (0.8), `min_width_seconds` (0.1 s) and `distance_seconds` (0.5 s).
- `eit.detect_rates`: `welch_overlap` (0.5).
- `eit.detect_breaths`: `averaging_window_seconds` (15 s), `amplitude_cutoff_fraction` (0.25), `invalid_data_removal_window_seconds` (0.5 s), `invalid_data_removal_percentile` (5) and `invalid_data_removal_multiplier` (4).
- `bandpass_filter_emg` and `detect_ecg_peaks` in `m3resp.emg.processing` take the band-pass order and cutoffs as arguments.

### One filter interface

The filters of `m3resp.processing.filters` (`butterworth_filter`, `lowpass_filter`, `highpass_filter`, `bandpass_filter`, `bandstop_filter`, `notch_filter` and `harmonic_notch_filter`) take a numpy array or a `Signal` (any `TimeSeries`) and give the same type.

- For a `Signal`, the filter takes the sample frequency from the `Signal` and runs along the first axis. The result has a copy of the time and the metadata, the processing state `"intermediate"` and the method of the filter, for example `"m3resp.processing.filters.butterworth_filter"`. The new argument `name` gives the name of the result.
- For an array, `sample_frequency` is needed.
- For arrays and Signals: a series of values with NaN at every sample (one pixel or one channel) stays NaN. A series with NaN or infinite values at some samples only gives a `ValueError`. Before, an array with any NaN gave a `ValueError`, and `notch_filter` and `harmonic_notch_filter` gave NaN without an error.
- A Butterworth order above `MAX_BUTTERWORTH_ORDER` (10) gives a `FilterSettingWarning` for all data. An order below 1 gives the message "The Butterworth order must be 1 or more".
- `m3resp.eit.processing.butterworth_filter_pixels` (before: `butterworth_filter_images`) and `MAX_EIT_BUTTERWORTH_ORDER` are removed. Call `butterworth_filter` with the pixel impedance. The step `eit.butterworth_filter` and `preprocess_eit_recording` give the same values, with the method `"m3resp.processing.filters.butterworth_filter"`.
- The captures of `harmonic_notch_filter` hold the data before and after all harmonics in `unfiltered_data` and `filtered_data`.

### One clock object in the session

The start times of the recordings and their synchronization records are in one object, `session.clock` (`SessionClock` in `m3resp.synchronization.clock`).

- `session.start_times` and `session.sync_methods` are `session.clock.start_times` and `session.clock.sync_methods`.
- The functions of `m3resp.synchronization.start_times` and `m3resp.synchronization.sync_methods` are methods of the clock, without the session argument: for example `session.clock.shared_clock_shift("eit")`, `session.clock.on_clock_of(breaths, "eit")` and `session.clock.warn_if_not_synchronized(...)`. The two modules are removed.
- `session.clock.move_start(modality, seconds)` moves the start time of a recording. `slice_emg`, `slice_eit` and `slice_ventilator` use it.
- The steps name the shared session data `session.clock` in place of `session.start_times` and `session.sync_methods`.
- The exported session summary keeps the keys `start_times` and `sync_methods`.

### Category tree

The categories of signals, parameter results, pixel maps and quality flags form a tree, in `m3resp/data/category_tree.yaml`. For example, `airway_pressure`, `esophageal_pressure`, `gastric_pressure` and `transpulmonary_pressure` are in the group `pressure`, and `airflow` is in the group `flow`.

- `is_category(category, group)` and `category_path(name)` in `m3resp.data` test and show the groups of a category.
- `for_category` of `SignalCollection`, `ParameterResultCollection` and `QualityReport` with a group gives the items of all categories in it.
- `"pressure"` is the group of all pressures and `"flow"` the group of all flows. They were aliases of `"airway_pressure"` and `"airflow"`.
- Category names may use spaces and hyphens: `"Airway pressure"` gives `"airway_pressure"`.
- The Timpel reader gives its pressure and flow the categories `airway_pressure` and `airflow`. The Draeger reader gives each waveform a category of the tree, for example `airflow` for "flow" and `esophageal_pressure` for "esophageal pressure (pod)".
- `StepArtifact` has a field `quantity`: the category that a step input needs or that a step output holds. The EIT, EMG and ventilator steps set it, for example `impedance` for the EIT pixel data.
- `validate_workflow` and `m3resp validate` give a `quantity_mismatch` warning when a connected output holds another quantity than the input needs. Before a step runs, a workflow run gives a `QuantityWarning` (a `DataWarning`) when an input value has a category of another quantity. Both warnings let the step run.

### Warning classes

Every m3resp warning has a class under `M3RespWarning` in `m3resp.core.exceptions`. `DataWarning` holds the warnings about the input data (`DeviceFileWarning`, `TimingErrorWarning`, `TimeAxisWarning`, `MissingValueWarning`, `OutsideDataWarning`, `UnsynchronizedDataWarning`), `ProcessingWarning` the warnings about a method and its result (`FilterSettingWarning`, `ShortDataWarning`, `RateRangeWarning`, `RateRangeEdgeWarning`, `BreathWarning`, `PixelMapWarning`, `UnfinishedMethodWarning`), and `OldNameWarning` (also a `FutureWarning`) the warnings for old names. The page "Warnings" in the concepts lists them.

- Turn a warning off with `warnings.filterwarnings("ignore", category=...)`. The switches `suppress_length_warnings` and `suppress_edge_case_warning` of `detect_rates`, `suppress_negative_warning` of `PixelMap`, and `suppress_zero_conversion_warning` and `suppress_all_nan_warning` of `PixelMask` are removed; a call that gives one of them raises a `TypeError`.
- `suppress_value_range_error` of `PixelMask` is called `allow_out_of_range`.
- `preprocess_eit_recording` and the step `eit.detect_rates` (also with `capture=True`) give the warning for data shorter than the Welch window.
- The warnings of the Draeger, Sentec and Timpel readers, of `find_pixel_breaths` and of the edge of the rate range were `RuntimeWarning`s. They are `DeviceFileWarning`, `TimingErrorWarning`, `BreathWarning` and `RateRangeEdgeWarning`, all `UserWarning`s.
- A workflow run keeps every warning of a step in its step record and sends it as a `step_warning` event, also a warning that a filter turns off.

### Named arguments in the EIT functions

The EIT functions take their data as the first argument and every other argument by name, for example `tiv_lungspace(pixels, breaths=breaths)` and `find_breaths(waveform, settings=settings)`. A call that gives these arguments by position raises a `TypeError`. The functions:

- `m3resp.eit.roi`: `breaths` and `signal` of `tiv_lungspace`, `amplitude_lungspace` and `watershed_lungspace`; `shape` of `geometric_mask`.
- `m3resp.eit.processing`: `settings` of `find_breaths` and `detect_rates`; `breaths` of `tidal_impedance_variation`, `end_expiratory_lung_impedance`, `pixel_tidal_impedance_variation`, `pixel_end_expiratory_lung_impedance` and `mean_breath_image`; `signal` and `breaths` of `find_pixel_breaths`; `mask` of `regional_impedance`; `lung_space` of `functional_impedance`. The parts of `find_breaths` in `m3resp.eit.processing.breath_detection` follow the same rule.
- `m3resp.eit.io`: `first_frame` and `max_n_frames` of `read_eit_file`, `read_draeger`, `read_sentec` and `read_timpel`.
- `m3resp.visualization`: `ax` of `plot_pixel_map`; `ax` and `labels` of `add_region_labels`; `time` of `eit_image_plot_data`; `start`, `end` and `step` of `eit_images_plot_data`; `settings` of `rate_spectrum_plot_data`; `session` of `save_eit_figures`; `values` of `scale_limits`, `pixel_colors` and `style_plot_data`.
- `m3resp.data`: `mask_name` of `masked_metadata`. `PixelBreaths` and `PixelMapStyle` take all fields by name.

`signal` of `amplitude_lungspace` and `watershed_lungspace` is optional. Without it, the functions use the sum of all pixels of each image. For masked pixel impedance, they raise a `ValueError` and ask for `signal`.

### Pixel impedance and the method of each EIT result

The docs, docstrings and error messages call the EIT data over time (frames, rows, columns) the pixel impedance. "Image" is one frame, as in `image_width`, `mean_breath_image` and `eit_image_plot_data`.


Each EIT function that makes a result has a `METHOD` constant with its public name, for example `"m3resp.eit.roi.watershed_lungspace"` in `m3resp.eit.roi.watershed`. The result and the provenance of its workflow step both use this constant. This now also holds for `geometric_mask`, `mdn_filter`, `global_impedance`, `regional_impedance`, `functional_impedance`, `detect_rates` and `breaths_to_interval_data`. The `NAME` and `PIXEL_NAME` constants are gone: the default name of each result is in the function signature.

### EIT needs no extra package

`pip install m3resp` reads, processes and plots EIT data. No file in `src/m3resp` imports eitprocessing, and every `eit.*` step has the status `"available"` in the base install. `tests/test_eit_without_eitprocessing.py` checks this with eitprocessing hidden.

Install options:

- `matplotlib>=3.9` is a main dependency, for the EIT figures.
- `interactive` installs `plotly`, for the interactive figures (`backend="plotly"`).
- `emg` installs `resurfemg` and `ipywidgets`, which `resurfemg.pipelines` needs when it loads.
- `all` installs `resurfemg`, `ipywidgets` and `plotly`.
- The new `reference` option installs `eitprocessing` from PyPI, for the comparison tests. These tests have the pytest marker `reference` and skip without eitprocessing. The CI job "Comparison with eitprocessing" runs them.

Loading:

- `EITRecording` holds the m3resp data only: `paths`, `vendor`, `sample_frequency`, `pixel_impedance`, `signals`, `events`, `intervals` and `raw_global_impedance`. The fields `data`, `raw` and `global_impedance` are removed. `EITRecording.from_file_data` and `to_file_data` change between an `EITRecording` and an `EITFileData`.
- The loader name `"eitprocessing"` of `session.load_eit`, `m3resp.io.load_eit` and `eit.load` is now `"vendor"`.
- A custom EIT loader is given as `M3Session(eit_loader=...)`, or as `eit_loader=` of `run_workflow` and `run_spec`. It returns an `EITFileData`. Any other value gives a `TypeError`. The argument `eit_adapter` of `M3Session`, `run_workflow` and `run_spec` is removed.
- All arguments of `M3Session` are keyword arguments, for example `M3Session(metadata=..., allow_overwrite=True)`.
- `eit.load` has no `loader_options` setting. Its options are `first_frame` and `max_n_frames`. `eit.load_custom` keeps `loader_options`.
- The output `eit_sequence` of `eit.load`, `eit.load_custom` and `eit.slice_recording`, the artifact type `eit_sequence`, the `eit_sequence` inputs of the filter and impedance steps and the key `session.processed["eit"]["sequence"]` are removed.
- `ventilator_payload_from_sequence` is now `ventilator_payload_from_eit`. It takes an `EITRecording` or an `EITFileData`.

Steps and session:

- The EIT steps take m3resp objects only. `eit.regional_impedance` and `eit.functional_impedance` take an m3resp `PixelMask` or a 2D grid; `eit.slice_signal`, `slice_by_index` and `slice_by_time` take a `Signal` or `TimeSeries`. Other types give a `TypeError` or an `UnsupportedWorkflowError`.
- The step outputs have no `metadata["eitprocessing_fields"]`. The filtered pixel impedance of `eit.mdn_filter` and `eit.butterworth_filter` keeps its `label` in `metadata["label"]`.
- `session.preprocess_eit()` calls the new `m3resp.eit.processing.preprocess_eit_recording`, with the same settings and defaults. The values are the same as before. In `session.processed["eit"]`, `raw_eit`, `filtered_eit`, `raw_global_impedance` and `filtered_global_impedance` are `Signal`s. The breaths name the stored waveform in `signal_name`, for example `"Global impedance (mdn_filtered)"`.
- Breaths of a custom `detector=` without a source get the source `"custom_detector"`.
- `m3resp.eit.processing` also exports `preprocess_eit_recording`, `breath_intervals_to_breath_events` and `breaths_to_interval_data`.
- `EITProcessingAdapter` and the code that builds eitprocessing objects moved to `tests/reference/eitprocessing/`. `m3resp.adapters` has `ReSurfEMGAdapter` and `VentilatorAdapter`.

### m3resp reads the EIT files

`eit.load` reads Draeger `.bin`, Sentec `.zri` and Timpel `.txt` files with the readers in `m3resp.eit.io` (`read_eit_file`, `read_draeger`, `read_sentec`, `read_timpel`). Each reader returns an `EITFileData`: the pixel impedance and the waveforms as `Signal`s, the device marks (breath minima and maxima, event markers, QRS complexes) as `EventData`, and the Timpel device breaths as `BreathEvent`s. The readers are copied from eitprocessing. The tests compare them with the saved eitprocessing results in `tests/regression/golden/eit/` and with eitprocessing itself.

The steps after `eit.load` still read an eitprocessing `Sequence`. `m3resp.adapters.eitprocessing_adapter.file_data_to_sequence` builds it from the reader result, field by field, so the `eit` extra still installs eitprocessing. The provenance record of `eit.load` names `m3resp.eit.io.read_eit_file`.

A recording loaded with `M3Session().load_eit` holds the m3resp data next to the `Sequence`: `EITRecording.pixel_impedance`, `signals`, `events`, `intervals` and `sample_frequency`. `m3resp.eit.io.join_eit_file_data` joins the data of files recorded one after the other; `EITFileData.paths` lists the files in recording order, also after a join or a cut. A custom loader may return an `EITFileData`.

### Interval duration statistics

The step `metric.interval_cv` is now `metric.interval_durations` (#195). Next to `cv`, `mean`, `std` and `n`, it gives the `median` and the percentiles `p05`, `q1` (25th), `q3` (75th) and `p95` of the durations, which also describe a skewed distribution of breath durations. Without intervals, all statistics are NaN and `n` is 0. `cv` is NaN when the mean duration is 0, for example for breaths that start and end at the same time. A workflow file with `metric.interval_cv` gets the error for an unknown step. The ROTARC example uses the new name.

### Set operators for pixel masks

`PixelMask` has the set operators `a | b` (union), `a & b` (intersection) and `a ^ b` (symmetric difference), and the methods `union`, `intersection`, `symmetric_difference` and `difference` (the same as `a - b`). Every pixel that is not NaN is part of a mask, also a pixel of weight 0. The union keeps the larger weight, the intersection the smaller weight, and the symmetric difference the weight of the one mask that holds the pixel. For masks of 1 and NaN, `a | b` equals `a + b` and `a & b` equals `a * b` (#181).

### One module for the breaths of all modalities

`m3resp.data.breaths` holds the breath functions of all modalities, with the modality and the method as arguments (#182):

- `as_breath_events` returns breaths from a list, a tuple or an `IntervalData` as `BreathEvent`s. It takes the place of `breath_intervals_to_breath_events` and `given_breath_events` of `m3resp.eit.processing.breath_inputs`.
- `breaths_to_interval_data` holds the breaths of any modality in an `IntervalData`; `modality` and `method` are required.
- `check_breaths` and `check_breath_modality` check the type and the modality of breaths.
- `sample_intervals_to_breath_events` moves here from `m3resp.processing.intervals`.

`m3resp.eit.processing.breath_inputs` is removed, and `m3resp.eit.processing` no longer exports `breath_intervals_to_breath_events` and `breaths_to_interval_data`. `pixel_sign_breaths` is in `m3resp.eit.processing.pixel_breath`.

### Functional lung space in the EIT preprocessing

`preprocess_eit_recording` and `session.preprocess_eit` take `lung_space` (`"tiv"`, `"amplitude"`, `"watershed"` or `"none"`, the default) and `lung_space_threshold` (default 0.15). With a method, the result holds `lung_space_mask` (a `PixelMask` of the filtered pixel impedance and the breaths) and `functional_impedance` (the sum of the filtered pixels inside the mask). The session adds the mask to `session.pixel_masks` and the functional impedance to `session.signals`. A lung space without the breaths gives a `ValueError` (#183).

### Short text forms of the session and its results

The session, the recordings, the signals, the breaths and events, the values per breath, the pixel maps and masks, the parameters, the quality flags and the collections print as one line of at most 79 characters in angle brackets, with the name and the main values, for example `<IntervalData('continuous_tivs', eit, 13 intervals, 13 values)>`. Each collection has `names` (the names of its items, each once) and `summary()` (one line per item), and `M3Session.summary()` lists the recordings, the collections, the event lists and the number of linked breaths (#175).

### Breaths from the device marks, for each device

`m3resp.eit.processing.breaths_from_device_marks(minima, maxima, signal)` makes EIT breaths from the breath minima and maxima that a Draeger or Timpel device marks (`"minvalues_(draeger)"` and `"maxvalues_(draeger)"`, or the Timpel ones). A breath runs from one minimum to the next, with the maximum between them as its extremum; `signal` (for example `session.eit.raw_global_impedance`) decides which extra minimum or maximum is removed. The Timpel reader no longer gives `"breaths_(timpel)"`. Bug fix: after a maximum before the first minimum, the higher of two maxima between two minima is kept (#163).

### No automatic global impedance

The Draeger and Timpel readers no longer add the sum of the raw pixels as the waveform `"global_impedance_(raw)"`, and `session.signals` holds no raw global impedance after `eit.load` or `session.preprocess_eit`. `EITRecording.raw_global_impedance` gives this sum on request, for plots before the preprocessing. `eit.load`, `eit.load_custom` and `eit.slice_recording` give only `raw_eit`. The breaths, TIV and EELI use the global impedance of the filtered pixel impedance. `m3resp.eit.processing.global_impedance` and the `eit.global_impedance` step sum the pixels of any pixel impedance (#156).

### Timing errors in Draeger files

The Draeger reader keeps the frames with a timing error as the `EventData` `"timing_errors_(draeger)"` (category `"timing_error"`, one event at the time of each frame), and gives one `RuntimeWarning` per file with their number. `session.preprocess_eit` adds the quality flag `"no_timing_errors"` (severity `"warning"`) for a Draeger recording: it fails when one or more frames have a timing error, with the number in `value` and the times in `metadata["times"]`. `m3resp.eit.processing.timing_error_flag` gives the same flag for the marks of any recording (#159).

### Changes in the EIT readers and the breath detection

- `find_breaths` removes every valley at the start or the end of the waveform that the edge can cut off, also when there are several, as in unfiltered data. The tutorial recording `m3resp_multimodal_1_eit_draeger.bin` gives 12 breaths, and the last one ends at 55.7 s (#177).
- `read_draeger`: the breath minima and maxima and the event markers have the time of their frame, also after midnight (#155).
- `read_draeger`: a breath flag other than -1, 0 or 1 gives one `RuntimeWarning` for each file, with the values and their number of frames. These frames give no minimum or maximum event (#157).
- `read_draeger`: the error for a file of unknown size says that files exported with the Draeger software SW 1.2 and SW 1.3 are supported (#154).
- The error for `first_frame` or `max_n_frames` with several EIT files says that they cannot be used, and how to cut the joined recording (#164).
- The largest number of frames to read is `max_n_frames` (it was `max_frames`) in `read_eit_file`, `read_draeger`, `read_sentec`, `read_timpel`, `session.load_eit` and the step `eit.load`. A workflow file with `max_frames` gets the error for an unknown setting (#160).
- The Draeger, Sentec and Timpel readers check the time axis with `m3resp.data.time_axis.check_loaded_time_axis`. Times that do not increase, and a sample frequency that differs by more than 0.1 % from both 1 / median step and 1 / mean step (gaps left out), raise a `ValueError`. A gap (a step longer than 1.5 median steps) gives a `UserWarning` with its place and length. Steps that differ from the median step by more than 0.1 %, for example frames with a Draeger timing error, give a `UserWarning` with their number and the largest difference (#150).
- `read_eit_file`, `read_draeger`, `read_sentec`, `read_timpel`, `session.load_eit` and the step `eit.load` have no `sample_frequency` argument. The Draeger and Sentec readers take the sample frequency from the frame times: 1 / the mean step without the gaps, rounded to 6 significant digits (`m3resp.data.time_axis.estimate_sample_frequency`). The Sentec test files give 50.8626 Hz, and the value in the file (50.86 Hz) must match it within 0.1 %. One frame gives a `ValueError`, except in a Sentec file that states its sample frequency. A Timpel file holds no times. Its frames are 0.02 s apart, so its sample frequency is 50 Hz (#161). Files whose sample frequencies differ by at most 0.1 % can be joined (#158).
- The EIT Butterworth filter, `mdn_filter` and `detect_rates` give one `UserWarning` when the time axis has gaps or uneven steps, for example after a join of files with a pause. They treat the samples as evenly spaced (#188).
- Ventilator signals and breaths use the time axis that the reader gives in `"time"`, next to `"array"`, after the check of the time axis. Ventilator data from an EIT file has the EIT frame times, so it starts at the time of day as the EIT data does. Without `metadata["fs"]`, the sample frequency is 1 / the median step. The synchronization reads the first time of each recording from its time axis, also for ventilator data; EMG times count from 0 s. The ventilator slicing and the synchronization traces use the same times. Each ventilator breath names its loaded recording in `metadata["recording"]`, and `session.clock.on_shared_clock` and `session.clock.on_clock_of` move it by the start time and first time of that recording. A breath made from a sample index without the reader's times has `metadata["times_from_zero"]` set, and moves by the start time only. `normalize_ventilator_breaths` converts all detections of one recording and reads its time axis once. A breath index outside the time axis, or reader times whose number differs from the number of samples, give a `ValueError` (#187).

### The EIT steps pass Signals

The pixel impedance and impedance waveforms that the EIT steps give and read are `Signal`s: `raw_eit`, `raw_global_impedance`, `filtered_eit`, `global_impedance`, `regional_impedance` and `functional_impedance`. Before, these were eitprocessing `EITData` and `ContinuousData` objects. The artifact types keep their names: `eit_pixel_signal` is a `Signal` with the pixel impedance (frames, rows, columns) and `eit_impedance_waveform` a `Signal` with one impedance value per frame. They are no longer marked as compatibility types. Each step gives each Signal under one name. The second names `raw_pixel_impedance_signal`, `raw_global_impedance_signal`, `filtered_eit_signal`, `regional_impedance_signal` and `functional_impedance_signal` are removed; use `raw_eit`, `raw_global_impedance`, `filtered_eit`, `regional_impedance` and `functional_impedance`. A step input of type `signal` accepts both EIT types; an input of type `eit_pixel_signal` refuses a waveform before the workflow runs. A step that calls eitprocessing turns its `Signal` inputs into eitprocessing objects first; `m3resp.adapters.eitprocessing_adapter` has the conversions (`signal_to_eit_data`, `signal_to_continuous_data` and back).

`eit.global_impedance` sums all pixels of each image with `m3resp.eit.processing.global_impedance`. For pixel impedance without a mask, the values are the same as before. Pixel impedance masked with `PixelMask.apply` gives an error, because its sum is a regional impedance.

`eit.regional_impedance` and `eit.functional_impedance` sum masked pixel impedance with `m3resp.eit.processing.regional_impedance`. `PixelMask.apply` multiplies the last two axes of an array, a `Signal` or a `PixelMap` by the mask. Masked pixels and regional waveforms have the same values as before. `PixelMask.apply` lists the name of the mask under `metadata["masks"]` of a masked `Signal`. Without a `name`, `regional_impedance` names its result `{mask.name}_impedance`.

### Native EIT slicing and device data

`session.slice_eit` and `eit.slice_recording` cut the native pixel impedance, waveforms, device marks and breaths, then rebuild the eitprocessing Sequence. `eit.slice_signal` cuts native Signals and accepts `start_inclusive` and `end_inclusive` in time mode. The time-selection rules are the same as before, including the rule for an interval boundary at exactly 0 s.

Ventilator waveforms can be read from `EITRecording.signals` or an `EITFileData`. Device marks and Timpel breaths remain available in `session.eit.events` and `session.eit.intervals`. Raw EIT Signals record the vendor in `source`. The raw global waveform is available as `session.eit.raw_global_impedance`; when the file has none, m3resp sums the native pixel impedance.

### m3resp finds the EIT rates and breaths

`eit.detect_rates`, `EITProcessingAdapter.detect_rates` and `session.preprocess_eit()` find the breathing rate and the heart rate with `m3resp.eit.processing.detect_rates`. `eit.detect_breaths`, `EITProcessingAdapter.find_breaths` and `session.preprocess_eit()` find the breaths with `m3resp.eit.processing.find_breaths`. The two functions are copied from `RateDetection` and `BreathDetection` of eitprocessing. Their settings are in `RateDetectionSettings` and `BreathDetectionSettings`, with the same names and defaults as in eitprocessing. The `method` of the rate results is `m3resp.eit.processing.detect_rates`.

Some step outputs have a new form:

- `breath_intervals` of `eit.detect_breaths` is an m3resp `IntervalData` whose `intervals` are `BreathEvent`s, with the artifact type `interval_data`. Before, it was an eitprocessing `IntervalData` of `Breath`s (type `interval_collection`). The peak of a breath is in `extremum_time`; before, it was `middle_time`.
- `rate_detector` of `eit.detect_rates` and `breath_detector` of `eit.detect_breaths` are the settings records. The artifact types `eit_rate_detector` and `eit_breath_detector` keep their names and now stand for the m3resp settings records. The TIV, EELI and pixel steps make an eitprocessing `BreathDetection` from the settings record.
- `metric.interval_durations` reads `BreathEvent`s and `Interval`s, and its input has the type `interval_data`.
- `eit.detect_rates`, `eit.detect_breaths` and `eit.normalize_breaths` run without eitprocessing.

`session.preprocess_eit()` also stores the breaths in the eitprocessing `Sequence` under `"eit_breaths"`, in the form of eitprocessing. `m3resp.visualization.plot_rate_detection` draws the figure of the rate detection (`rate_detection.png`), with the same look as before.

Five cases give a different result than before:

- A rate limit of 0 Hz stays 0 Hz. Before, it became the default limit of the subject type.
- When no frequency of the spectrum lies inside a rate range, `detect_rates` gives a ValueError that names the range in breaths per minute. Before, it stopped with a numpy error.
- `subject_type` can be None, for example for children or animals. Then all four rate limits must be given. `eit.detect_rates` and `session.preprocess_eit()` take the four limits as `min_respiratory_rate_hz`, `max_respiratory_rate_hz`, `min_heart_rate_hz` and `max_heart_rate_hz`.
- A rate at the edge of its range always gives a RuntimeWarning, also when the rate is not refined, and also in `eit.detect_rates` with `capture=True` and in `session.preprocess_eit()`. Before, the warning came only when the rate was refined.
- When the first and the last valley are removed and no valley is left, `find_breaths` gives no breaths. Before, it stopped with an IndexError.

### m3resp filters the EIT data

`eit.mdn_filter`, `EITProcessingAdapter.apply_mdn` and `session.preprocess_eit()` (filter `"mdn"`) remove the heart signal with `m3resp.eit.processing.mdn_filter`. The function is copied from `MDNFilter` of eitprocessing and gives the same numbers, with the same settings and defaults. `eit.butterworth_filter` and `session.preprocess_eit()` (filters `"lowpass"` and `"bandpass"`) run `m3resp.processing.filters.butterworth_filter`, which gives the same numbers as eitprocessing's `ButterworthFilter`.

Changes that a user can see:

- `eit.mdn_filter` has three new settings: `noise_frequency_limit_hz` (default 220 per minute), `notch_distance_hz` (default 10 per minute) and `order` (default 10, from 1 to 10). The defaults give the same result as before.
- `apply_mdn` returns the filtered pixel impedance as a `Signal`. Before, it returned an eitprocessing `EITData`.
- In `filter_captures` of both steps and of `session.preprocess_eit()`, `unfiltered_data` and `filtered_data` are the pixel impedance before and after the filter as `Signal`s. Before, they were eitprocessing `EITData` objects (MDN) or arrays (Butterworth).
- The filtered pixel impedance has the device maker in `source` and the filter function in `method`. The provenance of both steps names m3resp.
- The Butterworth order of the pixel impedance must be 1 or more in `eit.butterworth_filter` and in `session.preprocess_eit()`. An order above 10 gives a UserWarning and the filter runs. Before, an order above 10 was refused unless `ignore_max_order=True`.
- A pixel with NaN at some samples becomes NaN at every sample of the MDN result, as before. M3Resp also gives a warning that names these pixels.

### m3resp computes TIV and EELI, also on breaths of another modality

`eit.continuous_tiv`, `eit.eeli`, `EITProcessingAdapter.compute_eeli` and `session.preprocess_eit()` compute the tidal impedance variation (TIV) and the end-expiratory lung impedance (EELI) of each breath with `m3resp.eit.processing.tidal_impedance_variation` and `end_expiratory_lung_impedance`. The functions are copied from `TIV` and `EELI` of eitprocessing and give the same numbers with the same breaths. They take the breaths as a list of `BreathEvent`s and find no breaths themselves (#113).

Changes that a user can see:

- The steps `eit.continuous_tiv` and `eit.eeli` have a new optional input `breaths`, with the new artifact type `breaths`. It accepts a list of `BreathEvent`s or an `IntervalData` of breaths of any modality. Breaths of another modality are moved to the EIT clock with the start times of the session, with a warning when the recordings were never synchronized. Without `breaths`, the steps find the breaths on their waveform with the settings of `eit.detect_breaths`, as before.
- TIV and EELI are values at the start, end of inspiration and end of the given breaths. The default EMG breaths and the ventilator breaths of `ventilator.normalize_breaths` mark other moments of the breath (see the documentation of breaths of another modality).
- The outputs `continuous_tiv` and `eeli` (eitprocessing `SparseData`) and the input `eit_sequence` of the two steps are removed; the results are `continuous_tiv_result` and `eeli_result`. The two steps run without eitprocessing. `session.preprocess_eit()` gives `continuous_tiv` and `eeli` as m3resp `IntervalData`, and the eitprocessing `Sequence` no longer holds `continuous_tivs` and `continuous_eelis`.
- `eit.continuous_tiv` has the new setting `tiv_method`: `inspiratory` (default, as before), `expiratory` or `mean`.
- The TIV and EELI results have the unit of the waveform (before: no unit) and the function name in `method`.
- `EITProcessingAdapter.compute_eeli` takes the breaths (`breaths=`) and returns an `IntervalData`; the new `compute_continuous_tiv` does the same for TIV.
- `ventilator.normalize_breaths` gives the breaths as the new output `ventilator_breath_events`.
- A workflow check reports an `eit.continuous_tiv` or `eit.eeli` step that gets neither `breaths` nor `breath_detector`, with the code `missing_one_of_inputs`. A step can list such inputs in the new `one_of_reads` of `register_step`.
- Each breath time is read at the nearest sample. A breath partly outside the data or in a gap of the time axis gets NaN, with a warning. Before, the EELI read only a sample at exactly the breath end time.

### m3resp finds the pixel breaths and computes pixel TIV and pixel EELI

`eit.pixel_breaths`, `eit.pixel_tiv`, `EITProcessingAdapter.find_pixel_breaths`, `compute_pixel_tiv` and `session.preprocess_eit()` run m3resp code. `m3resp.eit.processing.find_pixel_breaths` is copied from `PixelBreath` of eitprocessing, and `pixel_tidal_impedance_variation` from the pixel part of `TIV`. With the same global breaths they give the same numbers, with the three phase correction modes, both timings and the three TIV methods. `pixel_end_expiratory_lung_impedance` is new: the impedance of each pixel at the end of each breath (#114).

The new type `m3resp.PixelBreaths` holds the global breaths and the start, end of inspiration and end time of the breath of each pixel, as three (breath, row, column) arrays in seconds, NaN for a pixel with no breath. `len()` gives the number of global breaths, `shape` the (breath, row, column) shape of the times and `grid_shape` the number of rows and columns. `pixel(row, column)` gives the breaths of one pixel as `BreathEvent`s. The pixel TIV and pixel EELI functions take a list of `BreathEvent`s (the times of the global breaths for every pixel) or a `PixelBreaths` (the times of each pixel), and give one `PixelMap` per global breath (#136).

Changes that a user can see:

- The output `pixel_breaths` of `eit.pixel_breaths` is the `PixelBreaths`, with the new artifact type `pixel_breaths`. Before, it was an eitprocessing `IntervalData` of `Breath` objects. `pixel_breath_timing_result` has the same grids as before. Its metadata gets `axes` and `landmarks` from `PixelBreaths.to_interval_data()`. The counts `valid_pixel_breath_count` and `valid_pixel_breath_fraction` are removed; `PixelBreaths.has_breath` gives them.
- `eit.pixel_breaths` has the new optional input `breaths`: EIT breaths, for example `breath_intervals` of `eit.detect_breaths`. Breaths of another modality give a `ValueError`. Without `breaths`, the step finds the breaths with `minimum_duration_seconds`, as before. `find_pixel_breaths(...)` also gives this `ValueError` for `breaths` or `sign_breaths` of another modality.
- `eit.pixel_tiv` has the new setting `tiv_method` (`inspiratory`, the default as before, `expiratory` or `mean`) and two new optional inputs. `breaths` takes breaths of any modality with the timing `continuous`, as `eit.continuous_tiv`, and EIT breaths with the timing `pixel`. `pixel_breaths` takes the `PixelBreaths` of `eit.pixel_breaths` for the timing `pixel`; by default it reads the output `pixel_breaths` of an earlier `eit.pixel_breaths` step. The timing `continuous` does not use it. With the timing `pixel` and no `pixel_breaths`, the step finds the pixel breaths in the mode "negative amplitude", as before.
- The new step `eit.pixel_eeli` gives `pixel_eeli_result`, one `PixelMap` of EELI per breath, with the setting `eeli_timing` (`continuous` or `pixel`) and the inputs of `eit.pixel_tiv`. `session.preprocess_eit(compute_pixel_eeli=True)` gives `pixel_eeli`; it is off by default. The new `EITProcessingAdapter.compute_pixel_eeli` gives pixel EELI.
- The output `pixel_tiv` (eitprocessing `SparseData`) of `eit.pixel_tiv` and the input `eit_sequence` of `eit.pixel_tiv` and `eit.pixel_breaths` are removed; the result is `pixel_tiv_result`. The three pixel steps run without eitprocessing. `session.preprocess_eit()` gives `pixel_tiv` as an m3resp `IntervalData`, and the eitprocessing `Sequence` no longer holds `pixel_tivs` and `pixel_breaths`. After a workflow, `session.processed["eit"]["pixel_tiv"]` is `pixel_tiv_result`.
- `EITProcessingAdapter.find_pixel_breaths` returns a `PixelBreaths` and takes the global breaths as `breaths=`. `compute_pixel_tiv` takes the pixel impedance and `breaths=` (global breaths or a `PixelBreaths`) and returns an `IntervalData`. Neither takes a `sequence`.
- The pixel breath search gives one warning for each reason (no cross-correlation peak; more than 25 % of the breaths left out), with the number of pixels and their positions. Before, the warning came once per pixel, and its text said "more than half". `metadata["skipped_pixels"]` of the `PixelBreaths` lists the pixels with no breaths and the reason.
- With fewer than 2 global breaths, `find_pixel_breaths` gives no pixel breaths. Before, it stopped with a `ValueError`.
- `find_pixel_breaths` leaves out a pixel breath when one of its two search windows lies partly outside the data. Before, such a window moved to the edge of the data and the pixel breath stayed; two global breaths after the end of the data gave a `ValueError`. In the mode "phase shift", the last pixel breath of some pixels is NaN where it had a value before.
- The 25 % rule of `find_pixel_breaths` counts each left-out pixel breath once. A pixel with every breath left out is listed under `too_many_breaths_skipped`, with a new warning.
- `find_pixel_breaths` gives a `ValueError` when the waveform is not on the time axis of the pixel impedance, and a warning when no pixel has a breath.
- `pixel_breath_events` gives a `ValueError` for a pixel breath with NaN in only some of its times, or with times out of order, and a `TypeError` for intervals that are not `BreathEvent`s. Before, it left out such a pixel breath and took any interval.
- `pixel_breath_timing_result` of `eit.pixel_breaths` names the three times `start_time`, `extremum_time` and `end_time` in `metadata["landmarks"]` (before: `middle_time`), and gives the number of rows and columns in `metadata["grid_shape"]`, so that a result with no breaths keeps its grid.
- A workflow step input that is optional and has no default context key is left out when the spec does not bind it. Before, the workflow check asked for an `in:` binding.

### m3resp finds the lung space and makes the geometric masks

`eit.roi_tiv_lungspace`, `eit.roi_amplitude_lungspace`, `eit.roi_watershed`, `eit.roi_filter_by_size` and the matching `EITProcessingAdapter` methods run the new functions `tiv_lungspace`, `amplitude_lungspace`, `watershed_lungspace` and `filter_mask_by_size` of `m3resp.eit.roi`. They are copied from `TIVLungspace`, `AmplitudeLungspace`, `WatershedLungspace` and `FilterROIBySize` of eitprocessing. With the default settings, the masks of the three test files are the same as before. The four steps run without eitprocessing. `scikit-image` (0.25.2 or newer) is a main dependency, for the watershed method.

`m3resp.eit.roi.geometric_mask(region, shape=shape)` gives the mask of the ventral or dorsal half, the anatomical right or left half, one of four layers or one of four quadrants, like `get_geometric_mask` of eitprocessing. The new step `eit.geometric_mask` makes one of these masks for the size of its pixel impedance and gives `geometric_mask_result`.

`PixelMap` has the new field `kind` (`"tiv"`, `"amplitude"`, `"odcl"`, `"difference"`, `"perfusion"`, `"pendelluft"`, `"signed_pendelluft"`, `"integer"` or None) and the methods of the eitprocessing `PixelMap`: `from_aggregate`, `normalize`, `create_mask_from_threshold`, `convert_to`, `to_boolean_array`, `to_integer_array`, `to_non_nan_array` and `+ - * /`. `PixelMask` has `* + -` and `is_weighted`, and `PixelMaskCollection` has `combine` and `apply`.

Changes that a user can see:

- The outputs `tiv_lungspace_mask`, `amplitude_lungspace_mask`, `watershed_lungspace_mask` and `size_filtered_roi_mask` (eitprocessing masks) and the artifact type `roi_mask` are removed. The masks are `tiv_lungspace_result`, `amplitude_lungspace_result`, `watershed_lungspace_result` and `size_filtered_roi_result`, as before. In a spec, bind `eit.roi_filter_by_size` with `in: { mask: watershed_lungspace_result }`. After a workflow, `session.processed["eit"]` holds the m3resp masks under the four old names.
- The input `mask` of `eit.roi_filter_by_size` has the artifact type `pixel_mask`, so the workflow check refuses other data there. It takes an m3resp `PixelMask` or a 2D grid; another type gives a `TypeError`.
- `eit.roi_tiv_lungspace`, `eit.roi_amplitude_lungspace` and `eit.roi_watershed` have the new optional input `breaths`. The TIV mask takes breaths of any modality, moved to the EIT clock; the amplitude and watershed masks take EIT breaths only and give a `ValueError` for other breaths. Without `breaths`, the steps find the breaths with the default settings, as before.
- The captures hold m3resp objects: `IntervalData` with one `PixelMap` per breath, `PixelMap`, `PixelMask` and (row, column) arrays of peaks. In the watershed captures, `"mean tiv"` and `"mean amplitude"` are named `"mean TIV of shared breaths"` and `"mean amplitude of shared breaths"`.
- The watershed method leaves the pixels with a NaN mean amplitude out of the search for local maxima and out of the watershed regions (region number 0). Before, NaN was read as 0 for the maxima and the NaN pixels went to the watershed, so the region borders near these pixels depended on scikit-image. At the default threshold, the masks of the test files are the same; at a threshold of 0.05, the Timpel test file has 2 (raw) or 7 (filtered) pixels fewer. This rule is unfinished and can change ([eitprocessing issue 483](https://github.com/EIT-ALIVE/eitprocessing/issues/483)). `watershed_lungspace` and `eit.roi_watershed` give a `UserWarning` when a pixel has a NaN mean amplitude.
- The watershed capture `"included watershed regions"` holds the included regions, NaN elsewhere. Before, it held every region.
- The watershed method computes the pixel TIV and the pixel amplitude once. Before, it computed them twice. The masks are the same. Its "no breaths" error comes only from breaths without TIV or amplitude values; other errors, such as pixel impedance that is not (time, row, column), keep their own message. The warning for a negative mean amplitude checks the mean over the shared breaths.
- The masks have `metadata` with the settings and `breath_count`. `PixelMask.included_pixel_fraction` gives the fraction of the pixels in the mask, next to `PixelMask.included_pixel_count`. The provenance of the four steps names m3resp.
- The adapter methods `compute_tiv_lungspace`, `compute_amplitude_lungspace` and `compute_watershed_lungspace` have the new argument `breaths` and return an m3resp `PixelMask` under `"mask"`. `filter_roi_by_size` returns an m3resp `PixelMask`; it also takes an eitprocessing mask.
- Dividing a `PixelMap` by the number 0 gives a warning, as dividing by a grid with a 0 does. A division gives no NumPy warning. The error of `geometric_mask` for a shape that does not divide gives the number; before, it showed the text `{height_divisor}`.
- A `PixelMap` made with `suppress_negative_warning=True` keeps this setting in its copies (`m * 2`, `normalize`, `convert_to`, `PixelMask.apply`, `dataclasses.replace`). Warnings of `PixelMap` and `PixelMask` point to the line of your own code, also for a map that an m3resp function makes. `normalize(mode="reference")`, `create_mask_from_threshold` and `+ - * /` take NumPy numbers and refuse `True` and `False`. A `PixelMask` leaves the grid you give it unchanged.

### m3resp draws the pixel maps and gives plot data for the GUI

`m3resp.visualization.pixel_maps.plot_pixel_map` draws a `PixelMap` or a `PixelMask` with a colour bar, in the style of its kind, as `PixelMap.plotting.imshow` of eitprocessing does. `add_region_labels` writes the number of each region of a map of kind `"integer"` inside that region, as `add_region_markers` does. On the test maps, the colour of each pixel, the scale ends and the colour bar label, ticks and tick texts are the same as before.

`m3resp.visualization.pixel_map_style` holds the style of each map kind, of a plain map and of a mask (`PixelMapStyle`, `pixel_map_style`): the colours, the colours below and above the scale, the rule for the scale ends and the colour bar. `scale_limits` and `pixel_colors` give the scale ends and the colour of each pixel without Matplotlib. The colours come from Matplotlib and are stored in the package (`pixel_map_colors.json`, made by `scripts/make_pixel_map_colors.py`), so the figures and the GUI use the same colours.

`m3resp.visualization.eit_plot_data` gives plot data for the GUI: `pixel_map_plot_data`, `pixel_mask_plot_data`, `eit_image_plot_data` (the EIT image at one time), `eit_images_plot_data` (the images from one time to another, with one colour scale), `lungspace_plot_data` (the captures of the lung-space methods) and `rate_spectrum_plot_data` (the spectra of `detect_rates`). Each result holds only numbers, text, lists, True/False and None, with None for a NaN pixel, so `json.dumps(..., allow_nan=False)` writes it.

With `backend="plotly"`, the EIT summary figure draws each pixel map in the colours of its style, with the same pixel colours as `plot_pixel_map`. The mask style, the region-number style and the ODCL style have no plotly version yet.

`m3resp.eit.processing.mean_breath_image(pixels, breaths=breaths, start_time=..., duration=...)` gives the mean pixel TIV (`quantity="tiv"`, a `PixelMap` of kind `"tiv"`) or pixel amplitude (`quantity="amplitude"`, kind `"amplitude"`) over the breaths fully inside a time window. The window ends at `end_time` or at `start_time + duration`; `duration=60` gives the minute image. The amplitude uses the pixel breaths of the "phase shift" mode, as `amplitude_lungspace`. A breath with a NaN value in every pixel, such as a breath that reaches past the data, does not count in the mean or in `breath_count`.

Changes that a user can see:

- `global_impedance.png` of `save_eit_figures` has the times of the data on its time axis, the same times as in the results. With `time_from_zero=True`, the axis starts at 0 s at the first sample, as before.
- `pixel_tiv.png` of `save_eit_figures` is drawn with `plot_pixel_map`, so it is written also when eitprocessing is not installed. Before, the figure was left out without eitprocessing. The picture is the same as before, pixel for pixel.
- The mean pixel TIV of `plot_eit_processing_summary` has the TIV colours of `plot_pixel_map` in both backends: reversed blues from 0, purple for negative pixels and grey behind NaN pixels. Before, it had the viridis colours.
- `add_region_labels` of a map of another kind raises `TypeError`; before, it raised `NotImplementedError`.
- Region 0, the background of the watershed regions, gets no label in `add_region_labels` and no label point in `lungspace_plot_data`. Before, the background got the label "0".
- A TIV, amplitude, perfusion or pendelluft map with only negative values gets the colour scale from its largest value to 0. Before, the scale went from 0 down to that value: Matplotlib stopped with an error, or, with a colour bar, turned the scale around and widened it by 10 %.

### Fixed: the EIT summary figure after a workflow

`m3resp.visualization.plot_eit_processing_summary` stopped with an `AttributeError` after a workflow run, because it read the `label` of the global impedance, which is a `Signal` there. The figure takes the axis label from the name of the `Signal`.

### Fixed: EIT reading options that stopped with an error

- Sentec: `first_frame` above 0 together with `max_n_frames` gives `max_n_frames` frames from `first_frame` on. Before, the reader stopped with an IndexError.
- Timpel: with no frame left after `first_frame`, the reader gives a ValueError about `first_frame`. With one frame left, it reads that frame. Before, the reader stopped with an IndexError in both cases.
- Timpel: when the device minima give fewer than two breath starts, the list of device breaths is empty. Before, the reader stopped with a ValueError.
- `vendor="simulated"` gives the "No loading method" error of an unknown vendor. Before, the reader stopped with a KeyError.

### Changed: Timpel sample frequency

- Timpel: the pixel impedance and the waveforms have the same sample frequency, a float (50.0 Hz). Before, the pixel impedance had 50.0 and the waveforms the whole number 50.

### Fixed: equal signals with NaN values

`TimeSeries ==`, `Signal ==` and `ParameterResult ==` count a NaN at the same place in both values as equal. Before, two copies of the same Sentec or Timpel pixel impedance were "not equal", because the pixels outside the chest are NaN. A NaN at a place where the other signal has a number still makes the signals different. Text values compare as before.

## 0.2.1 (2026-10-26)

### Interactive plotly figures

`plot_session_overview`, `plot_synchronization_comparison` and
`plot_eit_processing_summary` take `backend="plotly"` and then return an
interactive plotly figure: zoom, pan and read the values with the mouse. The
default `backend="matplotlib"` gives the same static figure as before. For a
plotly figure, `max_points` (default 5000) sets the largest number of points
drawn for one signal; a longer signal keeps the lowest and the highest value
of each short time bin. The tutorials use the plotly figures. The `eit`,
`emg` and `all` extras install plotly, and the `docs` extra also installs
kaleido, which needs Chrome to save the PNG thumbnails of the tutorials.

### Tests on recorded data (part of #92)

New tests run m3resp on dataset 3 of the 27 July 2026 recordings (TestPS3):
one minute with EIT on (37-97 s) and one with EIT off (140-200 s). The
FluxMed and EIT recordings are lined up on the Biopac clock by
cross-correlating the airway pressure. The tests check that each step gives
exactly what `eitprocessing` and `resurfemg` give, that the results equal the
stored values in `tests/regression/real_data/reference_values.json`, and that
heart rate, breathing rate and breath onsets agree with the ECG and the flow.
They run with `pytest -m real_data` and read the recordings from the folder
in `M3RESP_REAL_DATA`; the normal test run leaves them out.
`scripts/update_real_data_references.py` rewrites the stored values.

### Steps after a cut read the cut recording

`eit.slice_recording` cut the recording in the session, but `raw_eit`,
`eit_sequence` and `raw_global_impedance` kept the whole recording, so the
steps after it (rates, MDN filter, global impedance, breaths) used the whole
file. On one minute of TestPS3 this gave a heart rate of 40 per minute from
all 106 s; the cut minute gives 75.5 per minute. `eit.slice_recording` now
gives the cut recording under the names `eit.load` uses, and
`emg.slice_recording` does the same for `emg_recording` and
`raw_emg_signals`. The raw signals of the cut recording replace the uncut
ones in `session.signals`. Step registrations have a new field, `replaces`:
the outputs a step may write again under a name an earlier step wrote.

### uv commands next to the pip commands (#88)

The install, test, docs and run commands in the README, `CONTRIBUTING.md`,
the documentation site and the synthetic data README are shown both for pip
and for [uv](https://docs.astral.sh/uv/). On the
documentation site each command block has a "pip" and a "uv" tab, and the
choice carries over to every page. The `uv synx` typo in the README is fixed.

### Origin of the EIT code noted in each module (#87)

`processing/peaks.py` (`remove_duplicate_extrema`,
`remove_low_amplitude_peaks`) and `data/pixel_maps.py` (the checks of
`PixelMask`) have a Provenance block naming the eitprocessing code they
follow, and are listed in `NOTICE.md`. The eitprocessing blocks in
`filters.py`, `windows.py` and `metrics.py` give the commit m3resp installs
(`m3resp-integration`, `6d6da6a`, version 1.8.7). `CONTRIBUTING.md` describes
the block, and `tests/test_notice_provenance.py` checks that the blocks and
`NOTICE.md` list the same files.

### EMG polishing: session baseline and adapter docs (#72)

`M3Session.emg_moving_baseline(window_seconds=7.5, step_seconds=0.2,
percentile=33.0, variant=None)` computes the moving baseline of the
processed EMG envelope, with the same calculation as the
`emg.moving_baseline` step. The baseline is added to `session.signals` as
`<channel>_moving_baseline` (`<channel>_moving_baseline:<variant>` for a
preprocessing variant), replacing the one from an earlier call, and the
call is recorded in `session.provenance` as `emg_moving_baseline` with its
settings and variant. The EMG tutorial now runs preprocess, baseline, then
breath detection:

```python
session.preprocess_emg(channel=1)
baseline = session.emg_moving_baseline()
session.detect_emg_breaths(baseline=baseline)
```

The `"emg"` preset uses it, with the same numbers as before; its baseline
now also appears in `session.signals` and `session.provenance`.
`config={"baseline": {...}}` takes `window_seconds`, `step_seconds` and
`percentile` (converted to numbers, so `"7.5"` works); other keys,
including `variant`, raise `TypeError`, so the baseline always comes from
the processed EMG that breath detection uses. A zero window or step now
raises `ValueError`; before, it became one sample.

`M3Session.emg_slopesum_baseline(...)` computes the slope-sum baseline the
same way, with the settings and calculation of the `emg.slopesum_baseline`
step and the same `variant` argument. It adds the baseline, and the running
mean and running standard deviation of the moving baseline, to
`session.signals` as
`<channel>_slopesum_baseline`, `<channel>_slopesum_baseline_running_mean`
and `<channel>_slopesum_baseline_running_std` (`:<variant>` at the end for a
variant), replacing the ones from an earlier call, and records the call in
`session.provenance` as `emg_slopesum_baseline`.

`ReSurfEMGAdapter` and its method files have plain-language docstrings
(inputs, outputs, units, and which values come from ReSurfEMG and which are
computed in m3resp), and the adapter page in the developer docs lists every
method that way. References to planning documents and project stages are
removed from the EMG and ventilator code.

### Several EIT files loaded as one recording (#121)

`eit.load`, `eit.load_custom` and `session.load_eit()` take a list of files
recorded one after the other and read them as one recording:

```yaml
- uses: eit.load
  with: { file_path: [part_1.bin, part_2.bin], vendor: draeger }
```

The files are joined in the given order. A file that starts before the one
before it ends is refused with an error naming both files. A pause between
two files stays in the time axis and gives a warning with its length.
`first_frame` and `max_frames` are refused with several files, because
eitprocessing applies them to each file; cut the joined recording with
`eit.slice_recording`. A custom loader receives the list as given.

`EITRecording.path` is now `EITRecording.paths`, the files read, in
recording order (one file gives a list of one); the provenance record of `load_eit` lists them all, and the
data-model recorder stores one raw `DataFile` per file. Step parameters
have a new `allow_list` field, true for a `path` parameter that also takes
a list of paths; workflow checks resolve and check each path in the list.

### `eit.load_custom` for your own EIT loader; `eit.load` needs a vendor (#106)

`eit.load` reads Draeger, Sentec and Timpel files with eitprocessing, and
its `vendor` parameter is required. It uses eitprocessing even when the
session's EIT adapter has a loader of its own.

The new step `eit.load_custom` reads a file with the loader given as
`EITProcessingAdapter(loader=...)`, either on the session or through
`run_workflow(..., eit_adapter=...)`. It takes `file_path` and
`loader_options`, gives the same outputs as `eit.load`, and stops with an
error when no loader was given.

| Before | Now |
|---|---|
| `eit.load` with a custom loader set and no `vendor` | `eit.load_custom` |

`session.load_eit()` has a new `loader` argument: `"eitprocessing"`,
`"custom"`, or `"auto"` (default, the custom loader when there is one,
else eitprocessing, as before). `EITProcessingAdapter` has the matching
methods `load_with_eitprocessing` and `load_with_custom_loader`.

### EMG preprocessing as separate steps; the envelope has its own step (#124)

Four new workflow steps split EMG preprocessing into its parts:

| Step | Does |
| --- | --- |
| `emg.select_channel` | takes one channel of the loaded EMG recording |
| `emg.notch_filter` | removes a frequency and its harmonics (mains hum, EIT frame-rate comb) |
| `emg.bandpass_filter` | band-pass filter, 20-500 Hz by default |
| `emg.envelope` | RMS, ARV or median envelope over a moving window (0.25 s, RMS by default) |

`emg.preprocess` runs channel selection, the notch filter and the band-pass
filter in one step, and its settings are now listed as step parameters.
**The envelope is computed only by `emg.envelope`**, normally after ECG
removal:

- `emg.preprocess` returns the filtered EMG with `"envelope"` None. Its
  former `envelope_window_seconds`, `envelope_method` and
  `compute_envelope` settings are refused with an error that names
  `emg.envelope`.
- `emg.ecg_gating` and `emg.ecg_wavelet_denoising` drop their
  `envelope_window_seconds` and `envelope_method` parameters, and the
  processed EMG they return has `"envelope"` None.
- Steps that need the envelope stop with an error naming `emg.envelope`
  when it is missing.

| Before | Now |
|---|---|
| `emg.preprocess` with `envelope_window_seconds: 0.5`, then `emg.ecg_gating` with `out: { processed_emg_after_ecg: processed_emg }` | `emg.preprocess`, then `emg.ecg_gating`, then `emg.envelope` with `in: { processed_emg: processed_emg_after_ecg }`, `with: { window_seconds: 0.5 }` and `out: { processed_emg_with_envelope: processed_emg }` |

The four example workflows are changed this way and give the same numbers
as before. `session.preprocess_emg()` still filters and computes the
envelope in one call. The `"emg"` preset runs `emg.envelope` after ECG
gating with the window and method preprocessing used, or with
`config={"envelope": {...}}`; its results are the same as before.

The parts are also `ReSurfEMGAdapter` methods: `select_emg_channel`,
`notch_filter_emg`, `bandpass_filter_emg` and `emg_envelope`.

A notch `max_frequency` above the Nyquist frequency (half the sampling
rate) gives a warning and is lowered to the Nyquist frequency, in
`emg.notch_filter` and `emg.preprocess`. The recorded
`notch_max_frequency` is the frequency the filter used.

### `register_step(..., record=True)` logs each call (#104)

A step registered with `record=True` adds one record to
`session.provenance` after each call: step name and modality, its reads
and writes, the version of its upstream package, and the details the step
returns under the output key `"_provenance"`. The key is removed from the
outputs. The 33 built-in steps that logged their own call now use it, and
the three `_record_step` helpers in the EIT, EMG and ventilator step
modules are removed. See "Adding a custom step" in the workflow docs.

The records are the same as before, with one change: `upstream_version` is
the installed version of the first package in the step's
`optional_packages`, and None for a step without one.
`ventilator.pocc_time_product` and `emg.remove_invalid_breaths` compute
their values in m3resp, so their records now have None in place of the
ReSurfEMG version.

A workflow run warns when a step registered without `record=True` returns
`"_provenance"` details, because those details are not saved.

A workflow run also writes one `session.processing_history` entry per step,
as before. Steps with `record=True` therefore appear in both
`session.provenance` and `session.processing_history`.

### Step descriptions share one field list (#111)

The fields that describe a step (name, summary, description, modality,
category, parameters, inputs and outputs, alternatives, optional packages,
version, ...) are declared once, in the new `StepInfo` class in
`m3resp.workflows.registry`. `StepDefinition` and `StepDescription` both
build on it, and `describe_step` and `StepDescription.as_dict()` copy every
field from that list. A new step field is added in `StepInfo` and as a
`register_step` keyword; a test fails when one of the two is missing.

The output of `describe_step`, `describe_steps` and `m3resp describe` is
the same as before. `StepDefinition` and `StepDescription` take keyword
arguments only.

### `resample_signal` replaced by `interpolate_to_time` (#110)

`resample_signal(signal, target_frequency_hz)` built a new, evenly spaced
time axis from a rate in Hz. Device time axes are not perfectly even, so
that axis drifted away from the other device's real timestamps.
`interpolate_to_time(signal, time)` takes the time points themselves, so a
signal can be put on exactly the time points of another signal. It lives
with the other signal operations in `m3resp.processing`. **The old name is
removed.**

| Before | Now |
| --- | --- |
| `m3resp.resample_signal(emg, eit.sample_frequency)` | `m3resp.interpolate_to_time(emg, eit.time)` |
| `from m3resp.synchronization import resample_signal` | `from m3resp.processing import interpolate_to_time` |

Other differences:

- Time points before the first or after the last sample get NaN, with a
  warning. `resample_signal` copied the first or last value outward without
  a warning.
- Values with more than one number per time point (channels, EIT pixel
  frames) work. `resample_signal` handled one number per time point only.
- A signal with fewer than two samples, or a time axis that is not strictly
  increasing, raises `ValueError`.
- The result has `metadata["interpolation"] = "linear"`, and
  `sample_frequency` is 1 / the median time step of the new time points,
  rounded to 9 significant digits (a 20 Hz time axis gives exactly 20.0).
- Both time axes must be on the same clock. Synchronize the recordings
  first; the function cannot check this.

As before, the interpolation is linear with no anti-aliasing filter:
low-pass filter the signal first when the new time points are further
apart than the original samples.

### `capture_value` moved to `m3resp.processing.captures` (#91)

`capture_value` stores an extra result of a processing function in the
optional `captures` dictionary. It is used by the filters and the peak
detection, so it has its own module.

| Before | Now |
|---|---|
| `from m3resp.processing.filters import capture_value` | `from m3resp.processing.captures import capture_value` |

### One `QualityFlag` can cover several breaths (#94)

`QualityFlag` has a new field, `breath_ids`, for a check that judges a
set of breaths together, such as ten breaths marked as a stable stretch.
It works like `ParameterResult.breath_ids`. The list reaches
`quality_flags.csv` and `summary.json`, and `QualityFlag.to_dict()` gives
the same fields as a dictionary.

A `QualityFlag` or `ParameterResult` sets `breath_id` for one breath or
`breath_ids` for several breaths. Setting both, or giving an empty
`breath_ids` list, now raises `ValueError`.

- **Fixes** `DataModelRecorder.record_quality_flag` dropping the flag's
  breath and time window. The stored `QualityAnnotation` now keeps
  `start_time`/`end_time` as its time window, and its breaths in the new
  `QualityAnnotation.breath_ids` field.
- `validate_store` reports a `QualityAnnotation` whose time window ends
  before it starts, as it already did for derived features and clinical
  events.

### `FilterType` renamed to `ButterworthFilterType` (#90)

`m3resp.processing.filters` holds more than Butterworth filters, so the
list of allowed `filter_type` values (`"lowpass"`, `"highpass"`,
`"bandpass"`, `"bandstop"`) now says which filter it belongs to. The values
themselves do not change. **The old name is removed.**

| Before | Now |
|---|---|
| `from m3resp.processing.filters import FilterType` | `from m3resp.processing.filters import ButterworthFilterType` |

The `mode` choices of the `eit.butterworth_filter` step now come from the
same list, so the two cannot drift apart.

Found while doing the rename, all in `butterworth_filter`:

- **Fixes** infinite samples getting through the check for bad samples. One
  `inf` in the signal turned every filtered sample into NaN, with no error.
  Now NaN and infinite samples are both refused.
- An unknown `filter_type` (such as `"low"` or `"notch"`) is now refused with
  a clear message. It used to give a wrong message about `cutoff_frequency`,
  or an error from inside SciPy.
- numpy numbers (`np.float32`, `np.int64`, ...) are now accepted for
  `cutoff_frequency`, `sample_frequency` and `order`, so values read from
  data files work as they are.
- `True` is no longer taken as a filter `order` or a `sample_frequency`. It
  used to run quietly as order 1 or as 1 Hz.

### `compute_multimodal_parameters` renamed to `compute_breath_timing_parameters` (#116)

The old name could be read as "all results that use more than one
modality". What it computes is breath timing: the delay between two
modalities' breaths, the difference in breath duration, and how often the
modalities agree that a breath happened. **The old names are removed.**

| Before | Now |
| --- | --- |
| `session.compute_multimodal_parameters()` | `session.compute_breath_timing_parameters()` |
| `m3resp.synchronization.compute_multimodal_parameters` | `m3resp.synchronization.compute_breath_timing_parameters` |
| Module `m3resp.synchronization.multimodal_parameters` | `m3resp.synchronization.breath_timing_parameters` |
| Provenance action `"compute_multimodal_parameters"` | `"compute_breath_timing_parameters"` |

The results keep their names, units and `modality="multimodal"`.

Found while doing the rename:

- **Fixes** the event-agreement score counting linked breaths that hold
  neither modality of the pair. With a ventilator breath linked on its own,
  `eit_emg_event_agreement` dropped although EIT and EMG agreed on every
  breath they saw. Now only linked breaths holding a breath from at least
  one of the two count, so the score can be higher than before when a third
  modality was linked.
- **Fixes** a second call to `session.compute_breath_timing_parameters()`
  adding a second copy of every result, which then counted twice in
  `parameter_results.csv`. A second call now replaces the earlier results.
- With no linked breath holding either modality of a pair (for example
  when `link_breaths()` was not called), the event-agreement result is left
  out instead of being stored as 0.0.
- An unknown `anchor` (such as the old `"peak"`) is now always an error. It
  used to pass when no linked breath held both modalities.
- The provenance record now keeps `delay_pairs` and `duration_pairs`, so the
  call can be repeated from it.

### A labelled ventilator file no longer hands on an unnamed column

- **Fixes** ventilator channels being taken from columns 0, 1 and 2 when the
  file has labels but none for that channel. A file with `Paw, EMGdi, EMGsc`
  (airway pressure recorded next to the sEMG) used to give EMGdi as flow and
  EMGsc as volume, with no warning, and those then went into PEEP estimation
  and ventilator breath detection. Now, once one label names a known
  channel, a channel not named among the labels is reported as missing.
  Read such a file with `channels=("airway_pressure",)`.
- A file whose labels name no known channel at all (such as ReSurfEMG's
  synthetic `P, F, V`) is still read as columns 0, 1 and 2, but now with a
  warning. A file without labels is read the same way, without a warning.

### The ventilator's `pressure` channel is now `airway_pressure` (#117)

The channel only ever held the airway pressure, never an esophageal,
transpulmonary or gastric pressure, but its name did not say so, while the
other pressures next to it did (`esophageal_pressure`, ...). It is now
`airway_pressure`, the same as its category. **The old names are removed.**

| Before | Now |
| --- | --- |
| `session.ventilator.pressure` (`VentilatorRecording.pressure`) | `session.ventilator.airway_pressure` |
| Channel key `"pressure"`: `bundle["pressure"]`, `channels=("pressure", "flow", "volume")`, `Signal.channel == "pressure"` | `"airway_pressure"` |
| A second airway pressure `"pressure__pod"`, `"pressure__<recording>"` | `"airway_pressure__pod"`, `"airway_pressure__<recording>"` |
| `pressure_channel=` on `split_channels`, `VentilatorAdapter.preprocess` and the `ventilator.channels` step (`with: {pressure_channel: 0}` in a workflow file) | `airway_pressure_channel=` |
| `ventilator_pressure_channel=` on EMG postprocessing | `ventilator_airway_pressure_channel=` |
| `medibus.pressure_channel` in the synthetic data generator config | `medibus.airway_pressure_channel` |

Files are read as before: a column labelled `Pressure`, `Paw`, `Pvent` or
`airway pressure` still becomes the airway pressure channel. Exported signals
and the `channel` column carry the new name. `register_channel_alias` (and so
`load_channel_aliases`) still reads an alias pointing to `"pressure"`: it is
registered for `"airway_pressure"`, with a warning naming the new channel.

Found while doing the rename:

- **Fixes** EMG postprocessing reading the ventilator columns by position.
  It always asked for columns 0, 1 and 2 as airway pressure, flow and volume,
  which overrode the column labels. Labels now decide, as they already did in
  `ventilator.channels`; a recording without recognised labels still uses
  columns 0, 1 and 2.
- **Fixes** the unit on `pocc_time_product` and `pocc_quality` results. It was
  always cmH2O; it is now the unit the recording reports for its airway
  pressure. The `pocc_quality` thresholds are in that same unit, and their
  defaults are meant for cmH2O.
- **Fixes** `ventilator.normalize_breaths` letting the last breath run past
  the end of the recording when the airway pressure was not loaded.
- A column index given for a channel that is not being read (for example
  `channel_indices={"pressure": 2}`, or `flow_channel=` when flow is not
  asked for) is now an error. It used to be ignored.
- The Pocc steps now say they need an `airway_pressure` channel when it is
  missing, instead of failing with a bare `KeyError`. They also find the
  airway pressure of a second ventilator recording.

### "Pipeline" renamed to "workflow" everywhere; built-in pipelines are now presets (#112)

The engine module was already `m3resp.workflows`, but most names, files and
docs still said "pipeline", so one thing had two names. Everything now says
**workflow**. The small built-in shortcuts (`"eit"`, `"emg"`, `"multimodal"`)
are a different thing from a YAML workflow, so they are now called
**presets**, like the package they live in. **The old names are removed.**

| Before | Now |
| --- | --- |
| `run_pipeline(spec, session=...)`, `compile_pipeline`, `validate_pipeline` | `run_workflow`, `compile_workflow`, `validate_workflow` |
| `PipelineSpec`, `PipelineResult`, `PipelineContext`, `PipelineService`, `PipelineGraph`, `CompiledPipeline`, `PipelineStatus` | `WorkflowSpec`, `WorkflowResult`, `WorkflowContext`, `WorkflowService`, `WorkflowGraph`, `CompiledWorkflow`, `WorkflowStatus` |
| `PipelineError`, `PipelineSpecError`, `PipelineExecutionError` | `WorkflowError`, `WorkflowSpecError`, `WorkflowExecutionError` |
| `summarize_pipeline_result`, `DataModelRecorder.record_pipeline_result` | `summarize_workflow_result`, `record_workflow_result` |
| Events `pipeline_started`, `pipeline_completed`, `pipeline_failed`, `pipeline_cancelled` | `workflow_started`, `workflow_completed`, `workflow_failed`, `workflow_cancelled` |
| `ProcessingRun.pipeline_name`, `ProcessingRun.pipeline_version` | `ProcessingRun.name`, `ProcessingRun.version`, plus a new `ProcessingRun.kind`: `"workflow"`, `"step"` or `"session_action"` |
| Key `pipeline_name` in `run_manifest.json` | `workflow_name` (a manifest with `pipeline_name` was written by an older version) |
| `session.run_pipeline("eit")` | `session.run_preset("eit")` |
| `Pipeline`, `EITPipeline`, `EMGPipeline`, `MultimodalPipeline`, `PipelineConfig` | `Preset`, `EITPreset`, `EMGPreset`, `MultimodalPreset`, `PresetConfig` |
| `available_pipelines`, `get_pipeline`, `register_pipeline`, `PIPELINE_REGISTRY`, `UnknownPipelineError` | `available_presets`, `get_preset`, `register_preset`, `PRESET_REGISTRY`, `UnknownPresetError` |
| `examples/*/*.pipeline.yaml` | `examples/*/*.workflow.yaml` |
| `docs/pipelines.md`, `docs/developer/pipeline-contracts.md` | `docs/workflows.md`, `docs/developer/preset-contracts.md` (the old pages forward to the new ones) |

A `ProcessingRun` records a whole workflow, one step, or one session method
call such as `postprocess_emg`, so its name field is now plain `name`, and
`kind` says which of the three it is.

The old import path `m3resp.pipeline`, kept with a warning since v0.2.0, is
removed; import from `m3resp.workflows`. Its warning promised it would stay
until at least 0.3.0, so **the next release must be 0.3.0 or later**. A workflow file without a `name`
is now called `"workflow"` instead of `"pipeline"`. Error messages say
"Workflow" too.

### `peak_time` and `peak_index` renamed to `extremum_time` and `extremum_index` (#93)

"Peak" says the signal turns at a maximum. That holds for impedance, volume
and the EMG envelope, but not for esophageal pressure or the deepest pressure
of an occlusion, which turn at a minimum. "Extremum" covers both. **The old
names are removed:**

| Before | Now |
| --- | --- |
| `BreathEvent.peak_time`, `BreathEvent.peak_index` | `BreathEvent.extremum_time`, `BreathEvent.extremum_index` |
| Breath and linked-breath export columns `peak_time`, `peak_index`, `eit_peak_time`, `emg_peak_time`, `ventilator_peak_time` | `extremum_time`, `extremum_index`, `eit_extremum_time`, `emg_extremum_time`, `ventilator_extremum_time`; linked breaths also gain `eit_extremum_index`, `emg_extremum_index`, `ventilator_extremum_index` |
| `compute_breath_timing_parameters(anchor="peak")`, `compute_timing_delay(anchor="peak")` | `anchor="extremum"` (the first is called `compute_multimodal_parameters` before #116, see above) |
| Metadata `peak_sample_index`, `peak_time` on EMG and ventilator results and quality flags | `extremum_sample_index`, `extremum_time` |

`coerce_breath_event` still reads `peak_time`/`peak_index` from
dictionaries and objects made by other detectors, with a warning naming the
new keys. It tries `extremum_time`/`extremum_index` first, then
`peak_time`/`peak_index`, then eitprocessing's `middle_time`. It selects
the first pair with either value set and reads both from that pair,
even if one is `None`. Likewise
`emg.remove_invalid_breaths` still matches a quality flag carrying the old
`peak_sample_index`, with a warning.

### EIT results per breath, pixel maps and masks get their own types; global and regional impedance (#120, #107)

`ParameterResult` held real results (respiratory rate) next to in-between
EIT data: TIV and EELI as bare arrays with no breaths, per-pixel breath
timing, and lung-space masks. It was hard to tell what a `ParameterResult`
was. TIV, EELI, pixel TIV and pixel breath timing now keep each value next to
its breath, and masks have their own type.

| Step | Before | Now |
| --- | --- | --- |
| `eit.continuous_tiv` | upstream `SparseData` only | also `continuous_tiv_result`: `IntervalData`, one TIV per breath |
| `eit.eeli` | `eeli_result`: array `ParameterResult` | `IntervalData`, one EELI per breath |
| `eit.pixel_tiv` | `pixel_tiv_result`: (breath, row, column) `ParameterResult` | `IntervalData`, one `PixelMap` per breath |
| `eit.pixel_breaths` | `pixel_breath_timing_result`: (breath, row, column, 3) `ParameterResult` | `IntervalData`, one (row, column, 3) grid per breath |
| `eit.roi_tiv_lungspace`, `eit.roi_amplitude_lungspace`, `eit.roi_watershed`, `eit.roi_filter_by_size` | `*_result`: 2D `ParameterResult` | `PixelMask` |

New:

| Name | What it is |
| --- | --- |
| `PixelMap` | One number per EIT pixel, a 2D (row, column) grid |
| `PixelMask` | Which pixels belong to a region: NaN (left out), 1, or a weight between 0 and 1. A 0, or a number outside 0 to 1, raises `ValueError`. |
| `session.interval_data` | `IntervalDataCollection` holding the `IntervalData` results |
| `session.pixel_masks` | `PixelMaskCollection` holding the masks |
| `EITProcessingAdapter.to_interval_data` | Converts the TIV, EELI and pixel TIV of `preprocess_eit()` into `IntervalData` |

What changes for existing code:

- These results are no longer in `session.parameter_results` or in
  `parameter_results.csv`/`parameter_result_arrays.npz`. The export writes
  them to `interval_data.csv`, `interval_data_metadata.json` and
  `interval_data_arrays.npz` (values per breath) and `pixel_masks.csv` and
  `pixel_masks.npz` (masks). With a `DataModelRecorder` attached, numbers
  per breath are stored as one `DerivedFeature` per breath, with the breath's
  start and end as its time window. A missing value (NaN) is stored as no
  value, so the saved store stays valid JSON; a value that is not a number is
  stored as no value with a warning.
- Steps that use the same breath detector and signal share the same breath
  objects, and reuse the breath in `session.events["eit_breaths"]` with the
  same start and end time. The same holds for `preprocess_eit()` and
  `detect_eit_breaths()`, in either order: each TIV or EELI value points to
  the stored breath object. Stored items that are not a `BreathEvent` are
  ignored. `eit.pixel_breaths` stores its breaths with their
  turning point (`extremum_time`), like TIV and EELI.
- `preprocess_eit()` used to store TIV and EELI as one `ParameterResult` per
  breath and **dropped breaths whose value was NaN**. They are now
  `IntervalData` in `session.interval_data`, with every breath kept.
- Pixel TIV no longer keeps the per-pixel breath times in its metadata. With
  `tiv_timing="pixel"` these times are the result of `eit.pixel_breaths`.
- `EITProcessingAdapter.to_parameters` returns only the respiratory and heart
  rate. `_sparse_data_to_parameters` is removed; use
  `sparse_data_to_interval_data` from `m3resp.adapters.eitprocessing_adapter`.
- `eit.roi_filter_by_size` accepts a `PixelMask` or the eitprocessing mask,
  no longer a `ParameterResult`.
- The workflow input/output type `eit_global_impedance` is renamed
  `eit_impedance_waveform`, because these steps accept a global *or* a
  regional impedance waveform. The words follow the chest EIT consensus
  (Physiol. Meas. 2026, doi:10.1088/1361-6579/ae8b55): **global** is the
  whole image plane (all pixels), **regional** is a region of interest such
  as a lung mask. The step `eit.global_impedance` and the `global_impedance`
  output keep their names, so workflow files do not change.

`ProcessingRun.parameter_file_id` (one file) is replaced by
`ProcessingRun.parameter_file_ids` (a list), because one run can now write
three array files: `parameter_result_arrays.npz`, `interval_data_arrays.npz`
and `pixel_masks.npz`. The export links all three to the run. Exporting again
to the same path replaces the earlier link, and `validate_store` reports a run
that names a file missing from the store. **The old field is removed**, so
code reading `run.parameter_file_id` must read `run.parameter_file_ids`.

Also fixed: two array results whose names clean up to the same archive key
(for example `"a-b"` and `"a b"`) no longer overwrite each other in
`parameter_result_arrays.npz`.

See [Pixel maps and masks](docs/concepts/pixel-maps.md).

### New `Interval`, `IntervalData` and `EventData` types; `BreathEvent` is now an `Interval` (#103)

Only breaths could be stored with a start and an end. Other things that last,
such as an occlusion or a period of noise, had no type, and results with one
value per breath were kept as bare arrays that lost which breath each value
belonged to.

| New | What it is |
| --- | --- |
| `Interval` | Something that lasts: `modality`, `start_time`, `end_time`, and a required `name` such as `"occlusion"` |
| `IntervalData` | One value (a number or an array, such as a pixel map) per interval, in the same order |
| `EventData` | One value per `Event`, in the same order |
| `coerce_interval`, `coerce_intervals` | Turn a dictionary, a `(start, end)` pair or eitprocessing's `Interval` into an m3resp `Interval` |

`BreathEvent` is now an `Interval` whose `name` is always `"breath"`, plus
`extremum_time` and `extremum_index` (named `peak_time` and `peak_index` before #93). What changes for existing code:

- Only `modality`, `start_time` and `end_time` can be given by position.
  Every other field must be given by name, e.g.
  `BreathEvent("eit", 1.0, 2.0, extremum_time=1.5)`.
- Exported breath tables have two new columns, `name` (always `"breath"`)
  and `label`, and `extremum_time`/`extremum_index` are now the last two columns.
- `align_events_by_modality_offset` and `align_events_manual_offset` shift
  intervals as well as events and breaths.
- `coerce_breath_event` refuses an interval named anything other than
  `"breath"` (for example an occlusion), and now keeps `label` when it reads
  a dictionary or an object. A dictionary without `start_time` or `end_time`
  raises a `ValueError` that names the missing entry.

All new names can be imported from `m3resp` and `m3resp.data`. See
[Events, intervals and breaths](docs/concepts/events-and-breaths.md).

### `Event` and `BreathEvent` moved to `m3resp.data` (#96)

The event types sat in `m3resp.core` only because they were written before
the `m3resp.data` package existed. They now live with the other data types.
**The old path is removed**, so imports from it need updating:

| Before | Now |
| --- | --- |
| `from m3resp.core.events import BreathEvent` | `from m3resp.data.events import BreathEvent` |
| `from m3resp.core import BreathEvent` (also `Event`, `coerce_*`, `event_to_dict`) | `from m3resp.data import ...` |
| `from m3resp.data import Breath` | `from m3resp.data import BreathEvent` |

`from m3resp import BreathEvent` still works. `m3resp.data` now also offers
`coerce_event`, `coerce_breath_event`, `coerce_breath_events` and
`event_to_dict`. `m3resp.core` now only holds `M3Session`. The second name
`Breath` is gone, because `m3resp.datamodel.Breath` (the saved breath record)
and eitprocessing's `Breath` are different classes with that same name.

### `export_store` checks the data model store before writing it (#75)

`validate_store` had to be called separately, and it only returned a list of
problems, so a store whose records did not link up could be saved without
anyone noticing. `export_store` now runs the same checks first. If one fails,
**nothing is written** (not even the output folder) and a
`DataModelValidationError` lists every problem (also in its `problems`
attribute).

| Call | What it does |
| --- | --- |
| `export_store(store, path)` | Checks that every record points at records that exist and that no time window ends before it starts, then writes |
| `export_store(store, path, require_complete=True)` | Also checks that every record has the details a finished dataset needs (units, sampling rate, start time, file checksums) |
| `export_store(store, path, validate=False)` | Writes without checking, as before |

A store recorded from a session passes the default checks, so existing
exports keep working; all the example workflows were checked. Passing
`require_complete=True` together with `validate=False` raises an error
instead of being ignored.

### Synchronization code and steps tidied up; `Timebase` removed

Every synchronization step is now a `sync.*` step, in one file
(`m3resp.workflows.steps.sync`):

| Before | Now |
| --- | --- |
| `session.sync_raw` | `sync.raw_modalities` |
| - | `sync.skip` (new, see #115 below) |

The old name still works in specs, so existing YAML files run unchanged; only
the new name is listed by `m3resp steps` and the step catalogue. The example
specs use the new name. The Python module `m3resp.workflows.steps.session` is
gone; the step functions are now `raw_modalities` and `skip` in
`m3resp.workflows.steps.sync`.

`m3resp.synchronization.ventilator` was not about synchronization: it turns
ventilator breath detections into `BreathEvent`s. It moved to the ventilator
adapter. For code that imported from it:

| Was in `m3resp.synchronization.ventilator` | Now in |
| --- | --- |
| `iter_ventilator_detections`, `normalize_ventilator_breath` | `m3resp.adapters.ventilator_adapter` (still importable from `m3resp.synchronization`) |
| `infer_ventilator_fs`, `infer_ventilator_duration` | `m3resp.adapters.ventilator_adapter` |

Two smaller moves, with no change in behavior: the rules for which recording
is the reference when `reference_modality` is not given moved out of
`M3Session` into `m3resp.synchronization.alignment`
(`raw_reference_modality`, `breath_reference_modality`), and
`ventilator_recording` moved from `m3resp.synchronization.start_times` to
`m3resp.modalities.ventilator`, beside the other ventilator lookups.

`m3resp.synchronization.Timebase` was removed. Nothing used it: a signal's
own time axis, `TimeWindow` and the per-recording start times now do its job.

### Warn when recordings that were never synchronized are compared (#115)

A session is meant to hold recordings of the same stretch of real time, but
nothing checked that the recordings had been synchronized. Now:

- `session.sync_methods` records, per recording (`"eit"`, `"emg"`,
  `"ventilator:<name>"` for each standalone ventilator recording), how it was
  placed on the shared clock, using the data model's vocabulary: `"manual"`
  (`synchronize_raw_modalities`, `synchronize_multimodal_breaths`) or `"none"`.
- `session.skip_synchronization()` (workflow step `sync.skip`) is for
  recordings that really did start together: it records `"none"`.
- `link_breaths` and `emg.evaluate_event_timing` warn with
  `UnsynchronizedDataWarning` when they compare recordings on different
  clocks and one of them has no record. They do not stop. Data from one clock
  (EMG with airway pressure from the same file) never warns.
- **Fix:** `emg.evaluate_event_timing` now compares EMG and ventilator times
  on the shared clock. Since start times replaced cutting (#118), a
  standalone ventilator recording with a start time was compared on the
  wrong clock. Ventilator data from the EMG file gives the same results as
  before.
- Loading a file again clears that recording's start time and record: it is a
  new recording, back at full length, so an earlier start time (for example
  one moved by slicing) no longer applies.
- `summary.json` has a new `"synchronization"` section with the start times
  and the sync methods.
- With a data model recorder attached, `SignalStream.sync_method` and
  `SignalStream.time_offset_ms` (the start time in milliseconds) are now
  filled from the session, and updated after every session action. Ventilator
  signals from `preprocess_ventilator` carry the name of their recording in
  `metadata["recording"]`, so each stream is matched to the right recording.

### Cutting code moved to where it belongs; `m3resp.synchronization.cropping` removed

Synchronization no longer cuts recordings (see "Raw synchronization sets a
start time" below), so the module named after cutting was split up. For code
that imported from it:

| Was in `m3resp.synchronization.cropping` | Now in |
| --- | --- |
| `VENTILATOR`, `normalize_modality` | `m3resp.modalities.names` |
| `DEFAULT_VENTILATOR_NAME`, `ventilator_raw`, `ventilator_payload`, `ventilator_clock`, `ventilator_recordings` | `m3resp.modalities.ventilator` |
| `resolve_alignment_offsets`, `offsets_relative_to_reference`, `normalize_offset_key`, `ventilator_start_key` | `m3resp.synchronization.alignment` |
| `raw_synchronization_traces` | `m3resp.synchronization.raw_traces` |
| `crop_loaded_modality` and the `_crop_*` helpers | removed: cut a recording with `slice_emg` / `slice_eit` / `slice_ventilator` |

Cutting one recording now lives beside loading it, in
`m3resp.modalities.{emg,eit,ventilator}` (`sample_window` / `frame_window`
and `keep_samples` / `keep_frames`); the session methods only decide what is
cut together and update the start times. The signal-cutting helpers
`slice_by_index`, `slice_by_time` and `slice_signal_by_mode` moved from
`m3resp.workflows.utils` to `m3resp.processing.slicing` (still importable from
the old place), and every cutting step is registered from a `slicing.py` in
its step folder. See docs/concepts/slicing.md.

### Cutting steps renamed: `*.slice_recording` cuts the recording, `*.slice_signal` one signal

`emg.slice` cut the whole loaded EMG recording, while `eit.slice` cut only one
signal passed along in a workflow. The names now say which:

| Before | Now | What it cuts |
| --- | --- | --- |
| `emg.slice` | `emg.slice_recording` | The loaded EMG recording |
| - | `eit.slice_recording` (new, below) | The loaded EIT recording |
| `eit.slice` | `eit.slice_signal` | One EIT signal in a workflow |
| - | `ventilator.slice_recording` (new, below) | The standalone ventilator recordings |

The old names still work in specs, so existing YAML files run unchanged; only
the new names are listed by `m3resp steps` and the step catalogue. The
example specs use the new names.

`eit.slice_signal` now also cuts m3resp's own `Signal` (values and time axis
together, with the kept sample range noted in its metadata), not only
eitprocessing data. On a `Signal` a window that keeps no samples raises an
error instead of returning an empty result. Its time mode is unchanged: times
are the signal's own time values, which for data read from an EIT file is the
time of day.

### Cut standalone ventilator recordings to a time window: `session.slice_ventilator` / `ventilator.slice_recording`

Ventilator data could only be cut when it came inside the EMG or EIT file (by
`slice_emg` / `slice_eit`); a standalone ventilator or monitor export could not
be cut at all. `slice_ventilator(start_seconds, end_seconds=None)` now does
this, with times in seconds from the start of the recording. It cuts the
recording named with `name=`, or every standalone ventilator recording, and
moves each cut recording's start time later by `start_seconds` (see below). It
refuses ventilator data from the EIT or EMG file, which must be cut with its
host recording, and must run before `preprocess_ventilator`.

The `ventilator.load` step has a new `source` option (`ventilator`, `emg` or
`eit`), so a workflow can mark a file as a standalone export. Without it, a
`.bin` file is taken as EIT and anything else as the EMG device's export, as
before.

### Standalone ventilator recordings can each have their own start time

All standalone ventilator recordings shared the one `"ventilator"` start time,
so a ventilator export and a separate monitor export that were started at
different moments could not both be lined up. Each can now get its own start
time under `"ventilator:<name>"` (the name it was loaded under), e.g.
`synchronize_raw_modalities(offset_seconds={"ventilator": -30.0,
"ventilator:monitor": 12.5})`. A recording without its own entry uses
`"ventilator"` as before. A name that is not loaded, or one for ventilator data
inside the EIT or EMG file, raises an error rather than being ignored.

- `slice_ventilator(..., name=...)` cuts one named recording; without `name`
  it still cuts them all. Each cut recording's new start time is stored under
  its own `"ventilator:<name>"` entry, so no other recording moves.
- The `ventilator.load` step has a new `name` option, so a workflow can load
  more than one ventilator recording; `ventilator.slice_recording` has one
  too.
- A `"ventilator:<name>"` recording can be the `reference_modality`.

### Cut the loaded EIT recording to a time window: `session.slice_eit` / `eit.slice_recording`

The EIT counterpart of `slice_emg` / `emg.slice_recording`. It keeps only the part of
the loaded EIT recording between two times (seconds from the first frame, not
the time of day in the file). The cutting is done by `eitprocessing`'s own
`Sequence.select_by_index` (through `EITProcessingAdapter.slice_sequence`), so
pixel data, global impedance, pressure/flow channels and markers are cut to
the same frames, chosen by their time stamps. A ventilator recording loaded
from the same EIT file is cut at exactly those frames, and the EIT start time
moves later by the part cut off the front. It must run before
`preprocess_eit`.

### Raw synchronization sets a start time per recording instead of cutting samples (#118)

`synchronize_raw_modalities` (and the `session.sync_raw` /
`sync.apply_estimated_offset` workflow steps) used to line recordings up by
removing samples: a negative offset cut the start of a recording, a positive
one cut its end. That lost data - an EIT recording starting 90 minutes into a
three-hour pressure recording cost the first 90 minutes of pressure - and a
positive offset did not move the recording in time at all, it only shortened
it.

**This is a behavior change.**

- No samples are removed. Each recording gets a start time on a shared clock,
  stored in `session.start_times` (and in
  `session.parameters["raw_alignment"]["start_time_seconds"]`).
- The start times are added when modalities are compared:
  `synchronize_multimodal_breaths` adds them on top of its own offset (its
  `parameters["alignment"]["start_time_shift_seconds"]` records how much),
  `link_breaths` adds them to any list `synchronize_multimodal_breaths` did not
  already shift, and `plot_synchronization_comparison` draws the "after"
  traces moved rather than cut.
- `session.events` and each modality's signals stay on their own recording's
  clock.
- EIT breath times are now counted from the EIT recording's first sample when
  modalities are compared. A Draeger file's time axis is the time of day, so
  EIT breaths used to sit hours away from EMG and ventilator breaths.
- `slice_emg` moves the EMG start time later by `start_seconds`, so a sliced
  EMG stays lined up.
- `synchronize_raw_modalities` returns `{modality: {"start_time_seconds": ...}}`
  for every loaded modality. `cropped_samples` is gone from its return value
  and from `parameters["raw_alignment"]`.
- Breath detection now sees the whole recording, so it can find breaths near
  the start that used to be cut off. The multimodal example finds all 14 EMG
  breaths instead of 13.

## 0.2.0 (2026-09-25)

### The standard EMG pipeline now removes ECG, band-passes 20-500 Hz, and computes an RMS envelope

The `"emg"` preset was `preprocess_emg` -> `detect_emg_breaths` ->
`postprocess_emg`, with no ECG removal anywhere, so the pipeline advertised as
the standard EMG chain produced an ECG-contaminated envelope - and every breath
detection and amplitude-derived parameter computed from it. The standard chain
is band-pass -> ECG peak detection -> gating -> envelope -> baseline, and the
preset now runs it.

**These are behavior changes: EMG amplitudes, envelopes, and breath detections
will differ from previous runs.**

- `EMGPipeline` (`session.run_pipeline("emg")`) runs `emg.ecg_detect_peaks` +
  `emg.ecg_gating` between preprocessing and breath detection. Gating
  recomputes the envelope from the gated signal, so nothing downstream sees the
  pre-gating envelope.
  - `config={"ecg_detect_peaks": {...}}` / `config={"ecg_gating": {...}}` pass
    keyword arguments to either step; `{"ecg_detect_peaks": {"ecg_channel": n}}`
    points detection at a dedicated reference ECG channel.
  - `config={"ecg_removal": {"ecg_peak_indices": [...]}}` gates already-known
    peaks and skips detection.
  - `config={"ecg_removal": {"enabled": False}}` restores the old behavior. This
    is a data-check/exploratory path only.
- The default EMG band-pass is **20-500 Hz** (`high_pass_hz` was `10.0`).
  `low_pass_hz` still caps at 0.95 x Nyquist below 1053 Hz sampling. The
  high-pass no longer doubles as weak ECG suppression, since gating now owns
  that.
- The default EMG envelope is **RMS**, not ARV. `preprocess_emg` and
  `emg.preprocess` gained `envelope_method` (`"rms"` default, `"arv"`);
  `emg.ecg_gating` gained the same parameter, defaulting to whatever
  preprocessing used so the recomputed envelope cannot silently switch method.
  Pass `envelope_method="arv"` to reproduce `resurfemg`'s `full_rolling_arv`
  exactly.
- New shared primitive `m3resp.processing.rolling_envelope(values,
  window_length=..., method=...)` over the existing `rolling_rms`/`rolling_arv`,
  plus `ENVELOPE_METHODS`.
- `_preprocess_default` itself is unchanged in scope: it still only filters and
  envelopes. ECG removal lives in the preset, not in the adapter primitive, so
  composing the blocks by hand stays possible.

### The Annemijn example is replaced by the multidomain Recording1 example

`examples/annemijn_multimodal/annemijn.pipeline.yaml` is now
`examples/multidomain_recording1/recording1_a2.pipeline.yaml`. It runs the multidomain
results chain (`tools/visualization_tools/paper_results_v2.py`) on
Recording1 (`TestPS3.txt`), window A2 (140-200 s, EIT off), without the
adaptive harmonic stage, which A2 does not need. It gives the notebook's
numbers value for value: 77 ECG peaks, 9 breaths, 9.72 breaths/min, and the
same on/offsets, amplitudes and time products. EIT and FluxMed files are not
used (there is no EIT data in A2).

New options this needed, all off by default so existing pipelines do not
change:

- `emg.preprocess`: `notch_before_bandpass` (notch the raw signal first, as
  the multidomain results chain does) and `envelope_method: median` (median of the absolute
  signal, which ignores short spikes such as heartbeat leftovers).
- `emg.detect_breaths`: `merge_close_peaks_within_width` merges peaks closer
  than the minimum breath width, keeping the higher one.

### Biopac `.txt` files with a leading time column were read one column off

Some Biopac exports start every row with a time column (`min` before `CH1`).
The reader labelled that time column as the first channel, so every channel
was shifted by one and the last channel was dropped. The time column is now
skipped and named in `metadata["skipped_time_column"]`.

### `emg.ecg_wavelet_denoising` keeps the preprocessing envelope method

It always rebuilt the envelope as ARV, whatever preprocessing used. It now
uses the same method as preprocessing (like `emg.ecg_gating`), or the one
given in its new `envelope_method` setting. **Pipelines that combine this step
with the default RMS preprocessing now get an RMS envelope instead of ARV.**

### New steps: `emg.slice` and `ventilator.detect_pressure_breaths`

- `emg.slice` / `session.slice_emg(start_seconds, end_seconds=None)` keeps only
  a time window of the loaded EMG recording, for example to leave out a stretch
  where another device disturbed the EMG. Ventilator channels read from the same
  file (such as airway pressure on a Biopac export) are cut the same way, so
  they stay lined up. A window outside the recording raises `ValueError`.
- `ventilator.detect_pressure_breaths` finds spontaneous breaths as dips in the
  airway pressure, for recordings without a ventilator volume channel. It
  writes `ventilator_breath_indices`, so `ventilator.respiratory_rate` and
  `ventilator.normalize_breaths` work on its output. Missing pressure samples
  warn and never hold a breath.

### Respiratory rate with fewer than two breaths warns instead of crashing

`respiratory_rate_from_indices` (used by the `emg.respiratory_rate` and
`ventilator.respiratory_rate` steps) crashed with `index -1 is out of bounds`
when fewer than two breaths were found. It now warns and returns NaN and an
empty breath-to-breath array.

### EMG breath detection accepts breaths from 0.5 s wide (was 1.0 s)

The default `min_breath_width_seconds` of `emg.detect_breaths`,
`session.detect_emg_breaths()` and `run_pipeline("emg")` is now **0.5 s**. At
1.0 s the `emg_data_synth_quiet_breathing` file (about 22 breaths/min) gave
**0** breaths; at 0.5 s it gives 154 (22.0 breaths/min, against 154
ventilator breaths).

**This is a behavior change: EMG breath counts, and everything computed from
them, can differ from previous runs.** Pipelines that set
`min_breath_width_seconds` themselves are not affected. Pass
`min_breath_width_seconds=1.0` to get the old behavior.

### EMG preprocessing no longer analyses channel 0 by default

`preprocess_emg()` (and so `run_pipeline("emg")` and the `emg.preprocess` step)
used channel 0 whenever no `channel` was given. In the
`emg_data_synth_quiet_breathing` file, channel 0 is the ECG, so the breathing
analysis ran on the heart signal.

**This is a behavior change: code that relied on the silent channel 0 either
gets a different channel or an error.**

- When `channel` is not given, it is picked from the channel names: a
  recording with one channel uses it, and a channel named ECG/EKG is never
  picked. If exactly one other channel is left, that one is used.
- If the names do not show which channel is the breathing muscle (for example
  `emg_0` and `emg_1` from the synthetic generator), an `UnresolvedChannelError`
  lists the channels and asks for `channel=`.
- A `channel` you pass is always used as given.

### The EMG preset no longer crashes when saving the respiratory rate

`session.run_pipeline("emg")` and `session.postprocess_emg()` failed with
`ValueError: ... inhomogeneous shape` on every recording with at least two
detected breaths. The respiratory rate is a pair (median rate, rate of each
breath) with two different shapes, and it was saved as one value.

- The pair is now saved as two `ParameterResult`s: `respiratory_rate` (the
  median, a single number) and `respiratory_rate_breath_to_breath` (one value
  per breath, NaN for outlier breaths). Both are in breaths/min.
- A new test runs the EMG preset from start to end on a made-up recording.

### Signals carry a data *category* alongside their modality

`Signal`, `ParameterResult`, and `QualityFlag` gained a `category` field.
`modality` now means only "which device/technique produced this" (`"eit"`,
`"emg"`, `"ventilator"`); `category` means "what physical quantity is this"
(`"impedance"`, `"airway_pressure"`, `"airflow"`, `"volume"`). They are
independent axes: one device emits several quantities, and one quantity can
come from several devices.

- Physical quantities were removed from the `modality` vocabulary. Pocc results
  that were tagged `modality="pressure"` are now
  `modality="ventilator", category="airway_pressure"`. This value was never
  released on `main`, so no published API changes.
- Query either axis: `for_category(...)` joins `for_modality(...)` on
  `session.signals`, `session.parameter_results`, and `session.quality`.
  `for_modality` is unchanged.
- **Fixes** persisted signal types being recorded incorrectly. Resolving a
  Layer 2 `SignalStream.signal_type` needs both axes, so with only `modality`
  every ventilator signal was stored as `ventilator_pressure` regardless of
  what it measured, and `ventilator_volume` was unreachable. An uncategorized
  ventilator signal is now skipped with a warning instead of guessed.
- **Fixes** derived features being attributed to the wrong signal stream: the
  recorder cached streams by modality alone, so a device's channels overwrote
  one another.
- `parameter_results.csv` gains a `category` column.
- The category vocabulary is open and extensible at runtime via
  `register_category_alias` / `load_category_aliases`, so an externally
  maintained taxonomy can be adopted without vendoring it.

### Ventilator becomes a first-class modality

- Ventilator pipeline steps moved out of the `emg.*` namespace into
  `ventilator.*`, and now declare `modality="ventilator"`, so they are
  discoverable under their own prefix instead of buried among the EMG steps:

  | Was | Now |
  | --- | --- |
  | `emg.load_ventilator` | `ventilator.load` |
  | `emg.ventilator_channels` | `ventilator.channels` |
  | `emg.detect_ventilator_breath` | `ventilator.detect_breaths` |
  | `emg.normalize_ventilator_breaths` | `ventilator.normalize_breaths` |
  | `emg.ventilator_respiratory_rate` | `ventilator.respiratory_rate` |
  | `emg.find_occluded_breaths` | `ventilator.find_occluded_breaths` |
  | `emg.pocc_intervals` | `ventilator.pocc_intervals` |
  | `emg.pocc_time_product` | `ventilator.pocc_time_product` |
  | `emg.pocc_quality` | `ventilator.pocc_quality` |
  | `emg.detect_non_consecutive_manoeuvres` | `ventilator.detect_non_consecutive_manoeuvres` |

  Every former id keeps working as a **silent alias**, so existing pipeline
  specs compile and run unchanged with no warning. Aliases resolve to the
  current step, so a spec written against an old id still records the new
  `operation_id` in provenance. They are deliberately hidden from
  `available_steps()`/`describe_steps()` and from the "available steps" list in
  `UnknownStepError`, so discovery and any GUI built on it only ever offer
  current names. `register_step` gained an `aliases=` argument and the registry
  exports `STEP_ALIASES`.

  The step *functions* moved too, into a new `m3resp.workflows.steps.ventilator`
  package (`loading.py`/`detection.py`/`normalization.py`/`features.py`/
  `quality.py`, plus its own `_shared.py` mirroring the EIT/EMG packages'
  pattern of a per-modality provenance helper rather than a cross-package
  import). `from m3resp.workflows.steps.emg import pocc_quality` etc. must
  become `from m3resp.workflows.steps.ventilator import pocc_quality`.

  Moving these off the EMG package's shared `_record_step` also **fixes** a
  latent bug: `ventilator.pocc_intervals`/`.pocc_time_product`/`.pocc_quality`/
  `.detect_non_consecutive_manoeuvres` were recording their step-level
  provenance under `modality="emg"` (the EMG helper's hardcoded value) even
  though nothing about them is EMG-specific. They now correctly record
  `modality="ventilator"`.
- New `VentilatorAdapter` (`m3resp.adapters.ventilator_adapter`), completing the
  set alongside `EITProcessingAdapter` and `ReSurfEMGAdapter`. It is the first
  adapter that wraps **no upstream library**: neither `eitprocessing` nor
  `resurfemg` implements ventilator preprocessing, which is why ventilator
  channels were previously used unfiltered. Its defaults are native, built on
  `m3resp.processing.filters` and `m3resp.processing.peaks`.
  - `preprocess()` splits a recording into pressure/flow/volume and returns the
    channels as the ventilator recorded them. Low-passing ventilator waveforms
    is not standard practice, so no filter is applied unless `lowpass_hz` is
    given (clamped below Nyquist); `SUGGESTED_LOWPASS_HZ` (20 Hz) is offered as
    a starting point. When a cutoff is used the unfiltered arrays stay
    available under `"raw"`.
  - `to_signals()` emits `modality="ventilator"` with a per-channel `category`
    (`airway_pressure`/`airflow`/`volume`), so a ventilator's three quantities
    are finally distinguishable. Ventilator data has never reached
    `session.signals` before.
  - `detect_breaths()` returns `BreathEvent`s from the volume channel.
  - Loading delegates to `ReSurfEMGAdapter` unless a loader is injected, since
    ventilator channels usually share the sEMG's file.
- New `M3Session.preprocess_ventilator(variant=..., overwrite=..., **kwargs)`
  and `M3Session.detect_ventilator_breaths(variant=...)`, with the same
  `variant`/`overwrite`/`allow_overwrite` semantics as their EIT/EMG
  counterparts and a `processed_variants["ventilator"]` slot to match.
  - Ventilator signals now reach `session.signals` for the first time.
  - Ventilator breath detection used to be reachable only as a side effect of
    `postprocess_emg`; it is now a method of its own. `postprocess_emg` still
    populates `session.events["ventilator_breaths"]` unchanged.
- New `M3Session.load_ventilator(path, **kwargs)`, mirroring
  `load_eit`/`load_emg`. It stores a new `VentilatorRecording`
  (`m3resp.modalities.ventilator`) on `session.ventilator` and under
  `session.raw["ventilator"]`, and records `load_ventilator` provenance.
- `M3Session(ventilator_adapter=...)` allows a dedicated loader. It defaults to
  the EMG adapter, since ventilator channels usually share the sEMG's file, so
  an injected EMG loader keeps covering both.
- **Breaking:** `session.raw["ventilator"]`/`["vent"]` now hold a
  `VentilatorRecording` rather than the bare `{"array", "metadata"}` payload,
  matching what `raw["eit"]`/`raw["emg"]` have always held. Code reading
  `session.raw["vent"]["array"]` should use `session.ventilator.data["array"]`,
  or `m3resp.synchronization.cropping.ventilator_payload(...)`, which unwraps
  either shape. Assigning a bare dict to `raw["vent"]` still works.
- The `emg.load_ventilator` pipeline step now delegates to the session method,
  so `session.raw` bookkeeping and provenance happen in one place. Its emitted
  `ventilator_raw` artifact is unchanged.

### The ventilator modality canonicalizes to `"ventilator"`

Stage 1 used `"vent"` internally while the docs, `M3Session.link_breaths`, and
`Signal.modality` used `"ventilator"` - so a breath could be tagged
`modality="vent"` while the `LinkedBreath` holding it was keyed `"ventilator"`.
Everything now normalizes to `"ventilator"`.

`"vent"` keeps working everywhere it was previously accepted:

- `session.raw` stores the ventilator recording under **both** keys, pointing
  at the same object, so `session.raw["vent"]` still resolves. Cropping mutates
  that object in place, so the two views cannot drift apart.
- Alignment canonicalizes both the event's modality and the offset keys before
  matching, so events tagged `"vent"` still shift under a `"ventilator"` offset
  and vice versa.
- `sync.estimate_offset` accepts `vent` and `ventilator` as source values, so
  existing pipeline specs keep validating.

Detected ventilator breaths now carry `modality="ventilator"`, and
`session.parameters["alignment"]["offset_seconds"]` is keyed `"ventilator"`.
Code comparing those values against the literal `"vent"` needs updating.

## 0.1.0

- Create the initial Stage 1 M3Resp package skeleton.
- Add `M3Session`, event models, modality adapters, manual synchronization, and
  export helpers.
