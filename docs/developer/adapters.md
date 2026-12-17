# EMG, ventilator and EIT code

M3Resp has its own code for EIT, EMG and ventilator data. It does not call `eitprocessing` or `resurfemg` when it runs. These packages are needed only for the comparison tests (see {doc}`testing`).

Each modality has the same layout: `io/` reads the files, and `processing/` holds the calculations. The functions take and return the Layer 1 objects of the {doc}`concept guides <../concepts/index>`. The session, the workflow steps and the export read only these M3Resp objects.

```text
recording file
    |
    v
m3resp.eit.io, m3resp.emg.io, m3resp.ventilator.io
    |
    v
m3resp.eit.processing, m3resp.emg.processing, m3resp.ventilator.processing
    |   take Signal and BreathEvent objects
    v
Signal, BreathEvent, IntervalData, QualityFlag
```

## EIT

`m3resp.eit.io` reads the files of the EIT devices, `m3resp.eit.processing` holds the EIT calculations and `m3resp.eit.roi` the regions of interest. `session.load_eit` and `session.preprocess_eit` call these modules. A custom EIT loader is given as `M3Session(eit_loader=...)`. It returns an `EITFileData`.

## EMG

`m3resp.emg.io` reads the EMG files. `read_emg_file(path)` gives an `EMGFileData`. Like `EITFileData`, it has the channels as `signals`, and `events` and `intervals` for the marks of the device; the built-in readers fill only `signals`. `load_emg` keeps it as an `EMGRecording`, and `slice_emg` keeps the original times, as `slice_eit` does. `load(path)` gives the dictionary of the built-in readers, with the samples under `"array"`, one row per channel, and the sampling rate in Hz under `metadata["fs"]`. `register_loader(extension, loader)` adds a reader for another file type. A custom EMG reader for one session is given as `M3Session(emg_loader=...)`. `.Poly5` files need the `emg` option, which installs `mne`.

`m3resp.emg.processing` holds the calculations. All public functions are also available from `m3resp.emg`. They follow one pattern:

- A public function takes a `Signal`, and the breaths as a list of `BreathEvent`, where it needs them.
- It returns a `Signal`, a list of `BreathEvent`, an `IntervalData` with one value per breath, a `ParameterResult` for one value per recording (the respiratory rate, in Hz, as for EIT), or a list of `QualityFlag`.
- Extra results, for example a mask or an intermediate array, go into a `captures` dictionary when the caller gives one.
- Private helpers, with names that start with `_`, do the calculations on plain arrays.

| Module | Functions |
|---|---|
| `filters` | `notch_filter_emg`, `bandpass_filter_emg` |
| `preprocess` | `emg_envelope`, `preprocess_emg`, `preprocess_emg_recording` |
| `ecg` | `detect_ecg_peaks`, `gate_ecg`, `wavelet_denoise_ecg` |
| `baseline` | `moving_baseline`, `slopesum_baseline` |
| `breath_detection` | `detect_breaths`, `detect_breath_boundaries` |
| `features` | `amplitude`, `area_under_baseline`, `pseudo_slope`, `respiratory_rate`, `time_product`, `time_to_peak` |
| `quality` | `snr_pseudo`, `pocc_quality`, `interpeak_distance`, `percentage_under_baseline`, `detect_local_high_aub`, `detect_extreme_time_products`, `detect_non_consecutive_manoeuvres`, `evaluate_bell_curve_error`, `evaluate_event_timing`, `evaluate_respiratory_rates`, `pair_breaths_by_time`, `unpaired_breaths_flag` |
| `postprocess` | `postprocess_emg`, which runs the baselines, the start and end of each breath, the values per breath and the quality checks in one call, and returns an `EMGPostprocessResult` |

The session methods `load_emg`, `preprocess_emg`, `emg_moving_baseline`, `emg_slopesum_baseline`, `detect_emg_breaths` and `postprocess_emg` call these functions. The workflow steps in `workflows/steps/emg/` call them one by one.

## Ventilator

`m3resp.ventilator` loads and processes ventilator data with plain functions, as `m3resp.emg` does. There is no adapter object.

`load(path, ...)` reads ventilator data from three sources:

| Source | Read by |
|---|---|
| An EMG file with ventilator channels | The M3Resp EMG readers (`m3resp.emg.io.loaders.load`), the `loader=` given to `load`, or the session's `ventilator_loader` or `emg_loader` |
| An EIT `.bin` file with ventilator waveforms | The M3Resp EIT readers, the `eit_loader=` given to `load`, or the session's `eit_loader` |
| A file type with a reader of its own | The reader registered with `register_ventilator_loader` for its file extension |

The file extension selects the source. Without a registered reader, `.bin` files are read as EIT and all other files as EMG.

| Function | What it does |
|---|---|
| `preprocess(recording, ...)` | Split the recording into pressure, flow and volume channels. With `lowpass_hz`, also filter them with a low-pass filter. `session.preprocess_ventilator()` uses it. |
| `detect_breaths(processed, ...)` | Find the breaths as peaks of the volume channel. Gives a list of `BreathEvent`. With `detector=`, use your own function. |
| `to_signals(processed)` | Give the channels as a list of `Signal` |

The `ventilator.*` workflow steps calculate the ventilator values and quality checks.

The workflow steps in `workflows/steps/ventilator/` take the channels as a dictionary of `Signal` objects (`ventilator_signals`), and give `BreathEvent` lists, `IntervalData` and `QualityFlag` lists, like the EMG steps.

## Comparison tests

The tests in `tests/regression/` compare the M3Resp EMG and ventilator functions with `resurfemg`, and the M3Resp EIT code with `eitprocessing` 1.8.7, with the same settings. Most tests require exactly equal values. If one of these tests fails, look at the M3Resp function first. These tests need the `reference` option. The code that calls the outside packages for them is in `tests/reference/`. See {doc}`testing`.

## Add a calculation

1. Add a public function to the `processing/` folder of the modality. It takes `Signal` and `BreathEvent` objects and returns M3Resp objects. Do the array calculations in private helpers.
2. Add it to `__all__` in `processing/__init__.py`. For EMG, it is then also available from `m3resp.emg`.
3. If the function ports a function of `resurfemg` or `eitprocessing`, add a test in `tests/regression/` that compares the two.
4. To use the function in workflow files, add a step. See {doc}`../how-to/add-a-step`.

Continue with {doc}`preset-contracts`.
