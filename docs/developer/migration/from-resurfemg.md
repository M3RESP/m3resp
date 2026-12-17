# Move from resurfemg

This page lists the `resurfemg` calls and the M3Resp calls that do the same work. See the {doc}`../migration` for the tasks that are the same for all modalities.

To run all EMG steps in one call, use `session.run_preset("emg")`. See {doc}`../../how-to/emg-processing-settings`.

## Load a recording

`session.load_emg` reads the file with `m3resp.emg.read_emg_file`, the M3Resp copy of `load_file` of `resurfemg`:

```python
# resurfemg
from resurfemg.data_connector.converter_functions import load_file

array, dataframe, metadata = load_file("recording.Poly5")

# M3Resp
session.load_emg("recording.Poly5")
```

M3Resp reads `.Poly5`, `.adicht`, `.mat`, `.npy` and `.csv` files, and Biopac `.txt` exports with the sampling rate and the channel names from the file header. `.Poly5` files need the `emg` option, which installs `mne`. `m3resp.emg.register_loader(extension, loader)` adds a reader for another file type.

## Filter and make the envelope

`session.preprocess_emg` runs the band-pass filter (`bandpass_filter_emg`, the copy of `emg_bandpass_butter`), removes the ECG and then calculates the {term}`envelope`:

```python
session.preprocess_emg(channel=1, envelope_method="arv", envelope_window_seconds=0.25)
```

:::{note}
The default envelope of M3Resp is the RMS envelope. For the envelope of `full_rolling_arv`, set `envelope_method="arv"`.
:::

The default band-pass filter is 20 Hz to 500 Hz. Give the window of the envelope in seconds. The filtered EMG, the EMG without the ECG and the envelope are `Signal` objects in `session.processed["emg"]`, under `"filtered"`, `"ecg_cleaned"` and `"envelope"`.

## Remove the ECG

`m3resp.emg` has one function for each ECG function of `resurfemg.preprocessing.ecg_removal`. They take a `Signal`, so they read the sampling rate from it:

| `resurfemg` | M3Resp |
|---|---|
| `detect_ecg_peaks` | `detect_ecg_peaks(signal)`, which gives a list of `Event` objects |
| `gating` | `gate_ecg(signal, ecg_peaks)` |
| `wavelet_denoising` | `wavelet_denoise_ecg(signal, ecg_peaks)` |

`session.preprocess_emg` runs the peak detection and the gating, and stores the R peaks in `session.events["ecg_peaks"]`. Set `ecg_removal_method="wavelet"` for the wavelet denoising. In a workflow file, use the steps of {ref}`workflow-ecg-removal`.

## Detect breaths

`session.detect_emg_breaths()` finds the breaths in the envelope and gives `BreathEvent` objects. The detection uses the same rule as `detect_emg_breaths` of `resurfemg`. See {doc}`../../concepts/events-and-breaths`.

## Calculate parameters and quality checks

`session.postprocess_emg()` calculates the baselines, the start and end of each breath, the parameters of `resurfemg.postprocessing.features` and the checks of `resurfemg.postprocessing.quality_assessment`, with the M3Resp copies in `m3resp.emg`. It stores:

- the values per breath as `IntervalData` objects in `session.interval_data`;
- the EMG and the ventilator respiratory rate as `ParameterResult` objects (in Hz) in `session.parameter_results`;
- the checks as `QualityFlag` objects in `session.quality`.

It also returns all results as one `EMGPostprocessResult`. See {doc}`../../concepts/parameters` and {doc}`../../concepts/quality`.

## Call one function on its own

Each function of `resurfemg.postprocessing` that M3Resp uses has an M3Resp copy in `m3resp.emg`, for example `time_product`, `area_under_baseline`, `pseudo_slope`, `snr_pseudo` and `pocc_quality`. They take `Signal` objects and the breaths as `BreathEvent` objects, and give an `IntervalData` with one value per breath, or a list of `QualityFlag` objects:

```python
from m3resp.emg import time_product

envelope = session.processed["emg"]["envelope"]
breaths = session.events["emg_breaths"]
values = time_product(envelope, breaths)
```

{doc}`../adapters` lists all functions per module.

Continue with {doc}`../../tutorials/20_emg_only` for a full example.
