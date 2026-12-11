# How to change the EMG processing settings

The `"emg"` {term}`preset` runs the EMG processing in this order: band-pass filter, {term}`ECG` removal, {term}`envelope`, {term}`baseline`, breath detection, and the values and quality checks per breath. Its configuration has four groups:

| Group | Steps | Settings go to |
|---|---|---|
| `"preprocess"` | Channel selection, notch and band-pass filters, ECG removal and envelope | `session.preprocess_emg` (`m3resp.emg.preprocess_emg`) |
| `"baseline"` | Baseline of the envelope | `session.emg_moving_baseline` |
| `"detect_breaths"` | Breath detection | `session.detect_emg_breaths` (`m3resp.emg.detect_breaths`) |
| `"postprocess"` | Start and end of each breath, values per breath and quality checks | `session.postprocess_emg` (`m3resp.emg.postprocess_emg`) |

For example:

```python
session.run_preset(
    "emg",
    config={
        "preprocess": {"channel": 1, "high_pass_hz": 80.0},
        "baseline": {"window_seconds": 7.5, "step_seconds": 0.2},
    },
)
```

Other groups raise `TypeError`. The groups `"ecg_removal"`, `"ecg_detect_peaks"`, `"ecg_gating"` and `"envelope"` of older versions are now part of `"preprocess"`.

See [Workflows](../workflows.md) for the same steps in a {term}`workflow` file. There each step has its own settings.

## Select the channel

To select the EMG {term}`channel`, set `"preprocess": {"channel": n}`. The channel numbers start at 0. A channel name also works.

If you do not set `channel`, M3Resp uses the channel names. It never uses a channel with the name ECG or EKG as EMG. If the names do not show the breathing muscle channel, M3Resp raises `UnresolvedChannelError` and asks for `channel`.

## Change the band-pass filter

The default band-pass filter is 20 Hz to 500 Hz. If the {term}`sampling rate` is below 1053 Hz, the upper limit is 95% of the Nyquist frequency (half the sampling rate).

- To change the lower limit, set `"preprocess": {"high_pass_hz": ...}`.
- To change the upper limit, set `"preprocess": {"low_pass_hz": ...}`.

## Remove mains hum or EIT interference

A notch filter removes one frequency and its multiples, for example 50 Hz mains hum. An EIT device that records at the same time can also add a frequency and its multiples. To use the notch filter, set `"preprocess": {"notch_base_frequency": 50.0}`.

| Setting | Default | Meaning |
|---|---|---|
| `notch_base_frequency` | None (no notch filter) | The lowest frequency to remove, in Hz |
| `notch_max_frequency` | None (the Nyquist frequency) | The highest multiple to remove, in Hz |
| `notch_quality_factor` | 30.0 | Width of each notch: a higher value gives a narrower notch |
| `notch_before_bandpass` | False | If True, the notch filter runs before the band-pass filter |

## Change the envelope

| Setting | Default | Meaning |
|---|---|---|
| `envelope_method` | `"rms"` | `"rms"`: root mean square. `"arv"`: average rectified value. `"median"`: median of the absolute signal, which ignores short spikes such as parts of the ECG that stay after gating. |
| `envelope_window_seconds` | 0.25 | Length of the envelope window, in seconds |
| `compute_envelope` | True | If False, M3Resp gives no envelope. Then the preset skips the baseline. |

Put these settings in the `"preprocess"` group. The envelope is calculated from the signal after the ECG removal.

## Change the ECG removal

M3Resp finds the R peaks, removes a part of the signal around each R peak and fills the gap. Put these settings in the `"preprocess"` group:

| Setting | Default | Meaning |
|---|---|---|
| `remove_ecg` | True | If False, M3Resp does not remove the ECG |
| `ecg_channel` | A channel with the name ECG or EKG, else the filtered EMG | The channel in which M3Resp finds the R peaks |
| `ecg_peaks` | None | The R peaks, as a list of `Event` objects with `sample_index`. M3Resp then skips the peak detection. |
| `ecg_removal_method` | `"gating"` | `"gating"` removes a part of the signal at each R peak. `"wavelet"` uses wavelet denoising. |
| `ecg_gate_fill_method` | 3 | How M3Resp fills the gap: 0 fills with zeros, 1 interpolates, 2 uses the signal before the gap, 3 uses the moving RMS of the signal |

The preprocessing stores the R peaks in `session.events["ecg_peaks"]`.

:::{warning}
`"preprocess": {"remove_ecg": False}` turns ECG removal off. Then the ECG stays in the envelope, in the breath detection and in all amplitude values. Use it only to look at the data.
:::

To change the width of the removed part, use the step `emg.ecg_gating` in a workflow file. See {ref}`workflow-ecg-removal`.

## Change the baseline

The preset calculates the baseline as the 33rd percentile of the envelope in a moving window. Set the window in the `"baseline"` group:

| Setting | Default | Meaning |
|---|---|---|
| `window_seconds` | 7.5 | Length of the window, in seconds |
| `step_seconds` | 0.2 | Step of the window, in seconds |
| `percentile` | 33.0 | Percentile of the envelope in each window |

The preset gives the same settings to `postprocess_emg`, which calculates the baseline again for the values per breath.

Without the preset, calculate the baseline with a session method, and give it to the breath detection:

```python
session.preprocess_emg(channel=1)
baseline = session.emg_moving_baseline()  # 7.5 s window, 0.2 s step, 33rd percentile
session.detect_emg_breaths(baseline=baseline)
session.postprocess_emg()
```

`session.emg_slopesum_baseline()` gives the slope-sum baseline in place of the moving baseline. Give it to `detect_emg_breaths` in the same way. Both methods add the baseline to `session.signals`. Without a baseline, `detect_emg_breaths` measures the peaks against zero and gives a warning.

## Change the breath detection

Set the breath detection in the `"detect_breaths"` group:

| Setting | Default | Meaning |
|---|---|---|
| `min_breath_width_seconds` | 0.2 | The shortest breath, in seconds |
| `distance_seconds` | 0.5 | M3Resp keeps only the higher peak of two peaks that are closer than this, in seconds. None keeps all peaks. |

## Change the values per breath and the quality checks

The values per breath go to `session.interval_data`. The respiratory rate of the EMG and of the ventilator is one `ParameterResult` each in `session.parameter_results`, in Hz, as the EIT respiratory rate. As for EIT, two flags in `session.quality` say whether the rate and the breaths were found: `respiratory_rate_detected` and `breath_intervals_detected`.

Set these in the `"postprocess"` group. For example, `"postprocess": {"remove_invalid_breaths": True}` leaves out the breaths for which M3Resp could not find a valid start or end. By default, M3Resp keeps them.

`postprocess_emg` needs the ventilator breaths for some quality checks. If the ventilator recording is not preprocessed yet, it calls `session.preprocess_ventilator()` first. To preprocess the ventilator data with your own settings, call `session.preprocess_ventilator(...)` before `postprocess_emg` (or the `"emg"` preset). Afterwards, a second call needs `overwrite=True`. The checks that it cannot run, for example because there is no ventilator recording, give no flag. They are listed in `session.parameters["emg_postprocessing"]["skipped"]`.

## Use the functions without a session

All EMG functions are also available from `m3resp.emg`. They take `Signal` and `BreathEvent` objects:

```python
from m3resp import emg

envelope = session.processed["emg"]["envelope"]  # a Signal
fs = envelope.sample_frequency
baseline = emg.moving_baseline(
    envelope, window_samples=int(7.5 * fs), step_samples=int(0.2 * fs)
)
breaths = emg.detect_breaths(envelope, baseline=baseline)
snr = emg.snr_pseudo(
    envelope, breaths, baseline
)  # an IntervalData, one value per breath
```
