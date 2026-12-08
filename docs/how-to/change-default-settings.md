# How to change the default settings

Every {term}`setting <setting>` of a step has a default value in M3Resp. A defaults file changes some of these values for many workflows at once, for example for all the analyses of one study group. The file lists only the settings that change.

## See all default values

```bash
m3resp defaults --output all-defaults.yaml
```

This writes the default of every step setting, step by step. Add `--steps emg.` to write only the EMG steps. A value `null` means that the step chooses the value from the data, for example from the sampling rate.

## Write a defaults file

Copy the settings that you change into a new file, with the name of their step. Leave out all other settings: they keep their default.

```yaml
# group-defaults.yaml
eit.butterworth_filter:
  order: 5
emg.moving_baseline:
  window_seconds: 5.0
  percentile: 40
```

## Use the file in a workflow

Give the file in the workflow file. M3Resp reads a relative path from the folder of the workflow file.

```yaml
schema_version: 1
name: my-analysis
defaults_file: group-defaults.yaml
steps:
  - uses: emg.moving_baseline
```

To use another defaults file for one run, give it on the command line. It replaces the `defaults_file` of the workflow.

```bash
m3resp run my-analysis.workflow.yaml --defaults other-defaults.yaml
```

`m3resp validate` takes the same `--defaults` option.

## Change a default in the workflow file only

Put the changed settings in the `defaults` section of the workflow file. They apply to every use of the step in this workflow.

```yaml
defaults:
  emg.moving_baseline:
    percentile: 40
```

## Know which value applies

When a setting has a value in more than one place, the higher place in this list applies:

1. the `with:` block of the step,
2. the `defaults` section of the workflow file,
3. the defaults file (`defaults_file:`, or `--defaults` for one run),
4. the defaults of the session (see the next section),
5. the default of M3Resp.

Some steps take one of two settings for the same value, for example `gate_width_seconds` or `gate_width_samples` of `emg.ecg_gating`. A value for one of them in a higher place removes the other one.

To see the values that apply, before you run the workflow:

```bash
m3resp run my-analysis.workflow.yaml --dry-run
```

## Use the file in Python

Give the file, or a dictionary of the same form, to the session:

```python
from m3resp import M3Session

session = M3Session(defaults="group-defaults.yaml")
session.load_emg("recording.Poly5")
session.preprocess_emg()
baseline = session.emg_moving_baseline()  # window 5.0 s, percentile 40
```

The session methods use the changed settings of the step they run. A value that you give in the call applies first.

| Session method | Settings of the step |
|---|---|
| `preprocess_emg` | `emg.preprocess` |
| `emg_moving_baseline` | `emg.moving_baseline` |
| `emg_slopesum_baseline` | `emg.slopesum_baseline` |
| `detect_emg_breaths` | `emg.detect_breaths` |
| `detect_ventilator_breaths` | `breath_width_seconds` and the four fractions of `ventilator.detect_breaths` |
| `preprocess_eit` | the rate limits and `subject_type` of `eit.detect_rates`, `lowpass_hz`, `highpass_hz` and `order` (as `filter_order`) of `eit.butterworth_filter`, and `min_duration_s` (as `breath_min_duration_seconds`) of `eit.detect_breaths` |
| `postprocess_emg` | the settings of `emg.moving_baseline` (as `baseline_window_seconds`, `baseline_step_seconds` and `baseline_percentile`), `slope_window_seconds` of `emg.onoffpeak_slope_extrapolation`, and `window_seconds` of `emg.area_under_baseline` (as `aub_window_seconds`) |

A workflow that runs on this session also uses its defaults.

M3Resp checks a defaults file when it reads it. An unknown step, an unknown setting or a value that the setting does not accept gives an error that lists all problems.

Continue with {doc}`check-a-workflow`.
