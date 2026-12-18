# How to change the EIT processing settings

`session.preprocess_eit()` filters the {term}`EIT` data, finds the breaths and calculates the results per breath. Give the settings as keyword arguments. The settings go to `m3resp.eit.processing.preprocess_eit_recording`, which you can also call directly on an `EITRecording`.

## Change the filter

To select the filter, set `filter_mode`:

| `filter_mode` | What it does |
|---|---|
| `"mdn"` (default) | Removes the heart signal with a multiple digital notch filter. The filter needs the respiratory rate and the heart rate, so M3Resp always calculates them for this mode. |
| `"lowpass"` | A Butterworth low-pass filter with the cutoff `lowpass_hz` (default 1.0 Hz). |
| `"bandpass"` | A Butterworth band-pass filter from `highpass_hz` (default 0.05 Hz) to `lowpass_hz` (default 1.0 Hz). |
| `"none"` | No filter. |

`filter_order` sets the order of the low-pass and band-pass filters (default 4, 1 or more). An order above 10 gives a warning, because such a high order can give unstable results.

```python
session.preprocess_eit(filter_mode="bandpass", highpass_hz=0.05, lowpass_hz=1.0)
```

## Change the rate detection

M3Resp finds the respiratory rate and the heart rate in the raw EIT data. If the patient is a neonate, set `subject_type="neonate"` (default `"adult"`). For other subjects, for example children or animals, set `subject_type=None` and give the four rate limits in Hz: `min_respiratory_rate_hz`, `max_respiratory_rate_hz`, `min_heart_rate_hz` and `max_heart_rate_hz`. With `"adult"` or `"neonate"`, a limit that you give replaces the default of the subject type. To change the length of the analysis window, set `welch_window_seconds` (default 30.0 s).

A rate at the lowest or the highest limit of its range gives a warning, because such a rate is usually wrong. Check the data, or change the range.

## Give the rates

To use a rate that you know, give it in Hz as `respiratory_rate_hz` or `heart_rate_hz`. M3Resp then uses it for the MDN filter and measures only the other rate. `result["rate_sources"]` says for each rate if it was `"given"` or `"measured"`. The rate detection needs at least 30 s of data, so for a shorter recording give both rates.

## Give a section its own rates

When the heart rate or the breathing rate changes during the recording, give each section its own rates with `rate_sections`. The MDN filter runs on each section with its rates, and on the time outside the sections with the rates of the whole recording. The filtered sections then form one filtered signal of the whole recording, so M3Resp finds the breaths and calculates the results over the whole recording.

```python
from m3resp.eit.processing import RateSection

session.preprocess_eit(
    rate_sections=[
        RateSection(start=0.0, end=240.0, heart_rate_hz=1.0),
        RateSection(start=240.0, end=480.0, heart_rate_hz=1.5),
    ]
)
```

The times are in seconds, on the time axis of the EIT pixel impedance (`session.eit.pixel_impedance.time`). A section holds the samples from `start` up to `end`, with the sample at `end` in the next section. Sections must be in time order and must not overlap. A rate that a section does not give is the rate of the whole recording. A section can also be a dictionary with the same fields, for example `{"start": 0.0, "end": 240.0, "heart_rate_hz": 1.0}`. `rate_sections` works only with `filter_mode="mdn"`. Each filtered part, also a time range between two sections, needs at least 64 samples (3.2 s at 20 images per second).

`result["rate_sections"]` lists each filtered part with its start, its end, its two rates and their sources (`"section"` for a rate of the section). Each part is filtered on its own, so the filtered signal can show a short edge effect at each section edge.

## Change the breath detection

M3Resp finds the breaths during `preprocess_eit`. To change the shortest breath that M3Resp accepts, set `breath_min_duration_seconds` (default 2/3 s).

`detect_eit_breaths()` then stores these breaths as `BreathEvent` objects in `session.events["eit_breaths"]`.

## Calculate fewer results

Set a result to `False` to skip it:

| Setting | Result |
|---|---|
| `compute_rates` | Respiratory rate and heart rate, in Hz |
| `detect_breaths` | The start and end of each breath |
| `compute_continuous_tiv` | The tidal impedance variation (TIV) of each breath |
| `compute_eeli` | The end-expiratory lung impedance (EELI) of each breath |
| `compute_pixel_tiv` | A TIV map per breath, with one value per pixel |
| `compute_pixel_eeli` | An EELI map per breath, with one value per pixel. Off by default: set it to `True`. |

TIV, EELI, pixel TIV, pixel EELI and the lung space need the breaths. If you set `detect_breaths=False`, also set the TIV and EELI settings to `False` and `lung_space` to `"none"`.

## Find the functional lung space

The functional lung space is the part of the image that ventilates. To find it during `preprocess_eit`, set `lung_space`:

| `lung_space` | Pixels in the lung space |
|---|---|
| `"none"` (default) | No lung space |
| `"tiv"` | A mean TIV of at least `lung_space_threshold` times the largest mean TIV |
| `"amplitude"` | A mean amplitude of at least `lung_space_threshold` times the largest mean amplitude |
| `"watershed"` | The watershed regions of the mean amplitude whose peak lies inside the TIV lung space, and whose mean amplitude reaches the TIV threshold. This method also keeps regions with a low TIV, for example from pendelluft. |

`lung_space_threshold` is a fraction from 0 to 1 (default 0.15). M3Resp finds the lung space on the filtered pixel impedance and the breaths of the same run.

```python
result = session.preprocess_eit(lung_space="tiv")
mask = result["lung_space_mask"]
functional = result["functional_impedance"]
```

The mask goes to `session.pixel_masks`, and the functional impedance (the sum of the filtered pixels inside the mask) goes to `session.signals`. To remove small separate regions from the mask, use the step `eit.roi_filter_by_size` or `m3resp.eit.roi.filter_mask_by_size`.

## Keep more than one result

To compare two settings, store each result under a name with `variant`:

```python
session.preprocess_eit(variant="lowpass", filter_mode="lowpass")
session.detect_eit_breaths(variant="lowpass")
```

M3Resp stores the breaths of this result in `session.events["eit_breaths:lowpass"]`.

## Use the same settings with the preset

Put the settings under `"preprocess"` in the preset configuration:

```python
session.run_preset("eit", config={"preprocess": {"filter_mode": "lowpass"}})
```
