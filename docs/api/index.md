# Public API

This page lists the classes and functions that you import from `m3resp`. Each name links to a page with its arguments, its return value and the units. The page of a class or function also lists the tutorials that use it.

See the {doc}`../concepts/index` for what the objects mean.

## Sessions and workflows

An `M3Session` holds the recordings and the results of one analysis. The presets and the workflow functions run the processing steps. The defaults functions read and write the changed default settings of the steps (see {doc}`../how-to/change-default-settings`).

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.M3Session
   m3resp.Preset
   m3resp.EITPreset
   m3resp.EMGPreset
   m3resp.MultimodalPreset
   m3resp.WorkflowResult
   m3resp.available_presets
   m3resp.get_preset
   m3resp.register_preset
   m3resp.load_spec
   m3resp.run_workflow
   m3resp.run_spec
   m3resp.available_steps
   m3resp.register_step
   m3resp.workflows.Setting
   m3resp.workflows.WorkflowSpec
   m3resp.workflows.StepSpec
   m3resp.workflows.ValidationReport
   m3resp.workflows.CompiledWorkflow
   m3resp.workflows.WorkflowService
   m3resp.workflows.collect_diagnostics
   m3resp.workflows.compile_workflow
   m3resp.workflows.validate_workflow
   m3resp.workflows.validate_spec
   m3resp.workflows.read_step_defaults
   m3resp.workflows.builtin_step_defaults
   m3resp.workflows.format_step_defaults
```

## Signals, results and quality

These objects hold the processed signals, the calculated parameters, the quality checks and the record of each processing step.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.TimeSeries
   m3resp.Signal
   m3resp.SignalCollection
   m3resp.interpolate_to_time
   m3resp.ParameterResult
   m3resp.ParameterResultCollection
   m3resp.QualityFlag
   m3resp.QualityReport
   m3resp.ProcessingStep
   m3resp.ProcessingHistory
```

## Events and synchronization

These objects and functions hold breaths, events and values per breath, and put the recordings on one clock. A `RecordingSequence` names one or more time windows of the recordings on the shared clock, with their start times; `read_sequence`, `read_sequences` and `save_sequences` read and write sequence files, and `join_window_sessions` and `join_window_values` join the results of the windows of one sequence (see {doc}`../how-to/cut-into-sequences`). `m3resp.data.breaths` changes the breaths of any modality between a list of `BreathEvent`s and an `IntervalData`, checks their type and modality, and makes breaths from sample numbers.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.Event
   m3resp.Interval
   m3resp.BreathEvent
   m3resp.EventData
   m3resp.IntervalData
   m3resp.IntervalDataCollection
   m3resp.PixelMap
   m3resp.PixelMask
   m3resp.PixelMaskCollection
   m3resp.PixelBreaths
   m3resp.pixel_breath_events
   m3resp.LinkedBreath
   m3resp.coerce_event
   m3resp.coerce_events
   m3resp.coerce_interval
   m3resp.coerce_intervals
   m3resp.coerce_breath_event
   m3resp.coerce_breath_events
   m3resp.data.breaths.as_breath_events
   m3resp.data.breaths.breaths_to_interval_data
   m3resp.data.breaths.check_breath_modality
   m3resp.data.breaths.sample_intervals_to_breath_events
   m3resp.event_to_dict
   m3resp.compute_offsets_from_timestamps
   m3resp.link_breaths_by_time
   m3resp.synchronization.clock.SessionClock
   m3resp.RecordingSequence
   m3resp.read_sequence
   m3resp.synchronization.read_sequences
   m3resp.synchronization.save_sequences
   m3resp.synchronization.join_window_sessions
   m3resp.synchronization.join_window_values
   m3resp.synchronization.recombine_signal
```

## Data model

The data model is a set of checked records of a finished analysis. See {doc}`../concepts/provenance`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.Case
   m3resp.ClinicalEvent
   m3resp.DataFile
   m3resp.DataModelRecorder
   m3resp.DataModelStore
   m3resp.DerivedFeature
   m3resp.Device
   m3resp.ProcessingRun
   m3resp.QualityAnnotation
   m3resp.RecordingSession
   m3resp.SignalStream
   m3resp.export_store
   m3resp.validate_store
```

## Export

This function writes the results of a session to CSV, JSON and array files.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.export.export_session_summary
```

## Load a recording

These functions load one recording without a session.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.io.load_eit
   m3resp.io.load_emg
```

## Read EIT files

These functions read one EIT file of a Draeger, Sentec or Timpel device. Each returns an `EITFileData` with the pixel impedance, the waveforms and the marks of the device. `read_eit_file(...)` picks the reader from the device maker, and `join_eit_file_data(...)` joins the data of files recorded one after the other.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.eit.io.read_eit_file
   m3resp.eit.io.read_draeger
   m3resp.eit.io.read_sentec
   m3resp.eit.io.read_timpel
   m3resp.eit.io.EITFileData
   m3resp.modalities.eit.EITRecording
   m3resp.eit.io.join_eit_file_data
```

## Filters

The filters take a numpy array or a `Signal` and give the same type. An array needs `sample_frequency`; a `Signal` gives its own. A filter runs along time on each series of values, for example each pixel of the EIT pixel impedance or each EMG channel. A series with NaN at every sample, such as a pixel that was never measured, stays NaN. A series with NaN at some samples only gives a `ValueError`.

`butterworth_filter(...)` is a zero-phase Butterworth filter of the type `"lowpass"`, `"highpass"`, `"bandpass"` or `"bandstop"`. `lowpass_filter(...)`, `highpass_filter(...)`, `bandpass_filter(...)` and `bandstop_filter(...)` are the same filter with the type set. An order above `MAX_BUTTERWORTH_ORDER` (10) gives a `FilterSettingWarning`. `notch_filter(...)` removes one frequency. `harmonic_notch_filter(...)` removes a frequency and its multiples, for example the mains hum.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.processing.filters.butterworth_filter
   m3resp.processing.filters.lowpass_filter
   m3resp.processing.filters.highpass_filter
   m3resp.processing.filters.bandpass_filter
   m3resp.processing.filters.bandstop_filter
   m3resp.processing.filters.notch_filter
   m3resp.processing.filters.harmonic_notch_filter
```

## EIT calculations

`global_impedance(...)` sums the pixels of each EIT image into the global impedance waveform. `regional_impedance(...)` and `functional_impedance(...)` sum the pixels inside a mask. Each of these three functions returns a `Signal`. `detect_rates(...)` finds the breathing rate and the heart rate of the pixel impedance, in Hz, from their frequency spectra. `find_breaths(...)` finds the breaths of an impedance waveform and returns them as `BreathEvent`s. `RateDetectionSettings` and `BreathDetectionSettings` hold the settings of these two functions. `mdn_filter(...)` removes the heart signal from the pixel impedance or a waveform with the MDN (multiple digital notch) filter and returns a `Signal`. `tidal_impedance_variation(...)` and `end_expiratory_lung_impedance(...)` give the TIV and the EELI of each breath of an impedance waveform, as an `IntervalData`; the breaths are `BreathEvent`s of any modality, on the time axis of the waveform. `TIV_METHODS` lists the three TIV methods. `find_pixel_breaths(...)` finds the breaths of each pixel of the pixel impedance from the global breaths and returns a `PixelBreaths`. `pixel_tidal_impedance_variation(...)` and `pixel_end_expiratory_lung_impedance(...)` give one `PixelMap` of TIV or EELI per breath, with the times of the global breaths or of the breaths of each pixel. `mean_breath_image(...)` gives the mean pixel TIV or pixel amplitude over the breaths inside a time window, for example the minute image. `preprocess_eit_recording(...)` runs the rate detection, a filter, the breath detection, and the TIV and the EELI of each breath in one call on a loaded `EITRecording`; `M3Session.preprocess_eit(...)` uses it. `RateSection` gives one time range of the recording its own breathing and heart rate for the MDN filter of `preprocess_eit_recording(...)`. `breaths_from_device_marks(...)` makes breaths from the breath minima and maxima that a Draeger or Timpel device marks. `timing_error_flag(...)` gives the quality flag `no_timing_errors` for the frames of the file with a timing error (Draeger files only).

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.eit.processing.global_impedance
   m3resp.eit.processing.regional_impedance
   m3resp.eit.processing.functional_impedance
   m3resp.eit.processing.detect_rates
   m3resp.eit.processing.RateDetectionSettings
   m3resp.eit.processing.find_breaths
   m3resp.eit.processing.BreathDetectionSettings
   m3resp.eit.processing.mdn_filter
   m3resp.eit.processing.tidal_impedance_variation
   m3resp.eit.processing.end_expiratory_lung_impedance
   m3resp.eit.processing.find_pixel_breaths
   m3resp.eit.processing.pixel_tidal_impedance_variation
   m3resp.eit.processing.pixel_end_expiratory_lung_impedance
   m3resp.eit.processing.mean_breath_image
   m3resp.eit.processing.preprocess_eit_recording
   m3resp.eit.processing.RateSection
   m3resp.eit.processing.timing_error_flag
   m3resp.eit.processing.breaths_from_device_marks
   m3resp.eit.processing.slicing.slice_file_data
   m3resp.processing.slicing.slice_by_index
   m3resp.processing.slicing.slice_by_time
   m3resp.processing.slicing.slice_interval_list
   m3resp.processing.slicing.slice_intervals
   m3resp.processing.slicing.interval_indices
   m3resp.processing.slicing.time_slice_indices
```

## EIT regions of interest

These functions return a `PixelMask` with 1 for the pixels of a region and NaN for the other pixels. `geometric_mask(...)` gives a fixed part of the image: the ventral or dorsal half, the anatomical right or left half, one of four layers or one of four quadrants (`GEOMETRIC_REGIONS` lists the 12 names). `tiv_lungspace(...)`, `amplitude_lungspace(...)` and `watershed_lungspace(...)` find the functional lung space from the global breaths: the pixels with a large mean TIV, the pixels with a large mean amplitude, or both together with the watershed method. `filter_mask_by_size(...)` keeps the groups of connected pixels of a mask that have a minimum number of pixels. See {doc}`../concepts/pixel-maps`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.eit.roi.geometric_mask
   m3resp.eit.roi.tiv_lungspace
   m3resp.eit.roi.amplitude_lungspace
   m3resp.eit.roi.watershed_lungspace
   m3resp.eit.roi.filter_mask_by_size
```

## Plots

These functions make figures with Matplotlib (default) or Plotly. `plot_rate_detection(...)` makes Matplotlib figures only.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.visualization.plot_eit_processing_summary
   m3resp.visualization.plot_rate_detection
   m3resp.visualization.plot_session_overview
   m3resp.visualization.plot_synchronization_comparison
```

## Pixel map pictures

`plot_pixel_map(...)` draws a `PixelMap` or a `PixelMask` with Matplotlib, in the style of its kind, with a colour bar. `add_region_labels(...)` writes the region numbers on a map of kind `"integer"`. `pixel_map_style(...)` gives the style of a kind: the colours, the rule for the ends of the colour scale and the colour bar. `scale_limits(...)` and `pixel_colors(...)` give the ends of the colour scale and the colour of each pixel without Matplotlib. See {doc}`../concepts/pixel-maps`.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.visualization.pixel_maps.plot_pixel_map
   m3resp.visualization.pixel_maps.add_region_labels
   m3resp.visualization.pixel_map_style.PixelMapStyle
   m3resp.visualization.pixel_map_style.pixel_map_style
   m3resp.visualization.pixel_map_style.style_of
   m3resp.visualization.pixel_map_style.scale_limits
   m3resp.visualization.pixel_map_style.pixel_colors
```

## Plot data for the GUI

These functions give EIT results as dictionaries of numbers, text, lists, True/False and None, which `json.dumps(...)` writes as they are and the browser draws. A grid is a list of rows, each a list of numbers, with None for a NaN pixel. Colours are red, green, blue (and alpha) from 0 to 1, the same as in the PNG figures. Times are in seconds and frequencies in Hz. Each picture comes with its style.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.visualization.eit_plot_data.pixel_map_plot_data
   m3resp.visualization.eit_plot_data.pixel_mask_plot_data
   m3resp.visualization.eit_plot_data.eit_image_plot_data
   m3resp.visualization.eit_plot_data.eit_images_plot_data
   m3resp.visualization.eit_plot_data.lungspace_plot_data
   m3resp.visualization.eit_plot_data.rate_spectrum_plot_data
   m3resp.visualization.eit_plot_data.region_label_positions
```

## Synthetic data

These classes and functions make synthetic EIT, EMG and ventilator recordings for tests and examples.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.synthetic.SyntheticGeneratorConfig
   m3resp.synthetic.SyntheticDataset
   m3resp.synthetic.SyntheticRecord
   m3resp.synthetic.RespiratoryPatternConfig
   m3resp.synthetic.EITGeneratorConfig
   m3resp.synthetic.EMGGeneratorConfig
   m3resp.synthetic.VentilatorGeneratorConfig
   m3resp.synthetic.generate_synthetic_dataset
   m3resp.synthetic.generate_realistic_eit_signal
   m3resp.synthetic.load_synthetic_generator_config
```

## Warnings

The warning classes of M3Resp. {doc}`../concepts/warnings` says what each one means and how to turn it off.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :nosignatures:

   m3resp.core.exceptions.M3RespWarning
   m3resp.core.exceptions.DataWarning
   m3resp.core.exceptions.DeviceFileWarning
   m3resp.core.exceptions.TimingErrorWarning
   m3resp.core.exceptions.TimeAxisWarning
   m3resp.core.exceptions.MissingValueWarning
   m3resp.core.exceptions.OutsideDataWarning
   m3resp.core.exceptions.UnsynchronizedDataWarning
   m3resp.core.exceptions.QuantityWarning
   m3resp.core.exceptions.ProcessingWarning
   m3resp.core.exceptions.FilterSettingWarning
   m3resp.core.exceptions.ShortDataWarning
   m3resp.core.exceptions.RateRangeWarning
   m3resp.core.exceptions.RateRangeEdgeWarning
   m3resp.core.exceptions.BreathWarning
   m3resp.core.exceptions.PixelMapWarning
   m3resp.core.exceptions.UnfinishedMethodWarning
   m3resp.core.exceptions.OldNameWarning
```
