"""`ReSurfEMGAdapter`'s default preprocessing, breath detection and
postprocessing, and the preprocessing parts (channel, notch filter, band-pass
filter, envelope). The band-pass filter is ReSurfEMG's; channel choice, notch
filter, envelope and breath detection are computed in m3resp.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

from m3resp.core.exceptions import OptionalDependencyError, UnsupportedWorkflowError
from m3resp.data.events import BreathEvent
from m3resp.processing.filters import harmonic_notch_filter
from m3resp.processing.intervals import (
    onoff_from_baseline_crossings,
    onoff_from_slope,
)
from m3resp.processing.metrics import (
    amplitude_at_peaks,
    area_under_baseline,
    pseudo_slope,
    respiratory_rate_from_indices,
    time_to_peak,
    window_integral,
)
from m3resp.processing.peaks import (
    detect_emg_breath_peaks,
    detect_occluded_breath_peaks,
    detect_ventilator_breath_peaks,
    merge_close_peaks,
)
from m3resp.processing.ventilator import estimate_peep
from m3resp.processing.windows import rolling_envelope

from ._protocols import _PostprocessingOpsProtocol
from ._shared import (
    _category_for_function,
    _choose_emg_channel,
    _missing_postprocessing_dependency,
    _normalize_selected_postprocessing,
    _require_emg_recording,
    _unavailable_postprocessing_result,
)
from ._signals import peak_indices_from_events, ventilator_signals


def default_low_pass_hz(sample_frequency: float) -> float:
    """Default EMG low-pass cutoff in Hz: 500 Hz, or 95 % of Nyquist if lower."""

    return min(sample_frequency / 2 * 0.95, 500)


def notch_max_frequency_hz(
    sample_frequency: float, max_frequency: float | None
) -> float:
    """Highest harmonic the notch filter removes, in Hz.

    None or zero gives the Nyquist frequency (half the sampling rate). A value
    above the Nyquist frequency is lowered to it, with a warning, because the
    filter removes no harmonics above it.
    """

    nyquist = sample_frequency / 2
    if not max_frequency:
        return nyquist
    if max_frequency > nyquist:
        warnings.warn(
            f"Notch filter max_frequency ({max_frequency} Hz) is above the "
            f"Nyquist frequency ({nyquist} Hz for a sampling rate of "
            f"{sample_frequency} Hz); harmonics are removed up to {nyquist} Hz.",
            UserWarning,
            stacklevel=3,
        )
        return nyquist
    return max_frequency


class _DefaultsMixin:
    def _preprocess_default(
        self,
        recording: Any,
        *,
        channel: int | None = None,
        high_pass_hz: float = 20.0,
        low_pass_hz: float | None = None,
        envelope_window_seconds: float = 0.25,
        envelope_method: str = "rms",
        compute_envelope: bool = True,
        notch_base_frequency: float | None = None,
        notch_max_frequency: float | None = None,
        notch_quality_factor: float = 30.0,
        notch_before_bandpass: bool = False,
    ) -> dict[str, Any]:
        """Band-pass an EMG channel and optionally notch-filter and envelope it.

        The 20-500 Hz band-pass is the range used in respiratory-sEMG
        literature. The ECG stays in the band-passed signal: a high-pass steep
        enough to attenuate the QRS complex still leaves its higher-frequency
        content in the pass band. ECG gating (``emg.ecg_gating``, run by the
        ``"emg"`` preset) removes it from the filtered signal afterwards.
        When compute_envelope is False, the envelope settings are still
        recorded under ``filter``.

        RMS is the envelope used in the literature. ARV is an opt-in choice and
        gives different values from RMS on real sEMG. The median envelope (median
        of the absolute signal) ignores short spikes such as heartbeat leftovers.
        The notch filter removes mains hum (e.g. 50 Hz) or the harmonic comb a
        co-recorded EIT device adds at its frame rate and multiples of it.

        Args:
            recording: Loaded dictionary with a channel-major array
                (n_channels, n_samples) and metadata containing fs in Hz.
            channel: Zero-based EMG channel index. When None, channel labels select
                a breathing-muscle channel, excluding ECG/EKG labels.
            high_pass_hz: Band-pass lower cutoff in Hz; defaults to 20 Hz.
            low_pass_hz: Band-pass upper cutoff in Hz. None uses the smaller of
                500 Hz and 95 percent of the Nyquist frequency.
            envelope_window_seconds: Envelope window duration in seconds,
                converted to at least one sample.
            envelope_method: rms, arv or median absolute-signal envelope.
            compute_envelope: Calculate the envelope when True.
            notch_base_frequency: Optional fundamental notch frequency in Hz.
            notch_max_frequency: Upper harmonic notch frequency in Hz; an unset
                or zero value uses Nyquist. A value above Nyquist is lowered to
                it, with a warning.
            notch_quality_factor: Quality factor for harmonic notch filters.
            notch_before_bandpass: Apply the notch to raw data before band-pass
                filtering when True; otherwise notch the band-passed data.

        Returns:
            dict[str, Any]: Recording fields plus channel, fs, raw_channel,
                filtered signal, optional envelope and filter settings. Signals have
                one value per sample and retain the selected channel's units.

        Raises:
            OptionalDependencyError: If ReSurfEMG is unavailable.
            TypeError: If recording lacks the required array or metadata.
            UnresolvedChannelError: If channel labels do not select an unambiguous
                EMG channel and channel is None.
        """

        processed = self.select_emg_channel(recording, channel=channel)
        fs = processed["fs"]
        raw = processed["raw_channel"]
        if low_pass_hz is None:
            low_pass_hz = default_low_pass_hz(fs)
        if notch_base_frequency is not None:
            notch_max_frequency = notch_max_frequency_hz(fs, notch_max_frequency)

        def notch(values: Any, base_frequency: float) -> Any:
            return self.notch_filter_emg(
                values,
                sample_frequency=fs,
                base_frequency=base_frequency,
                max_frequency=notch_max_frequency,
                quality_factor=notch_quality_factor,
            )

        filtered = raw
        if notch_base_frequency is not None and notch_before_bandpass:
            filtered = notch(filtered, notch_base_frequency)
        filtered = self.bandpass_filter_emg(
            filtered,
            sample_frequency=fs,
            high_pass_hz=high_pass_hz,
            low_pass_hz=low_pass_hz,
        )
        if notch_base_frequency is not None and not notch_before_bandpass:
            filtered = notch(filtered, notch_base_frequency)
        # ECG removal replaces the band-passed signal, and the envelope is then
        # computed from the cleaned trace. `compute_envelope=False` skips it
        # here; the window and method are still recorded below.
        envelope = None
        if compute_envelope:
            envelope = self.emg_envelope(
                filtered,
                sample_frequency=fs,
                window_seconds=envelope_window_seconds,
                method=envelope_method,
            )

        return {
            **processed,
            "filtered": filtered,
            "envelope": envelope,
            "filter": {
                "high_pass_hz": high_pass_hz,
                "low_pass_hz": low_pass_hz,
                "envelope_window_seconds": envelope_window_seconds,
                "envelope_method": envelope_method,
                "notch_base_frequency": notch_base_frequency,
                "notch_max_frequency": (
                    notch_max_frequency if notch_base_frequency is not None else None
                ),
                "notch_quality_factor": (
                    notch_quality_factor if notch_base_frequency is not None else None
                ),
                "notch_before_bandpass": (
                    notch_before_bandpass if notch_base_frequency is not None else None
                ),
            },
        }

    def select_emg_channel(
        self, recording: Any, *, channel: int | None = None
    ) -> dict[str, Any]:
        """Take one channel of a loaded EMG recording as the trace to analyse.

        Args:
            recording: Loaded dictionary with a channel-major array
                (n_channels, n_samples) and metadata containing fs in Hz.
            channel: Zero-based channel index. When None, channel labels select
                a breathing-muscle channel, excluding ECG/EKG labels.

        Returns:
            dict[str, Any]: The recording fields plus ``channel``, ``fs`` (Hz),
                ``raw_channel`` (the channel's samples, in the file's units)
                and an empty ``filter`` record that the filter steps fill in.

        Raises:
            TypeError: If recording lacks the required array or metadata.
            UnresolvedChannelError: If channel labels do not select an
                unambiguous EMG channel and channel is None.
        """

        import numpy as np

        _require_emg_recording(recording)
        metadata = dict(recording["metadata"])
        fs = float(metadata["fs"])
        array = recording["array"]
        if channel is None:
            channel = _choose_emg_channel(len(array), metadata.get("labels"))
        return {
            **recording,
            "channel": channel,
            "fs": fs,
            "raw_channel": np.asarray(array[channel], dtype=float),
            "filter": {},
        }

    def bandpass_filter_emg(
        self,
        values: Any,
        *,
        sample_frequency: float,
        high_pass_hz: float = 20.0,
        low_pass_hz: float | None = None,
    ) -> Any:
        """Band-pass filter an EMG trace with ReSurfEMG's Butterworth filter.

        The 20-500 Hz band is the range used in respiratory-sEMG literature.

        Args:
            values: EMG samples, one value per sample.
            sample_frequency: Sampling rate in Hz.
            high_pass_hz: Lower cutoff in Hz.
            low_pass_hz: Upper cutoff in Hz. None uses the smaller of 500 Hz
                and 95 percent of the Nyquist frequency.

        Returns:
            numpy.ndarray: The filtered trace, same length and units.

        Raises:
            OptionalDependencyError: If ReSurfEMG is unavailable.
        """

        try:
            from resurfemg.preprocessing.filtering import emg_bandpass_butter
        except ImportError as exc:
            msg = (
                "EMG preprocessing requires the optional dependency `resurfemg`. "
                'Install with `pip install "m3resp[emg]"`.'
            )
            raise OptionalDependencyError(
                msg
            ) from exc

        if low_pass_hz is None:
            low_pass_hz = default_low_pass_hz(sample_frequency)
        return emg_bandpass_butter(
            emg_raw=values,
            high_pass=high_pass_hz,
            low_pass=low_pass_hz,
            fs_emg=sample_frequency,
        )

    def notch_filter_emg(
        self,
        values: Any,
        *,
        sample_frequency: float,
        base_frequency: float,
        max_frequency: float | None = None,
        quality_factor: float = 30.0,
    ) -> Any:
        """Notch-filter an EMG trace at a base frequency and its harmonics.

        Removes mains hum (e.g. 50 Hz) or the harmonic comb a co-recorded EIT
        device adds at its frame rate and multiples of it.

        Args:
            values: EMG samples, one value per sample.
            sample_frequency: Sampling rate in Hz.
            base_frequency: Lowest frequency to remove, in Hz.
            max_frequency: Highest harmonic to remove, in Hz. None or zero
                uses the Nyquist frequency, so a harmonic near the low-pass
                cutoff (which the low-pass filter only partly removes) is
                still notched.
            quality_factor: Quality factor of each notch; higher is narrower.

        Returns:
            numpy.ndarray: The filtered trace, same length and units.
        """

        return harmonic_notch_filter(
            values,
            base_frequency=base_frequency,
            sample_frequency=sample_frequency,
            max_frequency=max_frequency or (sample_frequency / 2),
            quality_factor=quality_factor,
        )

    def emg_envelope(
        self,
        values: Any,
        *,
        sample_frequency: float,
        window_seconds: float = 0.25,
        method: str = "rms",
    ) -> Any:
        """Compute the envelope of an EMG trace over a moving window.

        RMS is the envelope used in the literature. ARV gives different values
        from RMS on real sEMG. The median envelope (median of the absolute
        signal) ignores short spikes such as heartbeat leftovers.

        Args:
            values: EMG samples, one value per sample.
            sample_frequency: Sampling rate in Hz.
            window_seconds: Window length in seconds, converted to at least
                one sample (rounded down).
            method: ``"rms"``, ``"arv"`` or ``"median"``.

        Returns:
            numpy.ndarray: The envelope, one value per sample, in the units of
                the trace.
        """

        return rolling_envelope(
            values,
            window_length=max(1, int(window_seconds * sample_frequency)),
            method=method,
        )

    def _detect_breaths_default(
        self,
        processed_emg: Any,
        *,
        min_breath_width_seconds: float = 0.5,
        baseline: Any = None,
        merge_close_peaks_within_width: bool = False,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Detect EMG envelope peaks and return one breath row per peak.

        The threshold is measured above the supplied baseline, which accounts
        for changes in the quiet level. With baseline=None, detection uses zero
        and emits a UserWarning; drift in the quiet level can then affect which
        breaths are detected. Compute a baseline with ``emg.moving_baseline`` or
        ``emg.slopesum_baseline``.

        Each row has ``start_time == end_time == extremum_time`` in seconds and
        matching sample indices. ``metadata["boundaries_measured"]`` is False:
        these rows locate peaks before onset and offset have been measured.
        Use ``emg.onoffpeak_baseline_crossing`` to obtain those boundaries.

        Args:
            processed_emg: Processed EMG dictionary with ``envelope``, ``fs``
                (Hz) and ``channel``. Baseline values share the envelope's units.
            min_breath_width_seconds: Minimum detected peak width in seconds,
                converted to at least one sample.
            baseline: Local quiet level, one value per envelope sample, or None.
            merge_close_peaks_within_width: Keep the higher peak when peaks lie
                closer than the minimum breath width.
            **kwargs: Additional options passed to `detect_emg_breath_peaks`.

        Returns:
            list[dict[str, Any]]: Breath rows with times, sample indices, sampling
                rate, channel, detection source and boundary status.

        Raises:
            UnsupportedWorkflowError: If processed_emg is not a dictionary with
                an envelope.
        """

        if not isinstance(processed_emg, dict) or "envelope" not in processed_emg:
            msg = (
                "Default EMG breath detection expects processed EMG data from "
                "`preprocess_emg()`. Pass `detector=callable` to normalize "
                "custom detections."
            )
            raise UnsupportedWorkflowError(
                msg
            )
        if processed_emg["envelope"] is None:
            msg = (
                "EMG breath detection needs an EMG envelope, and the processed "
                "EMG has none. Add an 'emg.envelope' step after filtering and "
                "ECG removal."
            )
            raise UnsupportedWorkflowError(
                msg
            )

        fs = float(processed_emg["fs"])
        envelope = processed_emg["envelope"]
        min_width_samples = max(1, int(min_breath_width_seconds * fs))

        if baseline is None:
            warnings.warn(
                "EMG baseline not defined; detecting breath peaks relative to "
                "zero. Run `emg.moving_baseline` or `emg.slopesum_baseline` "
                "before `emg.detect_breaths` so the detection threshold "
                "follows the drifting quiet level.",
                UserWarning,
                stacklevel=2,
            )

        peak_indices = detect_emg_breath_peaks(
            envelope,
            baseline=baseline,
            min_peak_width_samples=min_width_samples,
            **kwargs,
        )
        if merge_close_peaks_within_width:
            # One breath's flat top can come out as two or three peaks a few
            # samples apart; peaks closer than the minimum breath width cannot
            # be separate breaths, so only the higher one is kept.
            peak_indices = merge_close_peaks(
                peak_indices, envelope, min_distance_samples=min_width_samples
            )

        events = []
        for peak_index in peak_indices:
            peak_time = int(peak_index) / fs
            events.append(
                {
                    "start_time": peak_time,
                    "end_time": peak_time,
                    "extremum_time": peak_time,
                    "start_index": int(peak_index),
                    "extremum_index": int(peak_index),
                    "end_index": int(peak_index),
                    "sample_frequency": fs,
                    "signal_name": processed_emg["channel"],
                    "source": "resurfemg.detect_emg_breaths",
                    "metadata": {"boundaries_measured": False},
                }
            )

        return events

    def _postprocess_default(
        self: _PostprocessingOpsProtocol,
        processed_emg: Any,
        events: Sequence[BreathEvent] | None = None,
        *,
        ventilator: Any | None = None,
        ventilator_airway_pressure_channel: int | None = None,
        ventilator_flow_channel: int | None = None,
        ventilator_volume_channel: int | None = None,
        ventilator_fs: float | None = None,
        ventilator_breath_width_seconds: float = 0.5,
        peep: float | None = None,
        baseline_window_seconds: float = 7.5,
        baseline_step_seconds: float = 0.2,
        baseline_percentile: float = 33.0,
        slope_window_seconds: float = 0.5,
        aub_window_seconds: float = 5.0,
        selected_functions: dict[str, dict[str, bool]] | None = None,
    ) -> dict[str, Any]:
        """Compute selected EMG breath features and quality measurements.

        Uses breath extrema from events and the envelope's own sampling rate. Results
        are grouped under baseline, event_detection, features and quality_assessment.
        Computations lacking required inputs are listed in skipped with a reason.
        Missing upstream postprocessing support returns an unavailable result.

        Args:
            processed_emg (Any): Preprocessing dict with a one-dimensional envelope
                and fs in Hz. Features retain the envelope's amplitude units.
            events (Sequence[BreathEvent] | None): Detected EMG breaths. Extrema in
                seconds are converted to EMG sample indices.
            ventilator (Any | None): Optional recording dict or array of channels by
                samples. Channel resolution follows `ventilator_signals`.
            ventilator_airway_pressure_channel (int | None): Explicit zero-based
                airway-pressure index, overriding label resolution.
            ventilator_flow_channel (int | None): Explicit zero-based flow index.
            ventilator_volume_channel (int | None): Explicit zero-based volume index.
            ventilator_fs (float | None): Ventilator sampling rate in Hz, overriding
                the recording metadata.
            ventilator_breath_width_seconds (float): Minimum volume-peak width in
                seconds for ventilator breath detection. Defaults to 0.5.
            peep (float | None): PEEP in the airway-pressure channel's units. None
                estimates it from pressure at end-expiratory volume minima.
            baseline_window_seconds (float): Moving-baseline window in seconds.
                Defaults to 30.0.
            baseline_step_seconds (float): Baseline calculation step in seconds.
                Defaults to 1.0.
            baseline_percentile (float): Baseline percentile from 0 to 100.
                Defaults to 33.0.
            slope_window_seconds (float): Window in seconds for estimating breath
                boundaries from slopes. Defaults to 0.5.
            aub_window_seconds (float): Window in seconds for the area-under-baseline
                calculation. Defaults to 5.0.
            selected_functions (dict[str, dict[str, bool]] | None): Computations to
                enable within each group. None uses the adapter's default selection.

        Returns:
            dict[str, Any]: Available computations, computed values, skip reasons,
                EMG peak_indices and settings.

        Raises:
            UnsupportedWorkflowError: If processed_emg lacks an envelope dictionary.
            TypeError: If supplied ventilator data lacks an array or sampling rate.
            UnresolvedChannelError: If a requested ventilator channel cannot be found.
        """

        try:
            import numpy as np
        except ImportError as exc:
            msg = "EMG postprocessing requires numpy."
            raise OptionalDependencyError(msg) from exc

        if not isinstance(processed_emg, dict) or "envelope" not in processed_emg:
            msg = (
                "Default EMG postprocessing expects processed EMG data from "
                "`preprocess_emg()`."
            )
            raise UnsupportedWorkflowError(
                msg
            )
        if processed_emg["envelope"] is None:
            msg = (
                "EMG postprocessing needs an EMG envelope, and the processed "
                "EMG has none. Add an 'emg.envelope' step after filtering and "
                "ECG removal."
            )
            raise UnsupportedWorkflowError(
                msg
            )

        envelope = np.asarray(processed_emg["envelope"], dtype=float)
        fs = float(processed_emg["fs"])
        window_samples = max(1, int(baseline_window_seconds * fs))
        step_samples = max(1, int(baseline_step_seconds * fs))
        selected = _normalize_selected_postprocessing(selected_functions)
        enabled = selected.__contains__

        computed: dict[str, Any] = {
            "baseline": {},
            "event_detection": {},
            "features": {},
            "quality_assessment": {},
        }
        skipped: dict[str, str] = {}

        peak_indices = peak_indices_from_events(events, fs)
        peak_indices_array = np.asarray(peak_indices, dtype=int)
        unavailable_reason = _missing_postprocessing_dependency()
        if unavailable_reason is not None:
            return _unavailable_postprocessing_result(
                selected=selected,
                peak_indices=peak_indices_array,
                computed=computed,
                reason=unavailable_reason,
                settings={
                    "baseline_window_seconds": baseline_window_seconds,
                    "baseline_step_seconds": baseline_step_seconds,
                    "baseline_percentile": baseline_percentile,
                    "slope_window_seconds": slope_window_seconds,
                    "aub_window_seconds": aub_window_seconds,
                    "ventilator_breath_width_seconds": ventilator_breath_width_seconds,
                    "peep": peep,
                },
            )

        baseline = None
        if enabled(("baseline", "moving_baseline")):
            moving_baseline = self.moving_baseline(
                envelope,
                window_samples=window_samples,
                step_samples=step_samples,
                percentile=baseline_percentile,
            )
            computed["baseline"]["moving_baseline"] = moving_baseline
            baseline = moving_baseline

        if enabled(("baseline", "slopesum_baseline")):
            slopesum_baseline = self.slopesum_baseline(
                envelope,
                window_samples=window_samples,
                step_samples=step_samples,
                sample_frequency=fs,
                percentile=baseline_percentile,
                moving_average_samples=max(1, int(fs // 2)),
                percentile_window_samples=max(1, int(fs)),
            )
            computed["baseline"]["slopesum_baseline"] = {
                "baseline": slopesum_baseline[0],
                "running_mean": slopesum_baseline[1],
                "running_std": slopesum_baseline[2],
                "series": slopesum_baseline[3],
            }
            baseline = slopesum_baseline[0]

        vent_signals = ventilator_signals(
            ventilator,
            airway_pressure_channel=ventilator_airway_pressure_channel,
            flow_channel=ventilator_flow_channel,
            volume_channel=ventilator_volume_channel,
            fs=ventilator_fs,
        )

        ventilator_breath_indices = np.asarray([], dtype=int)
        if vent_signals is not None:
            v_vent = vent_signals["volume"]
            p_vent = vent_signals["airway_pressure"]
            vent_fs = float(vent_signals["fs"])
            vent_width_samples = max(1, int(ventilator_breath_width_seconds * vent_fs))
            if enabled(("event_detection", "detect_ventilator_breath")):
                ventilator_breath_indices = np.asarray(
                    detect_ventilator_breath_peaks(
                        v_vent,
                        start_index=0,
                        end_index=len(v_vent) - 1,
                        width_samples=vent_width_samples,
                    ),
                    dtype=int,
                )
                computed["event_detection"]["detect_ventilator_breath"] = (
                    ventilator_breath_indices
                )

            pocc_indices = np.asarray([], dtype=int)
            if enabled(("event_detection", "find_occluded_breaths")):
                if peep is None:
                    peep = estimate_peep(p_vent, v_vent)
                pocc_indices = np.asarray(
                    detect_occluded_breath_peaks(
                        p_vent,
                        sample_frequency=vent_fs,
                        peep=peep,
                    ),
                    dtype=int,
                )
                computed["event_detection"]["find_occluded_breaths"] = pocc_indices

            if enabled(("quality_assessment", "detect_non_consecutive_manoeuvres")):
                if len(ventilator_breath_indices) and len(pocc_indices):
                    computed["quality_assessment"][
                        "detect_non_consecutive_manoeuvres"
                    ] = self.detect_non_consecutive_manoeuvres(
                        ventilator_breath_indices,
                        pocc_indices,
                    )
                else:
                    skipped["quality_assessment.detect_non_consecutive_manoeuvres"] = (
                        "Needs ventilator breath and manoeuvre indices."
                    )

            if (
                enabled(("quality_assessment", "evaluate_respiratory_rates"))
                and len(ventilator_breath_indices) >= 2
            ):
                computed["quality_assessment"]["ventilator_respiratory_rate"] = (
                    self.run_postprocessing_function(
                        "features",
                        "respiratory_rate",
                        ventilator_breath_indices,
                        vent_fs,
                    )
                )
            else:
                skipped["quality_assessment.ventilator_respiratory_rate"] = (
                    "Needs at least two ventilator breaths."
                )
        else:
            skipped.update(
                {
                    "event_detection.find_occluded_breaths": "Needs ventilator pressure and PEEP inputs.",
                    "event_detection.detect_ventilator_breath": "Needs ventilator volume input.",
                    "quality_assessment.detect_non_consecutive_manoeuvres": "Needs ventilator breath and manoeuvre indices.",
                    "quality_assessment.ventilator_respiratory_rate": "Needs ventilator volume input.",
                }
            )

        start_indices = None
        end_indices = None
        if len(peak_indices_array) and baseline is not None:
            if enabled(("event_detection", "onoffpeak_baseline_crossing")):
                computed["event_detection"]["onoffpeak_baseline_crossing"] = (
                    onoff_from_baseline_crossings(
                        envelope,
                        baseline,
                        peak_indices_array,
                    )
                )
                start_indices, end_indices, _valid_starts, _valid_ends, _valid_peaks = (
                    computed["event_detection"]["onoffpeak_baseline_crossing"]
                )
            slope_window_samples = max(1, int(slope_window_seconds * fs))
            if enabled(("event_detection", "onoffpeak_slope_extrapolation")):
                computed["event_detection"]["onoffpeak_slope_extrapolation"] = (
                    onoff_from_slope(
                        envelope,
                        sample_frequency=fs,
                        peak_indices=peak_indices_array,
                        slope_window=slope_window_samples,
                    )
                )

            if start_indices is not None and end_indices is not None:
                if enabled(("features", "time_to_peak")):
                    absolute_times, percent_times = time_to_peak(
                        envelope,
                        start_indices,
                        end_indices,
                    )
                    computed["features"]["time_to_peak"] = (
                        absolute_times,
                        percent_times,
                    )
                if enabled(("features", "pseudo_slope")):
                    computed["features"]["pseudo_slope"] = pseudo_slope(
                        envelope,
                        start_indices,
                        end_indices,
                    )
                if enabled(("features", "amplitude")):
                    computed["features"]["amplitude"] = amplitude_at_peaks(
                        envelope,
                        peak_indices_array,
                        baseline,
                    )
                if enabled(("features", "time_product")):
                    computed["features"]["time_product"] = window_integral(
                        envelope,
                        fs,
                        start_indices,
                        end_indices,
                        baseline,
                    )
                if enabled(("features", "area_under_baseline")):
                    areas, references = area_under_baseline(
                        envelope,
                        fs,
                        peak_indices_array,
                        start_indices,
                        end_indices,
                        max(1, int(aub_window_seconds * fs)),
                        baseline,
                    )
                    computed["features"]["area_under_baseline"] = (
                        areas,
                        references,
                    )
            else:
                skipped["features"] = (
                    "Needs event_detection.onoffpeak_baseline_crossing."
                )

            if (
                enabled(("features", "respiratory_rate"))
                and len(peak_indices_array) >= 2
            ):
                computed["features"]["respiratory_rate"] = (
                    respiratory_rate_from_indices(peak_indices_array, fs)
                )[1]
            elif enabled(("features", "respiratory_rate")):
                skipped["features.respiratory_rate"] = "Needs at least two EMG breaths."

            if enabled(("quality_assessment", "snr_pseudo")):
                computed["quality_assessment"]["snr_pseudo"] = self.snr_pseudo(
                    envelope,
                    peak_indices_array,
                    baseline,
                    sample_frequency=fs,
                )
            if (
                enabled(("quality_assessment", "percentage_under_baseline"))
                and start_indices is not None
                and end_indices is not None
            ):
                computed["quality_assessment"]["percentage_under_baseline"] = (
                    self.percentage_under_baseline(
                        envelope,
                        peak_indices_array,
                        start_indices,
                        end_indices,
                        baseline,
                        sample_frequency=fs,
                    )
                )
            if (
                enabled(("quality_assessment", "detect_local_high_aub"))
                and "area_under_baseline" in computed["features"]
            ):
                aubs = computed["features"]["area_under_baseline"][0]
                computed["quality_assessment"]["detect_local_high_aub"] = (
                    self.detect_local_high_aub(aubs)
                )
            if (
                enabled(("quality_assessment", "detect_extreme_time_products"))
                and "time_product" in computed["features"]
            ):
                time_products = computed["features"]["time_product"]
                computed["quality_assessment"]["detect_extreme_time_products"] = (
                    self.detect_extreme_time_products(time_products)
                )
            if (
                enabled(("quality_assessment", "evaluate_bell_curve_error"))
                and start_indices is not None
                and end_indices is not None
                and "time_product" in computed["features"]
            ):
                time_products = computed["features"]["time_product"]
                computed["quality_assessment"]["evaluate_bell_curve_error"] = (
                    self.evaluate_bell_curve_error(
                        peak_indices_array,
                        start_indices,
                        end_indices,
                        envelope,
                        time_products,
                        sample_frequency=fs,
                    )
                )
            if (
                enabled(("quality_assessment", "evaluate_event_timing"))
                and vent_signals is not None
                and len(ventilator_breath_indices)
            ):
                paired_count = min(
                    len(peak_indices_array), len(ventilator_breath_indices)
                )
                computed["quality_assessment"]["evaluate_event_timing"] = (
                    self.evaluate_event_timing(
                        peak_indices_array[:paired_count] / fs,
                        ventilator_breath_indices[:paired_count]
                        / float(vent_signals["fs"]),
                    )
                )
            elif enabled(("quality_assessment", "evaluate_event_timing")):
                skipped["quality_assessment.evaluate_event_timing"] = (
                    "Needs ventilator breath timing."
                )

            # Runs whenever 'ventilator_respiratory_rate' was computed (near
            # the top of this function), whether or not
            # 'evaluate_event_timing' is selected.
            if (
                enabled(("quality_assessment", "evaluate_respiratory_rates"))
                and "ventilator_respiratory_rate" in computed["quality_assessment"]
            ):
                rr_vent = computed["quality_assessment"]["ventilator_respiratory_rate"][
                    0
                ]
                computed["quality_assessment"]["evaluate_respiratory_rates"] = (
                    self.evaluate_respiratory_rates(
                        peak_indices_array,
                        len(envelope) / fs,
                        rr_vent,
                    )
                )
            elif enabled(("quality_assessment", "evaluate_respiratory_rates")):
                skipped["quality_assessment.evaluate_respiratory_rates"] = (
                    "Needs ventilator respiratory rate (requires "
                    "'evaluate_respiratory_rates' selected together with at "
                    "least two ventilator breaths)."
                )
        else:
            for name in (
                "onoffpeak_baseline_crossing",
                "onoffpeak_slope_extrapolation",
                "time_to_peak",
                "pseudo_slope",
                "amplitude",
                "time_product",
                "area_under_baseline",
                "respiratory_rate",
                "snr_pseudo",
                "percentage_under_baseline",
                "detect_local_high_aub",
                "detect_extreme_time_products",
                "evaluate_bell_curve_error",
            ):
                category = _category_for_function(name)
                if category is not None and enabled((category, name)):
                    skipped[f"{category}.{name}"] = (
                        "Needs detected EMG breath peaks and baseline."
                    )
            if enabled(("quality_assessment", "evaluate_event_timing")):
                skipped["quality_assessment.evaluate_event_timing"] = (
                    "Needs detected EMG breath peaks."
                )
            if enabled(("quality_assessment", "evaluate_respiratory_rates")):
                skipped["quality_assessment.evaluate_respiratory_rates"] = (
                    "Needs detected EMG breath peaks."
                )

        if enabled(("quality_assessment", "pocc_quality")):
            skipped["quality_assessment.pocc_quality"] = "Needs Pocc ventilator inputs."
        if enabled(("quality_assessment", "interpeak_dist")):
            skipped["quality_assessment.interpeak_dist"] = "Needs ECG peak indices."

        return {
            "available": self.available_postprocessing(),
            "computed": computed,
            "skipped": skipped,
            "peak_indices": peak_indices_array,
            "settings": {
                "baseline_window_seconds": baseline_window_seconds,
                "baseline_step_seconds": baseline_step_seconds,
                "baseline_percentile": baseline_percentile,
                "slope_window_seconds": slope_window_seconds,
                "aub_window_seconds": aub_window_seconds,
                "ventilator_breath_width_seconds": ventilator_breath_width_seconds,
                "peep": peep,
            },
        }
