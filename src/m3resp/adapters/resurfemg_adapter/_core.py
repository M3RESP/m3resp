"""`ReSurfEMGAdapter` methods that load EMG files, run preprocessing and
postprocessing, and turn their results into m3resp signals, parameters and
quality flags.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any, cast

import numpy as np

from m3resp.core.exceptions import OptionalDependencyError, UnsupportedWorkflowError
from m3resp.data import ParameterResult, QualityFlag, Signal
from m3resp.data.events import BreathEvent, coerce_breath_events
from m3resp.data.signals import ProcessingState
from m3resp.processing.quality import quality_flag_from_result, skipped_quality_flag

from ._protocols import _DefaultsProtocol
from ._shared import (
    _POSTPROCESSING_MODULES,
    POSTPROCESSING_FUNCTIONS,
    _as_parameter_value,
    _computed_category,
    _load_biopac_txt,
)


class _CoreMixin:
    def __init__(self, loader: Callable[..., Any] | None = None):
        self._loader = loader

    def load(self, path: str, **kwargs: Any) -> Any:
        """Read an EMG file.

        Uses the loader given as ``loader=`` when there is one. Biopac
        tab-delimited ``.txt`` exports are read by m3resp; other formats
        (``.Poly5``, ``.npy``, ``.csv``, ...) by ReSurfEMG's ``load_file``.

        Args:
            path: The EMG file.
            **kwargs: Passed on to the loader or to ``load_file``.

        Returns:
            dict: ``"array"`` (channels by samples, in the file's units),
                ``"dataframe"`` and ``"metadata"`` (with ``"fs"``, the
                sampling rate in Hz, and the channel ``"labels"`` and
                ``"units"``).
        """

        if self._loader is not None:
            return self._loader(path, **kwargs)

        # Biopac/AcqKnowledge tab-delimited text exports (used by the
        # eit_emg_annemijn dataset) are not one of resurfemg's supported
        # extensions and, unlike .npy/.csv, carry their sample rate and channel
        # labels in a text header. Parse them ourselves so `metadata["fs"]`
        # (required by `_preprocess_default`) is populated.
        if str(path).lower().endswith(".txt"):
            return _load_biopac_txt(path)

        try:
            from resurfemg.data_connector.converter_functions import load_file
        except ImportError as exc:
            msg = (
                "EMG support requires the optional dependency `resurfemg`. "
                'Install with `pip install "m3resp[emg]"` or inject a loader.'
            )
            raise OptionalDependencyError(
                msg
            ) from exc

        array, dataframe, metadata = load_file(path, **kwargs)
        return {
            "array": array,
            "dataframe": dataframe,
            "metadata": metadata,
        }

    def preprocess(self, signal: Any, **kwargs: Any) -> Any:
        """Choose a channel, filter it and compute its envelope.

        See `_preprocess_default` for the settings. ``preprocess=`` replaces
        the whole step with a function of your own, called as
        ``preprocess(signal, **kwargs)``.
        """

        preprocess = kwargs.pop("preprocess", None)
        if preprocess is not None:
            return preprocess(signal, **kwargs)

        return cast("_DefaultsProtocol", self)._preprocess_default(signal, **kwargs)

    def detect_breaths(self, signal: Any, **kwargs: Any) -> list[BreathEvent]:
        """Find the breaths in the EMG envelope, as `BreathEvent`s.

        See `_detect_breaths_default` for the settings. ``detector=`` replaces
        the detection with a function of your own; its results are turned
        into `BreathEvent`s the same way.
        """

        detector = kwargs.pop("detector", None)
        if detector is not None:
            detections = detector(signal, **kwargs)
            return coerce_breath_events(
                detections,
                modality="emg",
                source="resurfemg",
            )

        detections = cast("_DefaultsProtocol", self)._detect_breaths_default(
            signal, **kwargs
        )
        return coerce_breath_events(
            detections,
            modality="emg",
            source="resurfemg.detect_emg_breaths",
        )

    def compute_features(
        self, signal: Any, events: Sequence[BreathEvent], **kwargs: Any
    ) -> Any:
        """Compute EMG features with a function you pass as ``compute=``.

        The per-breath EMG measures themselves are workflow steps
        (``emg.amplitude``, ``emg.time_product``, ...) and
        `M3Session.postprocess_emg`.
        """

        compute = kwargs.pop("compute", None)
        if compute is None:
            msg = (
                "compute_features needs a function to compute the features: "
                "pass `compute=callable`. The built-in per-breath measures "
                "are the emg.* feature steps and session.postprocess_emg()."
            )
            raise UnsupportedWorkflowError(
                msg
            )
        return compute(signal, events, **kwargs)

    def to_signals(self, processed_emg: dict[str, Any]) -> list[Signal]:
        """The raw channel, filtered trace and envelope of a preprocessing
        result as m3resp `Signal`s, on a time axis in seconds from 0.

        Traces that are missing (for example an envelope not yet computed)
        are left out.
        """

        if not isinstance(processed_emg, dict) or "fs" not in processed_emg:
            msg = "to_signals expects processed EMG data from preprocess_emg()."
            raise UnsupportedWorkflowError(
                msg
            )

        fs = float(processed_emg["fs"])
        channel = processed_emg.get("channel")
        channel_name = str(channel) if channel is not None else None

        signals: list[Signal] = []
        channel_sources: list[tuple[str, str, ProcessingState]] = [
            ("raw_channel", "raw_channel", "raw"),
            ("filtered", "filtered", "intermediate"),
            ("envelope", "envelope", "processed"),
        ]
        for key, name, processing_state in channel_sources:
            array = processed_emg.get(key)
            if array is None:
                continue
            array = np.asarray(array, dtype=float)
            time = np.arange(array.shape[0], dtype=float) / fs
            signals.append(
                Signal(
                    values=array,
                    time=time,
                    sample_frequency=fs,
                    name=name,
                    modality="emg",
                    # Raw trace and envelope are both electrical potentials -
                    # what differs between them is processing_state, not the
                    # physical quantity.
                    category="electrical_potential",
                    channel=channel_name,
                    processing_state=processing_state,
                )
            )
        return signals

    def to_parameters(self, postprocessed: dict[str, Any]) -> list[ParameterResult]:
        """The per-breath measures of a `postprocess` result as `ParameterResult`s.

        The respiratory rate gives two results: ``respiratory_rate`` (the
        median, breaths/min) and ``respiratory_rate_breath_to_breath`` (one
        value per breath).
        """

        features = _computed_category(postprocessed, "features")
        parameters = []
        for name, value in features.items():
            if name == "respiratory_rate":
                # The respiratory rate comes as a pair: the median rate and
                # the rate of each breath. The two have different shapes, so
                # they are saved as two separate results.
                median_rate, breath_to_breath_rate = value
                parameters.append(
                    _emg_parameter(
                        "respiratory_rate",
                        float(median_rate),
                        source_name=name,
                        unit="breaths/min",
                    )
                )
                parameters.append(
                    _emg_parameter(
                        "respiratory_rate_breath_to_breath",
                        np.asarray(breath_to_breath_rate, dtype=float),
                        source_name=name,
                        unit="breaths/min",
                    )
                )
                continue
            parameters.append(
                _emg_parameter(name, _as_parameter_value(value), source_name=name)
            )
        return parameters

    def to_quality_flags(self, postprocessed: dict[str, Any]) -> list[QualityFlag]:
        """Convert computed EMG quality-assessment results into `QualityFlag`
        objects.

        ReSurfEMG's ``quality_assessment`` functions return heterogeneous
        shapes (booleans, SNR floats, per-breath arrays), so this performs a
        best-effort structural conversion rather than clinical judgment:
        boolean-like results become pass/fail, everything else is recorded as
        an informational flag with its scalar value attached where possible.
        Functions skipped for missing inputs (`postprocessed["skipped"]`)
        become failed, ``warning``-severity flags.
        """

        if not isinstance(postprocessed, dict):
            return []

        quality_results = _computed_category(postprocessed, "quality_assessment")
        flags = [
            quality_flag_from_result(
                name=name,
                result=value,
                modality="emg",
                source_method=f"resurfemg.{name}",
            )
            for name, value in quality_results.items()
        ]
        for name, reason in postprocessed.get("skipped", {}).items():
            flags.append(
                skipped_quality_flag(
                    name=name,
                    modality="emg",
                    reason=str(reason),
                )
            )
        return flags

    def available_postprocessing(self) -> dict[str, list[str]]:
        """The ReSurfEMG postprocessing functions m3resp can run, by group
        (baseline, event_detection, features, quality_assessment).
        """

        return {
            category: list(functions)
            for category, functions in POSTPROCESSING_FUNCTIONS.items()
        }

    def postprocess(
        self,
        processed_emg: Any,
        events: Sequence[BreathEvent] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute baselines, breath on/offsets, per-breath measures and
        quality checks from preprocessed EMG and detected breaths.

        See `_postprocess_default` for the settings and the result.
        ``postprocess=`` replaces it with a function of your own.
        """

        custom = kwargs.pop("postprocess", None)
        if custom is not None:
            return custom(processed_emg, events=events, **kwargs)

        return cast("_DefaultsProtocol", self)._postprocess_default(
            processed_emg, events=events, **kwargs
        )

    def run_postprocessing_function(
        self, category: str, function_name: str, *args: Any, **kwargs: Any
    ) -> Any:
        """Call one ReSurfEMG postprocessing function by group and name.

        For example ``run_postprocessing_function("features", "amplitude",
        ...)`` with the arguments ReSurfEMG's ``amplitude`` takes. Only the
        functions listed by `available_postprocessing` can be called;
        arguments are passed on unchanged.
        """

        if function_name not in POSTPROCESSING_FUNCTIONS.get(category, ()):
            msg = f"Unknown ReSurfEMG postprocessing function {category}.{function_name}."
            raise ValueError(
                msg
            )

        try:
            module = import_module(_POSTPROCESSING_MODULES[category])
        except ImportError as exc:
            msg = (
                "EMG postprocessing requires the optional dependency `resurfemg`. "
                'Install with `pip install "m3resp[emg]"`.'
            )
            raise OptionalDependencyError(
                msg
            ) from exc

        return getattr(module, function_name)(*args, **kwargs)


def _emg_parameter(
    name: str,
    value: float | np.ndarray,
    *,
    source_name: str,
    unit: str | None = None,
) -> ParameterResult:
    """Build one EMG `ParameterResult` from a computed feature value."""

    return ParameterResult(
        name=name,
        value=value,
        modality="emg",
        unit=unit,
        method=f"resurfemg.{source_name}",
        metadata={
            "source_method": f"resurfemg.{source_name}",
            "implementation": "m3resp.processing.metrics",
        },
    )
