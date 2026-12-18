"""Synchronization helpers for multimodal recordings."""

# These two turn ventilator detections into breaths. They live in
# `m3resp.adapters.ventilator_adapter` and are imported here so older code
# that imports them from `m3resp.synchronization` keeps working.
from m3resp.adapters.ventilator_adapter import (
    iter_ventilator_detections,
    normalize_ventilator_breath,
)
from m3resp.synchronization.alignment import (
    align_events_by_modality_offset,
    align_events_manual_offset,
    compute_offsets_from_timestamps,
)
from m3resp.synchronization.breath_timing_parameters import (
    compute_breath_duration_difference,
    compute_breath_timing_parameters,
    compute_event_agreement,
    compute_timing_delay,
    is_breath_timing_result,
)
from m3resp.synchronization.linking import link_breaths_by_time
from m3resp.synchronization.offset_estimation import (
    SyncOffsetResult,
    estimate_sync_offset,
)
from m3resp.synchronization.recombine import recombine_signal
from m3resp.synchronization.sequences import (
    RecordingSequence,
    read_sequence,
    read_sequences,
    save_sequences,
)
from m3resp.synchronization.window_join import (
    join_window_sessions,
    join_window_values,
)

__all__ = [
    "RecordingSequence",
    "SyncOffsetResult",
    "align_events_by_modality_offset",
    "align_events_manual_offset",
    "compute_breath_duration_difference",
    "compute_breath_timing_parameters",
    "compute_event_agreement",
    "compute_offsets_from_timestamps",
    "compute_timing_delay",
    "estimate_sync_offset",
    "is_breath_timing_result",
    "iter_ventilator_detections",
    "join_window_sessions",
    "join_window_values",
    "link_breaths_by_time",
    "normalize_ventilator_breath",
    "read_sequence",
    "read_sequences",
    "recombine_signal",
    "save_sequences",
]
