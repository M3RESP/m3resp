"""Checks of a ``DataModelStore``."""

from __future__ import annotations

from m3resp.datamodel.store import DataModelStore


def validate_store(
    store: DataModelStore, *, require_complete: bool = False
) -> list[str]:
    """Return the problems found in a data model store.

    There are two kinds of checks:

    - Reference checks always run. They check that every record points
      at records that exist in the store (for example, that a signal stream
      names a recording session that the store holds) and that no time window
      ends before it starts. A store that fails a reference check has an
      error to fix.
    - Completeness checks run only with ``require_complete=True``. They
      check that every record has the fields of a finished dataset: units,
      sampling rate, start time, file checksums and so on. A store made
      during a live session often lacks some of these. For example, an EIT
      or EMG recording knows only the time since its start, and a file gets
      its checksum when it is written. Use this check before you save a
      finished dataset.

    Args:
        store (DataModelStore): The store to check.
        require_complete (bool): Also run the completeness checks.

    Returns:
        list[str]: One readable text per problem. An empty list means that no
            problem was found.
    """

    problems: list[str] = []
    problems.extend(_check_references(store))
    problems.extend(_check_time_windows(store))
    if require_complete:
        problems.extend(_check_completeness(store))
    return problems


# -- reference checks (always run) -------------------------------------------


def _check_references(store: DataModelStore) -> list[str]:
    """List missing session, device, file, run, signal and annotation references.

    File checks concern records in the store. An empty list means all checked
    references resolve to stored records.
    """

    problems = []
    for stream in store.signal_streams.values():
        if stream.session_id not in store.sessions:
            problems.append(
                f"SignalStream {stream.signal_id!r} has no matching RecordingSession"
            )
        if stream.device_id not in store.devices:
            problems.append(f"SignalStream {stream.signal_id!r} has no matching Device")
    for run in store.processing_runs.values():
        for file_id in [*run.input_file_ids, *run.parameter_file_ids]:
            if file_id not in store.data_files:
                problems.append(
                    f"ProcessingRun {run.processing_run_id!r} names a file "
                    f"{file_id!r} that is not in the store"
                )
    for feature in store.derived_features.values():
        if feature.processing_run_id not in store.processing_runs:
            problems.append(
                f"DerivedFeature {feature.feature_id!r} has no matching ProcessingRun"
            )
        for source_signal_id in feature.source_signal_ids:
            if source_signal_id not in store.signal_streams:
                problems.append(
                    f"DerivedFeature {feature.feature_id!r} names a source signal "
                    "that is not in the store"
                )
    for annotation in store.quality_annotations.values():
        if not store.has_quality_annotation_target(
            annotation.target_type, annotation.target_id
        ):
            problems.append(
                f"QualityAnnotation {annotation.quality_annotation_id!r} has no "
                f"matching {annotation.target_type} target {annotation.target_id!r}"
            )
    return problems


def _check_time_windows(store: DataModelStore) -> list[str]:
    # A time window must not end before it starts.
    problems = []
    for feature in store.derived_features.values():
        start, end = feature.time_window_start, feature.time_window_end
        if start is not None and end is not None and end < start:
            problems.append(
                f"DerivedFeature {feature.feature_id!r} has a negative-duration "
                "time window"
            )
    for event in store.clinical_events.values():
        start, end = event.event_start_time, event.event_end_time
        if start is not None and end is not None and end < start:
            problems.append(
                f"ClinicalEvent {event.event_id!r} has a negative-duration time window"
            )
    for annotation in store.quality_annotations.values():
        start, end = annotation.time_window_start, annotation.time_window_end
        if start is not None and end is not None and end < start:
            problems.append(
                f"QualityAnnotation {annotation.quality_annotation_id!r} has a "
                "negative-duration time window"
            )
    return problems


# -- completeness checks (only when require_complete=True) --------------------


def _check_completeness(store: DataModelStore) -> list[str]:
    problems: list[str] = []
    problems.extend(_complete_signal_streams(store))
    problems.extend(_complete_data_files(store))
    problems.extend(_complete_processing_runs(store))
    problems.extend(_complete_clinical_events(store))
    problems.extend(_complete_derived_features(store))
    return problems


def _complete_signal_streams(store: DataModelStore) -> list[str]:
    # "Every SignalStream has a unit, sampling frequency, start time, and device."
    problems = []
    for stream in store.signal_streams.values():
        for field_name in ("unit", "sampling_frequency_hz", "start_time"):
            if getattr(stream, field_name) is None:
                problems.append(
                    f"SignalStream {stream.signal_id!r} is missing '{field_name}'"
                )
    return problems


def _complete_data_files(store: DataModelStore) -> list[str]:
    # "Every DataFile has a checksum and file format."
    # "Every processed or derived file references a ProcessingRun."
    problems = []
    for data_file in store.data_files.values():
        if data_file.checksum_sha256 is None:
            problems.append(f"DataFile {data_file.file_id!r} is missing a checksum")
        if data_file.file_format is None:
            problems.append(f"DataFile {data_file.file_id!r} is missing a file format")
        if data_file.file_role in ("processed", "derived") and not store.runs_for_file(
            data_file.file_id
        ):
            problems.append(
                f"DataFile {data_file.file_id!r} ({data_file.file_role}) has no "
                "ProcessingRun referencing it"
            )
    return problems


def _complete_processing_runs(store: DataModelStore) -> list[str]:
    # "Every ProcessingRun references its input files."
    problems = []
    for run in store.processing_runs.values():
        if not run.input_file_ids and run.status == "succeeded":
            problems.append(
                f"ProcessingRun {run.processing_run_id!r} references no input files"
            )
    return problems


def _complete_clinical_events(store: DataModelStore) -> list[str]:
    # "Every event has an event type and timestamp." (event_type is required by
    # the record itself already; check the timestamp.)
    problems = []
    for event in store.clinical_events.values():
        if event.event_start_time is None:
            problems.append(f"ClinicalEvent {event.event_id!r} is missing a timestamp")
    return problems


def _complete_derived_features(store: DataModelStore) -> list[str]:
    # "Every derived feature defines its source signal."
    problems = []
    for feature in store.derived_features.values():
        if not feature.source_signal_ids:
            problems.append(
                f"DerivedFeature {feature.feature_id!r} is missing its source signal"
            )
    return problems
