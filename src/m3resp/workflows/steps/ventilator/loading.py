"""Registered ventilator loading/channel-splitting workflow steps."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal

from m3resp.adapters.ventilator_adapter import DEFAULT_CHANNELS
from m3resp.core.session import M3Session
from m3resp.emg.processing.signals import ventilator_signals
from m3resp.modalities.ventilator import DEFAULT_VENTILATOR_NAME
from m3resp.synchronization.sequences import RecordingSequence
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from .._sequence import SEQUENCE_INPUT, cut_to_sequence
from ._shared import _RESURFEMG, _SESSION_ARTIFACT


@register_step(
    "ventilator.load",
    aliases=("emg.load_ventilator",),
    reads={"session": "session", "sequence": "sequence"},
    optional_reads=("sequence",),
    summary="Load a ventilator recording into the session.",
    description="Load a ventilator recording file through ReSurfEMG.",
    category="loading",
    modality="ventilator",
    optional_packages=_RESURFEMG,
    session_writes=(
        "session.raw.ventilator",
        # A new standalone recording is not synchronized: its start time is
        # cleared.
        "session.clock",
    ),
    input_artifacts=(_SESSION_ARTIFACT, SEQUENCE_INPUT),
    output_artifacts=(
        StepArtifact(
            name="ventilator_raw",
            artifact_type="ventilator_recording",
            description="Raw upstream ventilator recording dict.",
            compatibility_only=True,
        ),
    ),
)
def load(
    session: M3Session,
    sequence: RecordingSequence | None = None,
    *,
    file_path: Annotated[str, Setting(path="file")],
    source: Literal["ventilator", "emg", "eit"] | None = None,
    name: Annotated[str | None, Setting(advanced=True)] = None,
) -> dict[str, Any]:
    # Delegates to the session method - the same shape as `emg.load` calling
    # `session.load_emg` - so provenance and `session.raw` bookkeeping happen
    # in one place. The step still emits the raw payload dict, which is what
    # `ventilator.channels` downstream expects.
    """Load a ventilator recording into the session.

    Args:
        session (M3Session): The session of the workflow.
        sequence (RecordingSequence | None): A sequence from
            'sync.read_sequence'. The recording takes the start time of the
            sequence and keeps only its time window. Ventilator data from the
            EIT or EMG file is cut on the clock of that file, so load that
            recording first.
        file_path (str): Ventilator recording file to load.
        source (str | None): Which device's file this is, which decides its clock.
            'ventilator': a standalone ventilator or monitor export with its own clock.
            'emg' / 'eit': ventilator channels recorded inside the EMG or EIT file, on
            that file's clock. Left empty, a .bin file is taken as EIT and anything else
            as the EMG device's export.
        name (str | None): Name to file this recording under, when more than one
            ventilator recording is loaded (e.g. 'monitor'). Left empty, it is the main
            ventilator recording, and loading another one without a name replaces it.

    Returns:
        dict[str, Any]: The output ``ventilator_raw``.
    """

    options: dict[str, Any] = {"verbose": False}
    if source is not None:
        options["source"] = source
    session.load_ventilator(file_path, name=name, **options)
    cut_to_sequence(
        session, sequence, "ventilator", name=name or DEFAULT_VENTILATOR_NAME
    )
    recording = session.get_ventilator(name)
    return {"ventilator_raw": recording.data}


@register_step(
    "ventilator.channels",
    aliases=("emg.ventilator_channels",),
    reads={"ventilator_raw": "ventilator_raw"},
    summary="Split a raw ventilator recording into its named channels.",
    description="Split a raw ventilator recording into named channel arrays plus sample frequency, resolving channels by label where the recording provides them.",
    category="preprocessing",
    modality="ventilator",
    input_artifacts=(
        StepArtifact(
            name="ventilator_raw",
            artifact_type="ventilator_recording",
            description="Raw ventilator recording from 'ventilator.load'.",
            compatibility_only=True,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="ventilator_signals",
            artifact_type="ventilator_channel_bundle",
            description="Mapping of 'airway_pressure'/'flow'/'volume' arrays plus 'fs'.",
        ),
    ),
)
def channels(
    ventilator_raw: Any,
    *,
    channels: Sequence[str] = DEFAULT_CHANNELS,
    airway_pressure_channel: Annotated[
        int | None, Setting(minimum=0, advanced=True)
    ] = None,
    flow_channel: Annotated[int | None, Setting(minimum=0, advanced=True)] = None,
    volume_channel: Annotated[int | None, Setting(minimum=0, advanced=True)] = None,
    fs: Annotated[float | None, Setting(unit="Hz", advanced=True)] = None,
) -> dict[str, Any]:
    """Extract selected ventilator channels by label or explicit index.

    Args:
        ventilator_raw (Any): Recording dict or numeric (channels, samples) array.
        channels (Sequence[str]): Quantities to extract, found by channel label. Beyond
            the three standard ones a pressure pod can also supply
            'esophageal_pressure', 'transpulmonary_pressure' or 'gastric_pressure'.
        airway_pressure_channel (int | None): Explicit column index for airway pressure,
            overriding the label match. The way to read an unlabelled recording whose
            columns are not in the default order.
        flow_channel (int | None): Explicit column index for flow, overriding the label
            match.
        volume_channel (int | None): Explicit column index for volume, overriding the
            label match.
        fs (float | None): Sample frequency override; defaults to the recording's own
            metadata.

    Returns:
        dict[str, Any]: ventilator_signals channel bundle with arrays, per-channel
            labels and units, the primary channel mapping, and fs in Hz.

    Raises:
        TypeError: If the array or sampling rate is missing.
        ValueError: If a channel name or index selection is invalid.
        UnresolvedChannelError: If a requested channel cannot be found.
        IndexError: If a resolved index exceeds the available channels.
    """

    signals = ventilator_signals(
        ventilator_raw,
        channels=tuple(channels),
        airway_pressure_channel=airway_pressure_channel,
        flow_channel=flow_channel,
        volume_channel=volume_channel,
        fs=fs,
    )
    return {"ventilator_signals": signals}
