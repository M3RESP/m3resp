"""Registered ventilator loading/channel-splitting workflow steps."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from m3resp.core.session import M3Session
from m3resp.ventilator import DEFAULT_CHANNELS, split_channels
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import _SESSION_ARTIFACT, VENTILATOR_SIGNALS, _bundle_signals

_RECORDING_ARTIFACT = StepArtifact(
    name="ventilator_recording",
    artifact_type="ventilator_recording",
    default_context_key="ventilator_recording",
    description="The loaded VentilatorRecording, as in session.ventilators.",
)


@register_step(
    "ventilator.load",
    aliases=("emg.load_ventilator",),
    reads={"session": "session"},
    writes=("ventilator_recording",),
    summary="Load a ventilator recording into the session.",
    description="Load a ventilator recording file into the session (M3Session.load_ventilator) and give the loaded VentilatorRecording.",
    category="loading",
    modality="ventilator",
    session_writes=(
        "session.raw.ventilator",
        # A new standalone recording is not synchronized: its start time is
        # cleared.
        "session.start_times",
        "session.sync_methods",
    ),
    input_artifacts=(_SESSION_ARTIFACT,),
    parameters=(
        StepParameter(
            name="file_path",
            value_type="path",
            required=True,
            path_kind="file",
            description="Ventilator recording file to load.",
        ),
        StepParameter(
            name="source",
            value_type="choice",
            required=False,
            default=None,
            choices=("ventilator", "emg", "eit"),
            description=(
                "Which device's file this is, which decides its clock. "
                "'ventilator': a standalone ventilator or monitor export with "
                "its own clock. 'emg' / 'eit': ventilator channels recorded "
                "inside the EMG or EIT file, on that file's clock. Left "
                "empty, a .bin file is taken as EIT and anything else as the "
                "EMG device's export."
            ),
        ),
        StepParameter(
            name="name",
            value_type="string",
            required=False,
            default=None,
            description=(
                "Name to file this recording under, when more than one "
                "ventilator recording is loaded (e.g. 'monitor'). Left empty, "
                "it is the main ventilator recording, and loading another "
                "one without a name replaces it."
            ),
            advanced=True,
        ),
    ),
    output_artifacts=(_RECORDING_ARTIFACT,),
)
def load(
    session: M3Session,
    *,
    file_path: str | Path,
    source: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Load a ventilator recording into the session.

    Delegates to `M3Session.load_ventilator`, as ``emg.load`` does to
    ``load_emg``, so provenance and ``session.raw`` bookkeeping happen in one
    place.

    Returns:
        dict[str, Any]: ``ventilator_recording``, the loaded
            ``VentilatorRecording``.
    """

    options: dict[str, Any] = {"verbose": False}
    if source is not None:
        options["source"] = source
    session.load_ventilator(file_path, name=name, **options)
    return {"ventilator_recording": session.get_ventilator(name)}


@register_step(
    "ventilator.channels",
    aliases=("emg.ventilator_channels",),
    reads={"ventilator_recording": "ventilator_recording"},
    writes=("ventilator_signals",),
    summary="Split a ventilator recording into its named channels.",
    description="Split a ventilator recording into one Signal per named channel (airway pressure, flow, volume, ...), resolving channels by label where the recording provides them. Values keep their recorded units.",
    category="preprocessing",
    modality="ventilator",
    input_artifacts=(_RECORDING_ARTIFACT,),
    parameters=(
        StepParameter(
            name="channels",
            value_type="list",
            default=DEFAULT_CHANNELS,
            description="Quantities to extract, found by channel label. Beyond the three standard ones a pressure pod can also supply 'esophageal_pressure', 'transpulmonary_pressure' or 'gastric_pressure'.",
        ),
        StepParameter(
            name="airway_pressure_channel",
            value_type="integer",
            required=False,
            default=None,
            minimum=0,
            description="Explicit column index for airway pressure, overriding the label match. The way to read an unlabelled recording whose columns are not in the default order.",
            advanced=True,
        ),
        StepParameter(
            name="flow_channel",
            value_type="integer",
            required=False,
            default=None,
            minimum=0,
            description="Explicit column index for flow, overriding the label match.",
            advanced=True,
        ),
        StepParameter(
            name="volume_channel",
            value_type="integer",
            required=False,
            default=None,
            minimum=0,
            description="Explicit column index for volume, overriding the label match.",
            advanced=True,
        ),
        StepParameter(
            name="fs",
            value_type="number",
            required=False,
            default=None,
            unit="Hz",
            description="Sample frequency override; defaults to the recording's own metadata.",
            advanced=True,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="ventilator_signals",
            artifact_type=VENTILATOR_SIGNALS,
            description="Channel key ('airway_pressure', 'flow', 'volume', ...) -> Signal, the main channel of each quantity first.",
        ),
    ),
)
def channels(
    ventilator_recording: Any,
    *,
    channels: Sequence[str] = DEFAULT_CHANNELS,
    airway_pressure_channel: int | None = None,
    flow_channel: int | None = None,
    volume_channel: int | None = None,
    fs: float | None = None,
) -> dict[str, Any]:
    """Extract selected ventilator channels by label or explicit index.

    Args:
        ventilator_recording (Any): The ``VentilatorRecording`` (or its
            ``{"array", "metadata"}`` payload). None gives None, for a
            workflow without a ventilator recording.
        channels (Sequence[str]): Requested quantities. Defaults to
            airway_pressure, flow and volume. Additional options include
            esophageal_pressure, transpulmonary_pressure and gastric_pressure.
        airway_pressure_channel (int | None): Explicit zero-based pressure index.
        flow_channel (int | None): Explicit zero-based flow index.
        volume_channel (int | None): Explicit zero-based volume index. Indices
            override labels and must refer to requested channels.
        fs (float | None): Sampling rate in Hz; overrides recording metadata.

    Returns:
        dict[str, Any]: ``ventilator_signals``, channel key -> ``Signal``
            (modality "ventilator", the quantity in ``category``, the recorded
            unit, the file label and column in ``metadata``). The main
            channel of each quantity comes first.

    Raises:
        TypeError: If the array or sampling rate is missing.
        ValueError: If a channel name or index selection is invalid.
        UnresolvedChannelError: If a requested channel cannot be found.
        IndexError: If a resolved index exceeds the available channels.
    """

    if ventilator_recording is None:
        return {"ventilator_signals": None}
    bundle = split_channels(
        ventilator_recording,
        channels=tuple(channels),
        airway_pressure_channel=airway_pressure_channel,
        flow_channel=flow_channel,
        volume_channel=volume_channel,
        fs=fs,
    )
    return {"ventilator_signals": _bundle_signals(bundle)}
