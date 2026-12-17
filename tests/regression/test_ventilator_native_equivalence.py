"""Ventilator port regression tests.

`m3resp.ventilator` is the reorganised ventilator module: loading lives in
`m3resp.ventilator.io`, processing in `m3resp.ventilator.processing`, and the
per-instance readers of the old adapter are per-call `loader=`/`eit_loader=`
arguments of `m3resp.ventilator.load`. `reference.ventilator_adapter` is a frozen copy
of the `VentilatorAdapter` it replaces. For every operation the two share,
these tests feed both the same inputs and require the same outcome: the same
return value, or the same exception type and message.

Tolerance: exact equality (NaN == NaN). The reorganisation moved code; it was
not meant to change a single number, key order or default.

The two copies keep separate module-level registries (channel aliases and
ventilator loaders), so every test starts from reset registries and registers
anything it needs in both.

File readers are replaced by spies, so no test touches the disk, and the spies
record what each implementation passed to them: dispatch is compared by which
reader was called with which arguments, not only by the result.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import reference.ventilator_adapter as old
from reference.ventilator_adapter import VentilatorAdapter
from reference.ventilator_adapter import _breaths as old_breaths
from reference.ventilator_adapter import _channels as old_channels
from reference.ventilator_adapter import _eit_source as old_eit_source

import m3resp.emg.io.loaders as emg_io
import m3resp.modalities.eit as eit_modality
import m3resp.ventilator as new
from m3resp import M3Session
from m3resp.data import Signal
from m3resp.eit.io import EITFileData
from m3resp.modalities.eit import EITRecording
from m3resp.ventilator.io import eit_source as new_eit_source
from m3resp.ventilator.processing import breaths as new_breaths
from m3resp.ventilator.processing import channels as new_channels

FS = 100.0
N = 3000  # 30 s: several breaths at 0.25 Hz

#: Dataclass fields that are unique per object by design (random UUIDs).
UNIQUE_FIELDS = frozenset({"id"})

#: BreathEvent fields the native port fills in and the reference leaves None,
#: with the metadata key of the reference that holds the same value.
ADDED_BREATH_FIELDS = {"extremum_index": "sample_index", "sample_frequency": "fs"}


# -- comparison helpers ------------------------------------------------------


def assert_equivalent(actual: Any, expected: Any, path: str = "result") -> None:
    """Recursively assert that two results are exactly equal (NaN == NaN).

    Dataclasses are compared field by field and by class name, because each
    copy defines its own `ChannelSpec`. Fields in `UNIQUE_FIELDS` are skipped;
    the `ADDED_BREATH_FIELDS` of a breath are checked against its metadata.
    """

    if dataclasses.is_dataclass(expected) and not isinstance(expected, type):
        assert dataclasses.is_dataclass(actual), f"{path}: expected a dataclass"
        assert type(actual).__name__ == type(expected).__name__, (
            f"{path}: {type(actual).__name__} != {type(expected).__name__}"
        )
        for field in dataclasses.fields(expected):
            if field.name in UNIQUE_FIELDS:
                continue
            if (
                type(expected).__name__ == "BreathEvent"
                and field.name in ADDED_BREATH_FIELDS
                and getattr(expected, field.name) is None
                and getattr(actual, field.name) is not None
            ):
                # New in the native port: it must agree with the metadata.
                source = expected.metadata.get(ADDED_BREATH_FIELDS[field.name])
                assert getattr(actual, field.name) == source, (
                    f"{path}.{field.name}: {getattr(actual, field.name)!r} "
                    f"!= metadata {source!r}"
                )
                continue
            assert_equivalent(
                getattr(actual, field.name),
                getattr(expected, field.name),
                f"{path}.{field.name}",
            )
        return
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        actual_array = np.asarray(actual)
        expected_array = np.asarray(expected)
        assert actual_array.shape == expected_array.shape, (
            f"{path}: shape {actual_array.shape} != {expected_array.shape}"
        )
        assert actual_array.dtype == expected_array.dtype, (
            f"{path}: dtype {actual_array.dtype} != {expected_array.dtype}"
        )
        np.testing.assert_array_equal(actual_array, expected_array, err_msg=path)
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected a dict"
        assert list(actual) == list(expected), (
            f"{path}: keys {list(actual)} != {list(expected)}"
        )
        for key in expected:
            assert_equivalent(actual[key], expected[key], f"{path}[{key!r}]")
        return
    if isinstance(expected, list | tuple):
        assert type(actual) is type(expected), (
            f"{path}: {type(actual).__name__} != {type(expected).__name__}"
        )
        assert len(actual) == len(expected), f"{path}: length differs"
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            assert_equivalent(a, e, f"{path}[{index}]")
        return
    if isinstance(expected, float) and np.isnan(expected):
        assert isinstance(actual, float) and np.isnan(actual), f"{path}: not NaN"
        return
    assert type(actual) is type(expected), (
        f"{path}: {type(actual).__name__} != {type(expected).__name__}"
    )
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def outcome(func: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple:
    """What a call did: ``("returned", value)`` or ``("raised", type, message)``."""

    try:
        return ("returned", func(*args, **kwargs))
    except Exception as error:  # noqa: BLE001 - the exception is the outcome
        return ("raised", type(error).__name__, str(error))


class Spy:
    """A reader that records its calls and returns a fresh result each time."""

    def __init__(self, make_result: Callable[[], Any]):
        self.make_result = make_result
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, dict(kwargs)))
        return self.make_result()


@pytest.fixture(autouse=True)
def _reset_registries():
    for module in (old, new):
        module.reset_ventilator_loaders()
        module.reset_channel_aliases()
    yield
    for module in (old, new):
        module.reset_ventilator_loaders()
        module.reset_channel_aliases()


# -- inputs --------------------------------------------------------------------


def _wave(scale: float, frequency: float = 0.25, n: int = N) -> np.ndarray:
    return scale * np.sin(2 * np.pi * frequency * np.arange(n) / FS)


def _payload(
    labels: tuple[str, ...] = ("Paw", "Flow", "Volume"),
    units: tuple[str, ...] | None = ("cmH2O", "L/min", "mL"),
) -> dict[str, Any]:
    """A sEMG-file-style ventilator payload with one sine per channel."""

    metadata: dict[str, Any] = {"fs": FS, "labels": list(labels)}
    if units is not None:
        metadata["units"] = list(units)
    array = np.vstack([_wave(10.0 * (index + 1)) for index in range(len(labels))])
    return {"array": array, "metadata": metadata}


def _eit_signal(label: str, values: np.ndarray, unit: str | None) -> Signal:
    return Signal(
        values=values,
        time=np.arange(len(values)) / FS,
        sample_frequency=FS,
        unit=unit,
        name=label,
        modality="eit",
        source="draeger",
    )


def _draeger(*, drop: tuple[str, ...] = ()) -> EITFileData:
    """A Draeger EIT recording with the three Medibus waveforms."""

    waveforms = {
        "global_impedance_(raw)": _eit_signal(
            "global_impedance_(raw)", _wave(100.0), "a.u."
        ),
        "airway pressure": _eit_signal("airway pressure", _wave(10.0), "mbar"),
        "flow": _eit_signal("flow", _wave(5.0), "L/min"),
        "volume": _eit_signal("volume", _wave(500.0), "mL"),
    }
    return EITFileData(
        vendor="draeger",
        paths=(Path("recording.bin"),),
        sample_frequency=FS,
        pixel_impedance=Signal(
            values=np.zeros((N, 2, 2)), time=np.arange(N) / FS, sample_frequency=FS
        ),
        signals={name: wave for name, wave in waveforms.items() if name not in drop},
    )


# -- public surface ------------------------------------------------------------


@pytest.mark.ventilator
def test_new_module_exports_everything_the_adapter_exported():
    expected = set(old.__all__) - {"VentilatorAdapter"}
    missing = sorted(name for name in expected if not hasattr(new, name))
    assert not missing, f"m3resp.ventilator lacks {missing}"


@pytest.mark.ventilator
def test_module_has_every_adapter_method():
    # `to_parameters`/`to_quality_flags` always returned [] and were dropped.
    for name in ("load", "preprocess", "detect_breaths", "to_signals"):
        assert callable(getattr(new, name, None)), name


@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.parametrize(
    "name",
    [
        "CHANNEL_CATEGORIES",
        "DEFAULT_CHANNELS",
        "DEFAULT_CHANNEL_POSITIONS",
        "DEFAULT_CHANNEL_UNITS",
        "DEFAULT_EIT_CHANNELS",
        "DEFAULT_FILTER_ORDER",
        "EIT_ORIGIN",
        "SENTINEL_CUTOFF",
        "SUGGESTED_LOWPASS_HZ",
    ],
)
def test_constants_match(name):
    assert_equivalent(getattr(new, name), getattr(old, name), name)


@pytest.mark.ventilator
def test_default_channel_aliases_match():
    assert_equivalent(new.channel_aliases(), old.channel_aliases())


# -- source resolution and load dispatch --------------------------------------


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
@pytest.mark.parametrize(
    ("path", "source", "registered"),
    [
        ("recording.txt", None, None),
        ("recording.csv", None, None),
        ("recording.bin", None, None),
        ("RECORDING.BIN", None, None),
        ("recording", None, None),
        ("recording.txt", "eit", None),
        ("recording.bin", "emg", None),
        ("recording.bin", "ventilator", None),
        ("recording.txt", "impedance", None),
        ("study.mfx", None, "ventilator"),
        ("study.mfx", None, "eit"),
        ("study.MFX", None, "emg"),
        ("study.mfx", "emg", "eit"),
    ],
)
def test_resolve_ventilator_source_matches(path, source, registered):
    if registered is not None:
        for module in (old, new):
            module.register_ventilator_loader(
                ".mfx", lambda p, **k: None, source=registered
            )
    assert_equivalent(
        outcome(new.resolve_ventilator_source, path, source),
        outcome(old.resolve_ventilator_source, path, source),
    )


# One row per dispatch rule: (path, load kwargs, injected readers, registered source).
LOAD_CASES = {
    "semg file": ("recording.txt", {}, (), None),
    "semg file, reader kwargs": ("recording.mat", {"key_name": "data"}, (), None),
    "standalone ventilator export": (
        "recording.txt",
        {"source": "ventilator"},
        (),
        None,
    ),
    "explicit emg": (
        "recording.csv",
        {"source": "emg", "force_col_reading": True},
        (),
        None,
    ),
    "eit file": ("recording.bin", {}, (), None),
    "eit file, upper case": ("RECORDING.BIN", {}, (), None),
    "eit file, channels and fs": (
        "recording.bin",
        {"ventilator_channels": ("airway_pressure", "volume"), "fs": 50.0},
        (),
        None,
    ),
    "eit by explicit source": ("recording.txt", {"source": "eit"}, (), None),
    "bin read as emg": ("recording.bin", {"source": "emg"}, (), None),
    "invalid source": ("recording.txt", {"source": "impedance"}, (), None),
    "injected loader": ("recording.txt", {"extra": 1}, ("loader",), None),
    "injected loader, eit file": ("recording.bin", {}, ("loader",), None),
    "injected eit loader": (
        "recording.bin",
        {"vendor": "draeger"},
        ("eit_loader",),
        None,
    ),
    "injected both": ("recording.bin", {}, ("loader", "eit_loader"), None),
    "registered ventilator reader": ("study.mfx", {"extra": 1}, (), "ventilator"),
    "registered emg reader": ("study.mfx", {}, (), "emg"),
    "registered eit reader": (
        "study.mfx",
        {"ventilator_channels": ("flow",), "fs": 25.0, "vendor": "draeger"},
        (),
        "eit",
    ),
    "registered beats injected": ("study.mfx", {}, ("loader",), "ventilator"),
    "explicit source beats registered": (
        "study.mfx",
        {"source": "emg"},
        (),
        "ventilator",
    ),
    "explicit eit beats registered": ("study.mfx", {"source": "eit"}, (), "ventilator"),
}


def _run_load(monkeypatch, implementation: str, path, kwargs, injected, registered):
    """Load with spies in place of every reader; return the outcome and calls."""

    spies = {
        "builtin_emg": Spy(_payload),
        "builtin_eit": Spy(_draeger),
        "loader": Spy(lambda: _payload(("Pressure", "Flow", "Volume"))),
        "eit_loader": Spy(_draeger),
        "registered": Spy(_draeger if registered == "eit" else _payload),
    }
    monkeypatch.setattr(emg_io, "load", spies["builtin_emg"])
    monkeypatch.setattr(eit_modality, "load", spies["builtin_eit"])
    readers = {name: spies[name] for name in injected}

    if implementation == "old":
        if registered is not None:
            old.register_ventilator_loader(
                ".mfx", spies["registered"], source=registered
            )
        result = outcome(VentilatorAdapter(**readers).load, path, **dict(kwargs))
    else:
        if registered is not None:
            new.register_ventilator_loader(
                ".mfx", spies["registered"], source=registered
            )
        result = outcome(new.load, path, **readers, **dict(kwargs))

    calls = {name: spy.calls for name, spy in spies.items()}
    return result, calls


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
@pytest.mark.parametrize("case", LOAD_CASES.values(), ids=LOAD_CASES.keys())
def test_load_dispatch_matches(monkeypatch, case):
    path, kwargs, injected, registered = case
    old_result, old_calls = _run_load(
        monkeypatch, "old", path, kwargs, injected, registered
    )
    new_result, new_calls = _run_load(
        monkeypatch, "new", path, kwargs, injected, registered
    )

    assert_equivalent(new_calls, old_calls, "reader calls")
    assert_equivalent(new_result, old_result)


# -- preprocess -> signals -> breaths -----------------------------------------

PIPELINE_CASES = {
    "default": (_payload, {}),
    "lowpass": (_payload, {"lowpass_hz": 5.0}),
    "lowpass, order 2": (_payload, {"lowpass_hz": 5.0, "filter_order": 2}),
    "lowpass above nyquist": (_payload, {"lowpass_hz": 80.0}),
    "lowpass zero": (_payload, {"lowpass_hz": 0.0}),
    "fs override": (_payload, {"fs": 50.0}),
    "origin": (_payload, {"origin": "servo-u"}),
    "origin, qualified": (_payload, {"origin": "servo-u", "qualify": True}),
    "lower-case labels": (lambda: _payload(("pressure", "flow", "volume")), {}),
    "no units": (lambda: _payload(units=None), {}),
    "unknown labels": (lambda: _payload(("ch1", "ch2", "ch3")), {}),
    "explicit indices": (
        lambda: _payload(("ch1", "ch2", "ch3")),
        {"airway_pressure_channel": 2, "flow_channel": 1, "volume_channel": 0},
    ),
    "channel_indices": (
        lambda: _payload(("ch1", "ch2", "ch3")),
        {"channel_indices": {"airway_pressure": 0, "flow": 1, "volume": 2}},
    ),
    "extra pressures": (
        lambda: _payload(
            ("Paw", "Pes", "Flow", "Volume"), ("cmH2O", "cmH2O", "L/min", "mL")
        ),
        {"channels": ("airway_pressure", "esophageal_pressure", "flow", "volume")},
    ),
    "subset": (_payload, {"channels": ("flow",)}),
    "bare array": (lambda: _payload()["array"], {"fs": FS}),
    "eit payload": (
        lambda: new_eit_source.ventilator_payload_from_eit(_draeger()),
        {},
    ),
}


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
@pytest.mark.parametrize("case", PIPELINE_CASES.values(), ids=PIPELINE_CASES.keys())
def test_pipeline_matches(case):
    make_payload, kwargs = case
    adapter = VentilatorAdapter()

    old_bundle = outcome(adapter.preprocess, make_payload(), **kwargs)
    new_bundle = outcome(new.preprocess, make_payload(), **kwargs)
    assert_equivalent(new_bundle, old_bundle, "preprocess")
    if old_bundle[0] == "raised":
        return
    old_bundle, new_bundle = old_bundle[1], new_bundle[1]

    assert_equivalent(
        outcome(new.to_signals, new_bundle),
        outcome(adapter.to_signals, old_bundle),
        "to_signals",
    )

    for detect_kwargs in ({}, {"breath_width_seconds": 1.0}, {"channel": "flow"}):
        assert_equivalent(
            outcome(new.detect_breaths, new_bundle, **detect_kwargs),
            outcome(adapter.detect_breaths, old_bundle, **detect_kwargs),
            f"detect_breaths({detect_kwargs})",
        )


@pytest.mark.emg
@pytest.mark.ventilator
def test_custom_preprocess_and_detector_match():
    def preprocess(recording, **kwargs):
        return {"fs": FS, "seen": sorted(kwargs)}

    def detector(processed, **kwargs):
        return np.array([150, 550, 950])

    for kwargs in ({}, {"lowpass_hz": 3.0}):
        assert_equivalent(
            new.preprocess(_payload(), preprocess=preprocess, **kwargs),
            VentilatorAdapter().preprocess(_payload(), preprocess=preprocess, **kwargs),
        )
    bundle = new.preprocess(_payload())
    assert_equivalent(
        new.detect_breaths(bundle, detector=detector),
        VentilatorAdapter().detect_breaths(bundle, detector=detector),
    )


@pytest.mark.ventilator
@pytest.mark.parametrize("bad", [None, [1, 2, 3], {"no": "fs"}])
def test_errors_on_bad_bundles_match(bad):
    for method in ("detect_breaths", "to_signals"):
        assert_equivalent(
            outcome(getattr(new, method), bad),
            outcome(getattr(VentilatorAdapter(), method), bad),
            method,
        )


# -- channels, breaths and EIT helpers (module-level functions) ---------------

PAYLOAD = _payload()
BUNDLE = new.preprocess(_payload())

FUNCTION_CASES = [
    (new_channels, old_channels, "normalize_channel_label", ("Paw (Draeger)",), {}),
    (new_channels, old_channels, "normalize_channel_label", ("  FLOW  ",), {}),
    (new_channels, old_channels, "normalize_channel_label", ("volume_raw",), {}),
    (new_channels, old_channels, "label_qualifier", ("Paw (Draeger)",), {}),
    (new_channels, old_channels, "resolve_channel_name", ("Paw",), {}),
    (new_channels, old_channels, "resolve_channel_name", ("Pes",), {}),
    (new_channels, old_channels, "resolve_channel_name", ("Vt",), {}),
    (new_channels, old_channels, "resolve_channel_name", ("unknown",), {}),
    (
        new_channels,
        old_channels,
        "resolve_channels",
        (["Paw", "Flow", "Volume"],),
        {"units": ["cmH2O", "L/min", "mL"], "origin": "servo-u"},
    ),
    (
        new_channels,
        old_channels,
        "resolve_channels",
        (["Paw", "Paw", "Flow"],),
        {"qualify": True, "origin": "servo-u"},
    ),
    (new_channels, old_channels, "primary_channel", (BUNDLE, "volume"), {}),
    (
        new_channels,
        old_channels,
        "primary_channel",
        (BUNDLE, "esophageal_pressure"),
        {},
    ),
    (new_channels, old_channels, "recording_payload", (PAYLOAD,), {}),
    (new_channels, old_channels, "split_channels", (PAYLOAD,), {}),
    (
        new_channels,
        old_channels,
        "split_channels",
        (PAYLOAD,),
        {"origin": "x", "qualify": True},
    ),
    (
        new_breaths,
        old_breaths,
        "iter_ventilator_detections",
        (np.array([10, 20, 30]),),
        {},
    ),
    (new_breaths, old_breaths, "iter_ventilator_detections", ([10, 20],), {}),
    (
        new_breaths,
        old_breaths,
        "normalize_ventilator_breath",
        (150,),
        {"fs": FS, "width_seconds": 0.5},
    ),
    (
        new_breaths,
        old_breaths,
        "normalize_ventilator_breath",
        (150,),
        {"fs": FS, "width_seconds": 0.5, "duration_seconds": 30.0},
    ),
    (
        new_breaths,
        old_breaths,
        "normalize_ventilator_breath",
        (150,),
        {"fs": None, "width_seconds": 0.5},
    ),
    (new_breaths, old_breaths, "infer_ventilator_fs", (PAYLOAD, None), {}),
    (new_breaths, old_breaths, "infer_ventilator_fs", (None, 250.0), {}),
    (new_breaths, old_breaths, "infer_ventilator_duration", (PAYLOAD, FS), {}),
    (new_breaths, old_breaths, "infer_ventilator_duration", (None, FS), {}),
]


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
@pytest.mark.parametrize(
    ("new_module", "old_module", "name", "args", "kwargs"),
    FUNCTION_CASES,
    ids=[f"{case[2]}-{index}" for index, case in enumerate(FUNCTION_CASES)],
)
def test_function_matches(new_module, old_module, name, args, kwargs):
    assert_equivalent(
        outcome(getattr(new_module, name), *args, **kwargs),
        outcome(getattr(old_module, name), *args, **kwargs),
        name,
    )


EIT_CASES = {
    "default channels": (lambda: _draeger(), {}),
    "subset": (lambda: _draeger(), {"channels": ("volume",)}),
    "fs override": (lambda: _draeger(), {"fs": 50.0}),
    "missing channel": (lambda: _draeger(drop=("flow",)), {}),
    "eit recording": (lambda: EITRecording.from_file_data(_draeger()), {}),
}


@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.parametrize("case", EIT_CASES.values(), ids=EIT_CASES.keys())
def test_eit_payload_matches(case):
    make_recording, kwargs = case
    assert_equivalent(
        outcome(new_eit_source.ventilator_payload_from_eit, make_recording(), **kwargs),
        outcome(old_eit_source.ventilator_payload_from_eit, make_recording(), **kwargs),
    )
    assert_equivalent(
        outcome(new_eit_source.available_ventilator_channels, make_recording()),
        outcome(old_eit_source.available_ventilator_channels, make_recording()),
    )


@pytest.mark.emg
@pytest.mark.ventilator
def test_registered_alias_resolves_the_same():
    for module in (old, new):
        module.register_channel_alias("Druck", "airway_pressure", unit="mbar")
    labels = ("Druck", "Flow", "Volume")
    assert_equivalent(new.channel_aliases(), old.channel_aliases())
    assert_equivalent(
        outcome(new.preprocess, _payload(labels)),
        outcome(VentilatorAdapter().preprocess, _payload(labels)),
    )


# -- through the session -------------------------------------------------------


@pytest.mark.emg
@pytest.mark.ventilator
def test_session_load_and_preprocess_match():
    """The session no longer holds an adapter; what it ends up holding must
    match what the old adapter produced for the same file and options."""

    adapter = VentilatorAdapter(loader=lambda *args, **kwargs: _payload())
    old_loaded = adapter.load("ventilator.txt", source="ventilator")
    old_processed = adapter.preprocess(old_loaded, lowpass_hz=5.0)
    expected = {
        "loaded": old_loaded,
        "source_modality": old.resolve_ventilator_source(
            "ventilator.txt", "ventilator"
        ),
        "fs": float(old_loaded["metadata"]["fs"]),
        "processed": old_processed,
        **{
            quantity: old_processed.get(
                old.primary_channel(old_processed, quantity) or ""
            )
            for quantity in ("airway_pressure", "flow", "volume")
        },
    }

    session = M3Session(emg_loader=lambda *args, **kwargs: _payload())
    with warnings.catch_warnings():
        # The session goes through the EMG file loader, which warns that the
        # (fake) file is missing before calling the injected reader.
        warnings.filterwarnings("ignore", message="File .* does not exist")
        loaded = session.load_ventilator("ventilator.txt", source="ventilator")
    processed = session.preprocess_ventilator(lowpass_hz=5.0)
    actual = {
        "loaded": loaded,
        "source_modality": session.ventilator.source_modality,
        "fs": session.ventilator.fs,
        "processed": processed,
        "airway_pressure": session.ventilator.airway_pressure,
        "flow": session.ventilator.flow,
        "volume": session.ventilator.volume,
    }

    assert_equivalent(actual, expected)
