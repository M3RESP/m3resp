"""Reading EMG files (`m3resp.emg.io`): the format readers, `read_emg_file`,
the legacy `load`, `register_loader` and `EMGFileData`.

The Biopac ``.txt`` reader has its own tests (`test_biopac_txt_loader.py`);
Poly5 is read in the workflow and regression tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import m3resp.emg.io as emg_io
from m3resp.core.exceptions import OptionalDependencyError
from m3resp.emg.io import EMGFileData, load, loaders, read_emg_file, register_loader

pytestmark = pytest.mark.emg

FS = 1000.0
N_SAMPLES = 50


def _samples_by_channel(n_channels: int = 2) -> np.ndarray:
    """Channel-major samples: channel k holds k*100 + sample number."""

    return np.vstack(
        [k * 100.0 + np.arange(N_SAMPLES, dtype=float) for k in range(n_channels)]
    )


def _payload(**metadata) -> dict:
    return {"array": _samples_by_channel(), "dataframe": None, "metadata": metadata}


@pytest.fixture
def isolated_loader_table(monkeypatch):
    """Let a test register loaders without leaking them into other tests."""

    monkeypatch.setattr(loaders, "_LOADERS", dict(loaders._LOADERS))


# --- format readers --------------------------------------------------------


def test_npy_one_sample_per_row_is_read_one_channel_per_signal(tmp_path):
    path = tmp_path / "recording.npy"
    np.save(path, _samples_by_channel().T)  # (samples, channels), as saved by users

    data = read_emg_file(path, sample_frequency=FS)

    assert data.file_format == "npy"
    assert data.labels == ["channel_0", "channel_1"]
    np.testing.assert_array_equal(
        data.signals["channel_1"].values, 100 + np.arange(N_SAMPLES)
    )
    np.testing.assert_allclose(
        data.signals["channel_0"].time, np.arange(N_SAMPLES) / FS
    )


def test_npy_without_a_sampling_rate_counts_time_in_samples(tmp_path):
    path = tmp_path / "recording.npy"
    np.save(path, _samples_by_channel())

    data = read_emg_file(path)

    assert data.sample_frequency is None
    assert data.metadata["time_unit"] == "samples"
    np.testing.assert_array_equal(data.signals["channel_0"].time, np.arange(N_SAMPLES))
    assert data.signals["channel_0"].sample_frequency is None


@pytest.mark.xfail(
    strict=True,
    raises=IndexError,
    reason="_load_npy reads array.shape[1], which a 1-D array does not have",
)
def test_npy_with_a_single_channel_gives_one_signal(tmp_path):
    path = tmp_path / "single.npy"
    np.save(path, np.arange(N_SAMPLES, dtype=float))

    data = read_emg_file(path, sample_frequency=FS)

    assert data.labels == ["channel_0"]


def test_mat_reads_the_named_variable(tmp_path):
    sio = pytest.importorskip("scipy.io")
    path = tmp_path / "recording.mat"
    sio.savemat(path, {"emg": _samples_by_channel().T})

    data = read_emg_file(path, key_name="emg", sample_frequency=FS)

    assert data.file_format == "mat"
    assert data.sample_frequency == FS
    np.testing.assert_array_equal(
        data.signals["channel_1"].values, 100 + np.arange(N_SAMPLES)
    )


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="the loader table passes key_name='' when none is given, so "
    "_load_mat looks up mat_dict[''] instead of raising its TypeError",
)
def test_mat_without_a_variable_name_says_so(tmp_path):
    sio = pytest.importorskip("scipy.io")
    path = tmp_path / "recording.mat"
    sio.savemat(path, {"emg": _samples_by_channel()})

    with pytest.raises(TypeError, match="key_name"):
        read_emg_file(path)


def test_csv_with_a_header_takes_the_column_names_as_labels(tmp_path):
    path = tmp_path / "recording.csv"
    rows = "\n".join(f"{i},{100 + i}" for i in range(N_SAMPLES))
    path.write_text(f"EMGdi,Paw\n{rows}\n")

    data = read_emg_file(path, sample_frequency=FS)

    assert data.labels == ["EMGdi", "Paw"]
    np.testing.assert_array_equal(
        data.signals["Paw"].values, 100 + np.arange(N_SAMPLES)
    )
    assert list(data.dataframe.columns) == ["EMGdi", "Paw"]


def test_csv_without_a_header_numbers_the_channels(tmp_path):
    path = tmp_path / "recording.csv"
    path.write_text("\n".join(f"{i},{100 + i}" for i in range(N_SAMPLES)) + "\n")

    data = read_emg_file(path, sample_frequency=FS)

    assert data.labels == ["channel_0", "channel_1"]
    np.testing.assert_array_equal(
        data.signals["channel_0"].values, np.arange(N_SAMPLES)
    )


def test_csv_with_one_channel_per_line_needs_force_col_reading(tmp_path):
    path = tmp_path / "by_channel.csv"
    path.write_text(
        "\n".join(",".join(str(v) for v in row) for row in _samples_by_channel()) + "\n"
    )

    with pytest.raises(ValueError, match="force_col_reading"):
        read_emg_file(path, sample_frequency=FS)

    data = read_emg_file(path, sample_frequency=FS, force_col_reading=True)
    np.testing.assert_array_equal(
        np.vstack([s.values for s in data.signals.values()]), _samples_by_channel()
    )


def test_file_format_overrides_the_extension(tmp_path):
    path = tmp_path / "recording.dat"
    with path.open("wb") as handle:
        np.save(handle, _samples_by_channel())

    data = read_emg_file(path, file_format=".NPY", sample_frequency=FS)

    assert data.file_format == "npy"
    assert len(data.signals) == 2


# --- read_emg_file: channels, units and errors -----------------------------


def test_the_given_sampling_rate_overrides_the_files_own():
    data = read_emg_file(
        "any.txt", loader=lambda *a, **k: _payload(fs=500.0), sample_frequency=FS
    )

    assert data.sample_frequency == FS
    assert data.signals["channel_0"].sample_frequency == FS


def test_repeated_and_blank_labels_get_unique_keys():
    payload = {
        "array": _samples_by_channel(3),
        "metadata": {"fs": FS, "labels": ["EMGdi", "EMGdi", "  "]},
    }

    data = read_emg_file("any.txt", loader=lambda *a, **k: payload)

    assert data.labels == ["EMGdi", "EMGdi_2", "channel_2"]
    assert data.signals["EMGdi_2"].metadata["label"] == "EMGdi"


def test_a_voltage_unit_marks_the_channel_as_electrical_potential():
    payload = _payload(fs=FS, labels=["EMGdi", "Paw"], units=[" mV ", "cmH2O"])

    data = read_emg_file("any.txt", loader=lambda *a, **k: payload)

    assert data.signals["EMGdi"].category == "electrical_potential"
    assert data.signals["Paw"].category is None
    assert data.signals["Paw"].metadata["recorded_unit"] == "cmH2O"


def test_fewer_labels_than_channels_warns_and_numbers_the_rest():
    payload = _payload(fs=FS, labels=["EMGdi"], units=["uV", "cmH2O"])

    with pytest.warns(UserWarning, match="1 labels for 2 channels"):
        data = read_emg_file("any.txt", loader=lambda *a, **k: payload)

    assert data.labels == ["EMGdi", "channel_1"]
    assert data.signals["channel_1"].metadata["label"] is None
    assert data.signals["channel_1"].unit == "cmH2O"


def test_a_single_row_array_is_one_channel():
    payload = {"array": np.arange(N_SAMPLES, dtype=float), "metadata": {"fs": FS}}

    data = read_emg_file("any.txt", loader=lambda *a, **k: payload)

    assert data.labels == ["channel_0"]
    assert len(data.signals["channel_0"].values) == N_SAMPLES


def test_a_custom_loader_may_return_emg_file_data_as_it_is():
    expected = EMGFileData(
        path=Path("any.txt"), file_format="custom", sample_frequency=FS
    )

    assert read_emg_file("any.txt", loader=lambda *a, **k: expected) is expected


def test_a_custom_loader_needs_no_file_on_disk_and_gets_the_options():
    seen = {}

    def loader(path, **options):
        seen.update(path=path, **options)
        return _payload(fs=FS)

    data = read_emg_file("not/on/disk.txt", loader=loader, key_name="emg")

    assert data.file_format == "custom"
    assert seen == {"path": str(Path("not/on/disk.txt")), "key_name": "emg"}


def test_a_custom_loader_must_return_file_data_or_a_dict():
    with pytest.raises(TypeError, match="must return an EMGFileData"):
        read_emg_file("any.txt", loader=lambda *a, **k: [1, 2, 3])


def test_a_loader_must_be_callable():
    with pytest.raises(TypeError, match="callable"):
        read_emg_file("any.txt", loader="not a function")


def test_a_reader_that_returns_no_samples_is_an_error():
    with pytest.raises(ValueError, match="returned no samples"):
        read_emg_file("any.txt", loader=lambda *a, **k: {"array": np.empty((0, 0))})


def test_an_unknown_extension_is_an_error(tmp_path):
    path = tmp_path / "recording.xyz"
    path.write_text("")

    with pytest.raises(ValueError, match="No methods available for file extension xyz"):
        read_emg_file(path)


def test_a_missing_file_is_an_error_for_the_built_in_readers(tmp_path):
    with pytest.raises(FileNotFoundError, match="EMG file not found"):
        read_emg_file(tmp_path / "missing.npy")


# --- register_loader and the legacy load -----------------------------------


@pytest.mark.usefixtures("isolated_loader_table")
def test_a_registered_loader_reads_its_extension(tmp_path):
    path = tmp_path / "recording.xyz"
    path.write_text("")
    register_loader(".XYZ", lambda file_path, **kwargs: _payload(fs=FS))

    data = read_emg_file(path)

    assert data.file_format == "xyz"
    assert data.labels == ["channel_0", "channel_1"]


def test_registering_something_that_is_not_callable_is_an_error():
    with pytest.raises(TypeError, match="callable"):
        register_loader("xyz", "not a function")


def test_adi_extensions_share_one_reader():
    assert loaders._normalize_extension(".ADICHT") == "adi"
    assert loaders._normalize_extension("adidat") == "adi"


def test_legacy_load_warns_about_a_missing_file_with_the_modality_name(tmp_path):
    missing = str(tmp_path / "missing.txt")

    with pytest.warns(UserWarning, match="No ventilator data will be imported"):
        payload = load(
            missing, modality="ventilator", loader=lambda *a, **k: _payload()
        )

    assert payload["array"].shape == (2, N_SAMPLES)


def test_legacy_load_rejects_a_path_object_and_unknown_extensions(tmp_path):
    with pytest.raises(TypeError, match="file_path should be a str"):
        load(tmp_path / "recording.npy")

    path = tmp_path / "recording.xyz"
    path.write_text("")
    with pytest.raises(ValueError, match="No methods available"):
        load(str(path))
    with pytest.raises(TypeError, match="callable"):
        load(str(path), loader=42)


# --- EMGFileData ------------------------------------------------------------


def test_to_payload_gives_the_old_reader_dict_back():
    payload = _payload(fs=FS, labels=["EMGdi", "EMGdi"], units=["uV", "cmH2O"])
    data = read_emg_file("any.txt", loader=lambda *a, **k: payload)

    result = data.to_payload()

    np.testing.assert_array_equal(result["array"], _samples_by_channel())
    # The file's labels, not the de-duplicated keys.
    assert result["metadata"]["labels"] == ["EMGdi", "EMGdi"]
    assert result["metadata"]["units"] == ["uV", "cmH2O"]
    assert result["metadata"]["fs"] == FS
    assert result["dataframe"] is None


def test_to_payload_of_empty_file_data_has_no_rate_and_no_samples():
    result = EMGFileData(
        path=Path("x"), file_format="custom", sample_frequency=None
    ).to_payload()

    assert result["array"].shape == (0, 0)
    assert "fs" not in result["metadata"]
    assert result["metadata"]["labels"] == []


# --- optional dependencies -------------------------------------------------


def test_poly5_without_its_dependencies_says_how_to_install_them(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "m3resp.emg.io.vendors.poly5reader", None)
    path = tmp_path / "recording.poly5"
    path.write_bytes(b"")

    with pytest.raises(OptionalDependencyError, match=r"m3resp\[all\]"):
        read_emg_file(path)


def test_adicht_without_the_sdk_says_it_needs_windows(monkeypatch):
    monkeypatch.setitem(sys.modules, "m3resp.emg.io.vendors.adinstruments", None)

    with pytest.raises(OptionalDependencyError, match="Windows only"):
        emg_io._adicht_reader()
