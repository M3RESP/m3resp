"""Loaders for various EMG data formats."""

import csv
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from m3resp.data.signals import Signal

from .file_data import EMGFileData

#: Units of an electrical potential, lower case. A channel in one of these is
#: an EMG/ECG lead; anything else (cmH2O, L/min) gets no category at load.
_POTENTIAL_UNITS = frozenset({"v", "mv", "uv", "µv", "μv", "nv"})


# Every loader has the signature loader(file_path, **kwargs) -> dict.
_LOADERS: dict[str, Callable[..., dict[str, Any]]] = {
    "poly5": lambda fp, **kw: _load_poly5(fp),
    "mat": lambda fp, **kw: _load_mat(fp, kw.get("key_name", "")),
    "csv": lambda fp, **kw: _load_csv(fp, kw.get("force_col_reading", False)),
    "npy": lambda fp, **kw: _load_npy(fp),
    "adi": lambda fp, **kw: _load_adicht(
        fp,
        kw.get("record_index", 0),
        kw.get("channel_indexes"),
        kw.get("resample_channels"),
    ),
    "txt": lambda fp, **kw: _load_biopac_txt(fp),
}


def _normalize_extension(extension: str) -> str:
    ext = extension.strip().lower().lstrip(".")
    return "adi" if ext.startswith("adi") else ext


def register_loader(extension: str, loader: Callable[..., dict[str, Any]]) -> None:
    """Register (or override) the loader for a file extension.

    Args:
        extension (str): File extension, with or without the dot, any case.
        loader (Callable): Called as loader(file_path, **kwargs). Must return
            a dict with the same structure as the built-in loaders.

    Raises:
        TypeError: If loader is not callable.
    """
    if not callable(loader):
        msg = "loader should be a callable."
        raise TypeError(msg)
    _LOADERS[_normalize_extension(extension)] = loader


def load(file_path: str, **kwargs) -> dict[str, Any]:
    """Load a file as numpy array.

    This function loads a file from a given path and returns the data as a
    numpy array. The function can handle .poly5, .mat, .csv, and .npy files.
    The function can also rename channels and drop channels from the data.

    Args:
        file_path (str): Path to the file to be loaded.
        **kwargs: Passed to the loader. Built-in loaders use:
            - key_name (str): Key name for .mat files.
            - force_col_reading (bool): Force column reading for .csv files.
            - record_index (int): Record index for .adi* files. Default 0.
            - channel_indexes (list): Channel indices for .adi* files.
            - resample_channels: Resampling spec for .adi* files.
            - modality (str): Name used in the missing-file warning.
            - loader (Callable): One-off loader, bypasses the table.

    Returns:
        dict:
            - numpy.ndarray: Numpy array of the loaded data.
            - pandas.DataFrame: Pandas DataFrame of the loaded data.
            - dict: Metadata of the loaded data.

    Raises:
        TypeError: If file_path is not a str or loader is not callable.
        ValueError: If no loader exists for the file extension.
    """
    modality = kwargs.pop("modality", "EMG")
    loader = kwargs.pop("loader", None)

    if not isinstance(file_path, str):
        msg = "file_path should be a str."
        raise TypeError(msg)
    if not Path(file_path).exists():
        msg = f"File {file_path} does not exist. No {modality} data will be imported."
        warnings.warn(msg, UserWarning, stacklevel=2)

    if loader is None:
        extension = _normalize_extension(Path(file_path).suffix)
        loader = _LOADERS.get(extension)
        if loader is None:
            msg = f"No methods available for file extension {extension}."
            raise ValueError(msg)
    elif not callable(loader):
        msg = "loader should be a callable."
        raise TypeError(msg)

    return loader(file_path, **kwargs)


def read_emg_file(
    file_path: str | Path,
    *,
    file_format: str | None = None,
    sample_frequency: float | None = None,
    loader: Callable[..., Any] | None = None,
    **options: Any,
) -> EMGFileData:
    """Read one EMG file into an ``EMGFileData`` with one Signal per channel.

    The reader is chosen by ``file_format``, or by the file extension when
    that is None (see `register_loader`). ``loader=`` replaces the reader for
    this call.

    Args:
        file_path (str | Path): The file to read.
        file_format (str | None): ``"poly5"``, ``"txt"``, ``"adi"``, ``"mat"``,
            ``"npy"``, ``"csv"`` or a registered extension. None: the
            extension of ``file_path``.
        sample_frequency (float | None): Samples per second, in Hz. Overrides
            the rate in the file; needed for formats that store none (.mat,
            .npy, .csv) to get a time axis in seconds.
        loader (Callable | None): Called as ``loader(path, **options)``.
            Returns an ``EMGFileData``, or the ``{"array", "dataframe",
            "metadata"}`` dict of the built-in readers.
        **options (Any): Passed to the reader: ``key_name`` (.mat),
            ``force_col_reading`` (.csv), ``record_index``,
            ``channel_indexes``, ``resample_channels`` (.adi*).

    Returns:
        EMGFileData: The channels of the file as Signals.

    Raises:
        FileNotFoundError: If a built-in reader is used and the file does
            not exist.
        TypeError: If ``loader`` is not callable or returns something else.
        ValueError: If there is no reader for the format, or the reader
            returned no samples.
    """
    path = Path(file_path)
    if loader is not None:
        if not callable(loader):
            msg = "loader should be a callable."
            raise TypeError(msg)
        reader, fmt = loader, "custom"
    else:
        fmt = _normalize_extension(file_format or path.suffix)
        registered = _LOADERS.get(fmt)
        if registered is None:
            msg = f"No methods available for file extension {fmt}."
            raise ValueError(msg)
        reader = registered
        # Some vendor readers (Poly5) print the error and return an empty
        # reader for a missing file, which then fails far from the cause.
        if not path.is_file():
            msg = f"EMG file not found: {path}"
            raise FileNotFoundError(msg)

    result = reader(str(path), **options)
    if isinstance(result, EMGFileData):
        return result
    if not isinstance(result, dict):
        msg = (
            "An EMG reader must return an EMGFileData or an "
            f'{{"array", "metadata"}} dict, got {type(result).__name__}.'
        )
        raise TypeError(msg)
    return _file_data_from_payload(
        result, path=path, file_format=fmt, sample_frequency=sample_frequency
    )


def _file_data_from_payload(
    payload: dict[str, Any],
    *,
    path: Path,
    file_format: str,
    sample_frequency: float | None = None,
) -> EMGFileData:
    """Turn the dict of a reader into an ``EMGFileData``, one Signal per channel."""

    array = payload.get("array")
    if array is None or np.size(array) == 0:
        msg = f"The {file_format} reader returned no samples for {path}."
        raise ValueError(msg)
    array = np.asarray(array)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    n_channels, n_samples = array.shape

    metadata = dict(payload.get("metadata") or {})
    file_fs = metadata.pop("fs", None)
    fs = sample_frequency if sample_frequency is not None else file_fs
    fs = float(fs) if fs is not None else None
    labels = [
        None if label is None else str(label)
        for label in _as_list(metadata.pop("labels", None))
    ]
    units = [
        str(unit) if unit else None for unit in _as_list(metadata.pop("units", None))
    ]
    for name, values in (("labels", labels), ("units", units)):
        if values and len(values) != n_channels:
            msg = (
                f"{path.name}: {len(values)} {name} for {n_channels} channels; "
                "the missing ones are left empty."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)

    if fs is None:
        time = np.arange(n_samples, dtype=float)
        metadata["time_unit"] = "samples"
    else:
        time = np.arange(n_samples, dtype=float) / fs

    signals: dict[str, Signal] = {}
    for index, key in enumerate(_channel_keys(labels, n_channels)):
        label = labels[index] if index < len(labels) else None
        unit = units[index] if index < len(units) else None
        signals[key] = Signal(
            values=array[index],
            time=time.copy(),
            sample_frequency=fs,
            unit=unit,
            name=key,
            modality="emg",
            category=_category_for_unit(unit),
            channel=key,
            source=file_format,
            processing_state="raw",
            metadata={"index": index, "label": label, "recorded_unit": unit},
        )

    return EMGFileData(
        path=path,
        file_format=file_format,
        sample_frequency=fs,
        signals=signals,
        dataframe=payload.get("dataframe"),
        metadata=metadata,
    )


def _channel_keys(labels: list[str | None], n_channels: int) -> list[str]:
    """Unique keys for the channels: the label, ``channel_<i>`` without one,
    and ``_2``, ``_3``, ... after a repeated label."""

    keys: list[str] = []
    seen: dict[str, int] = {}
    for index in range(n_channels):
        label = labels[index] if index < len(labels) else None
        base = (label or "").strip() or f"channel_{index}"
        seen[base] = seen.get(base, 0) + 1
        keys.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    return keys


def _as_list(values: Any) -> list[Any]:
    """``values`` as a list; None gives an empty list (labels may be an array)."""

    return [] if values is None else list(values)


def _category_for_unit(unit: str | None) -> str | None:
    """``"electrical_potential"`` for a voltage unit, else None."""

    if unit is not None and unit.strip().lower() in _POTENTIAL_UNITS:
        return "electrical_potential"
    return None


def _load_biopac_txt(path: str) -> dict[str, Any]:
    """Load a Biopac/AcqKnowledge tab-delimited ``.txt`` export.

    The header looks like::
        Paw_EMG.gtl
        0.5 msec/sample
        3 channels
        Paw - TSD104A - Blood Pressure, DA100C
        cmH2O
        EMGdi - EMG100C
        mV
        EMGps - EMG100C
        mV
        CH1<TAB>CH2<TAB>CH3
        3571881<TAB>3571887<TAB>3571887
        <numeric data rows...>

    i.e. a title line, a ``msec/sample`` sampling-interval line, a
    ``N channels`` line, then two lines per channel (label, unit), a ``CHn``
    column header, a per-channel sample-count row, and finally the samples.
    Returns the same ``(array, dataframe, metadata)``-shaped dict as
    :meth:`ReSurfEMG.load`, with ``array`` channel-major
    ``(n_channels, n_samples)`` and ``metadata["fs"]`` populated.
    """
    with Path.open(Path(path), encoding="utf-8", errors="replace") as handle:
        header: list[str] = [handle.readline().rstrip("\n") for _ in range(7)]

    recording_name = header[0].strip()
    if "EMG" in recording_name:
        time_delta, time_unit = (
            float(header[1].split()[0]),
            header[1].split()[1],
        )
        fs = (
            1000.0 / time_delta
            if time_unit.lower() == "msec/sample"
            else 1.0 / time_delta
        )
        n_channels = int(header[2].split()[0])

        labels: list[str] = []
        units: list[str] = []
        with Path.open(Path(path), encoding="utf-8", errors="replace") as handle:
            for _ in range(3):
                handle.readline()
            for _ in range(n_channels):
                label_line = handle.readline().rstrip("\n")
                unit_line = handle.readline().rstrip("\n")
                # "Paw - TSD104A - Blood Pressure, DA100C" -> "Paw"
                labels.append(label_line.split(" - ")[0].strip())
                units.append(unit_line.strip())
            column_header = [
                name.strip() for name in handle.readline().rstrip("\n").split("\t")
            ]
        skiprows = 3 + 2 * n_channels + 2
        decimal = "."
        first_column = column_header[0] if column_header else ""
        has_time_column = bool(first_column) and not first_column.upper().startswith(
            "CH"
        )
        first_channel_column = 1 if has_time_column else 0
    else:
        fs = float(header[4].split()[2])
        n_channels = len(header[5].split())
        column_header = labels = [
            name.strip() for name in header[5].split()
        ]  # first column is time
        units = [name.strip() for name in header[6].split()]
        decimal = ","
        skiprows = 7
        first_channel_column = 0
        has_time_column = False
        first_column = ""

    dataframe = pd.read_csv(
        path,
        sep="\t",
        skiprows=skiprows,
        names=labels,
        usecols=range(first_channel_column, first_channel_column + n_channels),
        engine="c",
        decimal=decimal,
    )
    array = dataframe.to_numpy(dtype=float).T  # channel-major (n_channels, n_samples)
    metadata = {
        "fs": fs,
        "labels": labels,
        "units": units,
        "file_name": Path(path).name,
        "file_dir": str(Path(path).parent),
        "file_extension": "txt",
        "recording_name": recording_name,
    }
    if has_time_column:
        metadata["skipped_time_column"] = first_column
    return {"array": array, "dataframe": dataframe, "metadata": metadata}


def _load_poly5(file_path: str) -> dict[str, Any]:
    """Load a .Poly5 file and return the data as a pandas DataFrame.

    This function loads a .Poly5 file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the sampling rate,
    loaded channels, and units.

    Args:
        file_path (str): Path to the file to be loaded.

    Returns:
        dict:
            - array (np.ndarray): Numpy array of the loaded data.
            - dataframe (pandas.DataFrame): Pandas DataFrame of the loaded data.
            - metadata (dict): Metadata of the loaded data.
    """
    from . import _poly5_reader

    poly5_data = _poly5_reader()(file_path)
    n_samples = poly5_data.num_samples
    loaded_data = poly5_data.samples[:, :n_samples]
    metadata = {}
    metadata["fs"] = poly5_data.sample_rate
    metadata["labels"] = list(poly5_data.ch_names)
    metadata["units"] = list(poly5_data.ch_unit_names)
    array = np.asarray(loaded_data)
    dataframe = pd.DataFrame(array.T, columns=metadata["labels"])

    return {"array": array, "dataframe": dataframe, "metadata": metadata}


def _load_mat(file_path: str, key_name: str | None = None) -> dict[str, Any]:
    """Load a .mat file and return the data as a pandas DataFrame.

    This function loads a .mat file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the sampling rate,
    loaded channels, and units.

    Args:
        file_path (str): Path to the file to be loaded.
        key_name (str): Key name for .mat files.

    Returns:
        dict:
            - array (np.ndarray): Numpy array of the loaded data.
            - dataframe (pandas.DataFrame): Pandas DataFrame of the loaded data.
            - metadata (dict): Metadata of the loaded data.

    Raises:
        TypeError: If no key_name is provided.
    """
    sio = _sio()
    mat_dict = sio.loadmat(file_path, mdict=None, appendmat=False)
    array = np.array([])
    dataframe = pd.DataFrame()

    if isinstance(key_name, str):
        array = mat_dict[key_name]
        if array.shape[0] > array.shape[1]:
            array = array.T  # (n_samples, n_channels) -> channel-major
        dataframe = pd.DataFrame(array.T)

    else:
        msg = "No key_name provided."
        raise TypeError(msg)

    return {"array": array, "dataframe": dataframe, "metadata": {}}


def _load_csv(
    file_path: str,
    force_col_reading: bool,  # verbose: bool = True
) -> dict[str, Any]:
    """Load a .csv file and return the data as a pandas DataFrame.

    This function loads a .csv file and returns the data as a pandas
    DataFrame. The function also returns metadata such as the loaded channels.

    Args:
        file_path (str): Path to the file to be loaded.
        force_col_reading (bool): Force column reading for row based .csv
            files.

    Returns:
        dict:
            - array (np.ndarray): Numpy array of the loaded data.
            - dataframe (pandas.DataFrame): Pandas DataFrame of the loaded data.
            - metadata (dict): Metadata of the loaded data.

    Raises:
        UserWarning: If the .csv is row based and force_col_reading is not
            True.
    """
    dataframe = pd.DataFrame()

    def _has_header(file_path: str, nrows: int = 20) -> bool:
        dataframe = pd.read_csv(file_path, header=None, nrows=nrows)
        df_header = pd.read_csv(filepath_or_buffer=file_path, nrows=nrows)
        return tuple(dataframe.dtypes) != tuple(df_header.dtypes)

    def _check_one_sample_per_line(file_path: str, nrows: int = 20) -> bool:
        """True when the file has one sample per line (channels in columns).

        A file with one channel per line has far more fields per line than
        lines; a file with one sample per line has far fewer.
        """
        with Path(file_path).open("r", newline="") as f:
            reader = csv.reader(f)
            field_counts = [len(row) for _, row in zip(range(nrows), reader)]
            n_lines = len(field_counts) + sum(1 for _ in f)
        if not field_counts:
            return True
        return max(field_counts) <= n_lines

    one_sample_per_line = _check_one_sample_per_line(file_path, nrows=20)
    if not one_sample_per_line and not force_col_reading:
        msg = (
            "The .csv has one channel per line, which is slow to read. "
            "Pass force_col_reading=True to read it anyway."
        )
        raise ValueError(msg)

    metadata = {}

    if one_sample_per_line and _has_header(file_path):
        dataframe = pd.read_csv(file_path)
        metadata["labels"] = list(dataframe.columns)
    elif one_sample_per_line:
        dataframe = pd.read_csv(file_path, header=None)
    else:
        # One channel per line (force_col_reading=True): turn it into one
        # column per channel, like the other readers' dataframes.
        dataframe = pd.read_csv(file_path, header=None).T

    array = dataframe.to_numpy().T  # channel-major (n_channels, n_samples)
    return {"array": array, "dataframe": dataframe, "metadata": metadata}


def _load_adicht(
    file_path: str,
    record_index: int,
    channel_indexes: list[int] | None = None,
    resample_channels: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Load a .adicht file and return the data as a pandas DataFrame.

    This function loads a .adicht file and returns the data as a pandas
    DataFrame.

    Args:
        file_path (str): Path to the file to be loaded.
        record_index (int): The record index to extract data from.
        channel_indexes (list[int], optional): List of channel indices to
            extract.
        resample_channels (dict[int, int], optional): Map of channel_idx to
            target sampling rate.

    Returns:
        dict:
            - array (np.ndarray): Numpy array of the loaded data.
            - dataframe (pandas.DataFrame): Pandas DataFrame of the loaded data.
            - metadata (dict): Metadata of the loaded data, including sampling rate,
                channel indexes, labels, units, and record ID.

    Raises:
        UserWarning: If multiple sampling rates are detected and no
            channel_indexes are provided.

    """
    from . import _adicht_reader

    adi_data = _adicht_reader()(file_path)

    adi_metadata = adi_data.generate_metadata()
    if channel_indexes is None:
        channel_indexes = list(adi_data.channel_map.keys())
    resample = resample_channels or {}
    # Rate of each channel after resampling, in the requested record.
    fs_sel = [
        resample.get(idx, adi_metadata[idx]["fs"][record_index])
        for idx in channel_indexes
    ]
    if len(set(fs_sel)) > 1:
        msg = (
            "Multiple sampling rates detected, which cannot be parsed into "
            "one numpy array. Please specify the channel_indexes to select a subset "
            "of channels with the same sampling rate or resample channels "
            "with the resample_channels argument."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)

        max_fs = max(fs_sel)
        channel_indexes = [
            idx for idx, fs in zip(channel_indexes, fs_sel, strict=True) if fs == max_fs
        ]
    data_df, sampling_frequency = adi_data.extract_data(
        channel_index=channel_indexes,
        record_index=record_index,
        resample_channels=resample_channels,
    )
    metadata = {
        "fs": sampling_frequency,
        "channel_idxs": channel_indexes,
        "labels": adi_data.get_labels(channel_indexes),
        "units": adi_data.get_units(channel_indexes, record_index),
        "record_id": record_index,
    }

    # channel-major (n_channels, n_samples), like the other loaders
    return {"array": data_df.to_numpy().T, "dataframe": data_df, "metadata": metadata}


def _load_npy(file_path: str) -> dict[str, Any]:
    """This function loads a .npy file and returns the data as a numpy array.

    Args:
        file_path (str): Path to the file to be loaded.
        verbose (bool): Print verbose output.

    Returns:
        tuple:
            - pandas.DataFrame: Pandas DataFrame of the loaded data.
            - dict: Metadata of the loaded data.
    """
    array = np.load(file_path)
    if array.shape[0] > array.shape[1]:
        array = array.T  # (n_samples, n_channels) -> channel-major

    dataframe = pd.DataFrame(array.T)  # one column per channel, like the other readers

    return {"array": array, "dataframe": dataframe, "metadata": {}}


def _sio() -> Any:
    """Import scipy.io and raise an error if not installed."""
    try:
        import scipy.io as sio
    except ImportError as e:
        from m3resp.core.exceptions import OptionalDependencyError

        msg = (
            "scipy is required for loading .mat files. "
            "Please install scipy and try again."
        )
        raise OptionalDependencyError(msg) from e
    return sio
