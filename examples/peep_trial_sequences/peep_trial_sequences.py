"""Cut one PEEP trial into sequences and analyse each PEEP step on its own.

The recording is a synthetic decremental PEEP trial: ten PEEP steps from 20
to 2 cmH2O, 30 s each, with a driving pressure of 10 cmH2O and a breath every
4 s. After the trial, the PEEP is set back to 12 cmH2O for 30 s. The EIT file also holds the airway pressure, flow and volume of the
ventilator, as a Draeger file does. In the synthetic lung the ventral pixels
move less air at a high PEEP (overdistension), and the dorsal pixels open
only above a PEEP that rises with their depth (collapse).

The script:

1. loads the EIT and the ventilator data of the file into one session,
2. makes one sequence for each PEEP step and saves the ten sequences to a
   YAML file,
3. cuts the session into ten parts, one for each sequence; the parts stay
   in the session (``session.parts``),
4. finds the TIV of each breath and the pixel TIV in each part, and the
   tidal volume and the driving pressure from the ventilator data,
5. prints the respiratory system compliance (tidal volume / driving
   pressure) and the mean pixel compliance of the ventral and dorsal halves
   of the lung for each PEEP step,
6. analyses the two periods with PEEP 12 (in the trial and after it) as one
   sequence with two windows: each window is processed on its own, and the
   breaths of both windows are joined into one part,
7. exports the session with all its parts to one folder, and writes one
   table with the TIV of every breath of every part.

Run it from the root of the repository:

    python examples/peep_trial_sequences/peep_trial_sequences.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

from m3resp import M3Session, RecordingSequence
from m3resp.data import Signal
from m3resp.eit.io import EITFileData
from m3resp.processing.ventilator import estimate_peep
from m3resp.synchronization import read_sequences, save_sequences

PEEP_STEPS = (20, 18, 16, 14, 12, 10, 8, 6, 4, 2)  # cmH2O
#: The PEEP after the trial, in cmH2O.
FINAL_PEEP = 12
STEP_SECONDS = 30.0
SAMPLE_FREQUENCY = 20.0  # Hz
BREATH_SECONDS = 4.0
DRIVING_PRESSURE = 10.0  # cmH2O
#: The Draeger clock gives the time of day; the trial starts at 10:00.
FIRST_TIME = 10 * 3600.0


def synthetic_peep_trial(path: str | os.PathLike[str], **options) -> EITFileData:
    """Make the EIT file data of the synthetic PEEP trial.

    Used as the EIT loader of the session (``M3Session(eit_loader=...)``),
    in place of a file reader.

    Args:
        path (str | os.PathLike[str]): The name of the file; it is only
            stored.
        **options: Loader options; not used.

    Returns:
        EITFileData: Pixel impedance (frames x 32 x 32) and the airway
            pressure (cmH2O), flow (L/min) and volume (mL).
    """

    n_step = int(STEP_SECONDS * SAMPLE_FREQUENCY)
    levels = (*PEEP_STEPS, FINAL_PEEP)
    seconds = np.arange(n_step * len(levels)) / SAMPLE_FREQUENCY
    peep = np.repeat(np.asarray(levels, dtype=float), n_step)[:, None, None]
    # 0 to 1 during each breath: the part of the tidal volume taken in.
    breath = (1 - np.cos(2 * np.pi * seconds / BREATH_SECONDS)) / 2

    rows, columns = np.mgrid[0:32, 0:32]
    lung = ((columns - 15.5) / 14) ** 2 + ((rows - 15.5) / 12) ** 2 < 1
    depth = rows / 31  # 0 ventral, 1 dorsal
    ventral_part = (1 - depth) * np.clip(1 - (peep - 6) / 20, 0.2, 1)
    dorsal_part = depth / (1 + np.exp(-(peep - 6 - 4 * depth) / 1.5))
    # Air taken in by each pixel for each cmH2O of driving pressure.
    pixel_weight = lung * (ventral_part + dorsal_part)

    pixel_impedance = (
        pixel_weight * breath[:, None, None] * DRIVING_PRESSURE * 0.5
        + lung * peep * 2.0
    )
    volume = 0.1 * pixel_weight.sum(axis=(1, 2)) * DRIVING_PRESSURE * breath
    pressure = peep[:, 0, 0] + DRIVING_PRESSURE * breath
    flow = np.gradient(volume, 1 / SAMPLE_FREQUENCY) * 60 / 1000

    time = FIRST_TIME + seconds

    def waveform(values: np.ndarray, name: str, unit: str) -> Signal:
        return Signal(
            values=values,
            time=time,
            sample_frequency=SAMPLE_FREQUENCY,
            unit=unit,
            name=name,
            modality="eit",
            source="draeger",
        )

    return EITFileData(
        vendor="draeger",
        paths=(Path(path),),
        sample_frequency=SAMPLE_FREQUENCY,
        pixel_impedance=Signal(
            values=pixel_impedance,
            time=time,
            sample_frequency=SAMPLE_FREQUENCY,
            name="raw",
            modality="eit",
            channel="pixel_impedance",
            processing_state="raw",
            source="draeger",
        ),
        signals={
            "airway pressure": waveform(pressure, "airway pressure", "cmH2O"),
            "flow": waveform(flow, "flow", "L/min"),
            "volume": waveform(volume, "volume", "mL"),
        },
    )


def analyse_step(part: M3Session) -> dict[str, float]:
    """Analyse one PEEP step: TIV, tidal volume, driving pressure, compliance.

    Args:
        part (M3Session): The session of one sequence.

    Returns:
        dict[str, float]: The number of EIT breaths, the mean TIV (AU), the
            PEEP, tidal volume (mL), driving pressure (cmH2O) and compliance
            (mL/cmH2O) from the ventilator data, and the mean pixel
            compliance (AU/cmH2O) of the ventral and dorsal halves of the
            lung.
    """

    part.preprocess_eit(filter_mode="lowpass", compute_rates=False)
    tiv = np.asarray(part.interval_data.for_name("continuous_tivs")[0].values)
    pixel_tiv = np.asarray(part.interval_data.for_name("pixel_tivs")[0].values)

    if part.ventilator is None:
        raise ValueError("The PEEP step requires ventilator waveforms.")
    data = part.ventilator.data
    labels = list(data["metadata"]["labels"])
    pressure = np.asarray(data["array"][labels.index("airway pressure")])
    volume = np.asarray(data["array"][labels.index("volume")])
    times = np.asarray(data["time"])
    peak_times = [breath.extremum_time for breath in part.detect_ventilator_breaths()]
    peaks = np.searchsorted(times, peak_times)
    peep = estimate_peep(pressure, volume)
    driving_pressure = float(np.mean(pressure[peaks])) - peep
    tidal_volume = float(np.mean(volume[peaks]) - np.min(volume))

    pixel_compliance = np.nanmean(pixel_tiv, axis=0) / driving_pressure
    ventral, dorsal = np.array_split(pixel_compliance, 2, axis=0)
    return {
        "eit_breaths": float(len(tiv)),
        "mean_tiv": float(np.nanmean(tiv)),
        "peep": peep,
        "tidal_volume": tidal_volume,
        "driving_pressure": driving_pressure,
        "compliance": tidal_volume / driving_pressure,
        "ventral_pixel_compliance": float(np.nanmean(ventral[ventral > 0])),
        "dorsal_pixel_compliance": float(np.nanmean(dorsal[dorsal > 0])),
    }


def analyse_windows(session: M3Session, sequence: RecordingSequence) -> dict:
    """Analyse a sequence with several windows: each window on its own, then joined.

    Args:
        session (M3Session): The whole session.
        sequence (RecordingSequence): The sequence, with one or more windows.

    Returns:
        dict: The name of the sequence, the number of EIT breaths and the
            mean TIV (AU) over all breaths of all windows, and the number of
            breaths and the mean TIV of each window.
    """

    windows = session.cut_windows(sequence)
    for part in windows:
        part.preprocess_eit(filter_mode="lowpass", compute_rates=False)
    joined = session.join_windows(windows)
    tiv = joined.interval_data.for_name("continuous_tivs")[0]
    per_window = [
        np.asarray(part.interval_data.for_name("continuous_tivs")[0].values)
        for part in windows
    ]
    return {
        "sequence": sequence.name,
        "eit_breaths": len(tiv),
        "mean_tiv": float(np.nanmean(np.asarray(tiv.values))),
        "window_breaths": tiv.metadata["window_lengths"],
        "window_mean_tiv": [float(np.nanmean(values)) for values in per_window],
    }


def main(output_dir: str | os.PathLike[str] | None = None) -> list[dict]:
    """Cut the PEEP trial into sequences and analyse each sequence.

    Args:
        output_dir (str | os.PathLike[str] | None): Folder for the sequence
            file, the export (folder ``results``) and the TIV table
            (``tiv_per_breath.csv``). None uses a new temporary folder.

    Returns:
        list[dict]: One row for each sequence, in the order of the file: the
            results of `analyse_step` for each PEEP step of the trial, then
            the results of `analyse_windows` for the sequence with the two
            PEEP 12 periods.
    """

    folder = Path(output_dir or tempfile.mkdtemp(prefix="m3resp_sequences_"))
    folder.mkdir(parents=True, exist_ok=True)

    # 1. One session with the EIT and the ventilator data of the file.
    session = M3Session(eit_loader=synthetic_peep_trial)
    session.load_eit("peep_trial.bin", loader="custom")
    session.load_ventilator("peep_trial.bin", source="eit")
    # The ventilator data is in the EIT file, so both have one clock.
    session.skip_synchronization()

    # 2. One sequence for each PEEP step, on the shared clock. The EIT start
    # time is 0 s, so the trial runs from 0 s to 300 s on the shared clock,
    # and the PEEP is 12 cmH2O again from 300 s to 330 s.
    sequences = [
        RecordingSequence.from_session(
            session,
            f"PEEP {peep}",
            [(index * STEP_SECONDS, (index + 1) * STEP_SECONDS)],
        )
        for index, peep in enumerate(PEEP_STEPS)
    ]
    # 6. One sequence with both PEEP 12 periods: two windows.
    trial_step = PEEP_STEPS.index(FINAL_PEEP)
    after_trial = len(PEEP_STEPS)
    sequences.append(
        RecordingSequence.from_session(
            session,
            f"PEEP {FINAL_PEEP}, in and after the trial",
            [
                (trial_step * STEP_SECONDS, (trial_step + 1) * STEP_SECONDS),
                (after_trial * STEP_SECONDS, (after_trial + 1) * STEP_SECONDS),
            ],
        )
    )
    path = save_sequences(sequences, folder / "peep_trial.sequences.yaml")

    # 3 and 4. A part of the session for each sequence, in session.parts;
    # the recordings of the session stay whole.
    results: list[dict] = []
    for sequence in read_sequences(path).values():
        if len(sequence.windows) > 1:
            results.append(analyse_windows(session, sequence))
            continue
        part = session.cut_sequence(sequence)
        results.append({"sequence": sequence.name, **analyse_step(part)})

    # 7. One export for the session and its parts (results/sequences/<name>/),
    # and one table with the TIV of every breath of every part.
    session.export_summary(folder / "results")
    session.sequence_table("continuous_tivs").to_csv(
        folder / "tiv_per_breath.csv", index=False
    )
    return results


if __name__ == "__main__":
    *rows, repeated = main()
    print(
        f"{'sequence':>9} {'breaths':>7} {'TIV':>8} {'Pdrive':>6} {'VT':>6} "
        f"{'C':>5} {'C ventral':>9} {'C dorsal':>8}"
    )
    for row in rows:
        print(
            f"{row['sequence']:>9} {row['eit_breaths']:7.0f} "
            f"{row['mean_tiv']:8.1f} {row['driving_pressure']:6.1f} "
            f"{row['tidal_volume']:6.0f} {row['compliance']:5.1f} "
            f"{row['ventral_pixel_compliance']:9.2f} "
            f"{row['dorsal_pixel_compliance']:8.2f}"
        )
    best = max(rows, key=lambda row: row["compliance"])
    print(f"Highest compliance at {best['sequence']} cmH2O.")
    window_text = ", ".join(
        f"window {number}: {breaths} breaths, TIV {tiv:.1f}"
        for number, (breaths, tiv) in enumerate(
            zip(repeated["window_breaths"], repeated["window_mean_tiv"], strict=True),
            start=1,
        )
    )
    print(
        f"{repeated['sequence']}: {repeated['eit_breaths']} breaths, "
        f"mean TIV {repeated['mean_tiv']:.1f} ({window_text})."
    )
