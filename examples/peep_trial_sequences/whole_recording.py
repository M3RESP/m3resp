"""Filter sections, detect breaths once, then compare PEEP levels.

Run from the repository root with
``python examples/peep_trial_sequences/whole_recording.py``.
The synthetic trial has no cardiac component. A fourth-order 1 Hz low-pass
filter runs separately on each 30 s plateau. The comparison groups both
PEEP 12 plateaus together.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from peep_trial_sequences import (
    FINAL_PEEP,
    FIRST_TIME,
    PEEP_STEPS,
    STEP_SECONDS,
    synthetic_peep_trial,
)

from m3resp import RecordingSequence
from m3resp.eit.processing import (
    find_breaths,
    global_impedance,
    tidal_impedance_variation,
)
from m3resp.processing.filters import butterworth_filter
from m3resp.synchronization import save_sequences
from m3resp.workflows import run_workflow


def compare(folder: str | os.PathLike[str]) -> pd.DataFrame:
    """Write the selected breaths and return mean values for each PEEP level."""
    root = Path(folder).resolve()
    root.mkdir(exist_ok=True, parents=True)
    sections = []
    levels = (*PEEP_STEPS, FINAL_PEEP)
    for i, level in enumerate(levels):
        start = i * STEP_SECONDS
        sections.append(
            RecordingSequence(
                name=f"plateau {i + 1}",
                windows=((start, start + STEP_SECONDS),),
                modalities=("eit",),
                start_times={"eit": 0.0},
                sync_methods={"eit": "none"},
            )
        )
    conditions = [
        replace(
            sections[i],
            name=f"PEEP {level}",
            windows=tuple(
                part.window
                for part, setting in zip(sections, levels, strict=True)
                if setting == level
            ),
        )
        for i, level in enumerate(PEEP_STEPS)
    ]
    spec = yaml.safe_load(
        Path(__file__).with_suffix(".yaml").read_text(encoding="utf-8")
    )
    spec["inputs"] = {
        "recording": str(root / "synthetic.bin"),
        "sections_file": str(save_sequences(sections, root / "plateaus.yaml")),
        "conditions_file": str(save_sequences(conditions, root / "conditions.yaml")),
    }
    run = run_workflow(spec, eit_loader=synthetic_peep_trial)
    run.session.export_summary(root / "results")
    table = run.outputs["table"].copy()
    recording = run.session.eit
    if recording is None:
        raise ValueError("The workflow needs the original EIT recording.")
    pixels = recording.pixel_impedance
    pressure = recording.signals["airway pressure"].values
    volume = recording.signals["volume"].values
    # The pressure and volume in this trial have the same times as the EIT frames.
    bounds = np.searchsorted(pixels.time, table[["start_time", "end_time"]].to_numpy())
    table["VT_mL"] = [np.ptp(volume[a:b]) for a, b in bounds]
    table["driving_pressure_cmH2O"] = [np.ptp(pressure[a:b]) for a, b in bounds]
    table["compliance_mL_per_cmH2O"] = table["VT_mL"] / table["driving_pressure_cmH2O"]
    table.to_csv(root / "breaths.csv", index=False)

    # Calculate the same quantities directly on each complete breath.
    filtered = np.empty_like(pixels.values)
    for part in sections:
        a, b = np.searchsorted(pixels.time, FIRST_TIME + np.asarray(part.window))
        filtered[a:b] = butterworth_filter(
            pixels.values[a:b],
            sample_frequency=pixels.sample_frequency,
            filter_type="lowpass",
            cutoff_frequency=1.0,
            order=4,
        )
    np.testing.assert_array_equal(run.outputs["filtered_eit"].values, filtered)
    waveform = global_impedance(replace(pixels, values=filtered))
    breaths = find_breaths(waveform)
    tiv = tidal_impedance_variation(waveform, breaths=breaths)
    columns = ["value", "VT_mL", "driving_pressure_cmH2O", "compliance_mL_per_cmH2O"]
    for condition in conditions:
        expected = []
        for breath, value in zip(breaths, np.asarray(tiv.values), strict=True):
            if any(
                FIRST_TIME + start <= breath.start_time
                and breath.end_time <= FIRST_TIME + end
                for start, end in condition.windows
            ):
                keep = (pixels.time >= breath.start_time) & (
                    pixels.time < breath.end_time
                )
                vt, dp = np.ptp(volume[keep]), np.ptp(pressure[keep])
                expected.append([value, vt, dp, vt / dp])
        np.testing.assert_allclose(
            table.loc[table.sequence == condition.name, columns], expected
        )
    return table.groupby("sequence", sort=False)[columns].mean()


if __name__ == "__main__":
    destination = Path(tempfile.mkdtemp(prefix="peep_whole_"))
    print(compare(destination))
    print("Saved results in", destination)
