# How to cut a session into sequences

This guide cuts the recordings of one session into named parts, for example one part for each PEEP step of a PEEP trial, and analyses each part on its own.

A {term}`sequence` is a named time window of the recordings on the shared clock. `session.cut_sequence(sequence)` gives a new session with the recordings cut to the window. The session itself stays whole, so you can cut it into as many sequences as you need. See {doc}`../concepts/slicing` for the rules of every cut.

## Put the recordings on one clock

Load the recordings and give each one its {term}`start time` (see {doc}`synchronize-recordings`). A sequence stores these start times, so it is complete without the session.

```python
from m3resp import M3Session

session = M3Session()
session.load_eit("peep_trial.bin", vendor="draeger")
session.load_ventilator("peep_trial.bin", source="eit")
session.skip_synchronization()
```

Here the ventilator data comes from the EIT file, so both recordings have one clock. The first EIT frame is at 0 s on the shared clock.

## Make one sequence for each part

Give each sequence a name and its window as (start, end) in seconds on the shared clock. A window keeps the samples from the start up to the sample before the end, so neighbouring windows share no sample.

```python
from m3resp import RecordingSequence

peep_steps = (20, 18, 16, 14, 12, 10, 8, 6, 4, 2)
sequences = [
    RecordingSequence.from_session(
        session, f"PEEP {peep}", [(30.0 * index, 30.0 * (index + 1))]
    )
    for index, peep in enumerate(peep_steps)
]
```

`from_session` copies the start times and the synchronization methods of the session, and takes every loaded modality. Give `modalities=["eit"]` to cut only some of them.

## Save and read the sequences

Save the sequences to one YAML or JSON file, and read them back later or in another script:

```python
from m3resp.synchronization import read_sequences, save_sequences

save_sequences(sequences, "peep_trial.sequences.yaml")
sequences = read_sequences("peep_trial.sequences.yaml")  # a dict by name
```

The file holds, for each sequence, its name, windows, modalities, clock, start times and synchronization methods:

```yaml
sequences:
- name: PEEP 20
  windows:
  - [0.0, 30.0]
  modalities: [eit, ventilator]
  clock: shared
  start_times: {}
  sync_methods: {eit: none}
```

## Analyse each sequence

`cut_sequence` gives a new session for each sequence. Run the processing on the new session:

```python
for name, sequence in sequences.items():
    part = session.cut_sequence(sequence)
    part.preprocess_eit(filter_mode="lowpass")
    tiv = part.interval_data.for_name("continuous_tivs")[0]
    print(name, len(tiv.values), "breaths")
```

The new session has the loaders and the changed default settings of the session, and none of its results. `part.parameters["sequence"]` holds the sequence.

The example `examples/peep_trial_sequences/peep_trial_sequences.py` does this for a synthetic PEEP trial. For each PEEP step it finds the TIV and the pixel TIV, and the tidal volume, the driving pressure and the compliance from the ventilator data. Part of its output:

```text
 sequence breaths      TIV Pdrive     VT     C C ventral C dorsal
  PEEP 20       6   1728.4   10.0    346  34.6      0.27     0.38
  PEEP 12       6   2147.6   10.0    430  43.0      0.39     0.42
   PEEP 2       6   1351.9   10.0    270  27.0      0.34     0.17
```

## Use a sequence in a workflow

`sync.read_sequence` reads one sequence from a file. The load steps take it as their `sequence` input: each recording takes the start time from the sequence and keeps only its window.

```yaml
steps:
  - uses: sync.read_sequence
    with: { file_path: peep_trial.sequences.yaml, name: PEEP 12 }
  - uses: eit.load
    with: { file_path: "@eit_file", vendor: draeger }
  - uses: ventilator.load
    with: { file_path: "@eit_file", source: eit }
  - uses: eit.global_impedance
    in: { signal: raw_eit }
```

The sequence holds the start times, so the workflow needs no synchronization step. A workflow runs one sequence; run it once for each name to analyse all of them. Load the EIT or EMG file before the ventilator data that comes from that file.

## Limits

- A sequence can store several windows, but a cut takes one window. For a part made of several windows, make one sequence for each window.
- The new session holds a copy of each chosen recording while it cuts it. For long EIT recordings, cut the sequences one after the other and keep only the results you need.
- Ventilator data from the EIT or EMG file is cut with that file, so a sequence with `"ventilator"` also needs `"eit"` or `"emg"` for such data.
