"""Ready-made workflow files that the interface offers as a start.

Each file holds the steps of a full analysis and the links between them:
``eit`` for EIT, ``emg`` for EMG and ventilator, ``multimodal`` for EIT, EMG
and ventilator together. The paths of the recordings are empty. Channel
numbers are left out, so each step finds the channels from the channel
labels of the file. The clock offsets of the multimodal workflow are 0.0 s
until the user gives them.
"""

from __future__ import annotations

from pathlib import Path

TEMPLATE_DIR = Path(__file__).parent
TEMPLATE_SUFFIX = ".workflow.yaml"


def template_files() -> dict[str, Path]:
    """Return the ready-made workflow files by name.

    Returns:
        dict[str, Path]: The name of each file without ``.workflow.yaml``
        (for example ``"eit"``) and its full path, sorted by name.
    """

    return {
        path.name.removesuffix(TEMPLATE_SUFFIX): path
        for path in sorted(TEMPLATE_DIR.glob(f"*{TEMPLATE_SUFFIX}"))
    }
