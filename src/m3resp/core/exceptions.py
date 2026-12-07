"""M3Resp-specific exceptions."""


class M3RespError(Exception):
    """Base exception for M3Resp errors."""


class OptionalDependencyError(M3RespError, ImportError):
    """Raised when an optional modality package is not installed."""


class InvalidM3respModuleError(M3RespError, ImportError):
    """Raised when a module or class cannot be imported from m3resp."""


class MissingModalityDataError(M3RespError):
    """Raised when a workflow step needs missing modality data."""


class VariantAlreadyExistsError(M3RespError):
    """Raised when a preprocessing variant would silently overwrite an existing one."""


class UnsupportedWorkflowError(M3RespError):
    """Raised when an adapter cannot infer the requested workflow operation."""


class UnresolvedChannelError(M3RespError, LookupError):
    """Raised when a requested channel is not present in a recording, or when
    it cannot be worked out which channel is meant.

    Distinct from `MissingModalityDataError`: the modality was loaded, but the
    recording does not carry that particular channel - a ventilator export
    without an esophageal pressure, or one whose vendor naming is not yet
    registered.
    """


class WorkflowError(M3RespError):
    """Base exception for declarative workflow errors."""


class UnknownStepError(WorkflowError):
    """Raised when a spec references a step name that is not registered."""


class WorkflowSpecError(WorkflowError):
    """Raised when a workflow spec is malformed or fails static validation."""


class StepMetadataError(WorkflowError):
    """Raised when a step's registered GUI/discovery metadata is inconsistent."""


class UnknownPresetError(WorkflowError):
    """Raised when ``M3Session.run_preset`` references an unregistered name."""


class DataModelValidationError(M3RespError):
    """Raised by ``export_store`` when the data model store fails its checks,
    so nothing is written. ``problems`` lists every problem found, in the
    words of ``validate_store``.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        count = len(self.problems)
        noun = "problem" if count == 1 else "problems"
        listed = "\n".join(f"  - {problem}" for problem in self.problems)
        super().__init__(
            f"The data model store has {count} {noun}, so nothing was written:\n"
            f"{listed}\n"
            "Fix them, or pass validate=False to export_store to save anyway."
        )


class M3RespWarning(UserWarning):
    """Base class of every m3resp warning.

    A warning means that the step ran and gave a result, but the result
    needs a check. Turn off all m3resp warnings with
    ``warnings.filterwarnings("ignore", category=M3RespWarning)``, or one
    kind with its own class. In a workflow run, the step record keeps every
    warning, also one that the filter hides.
    """


class DataWarning(M3RespWarning):
    """Something in the input data is unusual: a device file, the time axis,
    missing values, or data outside the requested time.

    Check the recording before you trust the result.
    """


class ProcessingWarning(M3RespWarning):
    """A method gave a result that needs a check: a filter setting, too little
    data, a rate outside its range, breaths left out, or unusual pixel values.
    """


class OldNameWarning(M3RespWarning, FutureWarning):
    """An old name or an old form of a value is used. It works now, but a
    later version can stop reading it.

    Use the new name that the message gives.
    """


class DeviceFileWarning(DataWarning):
    """A device file holds something unusual, for example fewer frames than
    requested, unknown marker values, or columns with unknown names.

    The reader continues; the message says what it did with these values.
    """


class TimingErrorWarning(DeviceFileWarning):
    """Frames of a Draeger file have a timing error. Their times are stored
    as events, so you can find and leave out these frames.
    """


class TimeAxisWarning(DataWarning):
    """The time axis has gaps or uneven steps.

    Filters and rate estimates treat the samples as evenly spaced, so the
    result near these places can be wrong. Cut the recording around them.
    """


class MissingValueWarning(DataWarning):
    """The input has missing values (NaN or Inf), and the result is NaN where
    they are, for example a pixel, a breath or a peak.
    """


class OutsideDataWarning(DataWarning):
    """Breaths or time points lie partly outside the data, and their values
    are NaN.
    """


class UnsynchronizedDataWarning(DataWarning):
    """A step compares recordings that are not on one shared clock.

    Call ``M3Session.synchronize_raw_modalities``, or
    ``M3Session.skip_synchronization`` if the recordings started at the same
    moment.
    """


class QuantityWarning(DataWarning):
    """A step input holds another physical quantity than the step needs, for
    example an impedance signal at an input for pressure data.

    The step runs, but its method may not fit the data. Check that the right
    signal is connected. ``m3resp.data.categories`` holds the category tree.
    """


class FilterSettingWarning(ProcessingWarning):
    """A filter setting is outside its safe range, for example a high
    Butterworth order or a notch filter above the Nyquist frequency.

    The message says what the filter did. Check the filtered signal.
    """


class ShortDataWarning(ProcessingWarning):
    """The data is too short, or has too few breaths, for the method. The
    method shortens a window or gives NaN.
    """


class RateRangeWarning(ProcessingWarning):
    """A breathing or heart rate is outside its expected range. Check that
    the rate is in Hz and that it fits the recording.
    """


class RateRangeEdgeWarning(RateRangeWarning):
    """The highest power of a rate spectrum is at the edge of the rate range,
    so the rate is probably wrong. Check the data or widen the range.
    """


class BreathWarning(ProcessingWarning):
    """Breath detection found no breaths, or left breaths or pixels out. The
    message gives the number and the reason.
    """


class PixelMapWarning(ProcessingWarning):
    """A pixel map or mask has unusual values: negative values, zeros turned
    into NaN, a division by 0, or a normalization by a negative number.
    """


class UnfinishedMethodWarning(ProcessingWarning):
    """A part of the method is unfinished, so its result can change in a
    later version.
    """


class MutuallyExclusiveArgsError(M3RespError):
    """Raised when mutually exclusive arguments are both set."""
