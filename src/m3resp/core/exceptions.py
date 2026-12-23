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


class InvalidPathError(M3RespError, ValueError):
    """Raised when a text cannot be the name of a file or folder."""


class WorkflowError(M3RespError):
    """Base exception for declarative workflow errors."""


class UnknownStepError(WorkflowError):
    """Raised when a spec references a step name that is not registered."""


class WorkflowSpecError(WorkflowError):
    """Raised when a workflow spec is malformed or fails static validation."""


class WorkflowEditError(WorkflowError):
    """Raised when a change of a workflow graph cannot be made.

    Args:
        message (str): Why the change cannot be made.
        step_id (str | None): The step that stands in the way, or None.
    """

    def __init__(self, message: str, *, step_id: str | None = None) -> None:
        self.step_id = step_id
        super().__init__(message)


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


class UnsynchronizedDataWarning(UserWarning):
    """Warned when a step compares recordings that were never placed on a
    shared clock.

    Filter it with ``warnings.simplefilter("ignore", UnsynchronizedDataWarning)``
    - or better, call ``M3Session.synchronize_raw_modalities`` or
    ``M3Session.skip_synchronization``.
    """


class MutuallyExclusiveArgsError(M3RespError):
    """Raised when mutually exclusive arguments are both set."""
