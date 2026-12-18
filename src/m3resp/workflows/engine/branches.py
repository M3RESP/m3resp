"""Execute the calculations that use each selected time window."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from m3resp.core.exceptions import WorkflowSpecError
from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.synchronization.sequences import RecordingSequence
from m3resp.synchronization.window_join import join_window_sessions, join_window_values
from m3resp.workflows.compiler import CompiledStep, CompiledWorkflow
from m3resp.workflows.context import SESSION_KEY, WorkflowContext
from m3resp.workflows.lifecycle import WorkflowStatus
from m3resp.workflows.session_deps import Scope, sequence_scopes
from m3resp.workflows.spec import WorkflowSpec

from .execution import (
    _drop_unwritten_recordings,
    _execute_step,
    _new_results,
    _result_counts,
    _RunState,
    _warn_short_windows,
)


def _shared_array(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view


def _copy_for_window(session: M3Session) -> M3Session:
    """Copy the clock and mutable results. Give large signals read-only views."""
    memo: dict[int, Any] = {id(session.parts): {}}
    if session.datamodel is not None:
        memo[id(session.datamodel)] = None
    signals = list(session.signals)
    if session.eit is not None:
        signals.extend([session.eit.pixel_impedance, *session.eit.signals.values()])
    for signal in signals:
        for array in (signal.time, signal.values):
            memo[id(array)] = _shared_array(array)
    for recording in (session.emg, *session.ventilators.values()):
        if recording is None:
            continue
        for array in (
            (recording.raw, *recording.data.values())
            if isinstance(recording.data, dict)
            else (recording.raw,)
        ):
            if isinstance(array, np.ndarray):
                memo[id(array)] = _shared_array(array)
    return copy.deepcopy(session, memo)


@dataclass(eq=False)
class _Window:
    ctx: WorkflowContext
    path: tuple[str, ...] = ()
    number: int | None = None
    counts: dict[str, int] = field(default_factory=dict)
    events: dict[str, Any] = field(default_factory=dict)
    outputs: set[str] = field(default_factory=set)
    finished: bool = False
    parent: _Window | None = None

    def results(self) -> M3Session:
        return _new_results(self.ctx.session, self.counts, self.events)


@dataclass
class _Selection:
    """One named sequence in its parent's session."""

    parent: _Window
    sequence: RecordingSequence
    key: str
    name: str
    windows: list[_Window]
    single: bool
    published: bool = False

    def publish(
        self, steps: Sequence[CompiledStep], *, cancelled: bool = False
    ) -> None:
        windows = [w for w in self.windows if w.finished or not cancelled]
        if not windows or (not self.single and len(windows) != len(self.windows)):
            return
        session = self.parent.ctx.session
        for key in sorted(windows[0].outputs):
            values = [w.ctx.get(key) for w in windows]
            result = (
                join_window_values(values, list(range(1, len(values) + 1)))
                if windows[0].number
                else values[0]
            )
            if self.single:
                self.parent.ctx.set(key, result)
            else:
                self.parent.ctx.values.setdefault(key, {})[self.sequence.name] = result
            self.parent.outputs.add(key)
        if self.single:
            if not self.published:
                join_window_sessions([w.results() for w in windows], into=session)
        else:
            if windows[0].number:
                part = join_window_sessions([w.results() for w in windows])
                part.clock.start_times.update(windows[0].ctx.session.clock.start_times)
                part.clock.sync_methods.update(
                    windows[0].ctx.session.clock.sync_methods
                )
                part.processing_history.steps[:0] = session.processing_history.steps[
                    : windows[0].counts["processing_history"]
                ]
                part.provenance[:0] = session.provenance[
                    : windows[0].counts["provenance"]
                ]
                for w in windows:
                    part.parts.update(w.ctx.session.parts)
            else:
                w = windows[0]
                part = w.results()
                part.provenance = w.ctx.session.provenance
                part.processing_history = w.ctx.session.processing_history
                part.raw = dict(part.raw)
                part.clock = copy.deepcopy(part.clock, {id(w.ctx.session): part})
                _drop_unwritten_recordings(part, steps)
            part.parameters["sequence_set"] = self.key
            part.parameters["sequence"] = replace(
                self.sequence, name=self.name
            ).to_dict()
            if self.published:
                session.parts[self.name] = part
            else:
                session.add_part(part, overwrite=True)
        self.published = True


def _select(
    key: str,
    parents: list[_Window],
    steps: Sequence[CompiledStep],
) -> list[_Selection]:
    """Assign each child to the one parent window that contains it."""
    groups: list[_Selection] = []
    assigned: set[str] = set()
    selections: dict[str, RecordingSequence] = {}
    for parent in parents:
        value = parent.ctx.get(key)
        single = isinstance(value, RecordingSequence)
        selections = {value.name: value} if single else value
        if not isinstance(selections, dict) or not selections:
            raise WorkflowSpecError(f"Expected a nonempty sequence set for '{key}'.")
        for name, sequence in selections.items():
            if not isinstance(sequence, RecordingSequence) or sequence.name != name:
                raise WorkflowSpecError(f"Invalid sequence '{name}' in '{key}'.")
            session = parent.ctx.session
            if parent.parent is not None:
                outer = session.parameters["sequence"]
                if outer["clock"] != sequence.clock:
                    raise WorkflowSpecError(
                        f"Use the same clock for '{name}' and its parent."
                    )
                start, end = outer["windows"][0]
                if not all(start <= a and b <= end for a, b in sequence.windows):
                    continue
                if name in assigned:
                    raise WorkflowSpecError(
                        f"Sequence '{name}' fits several parent windows."
                    )
            assigned.add(name)
            stored = name
            if not single and name in session.parts:
                previous = session.parts[name].parameters.get("sequence_set")
                if previous and previous != key:
                    stored = f"{key}/{name}"
                if stored in session.parts and not session.allow_overwrite:
                    raise WorkflowSpecError(
                        f"The session has parts named {[stored]} already."
                    )
            _warn_short_windows(steps, sequence)
            windows = []
            for n, bounds in enumerate(sequence.windows, 1):
                section = replace(sequence, windows=(bounds,))
                child = _copy_for_window(session)
                child.parameters.pop("sequence_window", None)
                child.parameters["sequence"] = section.to_dict()
                number = n if len(sequence.windows) > 1 else None
                if number:
                    child.parameters["sequence_window"] = {
                        "sequence": name,
                        "window": n,
                        "windows": len(sequence.windows),
                        "start_time": bounds[0],
                        "end_time": bounds[1],
                    }
                ctx = WorkflowContext(
                    session=child,
                    inputs=parent.ctx.inputs,
                    root=parent.ctx.root,
                    values={key: section},
                )
                windows.append(
                    _Window(
                        ctx,
                        parent.path if single else (*parent.path, name),
                        number,
                        _result_counts(child),
                        copy.deepcopy(child.events),
                        parent=parent,
                    )
                )
            groups.append(_Selection(parent, sequence, key, stored, windows, single))
    missing = set(selections) - assigned if parents else set()
    if missing:
        raise WorkflowSpecError(
            f"Sequences {sorted(missing)} must each fit one parent window."
        )
    return groups


def _sequence_value(value: Any) -> bool:
    return (isinstance(value, RecordingSequence) and len(value.windows) > 1) or (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(item, RecordingSequence) for item in value.values())
    )


def execute_branches(
    spec: WorkflowSpec,
    compiled: CompiledWorkflow,
    ctx: WorkflowContext,
    run: _RunState,
) -> tuple[WorkflowStatus, tuple[M3Session, ...], CompiledWorkflow]:
    """Run consecutive steps with the same inputs together for each window."""
    steps = compiled.steps
    root = _Window(ctx)
    groups: dict[Scope, list[_Selection]] = {}
    windows: dict[Scope, list[_Window]] = {(): [root]}
    owners: dict[str, Scope] = {}
    scopes = {step.position: step.scope for step in steps}
    extra: set[str] = set()
    selections = {step.input_bindings.get("sequence") for step in steps}
    exports: list[CompiledStep] = []

    def refresh() -> None:
        nonlocal scopes
        found = {
            key for key in selections if key and _sequence_value(ctx.values.get(key))
        }
        if found - extra:
            extra.update(found)
            scopes, issues = sequence_scopes(spec, extra_sets=tuple(extra))
            for issue in issues:
                if issue.severity == "error":
                    raise WorkflowSpecError(issue.message)

    def visit(step: CompiledStep, window: _Window, scope: Scope) -> None:
        if step.scope != scope:
            step = replace(step, scope=scope)
        local = window.ctx
        for param, key in step.input_bindings.items():
            if key == SESSION_KEY or key in scope:
                continue
            if (
                param == "signals"
                and step.operation_id == "sync.recombine_signal"
                and key in owners
            ):
                pieces = {}
                for group in groups.get(owners[key], []):
                    if group.parent is window:
                        for member in group.windows:
                            label = group.sequence.name
                            if member.number:
                                label = f"{label} [{member.number}]"
                            if label in pieces:
                                raise WorkflowSpecError(
                                    f"Repeated window label {label!r}. Rename the selection."
                                )
                            pieces[label] = member.ctx.get(key)
                if pieces:
                    local = replace(local, values={**local.values, key: pieces})
                    continue
            if scope and key not in window.outputs:
                ancestor = window
                while ancestor.parent:
                    ancestor = ancestor.parent
                    if key in ancestor.outputs or ancestor is root:
                        if ancestor.ctx.has(key):
                            value = ancestor.ctx.get(key)
                            if isinstance(value, Signal):
                                value = replace(
                                    value,
                                    time=_shared_array(value.time),
                                    values=_shared_array(value.values),
                                    metadata=copy.deepcopy(value.metadata),
                                )
                            elif not isinstance(value, (str, float, int, bool)):
                                value = copy.deepcopy(value)
                            local.set(key, value)
                        break
        _execute_step(
            step,
            local,
            run,
            window=window.number,
            sequence="/".join(window.path) or None,
        )
        for key in step.output_bindings.values():
            if local is not window.ctx:
                window.ctx.set(key, local.get(key))
            window.outputs.add(key)
            owners[key] = scope

    refresh()
    i = 0
    while i < len(steps) and not run.cancelled():
        step = steps[i]
        scope = scopes[step.position]
        if step.category == "export" and groups:
            exports.append(step)
            i += 1
            continue
        if not scope:
            visit(step, root, ())
            refresh()
            i += 1
            continue

        related = [s for s in steps if scopes[s.position] == scope]
        if scope not in groups:
            for parent in windows[scope[:-1]]:
                if not parent.ctx.has(scope[-1]):
                    parent.ctx.set(scope[-1], ctx.get(scope[-1]))
            groups[scope] = _select(scope[-1], windows[scope[:-1]], related)
            windows[scope] = [w for g in groups[scope] for w in g.windows]
        end = i + 1
        while end < len(steps) and scopes[steps[end].position] == scope:
            end += 1
        last = not any(scopes[s.position][: len(scope)] == scope for s in steps[end:])
        for window in windows[scope]:
            for current in steps[i:end]:
                if run.cancelled():
                    break
                visit(current, window, scope)
            else:
                window.finished = last
            if run.cancelled():
                break
        for level in range(len(scope), 0, -1):
            branch = scope[:level]
            related = [s for s in steps if scopes[s.position] == branch]
            later = next(
                (s for s in steps[end:] if scopes[s.position][:level] == branch), None
            )
            # A table can inspect the completed results so far. Otherwise wait
            # until the last calculation that uses this selection.
            before_next = steps[end : later.position] if later else ()
            if later and not any(s.category == "collect" for s in before_next):
                continue
            for group in groups[branch]:
                if group.single and later:
                    continue
                if level < len(scope) and not later and not run.cancelled():
                    for parent_window in group.windows:
                        parent_window.finished = True
                group.publish(related, cancelled=run.cancelled())
        i = end

    for step in exports:
        if run.cancelled():
            break
        visit(step, root, ())
    completed = tuple(
        w.ctx.session
        for group_list in groups.values()
        for g in group_list
        if g.single
        for w in g.windows
        if w.finished
    )
    if extra:
        # A caller or a file can supply a selection after compilation.
        compiled = replace(
            compiled,
            steps=tuple(replace(s, scope=scopes[s.position]) for s in steps),
        )
    return ("cancelled" if run.cancelled() else "succeeded"), completed, compiled
