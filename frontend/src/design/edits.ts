// The changes of the open workflow, one after the other.
//
// Each change of steps, links and settings goes to the service, which holds
// the rules and gives the changed workflow back. The next change waits for
// this answer, because it starts from the changed workflow. Moves, undo and
// redo need no answer, but they wait in the same line.

import {
  type EditGraphRequest,
  type EditGraphResult,
  type LinkChangeView,
  serviceApi,
  type WorkflowGraphView,
} from '../api/generated';
import {
  type HistoryEntry,
  itemsMoved,
  redone,
  undone,
  viewChanged,
  workflowChanged,
} from '../app/designSlice';
import { noticeAdded } from '../app/noticesSlice';
import type { AppDispatch, RootState } from '../app/store';
import type { NodeView } from './models';
import { type ItemPlaces, readArrows, readNotes, withArrows, withNotes } from './picture';

export type WorkflowEdit = EditGraphRequest['edit'];

/**
 * A part of a change. A function makes the edit when its turn comes, from the
 * workflow as it is then and the answer to the part before it. It gives null
 * when there is nothing left to do.
 */
export type EditPart =
  | WorkflowEdit
  | ((workflow: WorkflowGraphView, previous: EditGraphResult | undefined) => WorkflowEdit | null);

type GetState = () => RootState;

/** The last change in line, for each store. */
const lines = new WeakMap<GetState, Promise<unknown>>();

function inLine<T>(getState: GetState, job: () => T | Promise<T>): Promise<T> {
  const turn = (lines.get(getState) ?? Promise.resolve()).then(job);
  lines.set(
    getState,
    turn.catch(() => undefined),
  );
  return turn;
}

/** Tell which steps now read other data, apart from the link that the user made. */
function otherChanges(results: EditGraphResult[], edits: WorkflowEdit[]): LinkChangeView[] {
  const asked = new Set(
    edits.flatMap((edit) => (edit.kind === 'link' ? [`${edit.target}\u0000${edit.input}`] : [])),
  );
  return results
    .flatMap((result) => result.changed_links)
    .filter(
      (change) =>
        change.before !== null &&
        change.after !== null &&
        !asked.has(`${change.step_id}\u0000${change.input}`),
    );
}

/** One sentence per step that now reads other data; at most three steps by name. */
export function changeText(changes: LinkChangeView[]): string {
  const sentences = [
    ...new Set(
      changes.map(
        (change) =>
          `${change.step_id} now gets data from ${change.after ?? ''}, before from ${change.before ?? ''}.`,
      ),
    ),
  ];
  const more = sentences.length - 3;
  return [
    ...sentences.slice(0, 3),
    ...(more > 0 ? [`${String(more)} more links changed in the same way.`] : []),
  ].join(' ');
}

export interface ChangeOptions {
  /** A change of the picture, made after the edits: places, notes, arrows, boxes. */
  picture?: (workflow: WorkflowGraphView) => WorkflowGraphView;
  /** Changes in a row with the same key count as one change. */
  mergeKey?: string | undefined;
}

/**
 * Change the open workflow with one or more edits that count as one change.
 *
 * When the service refuses one of the edits, the workflow stays as it was
 * and the message area shows the reason. An answer for a workflow that is no
 * longer open is dropped.
 *
 * @param label What the change does, for the undo button.
 * @param parts The edits, in their order. A change of the picture only has none.
 * @returns The answers of the service, or null when nothing changed.
 */
export function changeWorkflow(
  label: string,
  parts: EditPart[],
  { picture, mergeKey }: ChangeOptions = {},
) {
  return (dispatch: AppDispatch, getState: GetState): Promise<EditGraphResult[] | null> => {
    const opened = getState().design.openCount;
    return inLine(getState, async () => {
      const results: EditGraphResult[] = [];
      const edits: WorkflowEdit[] = [];
      let graph = getState().design.workflow;
      for (const part of parts) {
        if (graph === null || getState().design.openCount !== opened) {
          return null;
        }
        const edit: WorkflowEdit | null =
          typeof part === 'function' ? part(graph, results.at(-1)) : part;
        if (edit === null) {
          continue;
        }
        const call = dispatch(
          serviceApi.endpoints.editGraph.initiate(
            { editGraphRequest: { graph, edit } },
            { track: false },
          ),
        );
        const { data } = await call;
        // A failed call shows its message in the message area.
        if (data === undefined) {
          return null;
        }
        results.push(data);
        edits.push(edit);
        graph = data.graph;
      }
      if (graph === null || getState().design.openCount !== opened) {
        return null;
      }
      const changed = picture === undefined ? graph : picture(graph);
      if (changed === getState().design.workflow) {
        return null;
      }
      dispatch(
        workflowChanged({
          workflow: changed,
          label,
          ...(mergeKey === undefined ? {} : { mergeKey }),
        }),
      );
      const others = otherChanges(results, edits);
      if (others.length > 0) {
        dispatch(noticeAdded({ kind: 'info', message: changeText(others) }));
      }
      return results;
    });
  };
}

/** Take the link away from an input, when it is still there. */
export function unlinkPart(target: string, input: string): EditPart {
  return (workflow) =>
    workflow.edges.some(
      (edge) =>
        edge.kind === 'artifact' && edge.target_node === target && edge.target_handle === input,
    )
      ? { kind: 'unlink', target, input }
      : null;
}

/** Things to remove from the canvas. */
export interface Removal {
  /** Ids of steps. A step that is gone already is left out. */
  steps: string[];
  /** Links to remove, for example those to steps that stay. */
  links?: { target: string; input: string }[];
  /** Ids of notes and arrows. */
  notes?: string[];
  arrows?: string[];
}

function countOf(count: number, word: string): string[] {
  return count === 0 ? [] : [`${String(count)} ${word}${count === 1 ? '' : 's'}`];
}

/** What a removal takes away, for example "envelope" or "3 steps and 1 note". */
export function removalText({ steps, links = [], notes = [], arrows = [] }: Removal): string {
  const [step] = steps;
  const others = [...countOf(notes.length, 'note'), ...countOf(arrows.length, 'arrow')];
  const names = steps.length === 1 && step !== undefined ? [step] : countOf(steps.length, 'step');
  const all = [...names, ...others];
  if (all.length === 0) {
    const [link] = links;
    return links.length === 1 && link !== undefined
      ? `the link to ${link.target}`
      : (countOf(links.length, 'link')[0] ?? '');
  }
  return all.length < 3
    ? all.join(' and ')
    : `${all.slice(0, -1).join(', ')} and ${all.at(-1) ?? ''}`;
}

/** Remove things from the canvas as one change. A note offers to undo it, except for links. */
export function removeItems(removal: Removal, label = `Remove ${removalText(removal)}`) {
  return async (dispatch: AppDispatch, getState: GetState): Promise<boolean> => {
    const { steps, links = [], notes = [], arrows = [] } = removal;
    const result = await dispatch(
      changeWorkflow(
        label,
        [
          ...links.map(({ target, input }) => unlinkPart(target, input)),
          (workflow) => {
            const present = steps.filter((id) => workflow.nodes.some((node) => node.id === id));
            return present.length === 0 ? null : { kind: 'remove_steps', step_ids: present };
          },
        ],
        {
          picture: (workflow) => {
            let next = workflow;
            if (readNotes(next).some((note) => notes.includes(note.id))) {
              next = withNotes(next, (all) => all.filter((note) => !notes.includes(note.id)));
            }
            if (readArrows(next).some((arrow) => arrows.includes(arrow.id))) {
              next = withArrows(next, (all) => all.filter((arrow) => !arrows.includes(arrow.id)));
            }
            return next;
          },
        },
      ),
    );
    const change = getState().design.past.at(-1);
    if (result === null || change === undefined) {
      return false;
    }
    if (steps.length + notes.length + arrows.length > 0) {
      dispatch(
        noticeAdded({
          kind: 'info',
          message: `${removalText({ ...removal, links: [] })} removed`,
          undoOf: change.id,
        }),
      );
    }
    return true;
  };
}

/** Keep the new places of things on the canvas. */
export function moveItems(places: ItemPlaces, label: string, mergeKey?: string) {
  return (dispatch: AppDispatch, getState: GetState): Promise<void> => {
    const opened = getState().design.openCount;
    return inLine(getState, () => {
      if (getState().design.openCount === opened) {
        dispatch(itemsMoved({ places, label, ...(mergeKey === undefined ? {} : { mergeKey }) }));
      }
    });
  };
}

/**
 * Show the steps as circles or as cards.
 *
 * @param placesFor The places of everything in the new view.
 */
export function changeNodeView(
  nodeView: NodeView,
  placesFor: (workflow: WorkflowGraphView) => ItemPlaces,
) {
  return (dispatch: AppDispatch, getState: GetState): Promise<void> =>
    inLine(getState, () => {
      const { workflow } = getState().design;
      if (workflow !== null) {
        const label = nodeView === 'compact' ? 'Show compact steps' : 'Show detailed steps';
        dispatch(viewChanged({ nodeView, places: placesFor(workflow), label }));
      }
    });
}

/** Wait for the changes in line. Gives the design state after them. */
export function afterChanges() {
  return (_dispatch: AppDispatch, getState: GetState): Promise<RootState['design']> =>
    inLine(getState, () => getState().design);
}

/**
 * Undo the last change.
 *
 * @param only Undo only the change with this id. After a later change, a note
 *   tells the user how to go on.
 * @returns The entry of the change, or null when nothing was undone.
 */
export function undo(only?: number) {
  return (dispatch: AppDispatch, getState: GetState): Promise<HistoryEntry | null> =>
    inLine(getState, () => {
      const entry = getState().design.past.at(-1) ?? null;
      if (only !== undefined && entry?.id !== only) {
        dispatch(
          noticeAdded({
            kind: 'info',
            message: 'The workflow changed again after this. Use Undo above the canvas.',
          }),
        );
        return null;
      }
      dispatch(undone());
      return entry;
    });
}

/** Make the last undone change again. */
export function redo() {
  return (dispatch: AppDispatch, getState: GetState): Promise<HistoryEntry | null> =>
    inLine(getState, () => {
      const entry = getState().design.future.at(-1) ?? null;
      dispatch(redone());
      return entry;
    });
}
