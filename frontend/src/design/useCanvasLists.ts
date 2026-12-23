// The lists that open on the canvas: the steps to add, the actions of a step,
// box, note, arrow or link, and the inputs that a new link can go to.

import type { DiagramEngine } from '@projectstorm/react-diagrams-core';
import { type RefObject, useCallback, useRef, useState } from 'react';

import type { ArtifactTypeRules, StepCapability } from '../api/generated';
import type { CanvasStore, LinkDrop } from './canvasStore';
import { middleOfView } from './canvasView';
import {
  dropRefusal,
  type EditItem,
  inputFor,
  linkItems,
  stepItems,
  unlinkItem,
  unlinkItems,
} from './choices';
import type { WorkflowDiagram } from './diagram';
import type { EditPart } from './edits';
import {
  BoxModel,
  type ItemModel,
  NoteModel,
  type StepLinkModel,
  StepNodeModel,
  StepPortModel,
} from './models';
import { itemsText } from './moves';
import { itemKey, type StepBox } from './picture';
import type { PickItem } from './PickList';

/** An open list on the canvas. */
interface Popup {
  id: number;
  title: string;
  items: PickItem[];
  empty: string;
  searchable: boolean;
  /** Place in px from the corner of the box around the canvas. */
  x: number;
  y: number;
  /** The key of the thing that gets the focus back; null for the canvas itself. */
  returnTo: string | null;
  /** Runs after the list closed. It gives the focus back, or opens the next list. */
  onPick: (id: string) => void;
}

/** The data that a new step reads. */
export interface LinkFrom {
  step: string;
  output: string;
  artifactType: string;
}

/** The name of one step, or the number of steps. */
function countText(ids: string[]): string {
  return ids.length === 1 ? (ids[0] ?? '') : `${String(ids.length)} steps`;
}

interface ListOptions {
  /** The element around the canvas; the lists open inside it. */
  box: RefObject<HTMLElement | null>;
  diagram: WorkflowDiagram;
  engine: DiagramEngine;
  store: CanvasStore;
  steps: StepCapability[];
  rules: ArtifactTypeRules;
  change: (label: string, parts: EditPart[]) => Promise<unknown>;
  addStep: (operationId: string, centre: { x: number; y: number }, from: LinkFrom | null) => void;
  /** Remove the selected things. */
  removeSelection: () => void;
  /** Remove steps by their ids. */
  removeSteps: (ids: string[]) => void;
  selected: () => ItemModel[];
  /** The ids of the selected steps, also those in selected closed boxes. */
  selectedSteps: () => string[];
  returnFocus: (key: string | null) => void;
  packSteps: (ids: string[]) => void;
  toggleBox: (box: string) => void;
  unpackBox: (box: string) => void;
  takeStepOut: (step: string) => void;
  /** The place for a new step beside a step. */
  besideNode: (node: StepNodeModel) => { x: number; y: number };
}

/** The open list of the canvas, and the functions that open each kind of list. */
export function useCanvasLists({
  box,
  diagram,
  engine,
  store,
  steps,
  rules,
  change,
  addStep,
  removeSelection,
  removeSteps,
  selected,
  selectedSteps,
  returnFocus,
  packSteps,
  toggleBox,
  unpackBox,
  takeStepOut,
  besideNode,
}: ListOptions) {
  const [popup, setPopup] = useState<Popup | null>(null);
  /** Every list gets its own number, so a list never takes over the state of the one before. */
  const listCount = useRef(0);

  /** A place on the screen as a place in the box around the canvas. */
  function inBox(clientX: number, clientY: number): { x: number; y: number } {
    const corner = box.current?.getBoundingClientRect();
    return { x: clientX - (corner?.left ?? 0), y: clientY - (corner?.top ?? 0) };
  }

  function openList(next: Omit<Popup, 'id'>) {
    listCount.current += 1;
    setPopup({ ...next, id: listCount.current });
  }

  const closeList = useCallback(() => {
    setPopup(null);
    returnFocus(popup?.returnTo ?? null);
  }, [popup, returnFocus]);

  /** A list of changes; the picked one is made. */
  function openEdits(
    title: string,
    empty: string,
    items: EditItem[],
    at: { x: number; y: number },
    returnTo: string | null,
  ) {
    openList({
      title,
      empty,
      items,
      searchable: items.length > 8,
      ...at,
      returnTo,
      onPick: (id) => {
        const item = items.find((each) => each.id === id);
        returnFocus(returnTo);
        if (item !== undefined) {
          void change(item.change, [item.edit]);
        }
      },
    });
  }

  /** The list of steps to add. `from` keeps only the steps that take this data. */
  function openStepList(
    at: { x: number; y: number },
    centre: { x: number; y: number },
    from: LinkFrom | null = null,
    returnTo: string | null = null,
  ) {
    openList({
      title: from === null ? 'Add a step' : `Add a step that takes ${from.output}`,
      items: stepItems(
        steps,
        from === null ? undefined : (step) => inputFor(step, from.artifactType, rules) !== null,
      ),
      empty: 'No step takes this data.',
      searchable: true,
      ...at,
      returnTo,
      onPick: (id) => {
        returnFocus(returnTo);
        addStep(id, centre, from);
      },
    });
  }

  /** The list of steps in the middle of the view, for the button and the keyboard. */
  function openStepListInMiddle() {
    openStepList({ x: (box.current?.clientWidth ?? 0) / 2 - 150, y: 60 }, middleOfView(engine));
  }

  /** A list of actions; the picked one runs. */
  function openActions(
    title: string,
    actions: (PickItem & { run: () => void })[],
    at: { x: number; y: number },
    returnTo: string | null,
  ) {
    openList({
      title,
      items: actions,
      empty: '',
      searchable: false,
      ...at,
      returnTo,
      onPick: (picked) => actions.find((action) => action.id === picked)?.run(),
    });
  }

  function openStepActions(node: StepNodeModel, at: { x: number; y: number }) {
    const id = node.step.id;
    const steps = selectedSteps();
    const outputs = node.portsOf('out');
    const box = node.frame?.box;
    const hidden = diagram.boxes.some((each) => each.closed);
    openActions(
      id,
      [
        {
          id: 'link',
          label: 'Link to…',
          run: () => {
            openEdits(
              `Link ${id} to${hidden ? ' (steps in closed boxes are not listed)' : ''}`,
              'No input of another step takes the data of this step.',
              linkItems(outputs, diagram.nodes.values()),
              at,
              id,
            );
          },
        },
        {
          id: 'unlink',
          label: 'Remove a link…',
          run: () => {
            openEdits(
              `Remove a link of ${id}`,
              'This step has no links.',
              unlinkItems(node, diagram.dataLinks),
              at,
              id,
            );
          },
        },
        {
          id: 'after',
          label: 'Add a step after this…',
          run: () => {
            openStepAfter(node, at);
          },
        },
        ...(steps.length > 1
          ? [
              {
                id: 'pack',
                label: `Pack ${String(steps.length)} steps into a box`,
                run: () => {
                  packSteps(steps);
                },
              },
            ]
          : []),
        ...(box === undefined
          ? []
          : [
              {
                id: 'close-box',
                label: `Close ${box.name}`,
                run: () => {
                  toggleBox(box.id);
                },
              },
              {
                id: 'take-out',
                label: `Take ${id} out of ${box.name}`,
                run: () => {
                  takeStepOut(id);
                },
              },
            ]),
        { id: 'remove', label: `Remove ${itemsText(selected())}`, run: removeSelection },
      ],
      at,
      id,
    );
  }

  /** The actions of an open or closed box. */
  function openBoxActions(box: StepBox, at: { x: number; y: number }) {
    const steps = diagram.stepsInBox(box.id);
    const key = itemKey('box', box.id);
    openActions(
      box.name,
      [
        {
          id: 'toggle',
          label: box.closed ? 'Open' : 'Close',
          run: () => {
            toggleBox(box.id);
          },
        },
        {
          id: 'rename',
          label: 'Rename…',
          run: () => {
            store.edit(key);
          },
        },
        {
          id: 'unpack',
          label: 'Take the box away, keep the steps',
          run: () => {
            unpackBox(box.id);
          },
        },
        {
          id: 'remove',
          label: `Remove ${countText(steps)}`,
          run: () => {
            removeSteps(steps);
          },
        },
      ],
      at,
      key,
    );
  }

  /** The actions of the thing under the mouse or with the keyboard focus. */
  function openItemActions(item: ItemModel, at: { x: number; y: number }) {
    if (item instanceof StepNodeModel) {
      openStepActions(item, at);
      return;
    }
    if (item instanceof BoxModel && selected().length < 2) {
      openBoxActions(item.box, at);
      return;
    }
    const steps = selectedSteps();
    openActions(
      itemsText(selected()),
      [
        ...(item instanceof NoteModel
          ? [
              {
                id: 'edit',
                label: 'Change the text…',
                run: () => {
                  store.edit(item.key);
                },
              },
            ]
          : []),
        ...(steps.length > 1
          ? [
              {
                id: 'pack',
                label: `Pack ${String(steps.length)} steps into a box`,
                run: () => {
                  packSteps(steps);
                },
              },
            ]
          : []),
        { id: 'remove', label: 'Remove', run: removeSelection },
      ],
      at,
      item.key,
    );
  }

  /** The steps that take one of the outputs of a step; first the output, when there are more. */
  function openStepAfter(node: StepNodeModel, at: { x: number; y: number }) {
    const outputs = node.portsOf('out');
    const choose = (output: StepPortModel | undefined) => {
      openStepList(
        at,
        besideNode(node),
        output === undefined
          ? null
          : {
              step: node.step.id,
              output: output.artifactName,
              artifactType: output.artifactType,
            },
        node.step.id,
      );
    };
    if (outputs.length < 2) {
      choose(outputs[0]);
      return;
    }
    openList({
      title: 'Which data does the new step take?',
      items: outputs.map((output) => ({
        id: output.artifactName,
        label: output.artifactName,
        detail: output.description,
      })),
      empty: '',
      searchable: outputs.length > 8,
      ...at,
      returnTo: node.step.id,
      onPick: (name) => {
        choose(outputs.find((output) => output.artifactName === name));
      },
    });
  }

  function onLinkDrop({ source, target, clientX, clientY }: LinkDrop) {
    const at = inBox(clientX, clientY);
    if (target === null) {
      openStepList(at, engine.getRelativeMousePoint({ clientX, clientY }), {
        step: source.getStep().step.id,
        output: source.artifactName,
        artifactType: source.artifactType,
      });
      return;
    }
    if (target === source || target === source.getStep()) {
      return;
    }
    if (target instanceof BoxModel) {
      store.setMessage(`Open ${target.box.name} to link to one of its steps.`);
      return;
    }
    if (target instanceof StepPortModel) {
      const reason = source.refusalReason(target);
      if (reason !== null) {
        store.setMessage(reason);
        return;
      }
    }
    const node = target instanceof StepPortModel ? target.getStep() : target;
    const items = linkItems([source], [node]).filter(
      (item) =>
        target === node ||
        (item.edit.kind === 'link' &&
          target instanceof StepPortModel &&
          item.edit.input === target.artifactName),
    );
    const [only] = items;
    if (only === undefined) {
      if (target === node) {
        store.setMessage(dropRefusal(source, node, rules));
      }
      return;
    }
    // A link that would replace another one needs a click in the list.
    const replaces = node
      .portsOf('in')
      .some(
        (input) =>
          only.edit.kind === 'link' &&
          input.artifactName === only.edit.input &&
          input.linkedOutput() !== null,
      );
    if (items.length === 1 && !replaces) {
      void change(only.change, [only.edit]);
    } else {
      openEdits(
        items.length === 1 ? 'Replace the link?' : `Link ${source.artifactName} to`,
        '',
        items,
        at,
        null,
      );
    }
  }

  /** The actions of a line: remove one of the links that it stands for. */
  function openLinkActions(link: StepLinkModel, at: { x: number; y: number }) {
    const items = link.data.map(unlinkItem);
    const [only] = items;
    if (items.length === 1 && only !== undefined) {
      openEdits(only.label, '', [{ ...only, label: 'Remove the link' }], at, null);
    } else if (items.length > 1) {
      openEdits('Remove one of these links', '', items, at, null);
    }
  }

  function pick(id: string) {
    setPopup(null);
    popup?.onPick(id);
  }

  return {
    popup,
    pick,
    closeList,
    inBox,
    openStepList,
    openStepListInMiddle,
    openItemActions,
    openBoxActions,
    openLinkActions,
    onLinkDrop,
  };
}
