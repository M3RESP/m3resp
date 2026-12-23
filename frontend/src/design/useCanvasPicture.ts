// The changes of the picture around the steps: notes, arrows and boxes. They
// change nothing in what the workflow calculates.

import type { DiagramEngine } from '@projectstorm/react-diagrams-core';
import { useRef } from 'react';

import type { WorkflowGraphView } from '../api/generated';
import type { CanvasStore, EditedText } from './canvasStore';
import { middleOfView } from './canvasView';
import type { WorkflowDiagram } from './diagram';
import type { ChangeOptions, EditPart } from './edits';
import {
  type Arrow,
  freeId,
  itemKey,
  type Note,
  pack,
  placeForNew,
  readArrows,
  readBoxes,
  readNotes,
  setClosed,
  type SizeOf,
  takeOut,
  unpack,
  withArrows,
  withNotes,
  withText,
} from './picture';

const NEW_NOTE = { width: 180, height: 80 };
const NEW_ARROW = { width: 140, height: 0 };

interface PictureOptions {
  diagram: WorkflowDiagram;
  engine: DiagramEngine;
  store: CanvasStore;
  /** The size of a step in the present view. */
  sizeOf: SizeOf;
  change: (label: string, parts: EditPart[], options?: ChangeOptions) => Promise<unknown>;
  /** Select a thing and bring it into view, as soon as it is on the canvas. */
  goTo: (key: string, focus?: boolean) => void;
  /** Bring the frame of an open box into view, as soon as it is on the canvas. */
  showFrame: (box: string) => void;
  /** Give the keyboard focus to a thing, or to the canvas when it is not there. */
  returnFocus: (key: string | null) => void;
}

export function useCanvasPicture({
  diagram,
  engine,
  store,
  sizeOf,
  change,
  goTo,
  showFrame,
  returnFocus,
}: PictureOptions) {
  const newItems = useRef(0);

  /** A key that is the same for a new thing and for its first text. */
  function newMergeKey(): string {
    newItems.current += 1;
    return `new:${String(newItems.current)}`;
  }

  /** Make a change of the picture only. Gives true when something changed. */
  async function draw(
    label: string,
    picture: (workflow: WorkflowGraphView) => WorkflowGraphView,
    mergeKey?: string,
  ): Promise<boolean> {
    return (await change(label, [], { picture, mergeKey })) !== null;
  }

  function middle(size: { width: number; height: number }) {
    const centre = middleOfView(engine);
    return {
      x: Math.round(centre.x - size.width / 2),
      y: Math.round(centre.y - size.height / 2),
      ...size,
    };
  }

  /** Add an empty note in the middle of the view and let the user write in it. */
  async function addNote() {
    const area = middle(NEW_NOTE);
    const mergeKey = newMergeKey();
    let id = '';
    const done = await draw(
      'Add a note',
      (workflow) => {
        id = freeId(readNotes(workflow));
        const { x, y } = placeForNew(workflow, area, sizeOf);
        return withNotes(workflow, (notes) => [...notes, { id, text: '', ...NEW_NOTE, x, y }]);
      },
      mergeKey,
    );
    if (done) {
      goTo(itemKey('note', id), false);
      store.edit(itemKey('note', id), mergeKey);
    }
  }

  async function addArrow() {
    const area = middle(NEW_ARROW);
    let id = '';
    const done = await draw('Add an arrow', (workflow) => {
      id = freeId(readArrows(workflow));
      const { x, y } = placeForNew(workflow, area, sizeOf);
      return withArrows(workflow, (arrows) => [
        ...arrows,
        { id, x1: x, y1: y, x2: x + area.width, y2: y + area.height },
      ]);
    });
    if (done) {
      goTo(itemKey('arrow', id));
    }
  }

  /** Put steps into a new closed box and let the user name it. */
  async function packSteps(ids: string[]) {
    if (ids.length < 2) {
      store.setMessage('Select two or more steps first. Then Pack puts them into a box.');
      return;
    }
    const mergeKey = newMergeKey();
    let id = '';
    const done = await draw(
      `Pack ${String(ids.length)} steps`,
      (workflow) => {
        id = freeId(readBoxes(workflow));
        return pack(workflow, ids, id, `Box ${id}`, sizeOf);
      },
      mergeKey,
    );
    if (done) {
      goTo(itemKey('box', id), false);
      store.edit(itemKey('box', id), mergeKey);
    }
  }

  async function toggleBox(id: string) {
    const open = diagram.frames.get(id);
    const closed = diagram.items.get(itemKey('box', id));
    const name = open?.box.name ?? (closed === undefined ? '' : boxName(id));
    const close = open !== undefined;
    const done = await draw(`${close ? 'Close' : 'Open'} ${name}`, (workflow) =>
      setClosed(workflow, id, close, sizeOf),
    );
    if (done && close) {
      goTo(itemKey('box', id));
    } else if (done) {
      showFrame(id);
    }
  }

  function boxName(id: string): string {
    return diagram.boxes.find((box) => box.id === id)?.name ?? '';
  }

  /** Take the box away; its steps stay on the canvas. */
  async function unpackBox(id: string) {
    const steps = diagram.stepsInBox(id);
    if (
      await draw(`Take the box ${boxName(id)} away`, (workflow) => unpack(workflow, id, sizeOf))
    ) {
      goTo(steps[0] ?? '');
    }
  }

  async function takeStepOut(step: string) {
    if (await draw(`Take ${step} out of its box`, (workflow) => takeOut(workflow, step, sizeOf))) {
      goTo(step);
    }
  }

  function onText({ key, text, mergeKey, refocus }: EditedText) {
    if (text !== null) {
      const box = diagram.boxes.find((each) => itemKey('box', each.id) === key);
      const label = box === undefined ? 'Write a note' : `Rename ${box.name}`;
      void draw(label, (workflow) => withText(workflow, key, text), mergeKey);
    }
    if (refocus) {
      returnFocus(key);
    }
  }

  function onNoteResized(note: Note) {
    void draw('Change the size of a note', (workflow) =>
      withNotes(workflow, (notes) =>
        notes.map((each) =>
          each.id === note.id ? { ...each, width: note.width, height: note.height } : each,
        ),
      ),
    );
  }

  function onArrowChanged(arrow: Arrow) {
    void draw('Move an end of an arrow', (workflow) =>
      withArrows(workflow, (arrows) =>
        arrows.map((each) => (each.id === arrow.id ? { ...each, ...arrow } : each)),
      ),
    );
  }

  return {
    addNote,
    addArrow,
    packSteps,
    toggleBox,
    unpackBox,
    takeStepOut,
    handlers: {
      onText,
      onNoteResized,
      onArrowChanged,
      onToggleBox: (id: string) => {
        void toggleBox(id);
      },
    },
  };
}
