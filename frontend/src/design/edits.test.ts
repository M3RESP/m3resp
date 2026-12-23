import { describe, expect, it } from 'vitest';

import type { EditGraphRequest } from '../api/generated';
import { workflowOpened } from '../app/designSlice';
import { makeStore } from '../app/store';
import { fakeService } from '../test/service';
import { editedGraph, smallGraph } from '../test/workflow';
import { changeText, changeWorkflow, moveItems, removeItems, undo, unlinkPart } from './edits';

const SOURCE = { kind: 'file', path: '/data/a.yaml' } as const;

function openStore() {
  const store = makeStore();
  store.dispatch(workflowOpened({ workflow: smallGraph(), source: SOURCE }));
  const names = () => store.getState().design.workflow?.nodes.map((node) => node.id);
  return { store, names };
}

/** A service that answers each change after `wait`. */
function editService(wait: () => Promise<void> = () => Promise.resolve()) {
  fakeService({
    'POST /api/graph/edit': async (request) => {
      const body = (await request.json()) as EditGraphRequest;
      await wait();
      return Response.json(editedGraph(body));
    },
  });
}

describe('changeWorkflow', () => {
  it('makes changes one after the other, each from the result of the one before', async () => {
    editService();
    const { store, names } = openStore();

    const jobs = [
      store.dispatch(changeWorkflow('Remove load', [{ kind: 'remove_steps', step_ids: ['load'] }])),
      store.dispatch(moveItems({ filter: { x: 3, y: 4 } }, 'Move filter')),
      store.dispatch(
        changeWorkflow('Remove breaths', [{ kind: 'remove_steps', step_ids: ['breaths'] }]),
      ),
    ];
    await Promise.all(jobs);

    expect(names()).toEqual(['filter']);
    expect(store.getState().design.workflow?.nodes[0]?.ui).toEqual({ x: 3, y: 4 });
    expect(store.getState().design.past.map((entry) => entry.label)).toEqual([
      'Remove load',
      'Move filter',
      'Remove breaths',
    ]);

    // An undo that comes during a change waits for it.
    const change = store.dispatch(
      changeWorkflow('Remove filter', [{ kind: 'remove_steps', step_ids: ['filter'] }]),
    );
    const undone = await store.dispatch(undo());
    await change;
    expect(undone?.label).toBe('Remove filter');
    expect(names()).toEqual(['filter']);
  });

  it('keeps the workflow and shows the reason when the service refuses one part', async () => {
    let calls = 0;
    fakeService({
      'POST /api/graph/edit': async (request) => {
        calls += 1;
        return calls === 1
          ? Response.json(editedGraph((await request.json()) as EditGraphRequest))
          : Response.json({ code: 'edit_refused', message: 'It does not fit.' }, { status: 409 });
      },
    });
    const { store } = openStore();
    const before = store.getState().design.workflow;

    const result = await store.dispatch(
      changeWorkflow('Add load', [
        { kind: 'add_step', operation_id: 'eit.load' },
        (_workflow, added) => ({
          kind: 'link',
          source: added?.new_step_id ?? '',
          output: 'raw_eit',
          target: 'breaths',
          input: 'breaths',
        }),
      ]),
    );

    expect(result).toBeNull();
    expect(store.getState().design.workflow).toBe(before);
    expect(store.getState().design.past).toEqual([]);
    expect(store.getState().notices.items.map((notice) => notice.message)).toEqual([
      'It does not fit.',
    ]);
  });

  it('drops the answer when another workflow opened in the meantime', async () => {
    const answers: (() => void)[] = [];
    editService(() => new Promise((resolve) => answers.push(resolve)));
    const { store, names } = openStore();
    const change = store.dispatch(
      changeWorkflow('Remove load', [{ kind: 'remove_steps', step_ids: ['load'] }]),
    );
    await expect.poll(() => answers).toHaveLength(1);
    store.dispatch(workflowOpened({ workflow: smallGraph(), source: SOURCE }));
    answers[0]?.();

    expect(await change).toBeNull();
    expect(names()).toEqual(['load', 'filter', 'breaths']);
  });

  it('makes a second, equal change only when something is left to change', async () => {
    editService();
    const { store, names } = openStore();

    await Promise.all([
      store.dispatch(removeItems({ steps: ['load'] })),
      store.dispatch(removeItems({ steps: ['load'] })),
      store.dispatch(changeWorkflow('Remove the link', [unlinkPart('breaths', 'signal')])),
      store.dispatch(changeWorkflow('Remove the link', [unlinkPart('breaths', 'signal')])),
    ]);

    expect(names()).toEqual(['filter', 'breaths']);
    expect(store.getState().design.past.map((entry) => entry.label)).toEqual([
      'Remove load',
      'Remove the link',
    ]);
    expect(store.getState().notices.items.map((notice) => notice.message)).toEqual([
      'load removed',
    ]);
  });

  it('undoes one given change only while it is the last one', async () => {
    editService();
    const { store, names } = openStore();
    await store.dispatch(removeItems({ steps: ['load'] }));
    const removal = store.getState().design.past.at(-1)?.id;
    await store.dispatch(moveItems({ filter: { x: 1, y: 2 } }, 'Move filter'));

    expect(await store.dispatch(undo(removal))).toBeNull();
    expect(store.getState().design.past).toHaveLength(2);

    await store.dispatch(undo());
    expect((await store.dispatch(undo(removal)))?.label).toBe('Remove load');
    expect(names()).toEqual(['load', 'filter', 'breaths']);
  });

  it('tells which other steps read other data', async () => {
    fakeService({
      'POST /api/graph/edit': async (request) => {
        const result = editedGraph((await request.json()) as EditGraphRequest);
        const changed = { step_id: 'filter', input: 'signal', before: 'load', after: 'slice' };
        return Response.json({
          ...result,
          changed_links: [changed, { ...changed, step_id: 'breaths', before: null }],
        });
      },
    });
    const { store } = openStore();

    await store.dispatch(
      changeWorkflow('Add slice', [{ kind: 'add_step', operation_id: 'eit.slice' }]),
    );

    // breaths had no data before, so its new link is no surprise.
    expect(store.getState().notices.items.map((notice) => notice.message)).toEqual([
      'filter now gets data from slice, before from load.',
    ]);
  });
});

describe('changeText', () => {
  it('names at most three steps', () => {
    const changes = ['a', 'b', 'c', 'd', 'e'].map((step_id) => ({
      step_id,
      input: 'signal',
      before: 'load',
      after: 'slice',
    }));

    expect(changeText(changes)).toMatch(/^a now.* b now.* c now.* 2 more links changed/);
  });
});
