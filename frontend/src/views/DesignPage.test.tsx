import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import type { EditGraphRequest } from '../api/generated';
import { renderApp } from '../test/render';
import { fakeService, sessionView } from '../test/service';
import {
  CAPABILITIES,
  editedGraph,
  newGraph,
  RULES,
  smallGraph,
  TEMPLATES,
} from '../test/workflow';

function startApp() {
  return startService().requests;
}

function startStoreApp() {
  return startService().store;
}

function startService() {
  const requests: string[] = [];
  const edits: EditGraphRequest['edit'][] = [];
  fakeService({
    'GET /api/session': () => Response.json(sessionView()),
    'GET /api/capabilities': () => Response.json(CAPABILITIES),
    'GET /api/artifact-types': () => Response.json(RULES),
    'GET /api/workflows/templates': () => Response.json(TEMPLATES),
    'GET /api/workflows/templates/eit': () => {
      requests.push('template eit');
      return Response.json({ ...smallGraph(), name: 'eit-full' });
    },
    'POST /api/graph/import': async (request) => {
      const body = (await request.json()) as { path: string };
      requests.push(body.path);
      return Response.json(smallGraph());
    },
    'GET /api/graph/new': () => {
      requests.push('new');
      return Response.json(newGraph());
    },
    'POST /api/graph/edit': async (request) => {
      const body = (await request.json()) as EditGraphRequest;
      edits.push(body.edit);
      return Response.json(editedGraph(body));
    },
  });
  const store = renderApp();
  return { requests, edits, store };
}

async function openDesign() {
  const user = userEvent.setup();
  await user.click(await screen.findByRole('tab', { name: '2 · Design' }));
  return user;
}

/** Open the small workflow: load → filter → breaths. */
async function openSmall() {
  const user = await openDesign();
  await user.type(screen.getByLabelText('Workflow file'), '/data/small.workflow.yaml');
  await user.click(screen.getByRole('button', { name: 'Open' }));
  await screen.findByRole('button', { name: 'load: Summary of eit.load.' });
  // The first layout gives every step a place.
  return user;
}

function step(name: string) {
  return screen.getByRole('button', { name: new RegExp(`^${name}: `) });
}

/** Drag from an output dot and let go over `target`, or over the empty canvas. */
function dragLink(source: HTMLElement, output: string, target: HTMLElement | null) {
  const dot = source.querySelector(`[data-name="out:${output}"]`);
  if (dot === null) {
    throw new Error(`No output ${output}`);
  }
  // jsdom has no layout, so the test says what is under the mouse.
  document.elementsFromPoint = () => (target === null ? [] : [target]);
  fireEvent.mouseDown(dot, { clientX: 10, clientY: 10 });
  fireEvent.mouseMove(dot, { clientX: 60, clientY: 60, buttons: 1 });
  fireEvent.mouseUp(dot, { clientX: 60, clientY: 60 });
}

function stepNames(store: ReturnType<typeof renderApp>) {
  return store.getState().design.workflow?.nodes.map((node) => node.id);
}

describe('2 · Design page', () => {
  it('opens a workflow file and shows its steps on the canvas', async () => {
    const requests = startApp();
    const user = await openDesign();

    expect(
      await screen.findByText(/^Open a workflow file, or a ready-made workflow/),
    ).toBeVisible();

    await user.type(screen.getByLabelText('Workflow file'), '  /data/small.workflow.yaml ');
    await user.click(screen.getByRole('button', { name: 'Open' }));

    expect(await screen.findByRole('button', { name: 'load: Summary of eit.load.' })).toBeVisible();
    expect(requests).toEqual(['/data/small.workflow.yaml']);
    expect(screen.getAllByRole('button', { name: /^(load|filter|breaths): / })).toHaveLength(3);
    expect(screen.getByText(/3 steps · 2 links · 1 shared/)).toBeVisible();
    expect(screen.getByText('small')).toBeVisible();
  });

  it('shows the inputs and outputs of each step in the detailed view', async () => {
    startApp();
    const user = await openDesign();
    await user.type(screen.getByLabelText('Workflow file'), '/data/small.workflow.yaml');
    await user.click(screen.getByRole('button', { name: 'Open' }));
    const filter = await screen.findByRole('button', {
      name: 'filter: Summary of eit.mdn_filter.',
    });

    await user.click(screen.getByRole('button', { name: 'Detailed' }));
    expect(within(filter).getByText('signal')).toBeVisible();
    expect(within(filter).getByText('filtered_eit')).toBeVisible();
    expect(within(filter).queryByText('filter_captures')).toBeNull();
  });

  it('selects a step with Tab, and Enter and Space change the choice', async () => {
    startApp();
    const user = await openDesign();
    await user.type(screen.getByLabelText('Workflow file'), '/data/small.workflow.yaml');
    await user.click(screen.getByRole('button', { name: 'Open' }));
    const load = await screen.findByRole('button', { name: 'load: Summary of eit.load.' });
    const pressed = async (value: string) => {
      await waitFor(() => {
        expect(load).toHaveAttribute('aria-pressed', value);
      });
    };

    // Keyboard focus selects the step.
    load.focus();
    await pressed('true');
    await user.keyboard('{Enter}');
    await pressed('false');
    await user.keyboard(' ');
    await pressed('true');
  });
});

describe('2 · Design palette', () => {
  it('lists the steps by modality and category, and the search finds them', async () => {
    startApp();
    const user = await openDesign();
    const palette = await screen.findByRole('complementary', { name: 'Palette' });

    // The first modality is open at the start; one modality is open at a time.
    const eit = await within(palette).findByRole('button', { name: /^EIT/ });
    expect(eit).toHaveAttribute('aria-expanded', 'true');
    expect(within(palette).getByText('mdn_filter')).toBeVisible();
    expect(within(palette).getByText('Preprocessing')).toBeVisible();

    await user.type(within(palette).getByRole('searchbox', { name: /Search 3 steps/ }), 'breath');
    expect(within(palette).getByText('detect_breaths')).toBeVisible();
    expect(within(palette).queryByText('mdn_filter')).toBeNull();

    await user.clear(within(palette).getByRole('searchbox', { name: /Search 3 steps/ }));
    await user.type(within(palette).getByRole('searchbox', { name: /Search 3 steps/ }), 'zzz');
    expect(within(palette).getByText('No step matches “zzz”.')).toBeVisible();
  });

  it('closes one section during a search and keeps the search text', async () => {
    startApp();
    const user = await openDesign();
    const palette = await screen.findByRole('complementary', { name: 'Palette' });
    const search = await within(palette).findByRole('searchbox', { name: /Search 3 steps/ });

    await user.type(search, 'eit');
    const eit = within(palette).getByRole('button', { name: /^EIT/ });
    expect(eit).toHaveAttribute('aria-expanded', 'true');
    await user.click(eit);

    expect(eit).toHaveAttribute('aria-expanded', 'false');
    expect(search).toHaveValue('eit');
  });

  it('shows the steps as a list with their summary', async () => {
    startApp();
    const user = await openDesign();
    const palette = await screen.findByRole('complementary', { name: 'Palette' });

    await user.click(await within(palette).findByRole('button', { name: 'List' }));
    expect(within(palette).getByText('Summary of eit.mdn_filter.')).toBeVisible();
  });

  it('opens a ready-made workflow from the Workflows tab', async () => {
    const requests = startApp();
    const user = await openDesign();
    const palette = await screen.findByRole('complementary', { name: 'Palette' });

    await user.click(await within(palette).findByRole('tab', { name: 'Workflows' }));
    const template = await within(palette).findByRole('button', { name: /eit-full/ });
    expect(template).toHaveTextContent('14 steps');
    expect(template).toHaveTextContent('Full EIT analysis.');

    await user.click(template);
    expect(await screen.findByRole('button', { name: 'load: Summary of eit.load.' })).toBeVisible();
    expect(requests).toEqual(['template eit']);
    expect(template).toHaveAttribute('aria-current', 'true');
    expect(template).toHaveTextContent('Open');
  });

  it('lists the data that the steps of the open workflow make', async () => {
    startApp();
    const user = await openDesign();
    const palette = await screen.findByRole('complementary', { name: 'Palette' });
    expect(await within(palette).findByText(/^No data yet/)).toBeVisible();

    await user.type(screen.getByLabelText('Workflow file'), '/data/small.workflow.yaml');
    await user.click(screen.getByRole('button', { name: 'Open' }));
    await screen.findByRole('button', { name: 'load: Summary of eit.load.' });

    // raw_eit, filtered_eit and breath_intervals; filter_captures is not a result.
    const data = within(palette).getByRole('region', { name: /Available data/ });
    expect(within(data).getByRole('button', { name: /Available data/ })).toHaveTextContent('3');
    expect(within(data).getByText('filtered_eit')).toBeVisible();
    expect(within(data).queryByText('filter_captures')).toBeNull();
  });

  it('keeps the open workflow when the user goes to another tab and back', async () => {
    const store = startStoreApp();
    const user = await openDesign();
    await user.type(screen.getByLabelText('Workflow file'), '/data/small.workflow.yaml');
    await user.click(screen.getByRole('button', { name: 'Open' }));
    await screen.findByRole('button', { name: 'load: Summary of eit.load.' });

    await user.click(screen.getByRole('tab', { name: '1 · Prepare' }));
    expect(screen.queryByRole('button', { name: 'load: Summary of eit.load.' })).toBeNull();
    await user.click(screen.getByRole('tab', { name: '2 · Design' }));

    expect(await screen.findByRole('button', { name: 'load: Summary of eit.load.' })).toBeVisible();
    expect(screen.getByLabelText('Workflow file')).toHaveValue('/data/small.workflow.yaml');
    // The canvas gave the places of its steps to the store when it closed.
    const saved = store.getState().design;
    expect(saved.canvasView).not.toBeNull();
    expect(saved.past).toEqual([]);
    expect(saved.workflow?.nodes.map((node) => typeof node.ui.x)).toEqual([
      'number',
      'number',
      'number',
    ]);
    expect(screen.getByText('small')).toBeVisible();
  });
});

describe('2 · Design changes', () => {
  it('starts an empty canvas with New and adds the first step from the palette', async () => {
    const { store, edits, requests } = startService();
    const user = await openDesign();
    await user.click(await screen.findByRole('button', { name: 'New' }));
    expect(await screen.findByText(/^Click a step in the palette/)).toBeVisible();

    await user.click(screen.getByRole('button', { name: 'load' }));

    expect(await screen.findByRole('button', { name: /^load: / })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    expect(edits).toMatchObject([{ kind: 'add_step', operation_id: 'eit.load' }]);
    expect(stepNames(store)).toEqual(['load']);
    expect(screen.getByText('Changes not saved')).toBeVisible();
    expect(requests).toEqual(['new']);
  });

  it('starts a new workflow with a step when no workflow is open', async () => {
    const { store } = startService();
    const user = await openDesign();

    await user.click(await screen.findByRole('button', { name: 'mdn_filter' }));

    expect(await screen.findByRole('button', { name: /^mdn_filter: / })).toBeVisible();
    expect(store.getState().design.source).toEqual({ kind: 'new' });
  });

  it('removes a step with Delete, and Undo in the note brings it back', async () => {
    const { store, edits } = startService();
    const user = await openSmall();
    const before = store.getState().design.workflow;

    step('filter').focus();
    await user.keyboard('{Delete}');
    expect(await screen.findByText('filter removed')).toBeVisible();
    expect(edits).toEqual([{ kind: 'remove_steps', step_ids: ['filter'] }]);
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: /^filter: / })).toBeNull();
    });

    await user.click(screen.getByRole('button', { name: 'Undo' }));
    expect(await screen.findByRole('button', { name: /^filter: / })).toBeVisible();
    expect(store.getState().design.workflow).toBe(before);
    expect(screen.queryByText('Changes not saved')).toBeNull();
  });

  it('undoes and redoes with the keys, but not inside a text field', async () => {
    const { store } = startService();
    const user = await openSmall();
    step('breaths').focus();
    await user.keyboard('{Delete}');
    await waitFor(() => {
      expect(stepNames(store)).toEqual(['load', 'filter']);
    });

    await user.click(screen.getByLabelText('Workflow file'));
    await user.keyboard('{Control>}z{/Control}');
    expect(stepNames(store)).toEqual(['load', 'filter']);

    step('load').focus();
    await user.keyboard('{Control>}z{/Control}');
    await waitFor(() => {
      expect(stepNames(store)).toEqual(['load', 'filter', 'breaths']);
    });
    expect(screen.getByRole('button', { name: 'Redo: Remove breaths' })).toBeVisible();
    await user.keyboard('{Control>}y{/Control}');
    await waitFor(() => {
      expect(stepNames(store)).toEqual(['load', 'filter']);
    });
  });

  it('is one stop for Tab, and the arrow keys follow the links', async () => {
    startService();
    const user = await openSmall();
    const stops = () =>
      ['load', 'filter', 'breaths'].map((name) => step(name).getAttribute('tabindex'));
    expect(stops()).toEqual(['0', '-1', '-1']);

    step('load').focus();
    await user.keyboard('{ArrowRight}');
    await waitFor(() => {
      expect(step('filter')).toHaveFocus();
    });
    expect(stops()).toEqual(['-1', '0', '-1']);
    await user.keyboard('{End}');
    await waitFor(() => {
      expect(step('breaths')).toHaveFocus();
    });
    await user.keyboard('{ArrowLeft}');
    await waitFor(() => {
      expect(step('filter')).toHaveFocus();
    });
  });

  it('moves a step with Alt and the arrow keys as one change', async () => {
    const { store } = startService();
    const user = await openSmall();
    const place = () => store.getState().design.workflow?.nodes[0]?.ui as { x: number; y: number };
    await waitFor(() => {
      expect(place().x).toBeTypeOf('number');
    });
    const { x } = place();

    step('load').focus();
    await user.keyboard('{Alt>}{ArrowRight}{ArrowRight}{/Alt}');

    await waitFor(() => {
      expect(place().x).toBe(x + 16);
    });
    expect(store.getState().design.past.map((entry) => entry.label)).toEqual(['Move load']);
  });

  it('adds a step that takes the data of a step, with the keyboard only', async () => {
    const { store, edits } = startService();
    const user = await openSmall();
    step('filter').focus();
    fireEvent.contextMenu(step('filter'));
    const actions = await screen.findByRole('listbox', { name: 'filter' });
    expect(actions).toHaveFocus();
    await user.keyboard('{ArrowDown}{ArrowDown}{Enter}');

    // Only the steps that take filtered_eit: the filter itself and the breath detection.
    const list = await screen.findByRole('listbox', { name: 'Add a step that takes filtered_eit' });
    expect(within(list).getAllByRole('option')).toHaveLength(2);
    await user.keyboard('breath');
    expect(within(list).getAllByRole('option')).toHaveLength(1);
    await user.keyboard('{Enter}');

    await waitFor(() => {
      expect(step('detect_breaths')).toHaveFocus();
    });
    expect(edits).toMatchObject([
      { kind: 'add_step', operation_id: 'eit.detect_breaths' },
      {
        kind: 'link',
        source: 'filter',
        output: 'filtered_eit',
        target: 'detect_breaths',
        input: 'signal',
      },
    ]);
    // The new step and its link are one change.
    expect(store.getState().design.past.map((entry) => entry.label)).toEqual([
      'Add detect_breaths',
    ]);
  });

  it('links to an input and removes a link from the list of the step', async () => {
    const { edits } = startService();
    const user = await openSmall();
    fireEvent.contextMenu(step('load'));
    await user.click(await screen.findByRole('option', { name: 'Link to…' }));
    const target = await screen.findByRole('option', { name: /breaths · signal/ });
    expect(target).toHaveTextContent('replaces the link from filter');
    await user.click(target);
    await waitFor(() => {
      expect(edits).toHaveLength(1);
    });
    expect(edits[0]).toEqual({
      kind: 'link',
      source: 'load',
      output: 'raw_eit',
      target: 'breaths',
      input: 'signal',
    });

    fireEvent.contextMenu(step('filter'));
    await user.click(await screen.findByRole('option', { name: 'Remove a link…' }));
    await user.click(await screen.findByRole('option', { name: /load → filter/ }));
    await waitFor(() => {
      expect(edits[1]).toEqual({ kind: 'unlink', target: 'filter', input: 'signal' });
    });
  });

  it('offers the steps that take the data when a link ends on the empty canvas', async () => {
    const { edits } = startService();
    const user = await openSmall();

    dragLink(step('filter'), 'filtered_eit', null);

    expect(
      await screen.findByRole('dialog', { name: 'Add a step that takes filtered_eit' }),
    ).toBeVisible();
    await user.keyboard('{Enter}');
    await waitFor(() => {
      expect(edits.map((edit) => edit.kind)).toEqual(['add_step', 'link']);
    });
    expect(edits[1]).toMatchObject({ source: 'filter', output: 'filtered_eit' });
  });

  it('tells why a link that ends on a step changes nothing', async () => {
    const { edits } = startService();
    await openSmall();

    dragLink(step('filter'), 'filtered_eit', step('breaths'));
    expect(
      await screen.findByText('breaths already takes filtered_eit from filter.'),
    ).toBeVisible();

    dragLink(step('filter'), 'filtered_eit', step('load'));
    expect(await screen.findByText(/^load has no input that takes filtered_eit/)).toBeVisible();
    expect(edits).toEqual([]);
  });

  it('asks before a new link takes the place of another one', async () => {
    const { edits } = startService();
    const user = await openSmall();

    dragLink(step('load'), 'raw_eit', step('breaths'));

    expect(await screen.findByRole('dialog', { name: 'Replace the link?' })).toBeVisible();
    expect(edits).toEqual([]);
    await user.keyboard('{Enter}');
    await waitFor(() => {
      expect(edits).toMatchObject([{ kind: 'link', source: 'load', target: 'breaths' }]);
    });
  });

  it('gives two steps that are added quickly different places', async () => {
    const { store } = startService();
    const user = await openDesign();
    await user.click(await screen.findByRole('button', { name: 'New' }));
    await screen.findByText(/^Click a step in the palette/);

    await user.dblClick(screen.getByRole('button', { name: 'mdn_filter' }));

    await waitFor(() => {
      expect(stepNames(store)).toEqual(['mdn_filter', 'mdn_filter_2']);
    });
    const [first, second] = store.getState().design.workflow?.nodes ?? [];
    expect(first?.ui).not.toEqual(second?.ui);
  });

  it('keeps the places that the user chose when the view changes', async () => {
    const { store } = startService();
    const user = await openSmall();
    const places = () => store.getState().design.workflow?.nodes.map((node) => node.ui);
    const arranged = places();

    // Arranged steps stay arranged.
    await user.click(screen.getByRole('button', { name: 'Detailed' }));
    await waitFor(() => {
      expect(places()).not.toEqual(arranged);
    });
    await user.click(screen.getByRole('button', { name: 'Compact' }));
    await waitFor(() => {
      expect(places()).toEqual(arranged);
    });

    // A step far below the others stays there.
    step('load').focus();
    await user.keyboard('{Alt>}{Shift>}' + '{ArrowDown}'.repeat(12) + '{/Shift}{/Alt}');
    await user.click(screen.getByRole('button', { name: 'Detailed' }));
    await waitFor(() => {
      const [load, filter] = places() ?? [];
      expect(Number(load?.y) - Number(filter?.y)).toBeGreaterThan(300);
    });
  });

  it('undoes a change of the view together with the places', async () => {
    const { store } = startService();
    const user = await openSmall();
    const before = store.getState().design.workflow;
    await user.click(screen.getByRole('button', { name: 'Detailed' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Detailed' })).toHaveAttribute(
        'aria-pressed',
        'true',
      );
    });

    await user.click(screen.getByRole('button', { name: 'Undo: Show detailed steps' }));

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Compact' })).toHaveAttribute(
        'aria-pressed',
        'true',
      );
    });
    expect(store.getState().design.workflow).toBe(before);
  });

  it('closes a list with Escape and gives the focus back to the step', async () => {
    startService();
    const user = await openSmall();
    fireEvent.contextMenu(step('load'));
    await screen.findByRole('listbox', { name: 'load' });

    await user.keyboard('{Escape}');

    expect(screen.queryByRole('listbox')).toBeNull();
    await waitFor(() => {
      expect(step('load')).toHaveFocus();
    });
  });

  it('asks before another workflow takes the place of unsaved changes', async () => {
    const { requests, store } = startService();
    const user = await openSmall();
    await user.click(screen.getByRole('button', { name: 'Clear' }));
    expect(await screen.findByText('3 steps removed')).toBeVisible();

    await user.click(screen.getByRole('tab', { name: 'Workflows' }));
    await user.click(await screen.findByRole('button', { name: /eit-full/ }));
    expect(screen.getByRole('dialog', { name: 'Open another workflow?' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(requests).toEqual(['/data/small.workflow.yaml']);

    await user.click(screen.getByRole('button', { name: /eit-full/ }));
    await user.click(screen.getByRole('button', { name: 'Open anyway' }));
    await waitFor(() => {
      expect(store.getState().design.workflow?.name).toBe('eit-full');
    });
    expect(store.getState().design.past).toEqual([]);
  });

  it('asks also when the workflow changed while the other one was on its way', async () => {
    const { store } = startService();
    const user = await openSmall();
    step('breaths').focus();

    // The answer to the removal comes after the click on the other workflow.
    await user.keyboard('{Delete}');
    await user.click(screen.getByRole('tab', { name: 'Workflows' }));
    await user.click(await screen.findByRole('button', { name: /eit-full/ }));

    expect(await screen.findByRole('dialog', { name: 'Open another workflow?' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(stepNames(store)).toEqual(['load', 'filter']);
  });
});

describe('2 · Design notes, arrows and boxes', () => {
  it('adds a note and its text as one change', async () => {
    const { edits, store } = startService();
    const user = await openSmall();

    await user.click(screen.getByRole('button', { name: 'Note' }));
    await user.type(await screen.findByLabelText('Text of the note'), 'Check the filter');
    await user.click(screen.getByRole('button', { name: 'Show all' }));

    expect(await screen.findByRole('button', { name: 'Check the filter' })).toBeVisible();
    expect(store.getState().design.past.map((entry) => entry.label)).toEqual(['Add a note']);
    // The picture never goes to the rules of the engine.
    expect(edits).toEqual([]);

    await user.click(screen.getByRole('button', { name: 'Undo: Add a note' }));
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: 'Check the filter' })).toBeNull();
    });
  });

  it('keeps the text of before after Escape, and gives the focus back to the note', async () => {
    startApp();
    const user = await openSmall();
    await user.click(screen.getByRole('button', { name: 'Note' }));
    await user.type(
      await screen.findByLabelText('Text of the note'),
      'First{Control>}{Enter}{/Control}',
    );
    const note = await screen.findByRole('button', { name: 'First' });
    await waitFor(() => {
      expect(note).toHaveFocus();
    });

    await user.keyboard('{Enter}');
    await user.type(await screen.findByLabelText('Text of the note'), 'Second{Escape}');
    expect(await screen.findByRole('button', { name: 'First' })).toBeVisible();
  });

  it('adds an arrow and removes it with Delete', async () => {
    startApp();
    const user = await openSmall();
    await user.click(screen.getByRole('button', { name: 'Arrow' }));
    const arrow = await screen.findByRole('button', { name: 'Arrow', pressed: true });
    await waitFor(() => {
      expect(arrow).toHaveFocus();
    });

    await user.keyboard('{Delete}');
    expect(await screen.findByText('1 arrow removed')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Arrow', pressed: true })).toBeNull();
  });

  it('packs the selected steps into a box with a name, and opens it again', async () => {
    const { edits, store } = startService();
    const user = await openSmall();

    await user.click(screen.getByRole('button', { name: 'Pack' }));
    expect(await screen.findByText(/^Select two or more steps first/)).toBeVisible();

    fireEvent.mouseDown(step('load'));
    fireEvent.mouseUp(step('load'));
    fireEvent.mouseDown(step('filter'), { shiftKey: true });
    fireEvent.mouseUp(step('filter'), { shiftKey: true });
    await user.click(screen.getByRole('button', { name: 'Pack' }));
    const name = await screen.findByLabelText('Name of the box');
    await user.clear(name);
    await user.type(name, 'Read and filter{Enter}');

    const box = await screen.findByRole('button', {
      name: 'Read and filter: box with 2 steps, closed',
    });
    expect(screen.queryByRole('button', { name: /^filter: / })).toBeNull();
    expect(edits).toEqual([]);
    expect(stepNames(store)).toEqual(['load', 'filter', 'breaths']);

    await waitFor(() => {
      expect(box).toHaveFocus();
    });
    await user.keyboard('{Enter}');
    expect(await screen.findByRole('group', { name: 'Read and filter: open box' })).toBeVisible();
    expect(step('filter')).toBeVisible();
  });

  it('selects more steps with Shift and the arrow keys, for the box', async () => {
    startApp();
    const user = await openSmall();
    step('load').focus();
    await user.keyboard('{Shift>}{ArrowRight}{/Shift}');
    await waitFor(() => {
      expect(step('filter')).toHaveFocus();
    });
    expect(step('load')).toHaveAttribute('aria-pressed', 'true');

    fireEvent.contextMenu(step('filter'));
    expect(await screen.findByRole('option', { name: 'Pack 2 steps into a box' })).toBeVisible();
  });

  it('tells to open a box when a link ends on it', async () => {
    const { edits } = startService();
    const user = await openSmall();
    fireEvent.mouseDown(step('filter'));
    fireEvent.mouseUp(step('filter'));
    fireEvent.mouseDown(step('breaths'), { shiftKey: true });
    fireEvent.mouseUp(step('breaths'), { shiftKey: true });
    await user.click(screen.getByRole('button', { name: 'Pack' }));
    await user.type(await screen.findByLabelText('Name of the box'), '{Enter}');
    const box = await screen.findByRole('button', { name: 'Box 1: box with 2 steps, closed' });

    dragLink(step('load'), 'raw_eit', box);

    expect(await screen.findByText('Open Box 1 to link to one of its steps.')).toBeVisible();
    expect(edits).toEqual([]);
  });
});
