import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { renderApp } from '../test/render';
import { fakeService, sessionView } from '../test/service';
import { CAPABILITIES, RULES, smallGraph, TEMPLATES } from '../test/workflow';

function startApp() {
  return startService().requests;
}

function startStoreApp() {
  return startService().store;
}

function startService() {
  const requests: string[] = [];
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
  });
  const store = renderApp();
  return { requests, store };
}

async function openDesign() {
  const user = userEvent.setup();
  await user.click(await screen.findByRole('tab', { name: '2 · Design' }));
  return user;
}

describe('2 · Design page', () => {
  it('opens a workflow file and shows its steps on the canvas', async () => {
    const requests = startApp();
    const user = await openDesign();

    expect(
      await screen.findByText(/^Open a workflow file, or a ready-made workflow/),
    ).toBeVisible();
    expect(screen.getByRole('button', { name: /Test: 75 steps/ })).toBeDisabled();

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

  it('adds copies of the steps for the speed test', async () => {
    startApp();
    const user = await openDesign();
    await user.type(screen.getByLabelText('Workflow file'), '/data/small.workflow.yaml');
    await user.click(screen.getByRole('button', { name: 'Open' }));
    await screen.findByRole('button', { name: 'load: Summary of eit.load.' });

    const speedTest = screen.getByRole('button', { name: /Test: 75 steps/ });
    await user.click(speedTest);
    expect(speedTest).toHaveAttribute('aria-pressed', 'true');
    expect(await screen.findByText(/^75 steps ·/)).toBeVisible();
    // The canvas draws the new steps after its next repaint.
    await waitFor(() => {
      expect(screen.getAllByRole('button', { name: /^load(_copy\d+)?: / })).toHaveLength(25);
    });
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
    expect(saved.workflow?.nodes.map((node) => typeof node.ui.x)).toEqual([
      'number',
      'number',
      'number',
    ]);
    expect(screen.getByText('small')).toBeVisible();
  });
});
