import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { renderApp } from '../test/render';
import { fakeService, sessionView } from '../test/service';
import { CAPABILITIES, RULES, smallGraph } from '../test/workflow';

function startApp() {
  const requests: string[] = [];
  fakeService({
    'GET /api/session': () => Response.json(sessionView()),
    'GET /api/capabilities': () => Response.json(CAPABILITIES),
    'GET /api/artifact-types': () => Response.json(RULES),
    'POST /api/graph/import': async (request) => {
      const body = (await request.json()) as { path: string };
      requests.push(body.path);
      return Response.json(smallGraph());
    },
  });
  renderApp();
  return requests;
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

    expect(await screen.findByText('Open a workflow file to show its steps.')).toBeVisible();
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
