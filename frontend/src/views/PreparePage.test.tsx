import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { renderApp } from '../test/render';
import { fakeService, sessionView } from '../test/service';

function startApp() {
  fakeService({ 'GET /api/session': () => Response.json(sessionView()) });
  renderApp();
}

describe('1 · Prepare page', () => {
  it('goes through the three steps with Next and continues to 2 · Design', async () => {
    startApp();
    const user = userEvent.setup();

    expect(await screen.findByText('Step 1 of 3 · Signals')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Back' })).toHaveAttribute('aria-disabled', 'true');
    expect(screen.getByRole('button', { name: /1\s*Signals/ })).toHaveAttribute(
      'aria-current',
      'step',
    );

    await user.click(screen.getByRole('button', { name: 'Next' }));
    expect(screen.getByText('Step 2 of 3 · Synchronization')).toBeInTheDocument();
    expect(screen.getByText('Next: Working window')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Next' }));
    await user.click(screen.getByRole('button', { name: 'Continue to 2 · Design' }));
    expect(screen.getByRole('tab', { name: '2 · Design' })).toHaveAttribute(
      'aria-selected',
      'true',
    );
  });

  it('opens a step from the side panel, and Back keeps the focus on the first step', async () => {
    startApp();
    const user = userEvent.setup();

    await user.click(await screen.findByRole('button', { name: /3\s*Working window/ }));
    expect(screen.getByText('Step 3 of 3 · Working window')).toBeInTheDocument();

    const back = screen.getByRole('button', { name: 'Back' });
    await user.click(back);
    await user.click(back);
    expect(screen.getByText('Step 1 of 3 · Signals')).toBeInTheDocument();
    await user.click(back);
    expect(screen.getByText('Step 1 of 3 · Signals')).toBeInTheDocument();
    expect(back).toHaveFocus();
  });

  it('gives each step a help text that screen readers read with the "?"', async () => {
    startApp();
    const user = userEvent.setup();

    expect(
      await screen.findByRole('button', { name: 'Help: Signals' }),
    ).toHaveAccessibleDescription(
      'Load the EIT, EMG and ventilator files of one session and look at their signals.',
    );
    await user.click(screen.getByRole('button', { name: 'Next' }));
    expect(screen.getByRole('button', { name: 'Help: Synchronization' })).toBeInTheDocument();
  });

  it('closes and opens the side panel', async () => {
    startApp();
    const user = userEvent.setup();

    await user.click(await screen.findByRole('button', { name: 'Close the Session panel' }));
    expect(screen.queryByRole('list', { name: 'Steps of 1 · Prepare' })).not.toBeInTheDocument();

    const open = screen.getByRole('button', { name: 'Open the Session panel' });
    expect(open).toHaveAttribute('aria-expanded', 'false');
    await user.click(open);
    expect(screen.getByRole('list', { name: 'Steps of 1 · Prepare' })).toBeVisible();
  });
});
