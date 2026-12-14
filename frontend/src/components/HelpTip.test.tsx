import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { HelpTip } from './HelpTip';

describe('HelpTip', () => {
  it('shows the text while the mouse is on the "?" and closes it with Escape', async () => {
    render(<HelpTip topic="Signals">Look at the signals.</HelpTip>);
    const user = userEvent.setup();
    const text = screen.getByRole('tooltip', { hidden: true });
    expect(text).not.toBeVisible();

    await user.hover(screen.getByRole('button', { name: 'Help: Signals' }));
    expect(text).toBeVisible();

    await user.keyboard('{Escape}');
    expect(text).not.toBeVisible();

    await user.unhover(screen.getByRole('button', { name: 'Help: Signals' }));
    await user.hover(screen.getByRole('button', { name: 'Help: Signals' }));
    expect(text).toBeVisible();
  });

  it('shows the text while the "?" has the keyboard focus', async () => {
    render(<HelpTip topic="Signals">Look at the signals.</HelpTip>);
    const user = userEvent.setup();

    await user.tab();
    expect(screen.getByRole('button', { name: 'Help: Signals' })).toHaveAccessibleDescription(
      'Look at the signals.',
    );
    expect(screen.getByRole('tooltip')).toBeVisible();

    await user.tab();
    expect(screen.getByRole('tooltip', { hidden: true })).not.toBeVisible();
  });
});
