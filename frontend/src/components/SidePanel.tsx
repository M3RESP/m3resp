// A side panel at the left or right edge of a page: a top bar with its
// label and an arrow button that closes the panel to a narrow strip and
// opens it again.

import { useId, useState, type ReactNode } from 'react';

import { classNames } from './classNames';
import { Icon } from './Icon';
import styles from './SidePanel.module.css';

interface SidePanelProps {
  label: string;
  side: 'left' | 'right';
  children: ReactNode;
}

export function SidePanel({ label, side, children }: SidePanelProps) {
  const [closed, setClosed] = useState(false);
  const bodyId = useId();
  // The arrow points the way the panel moves when it is clicked.
  const towardsEdge = side === 'left' ? 'chevronLeft' : 'chevronRight';
  const awayFromEdge = side === 'left' ? 'chevronRight' : 'chevronLeft';

  return (
    <aside
      className={classNames(styles.panel, styles[side], closed && styles.closed)}
      aria-label={label}
    >
      <div className={styles.bar}>
        {!closed && <span className={styles.label}>{label}</span>}
        <button
          type="button"
          className={styles.toggle}
          title={closed ? 'Open this panel' : 'Close this panel'}
          aria-label={closed ? `Open the ${label} panel` : `Close the ${label} panel`}
          aria-expanded={!closed}
          aria-controls={bodyId}
          onClick={() => {
            setClosed(!closed);
          }}
        >
          <Icon name={closed ? awayFromEdge : towardsEdge} size={16} />
        </button>
      </div>
      <div className={styles.body} id={bodyId} hidden={closed}>
        {children}
      </div>
    </aside>
  );
}
