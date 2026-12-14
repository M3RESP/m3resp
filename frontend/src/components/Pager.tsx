// The Back / Next bar under the steps of a page: Back, where the user is,
// what comes next, and Next.

import { Button } from './Button';
import { Icon } from './Icon';
import styles from './Pager.module.css';

interface PagerProps {
  /** Where the user is, for example "Step 1 of 3 · Signals". */
  position: string;
  /** What Next opens, for example "Next: Synchronization". */
  hint: string;
  /** Text of the Next button. */
  nextLabel?: string;
  /** Undefined on the first step: Back does nothing. */
  onBack: (() => void) | undefined;
  onNext: () => void;
}

export function Pager({ position, hint, nextLabel = 'Next', onBack, onNext }: PagerProps) {
  return (
    <nav className={styles.pager} aria-label="Step navigation">
      <Button
        className={styles.back}
        aria-disabled={onBack === undefined}
        onClick={() => {
          onBack?.();
        }}
      >
        <Icon name="chevronLeft" size={16} />
        Back
      </Button>
      <span className={styles.position}>{position}</span>
      <span className={styles.hint}>{hint}</span>
      <Button kind="primary" className={styles.next} onClick={onNext}>
        {nextLabel}
        <Icon name="chevronRight" size={16} />
      </Button>
    </nav>
  );
}
