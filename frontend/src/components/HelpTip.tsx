// A "?" next to a title. The help text opens while the mouse is on the "?"
// or on the text, and while the "?" has the keyboard focus; Escape closes
// it. Screen readers read the text as the description of the "?". The text
// is placed on the window, so a side panel or a scrolled page does not cut
// it off.

import { useEffect, useId, useRef, useState, type ReactNode } from 'react';

import styles from './HelpTip.module.css';
import { Icon } from './Icon';

interface HelpTipProps {
  /** What the help is about, for example "Signals". */
  topic: string;
  /** "end": the text opens towards the left, for a "?" at the right edge. */
  align?: 'start' | 'end';
  /** The help text: text and inline marks such as <b> and <code>. */
  children: ReactNode;
}

/** Width of the help text and its distance from the "?" and the window edge, in pixels. */
const TEXT_WIDTH = 400;
const GAP = 6;
const EDGE = 8;

export function HelpTip({ topic, align = 'start', children }: HelpTipProps) {
  const textId = useId();
  const buttonRef = useRef<HTMLButtonElement>(null);
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  const [closedByKey, setClosedByKey] = useState(false);
  const [place, setPlace] = useState({ top: 0, left: 0, width: TEXT_WIDTH });
  const shown = (hovered || focused) && !closedByKey;

  /** Place the text under the "?", inside the window. */
  function placeText() {
    const button = buttonRef.current;
    if (button === null) {
      return;
    }
    const box = button.getBoundingClientRect();
    const width = Math.min(TEXT_WIDTH, window.innerWidth - 2 * EDGE);
    const wanted = align === 'end' ? box.right + GAP - width : box.left - GAP;
    setPlace({
      top: box.bottom + GAP,
      left: Math.max(EDGE, Math.min(wanted, window.innerWidth - width - EDGE)),
      width,
    });
  }

  // Escape closes the text, also when the mouse opened it.
  useEffect(() => {
    if (!shown) {
      return;
    }
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setClosedByKey(true);
      }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
    };
  }, [shown]);

  return (
    <span
      className={styles.tip}
      onMouseEnter={() => {
        placeText();
        setHovered(true);
      }}
      onMouseLeave={() => {
        setHovered(false);
        setClosedByKey(false);
      }}
    >
      <button
        ref={buttonRef}
        type="button"
        className={styles.button}
        aria-label={`Help: ${topic}`}
        aria-describedby={textId}
        onFocus={() => {
          placeText();
          setFocused(true);
        }}
        onBlur={() => {
          setFocused(false);
          setClosedByKey(false);
        }}
      >
        <Icon name="help" />
      </button>
      <span className={styles.text} id={textId} hidden={!shown} role="tooltip" style={place}>
        {children}
      </span>
    </span>
  );
}
