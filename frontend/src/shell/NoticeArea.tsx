// One place for every error, warning and note of the interface. Notes close
// by themselves after a few seconds, but not while the mouse or the keyboard
// focus is on them; errors and warnings stay until closed.
// A lost live connection shows a warning until the connection is back.

import { useEffect, useRef, useState } from 'react';

import { useAppDispatch, useAppSelector } from '../app/hooks';
import { noticeClosed, type Notice } from '../app/noticesSlice';
import { Button } from '../components/Button';
import { classNames } from '../components/classNames';
import { Icon } from '../components/Icon';
import { undo } from '../design/edits';
import { focusPage } from './focusPage';
import styles from './NoticeArea.module.css';

const NOTE_SECONDS = 6;

function NoticeItem({ notice }: { notice: Notice }) {
  const dispatch = useAppDispatch();
  const canUndo = useAppSelector(
    (state) => notice.undoOf !== undefined && state.design.past.at(-1)?.id === notice.undoOf,
  );

  const element = useRef<HTMLDivElement>(null);
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  const inUse = hovered || focused;

  /** Close the note; the keyboard focus goes back to the page. */
  function close() {
    if (element.current?.contains(document.activeElement) === true) {
      focusPage();
    }
    dispatch(noticeClosed(notice.id));
  }

  useEffect(() => {
    if (notice.kind !== 'info' || inUse) return;
    const timer = window.setTimeout(() => dispatch(noticeClosed(notice.id)), NOTE_SECONDS * 1000);
    return () => {
      window.clearTimeout(timer);
    };
  }, [dispatch, notice, inUse]);

  return (
    <div
      ref={element}
      onMouseEnter={() => {
        setHovered(true);
      }}
      onMouseLeave={() => {
        setHovered(false);
      }}
      onFocus={() => {
        setFocused(true);
      }}
      onBlur={() => {
        setFocused(false);
      }}
      className={classNames(styles.notice, notice.kind !== 'info' && styles[notice.kind])}
      role={notice.kind === 'error' ? 'alert' : 'status'}
    >
      <div className={styles.text}>
        {notice.message}
        {notice.hint != null && <div className={styles.hint}>{notice.hint}</div>}
        {notice.logId != null && <div className={styles.logId}>Log id: {notice.logId}</div>}
      </div>
      {canUndo && (
        <Button
          onClick={() => {
            void dispatch(undo(notice.undoOf));
            close();
          }}
        >
          Undo
        </Button>
      )}
      <Button kind="quiet" iconOnly aria-label="Close the message" title="Close" onClick={close}>
        <Icon name="close" />
      </Button>
    </div>
  );
}

/** Shown while the live connection to the service is lost; it goes away by itself. */
function ConnectionLostNotice() {
  return (
    <div className={classNames(styles.notice, styles.warning)}>
      <div className={styles.text}>
        The connection to the M3Resp service is lost. M3Resp tries to connect again.
        <div className={styles.hint}>
          Check that &quot;m3resp gui&quot; still runs. After a new start of M3Resp, open the
          address that it shows.
        </div>
      </div>
    </div>
  );
}

export function NoticeArea() {
  const notices = useAppSelector((state) => state.notices.items);
  const connectionLost = useAppSelector((state) => state.live.connection === 'lost');
  return (
    <div className={styles.area}>
      {/* Screen readers read a status region only when it exists before its text. */}
      <div className={styles.status} role="status">
        {connectionLost && <ConnectionLostNotice />}
      </div>
      {notices.map((notice) => (
        <NoticeItem key={notice.id} notice={notice} />
      ))}
    </div>
  );
}
