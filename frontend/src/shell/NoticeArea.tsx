// One place for every error, warning and note of the interface. Notes close
// by themselves after a few seconds; errors and warnings stay until closed.

import { useEffect } from 'react';

import { useAppDispatch, useAppSelector } from '../app/hooks';
import { noticeClosed, type Notice } from '../app/noticesSlice';
import { Button } from '../components/Button';
import { classNames } from '../components/classNames';
import { Icon } from '../components/Icon';
import styles from './NoticeArea.module.css';

const NOTE_SECONDS = 6;

function NoticeItem({ notice }: { notice: Notice }) {
  const dispatch = useAppDispatch();

  useEffect(() => {
    if (notice.kind !== 'info') return;
    const timer = window.setTimeout(() => dispatch(noticeClosed(notice.id)), NOTE_SECONDS * 1000);
    return () => {
      window.clearTimeout(timer);
    };
  }, [dispatch, notice]);

  return (
    <div
      className={classNames(styles.notice, notice.kind !== 'info' && styles[notice.kind])}
      role={notice.kind === 'error' ? 'alert' : 'status'}
    >
      <div className={styles.text}>
        {notice.message}
        {notice.hint != null && <div className={styles.hint}>{notice.hint}</div>}
        {notice.logId != null && <div className={styles.logId}>Log id: {notice.logId}</div>}
      </div>
      <Button
        kind="quiet"
        iconOnly
        aria-label="Close the message"
        title="Close"
        onClick={() => dispatch(noticeClosed(notice.id))}
      >
        <Icon name="close" />
      </Button>
    </div>
  );
}

export function NoticeArea() {
  const notices = useAppSelector((state) => state.notices.items);
  if (notices.length === 0) return null;
  return (
    <div className={styles.area}>
      {notices.map((notice) => (
        <NoticeItem key={notice.id} notice={notice} />
      ))}
    </div>
  );
}
