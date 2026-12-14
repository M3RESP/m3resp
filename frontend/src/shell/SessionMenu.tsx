// The ☰ menu left of the logo: the open session and its actions (new, save,
// save to a folder, load). The session lives on the service, so a reload of
// the page keeps it.

import { useEffect, useRef, useState } from 'react';

import {
  useNewSessionMutation,
  useReadSessionQuery,
  useSaveSessionMutation,
} from '../api/generated';
import { useAppDispatch } from '../app/hooks';
import { noticeAdded } from '../app/noticesSlice';
import { classNames } from '../components/classNames';
import { Icon, type IconName } from '../components/Icon';
import styles from './SessionMenu.module.css';
import barStyles from './AppBar.module.css';
import { LoadSessionDialog, NewSessionDialog, SaveSessionDialog } from './SessionDialogs';

type OpenDialog = 'new' | 'saveTo' | 'load' | null;

export function SessionMenu() {
  const dispatch = useAppDispatch();
  const { data } = useReadSessionQuery();
  const [newSession] = useNewSessionMutation();
  const [saveSession] = useSaveSessionMutation();
  const [menuOpen, setMenuOpen] = useState(false);
  const [dialog, setDialog] = useState<OpenDialog>(null);
  const wrap = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onPointer = (event: MouseEvent) => {
      if (!wrap.current?.contains(event.target as Node)) setMenuOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('mousedown', onPointer);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onPointer);
      window.removeEventListener('keydown', onKey);
    };
  }, [menuOpen]);

  const session = data?.session;
  const unsaved = data?.unsaved_changes ?? false;

  async function save() {
    const result = await saveSession({ saveSessionRequest: {} });
    if (result.data !== undefined) {
      dispatch(
        noticeAdded({ kind: 'info', message: `Session saved to ${result.data.folder ?? ''}.` }),
      );
    }
  }

  function startNew() {
    if (unsaved) {
      setDialog('new');
    } else {
      void newSession();
    }
  }

  const actions: { label: string; icon: IconName; run: () => void }[] = [
    { label: 'New session', icon: 'plus', run: startNew },
    { label: 'Save session', icon: 'save', run: () => void save() },
    {
      label: 'Save to folder…',
      icon: 'save',
      run: () => {
        setDialog('saveTo');
      },
    },
    {
      label: 'Load session…',
      icon: 'folder',
      run: () => {
        setDialog('load');
      },
    },
  ];

  const sessionLabel = session === undefined ? 'no session' : session.id;
  return (
    <div className={styles.menuWrap} ref={wrap}>
      <button
        type="button"
        className={barStyles.barButton}
        aria-haspopup="menu"
        aria-expanded={menuOpen}
        title={`Session ${sessionLabel}: new, save, load`}
        aria-label="Session menu"
        onClick={() => {
          setMenuOpen((open) => !open);
        }}
      >
        <Icon name="menu" size={18} />
      </button>
      {menuOpen && (
        <div className={styles.menu} role="menu">
          <div className={styles.head}>
            <span className={classNames(styles.dot, unsaved && styles.dotUnsaved)} />
            <div>
              <div>
                Session <b>{sessionLabel}</b>
              </div>
              {session !== undefined && (
                <div className={styles.sub}>
                  started {new Date(session.created).toLocaleString()}
                  {unsaved ? ' · unsaved changes' : ''}
                </div>
              )}
              {data?.folder != null && <div className={styles.sub}>{data.folder}</div>}
            </div>
          </div>
          {actions.map((action) => (
            <button
              key={action.label}
              type="button"
              role="menuitem"
              className={styles.item}
              onClick={() => {
                setMenuOpen(false);
                action.run();
              }}
            >
              <Icon name={action.icon} />
              {action.label}
            </button>
          ))}
        </div>
      )}
      {dialog === 'new' && session !== undefined && (
        <NewSessionDialog
          sessionId={session.id}
          onClose={() => {
            setDialog(null);
          }}
        />
      )}
      {dialog === 'saveTo' && (
        <SaveSessionDialog
          currentFolder={data?.folder ?? null}
          onClose={() => {
            setDialog(null);
          }}
        />
      )}
      {dialog === 'load' && (
        <LoadSessionDialog
          unsaved={unsaved}
          onClose={() => {
            setDialog(null);
          }}
        />
      )}
    </div>
  );
}
