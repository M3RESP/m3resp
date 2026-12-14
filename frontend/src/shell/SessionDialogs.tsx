// Dialogs of the session menu: confirm a new session, save to a folder,
// load a saved session.

import { useState } from 'react';

import {
  useListSavedSessionsQuery,
  useLoadSessionMutation,
  useNewSessionMutation,
  useSaveSessionMutation,
} from '../api/generated';
import { useAppDispatch } from '../app/hooks';
import { noticeAdded } from '../app/noticesSlice';
import { Button } from '../components/Button';
import { Dialog } from '../components/Dialog';
import styles from './SessionDialogs.module.css';

interface DialogProps {
  onClose: () => void;
}

export function NewSessionDialog({ sessionId, onClose }: DialogProps & { sessionId: string }) {
  const [newSession] = useNewSessionMutation();
  return (
    <Dialog
      title="Start a new session?"
      onClose={onClose}
      actions={
        <>
          <Button kind="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button
            kind="primary"
            onClick={() => {
              void newSession();
              onClose();
            }}
          >
            Start a new session
          </Button>
        </>
      }
    >
      Session {sessionId} has unsaved changes. A new session closes it. Use Save first to keep it.
    </Dialog>
  );
}

export function SaveSessionDialog({
  currentFolder,
  onClose,
}: DialogProps & { currentFolder: string | null }) {
  const dispatch = useAppDispatch();
  const [saveSession, { isLoading }] = useSaveSessionMutation();
  const [folder, setFolder] = useState(currentFolder ?? '');

  async function save() {
    const result = await saveSession({ saveSessionRequest: { folder } });
    if (result.data !== undefined) {
      dispatch(
        noticeAdded({ kind: 'info', message: `Session saved to ${result.data.folder ?? folder}.` }),
      );
      onClose();
    }
  }

  return (
    <Dialog
      title="Save the session to a folder"
      onClose={onClose}
      actions={
        <>
          <Button kind="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button
            kind="primary"
            disabled={folder.trim() === '' || isLoading}
            onClick={() => void save()}
          >
            Save
          </Button>
        </>
      }
    >
      M3Resp writes the file session.json into this folder. A new folder is made when it does not
      exist.
      <div className={styles.field}>
        <label htmlFor="save-folder">Folder (full path)</label>
        <input
          id="save-folder"
          value={folder}
          spellCheck={false}
          placeholder="~/M3Resp/sessions/my_session"
          onChange={(event) => {
            setFolder(event.target.value);
          }}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && folder.trim() !== '') void save();
          }}
        />
      </div>
    </Dialog>
  );
}

export function LoadSessionDialog({ unsaved, onClose }: DialogProps & { unsaved: boolean }) {
  const dispatch = useAppDispatch();
  const { data: saved = [], isLoading: listLoading } = useListSavedSessionsQuery();
  const [loadSession, { isLoading }] = useLoadSessionMutation();
  const [folder, setFolder] = useState('');

  async function load() {
    const result = await loadSession({ loadSessionRequest: { folder } });
    if (result.data !== undefined) {
      dispatch(noticeAdded({ kind: 'info', message: `Session ${result.data.session.id} loaded.` }));
      onClose();
    }
  }

  return (
    <Dialog
      title="Load a session"
      onClose={onClose}
      actions={
        <>
          <Button kind="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button
            kind="primary"
            disabled={folder.trim() === '' || isLoading}
            onClick={() => void load()}
          >
            Load
          </Button>
        </>
      }
    >
      {unsaved && 'The open session has unsaved changes. Loading another session closes it. '}
      Choose a saved session or type the folder of a session.
      <ul className={styles.list} aria-label="Saved sessions">
        {listLoading && <li className={styles.empty}>Reading the saved sessions…</li>}
        {!listLoading && saved.length === 0 && (
          <li className={styles.empty}>No saved sessions in the M3Resp sessions folder.</li>
        )}
        {saved.map((entry) => (
          <li key={entry.folder}>
            <button
              type="button"
              className={styles.row}
              aria-pressed={entry.folder === folder}
              onClick={() => {
                setFolder(entry.folder);
              }}
              onDoubleClick={() => {
                setFolder(entry.folder);
                void loadSession({ loadSessionRequest: { folder: entry.folder } }).then(
                  (result) => {
                    if (result.data !== undefined) onClose();
                  },
                );
              }}
            >
              <span>
                {entry.id}
                {entry.subject_id !== '' ? ` · ${entry.subject_id}` : ''}
              </span>
              <span className={styles.rowMeta}>
                {entry.saved === null ? 'never saved' : new Date(entry.saved).toLocaleString()}
              </span>
            </button>
          </li>
        ))}
      </ul>
      <div className={styles.field}>
        <label htmlFor="load-folder">Session folder (full path)</label>
        <input
          id="load-folder"
          value={folder}
          spellCheck={false}
          onChange={(event) => {
            setFolder(event.target.value);
          }}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && folder.trim() !== '') void load();
          }}
        />
      </div>
    </Dialog>
  );
}
