// 2 · Design, first version: open a workflow file and show its steps on the
// canvas. "Test: 75 steps" adds copies of the steps, to check the speed of
// the canvas with a large workflow.

import { type ReactNode, type SubmitEvent, useMemo, useState } from 'react';

import {
  type StepCapability,
  useImportWorkflowMutation,
  useListCapabilitiesQuery,
  useReadArtifactTypesQuery,
} from '../api/generated';
import { Button } from '../components/Button';
import { DesignCanvas } from '../design/DesignCanvas';
import { SPEED_TEST_STEPS, withCopies } from '../design/speedTest';
import styles from './DesignPage.module.css';

export function DesignPage() {
  const [path, setPath] = useState('');
  const [speedTest, setSpeedTest] = useState(false);
  const capabilities = useListCapabilitiesQuery({});
  const rules = useReadArtifactTypesQuery();
  const [importWorkflow, imported] = useImportWorkflowMutation();

  const byName = useMemo(
    () =>
      new Map<string, StepCapability>((capabilities.data ?? []).map((step) => [step.name, step])),
    [capabilities.data],
  );
  const graph = useMemo(() => {
    if (imported.data === undefined) {
      return undefined;
    }
    return speedTest ? withCopies(imported.data, SPEED_TEST_STEPS) : imported.data;
  }, [imported.data, speedTest]);

  function open(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = path.trim();
    if (trimmed !== '') {
      setSpeedTest(false);
      void importWorkflow({ importWorkflowRequest: { path: trimmed } });
    }
  }

  let content: ReactNode;
  if (capabilities.isError || rules.isError) {
    content = (
      <p className={styles.note}>The list of steps could not be read from the M3Resp service.</p>
    );
  } else if (capabilities.data === undefined || rules.data === undefined) {
    content = <p className={styles.note}>Reading the steps of M3Resp…</p>;
  } else if (graph === undefined) {
    content = (
      <p className={styles.note}>
        {imported.isLoading ? 'Opening the workflow…' : 'Open a workflow file to show its steps.'}
      </p>
    );
  } else {
    content = <DesignCanvas graph={graph} capabilities={byName} rules={rules.data} />;
  }

  return (
    <div className={styles.page}>
      <form className={styles.openBar} onSubmit={open}>
        <label className={styles.pathLabel} htmlFor="workflow-path">
          Workflow file
        </label>
        <input
          id="workflow-path"
          className={styles.pathInput}
          type="text"
          value={path}
          placeholder="Full path, for example /data/study/multimodal.workflow.yaml"
          spellCheck={false}
          onChange={(event) => {
            setPath(event.target.value);
          }}
        />
        <Button type="submit" kind="primary" disabled={imported.isLoading}>
          Open
        </Button>
        <Button
          aria-pressed={speedTest}
          disabled={imported.data === undefined}
          onClick={() => {
            setSpeedTest((current) => !current);
          }}
        >
          Test: {SPEED_TEST_STEPS} steps
        </Button>
        {imported.data !== undefined && (
          <span className={styles.workflowName}>{imported.data.name}</span>
        )}
      </form>
      <div className={styles.body}>{content}</div>
    </div>
  );
}
