// 2 · Design: the palette at the left, and at the right a bar that opens a
// workflow file above the canvas with its steps. The open workflow stays in
// the store, so it is still there when the user comes back from another tab.
// "Test: 75 steps" adds copies of the steps, to check the speed of the
// canvas with a large workflow.

import { type ReactNode, type SubmitEvent, useMemo, useRef, useState } from 'react';

import {
  serviceApi,
  type StepCapability,
  useImportWorkflowMutation,
  useListCapabilitiesQuery,
  useReadArtifactTypesQuery,
  type WorkflowGraphView,
} from '../api/generated';
import { canvasLeft, type WorkflowSource, workflowOpened } from '../app/designSlice';
import { useAppDispatch, useAppSelector } from '../app/hooks';
import { Button } from '../components/Button';
import { SidePanel } from '../components/SidePanel';
import { DesignCanvas } from '../design/DesignCanvas';
import { Palette } from '../design/Palette';
import { SPEED_TEST_STEPS, withCopies } from '../design/speedTest';
import styles from './DesignPage.module.css';

export function DesignPage() {
  const dispatch = useAppDispatch();
  const { workflow, source, canvasView } = useAppSelector((state) => state.design);
  const [path, setPath] = useState(source?.kind === 'file' ? source.path : '');
  const [speedTest, setSpeedTest] = useState(false);
  const capabilities = useListCapabilitiesQuery({});
  const rules = useReadArtifactTypesQuery();
  const [importWorkflow, imported] = useImportWorkflowMutation();
  const [openTemplate, template] = serviceApi.endpoints.openWorkflowTemplate.useLazyQuery();
  const openingTemplate = template.isFetching ? (template.originalArgs?.templateId ?? null) : null;
  // Number of the newest open request: an older request that ends later is not shown.
  const lastOpen = useRef(0);

  const byName = useMemo(
    () =>
      new Map<string, StepCapability>((capabilities.data ?? []).map((step) => [step.name, step])),
    [capabilities.data],
  );
  const graph = useMemo(() => {
    if (workflow === null) {
      return undefined;
    }
    return speedTest ? withCopies(workflow, SPEED_TEST_STEPS) : workflow;
  }, [workflow, speedTest]);

  function show(request: number, opened: WorkflowGraphView, from: WorkflowSource) {
    if (request === lastOpen.current) {
      setSpeedTest(false);
      dispatch(workflowOpened({ workflow: opened, source: from }));
    }
  }

  // A failed call shows its error in the notice area; the open workflow stays.
  function open(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = path.trim();
    if (trimmed !== '') {
      lastOpen.current += 1;
      const request = lastOpen.current;
      importWorkflow({ importWorkflowRequest: { path: trimmed } })
        .unwrap()
        .then((opened) => {
          show(request, opened, { kind: 'file', path: trimmed });
        })
        .catch(() => undefined);
    }
  }

  function openReadyMade(id: string) {
    lastOpen.current += 1;
    const request = lastOpen.current;
    openTemplate({ templateId: id })
      .unwrap()
      .then((opened) => {
        show(request, opened, { kind: 'template', id });
      })
      .catch(() => undefined);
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
        {imported.isLoading || openingTemplate !== null
          ? 'Opening the workflow…'
          : 'Open a workflow file, or a ready-made workflow from the palette, to show its steps.'}
      </p>
    );
  } else {
    content = (
      <DesignCanvas
        graph={graph}
        capabilities={byName}
        rules={rules.data}
        savedView={canvasView}
        onLeave={(places, view) => {
          // The places of the speed test are not the places of the workflow.
          if (!speedTest) {
            dispatch(canvasLeft({ places, view }));
          }
        }}
      />
    );
  }

  return (
    <div className={styles.page}>
      <SidePanel label="Palette" side="left">
        {capabilities.data === undefined ? (
          <p className={styles.panelNote}>
            {capabilities.isError ? 'The steps could not be read.' : 'Reading the steps…'}
          </p>
        ) : (
          <Palette
            steps={capabilities.data}
            capabilities={byName}
            workflow={workflow}
            source={source}
            openingTemplate={openingTemplate}
            onOpenTemplate={openReadyMade}
          />
        )}
      </SidePanel>
      <div className={styles.main}>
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
            disabled={workflow === null}
            onClick={() => {
              setSpeedTest((current) => !current);
            }}
          >
            Test: {SPEED_TEST_STEPS} steps
          </Button>
          {workflow !== null && <span className={styles.workflowName}>{workflow.name}</span>}
        </form>
        <div className={styles.body}>{content}</div>
      </div>
    </div>
  );
}
