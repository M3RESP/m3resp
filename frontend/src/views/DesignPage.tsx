// 2 · Design: the palette at the left, and at the right a bar that opens a
// workflow above the canvas with its steps. The open workflow stays in the
// store, so it is still there when the user comes back from another tab.

import { type DragEvent, type ReactNode, type SubmitEvent, useMemo, useRef, useState } from 'react';

import {
  serviceApi,
  type StepCapability,
  useImportWorkflowMutation,
  useListCapabilitiesQuery,
  useReadArtifactTypesQuery,
  type WorkflowGraphView,
} from '../api/generated';
import { hasUnsavedChanges, type WorkflowSource, workflowOpened } from '../app/designSlice';
import { useAppDispatch, useAppSelector } from '../app/hooks';
import { Button } from '../components/Button';
import { Dialog } from '../components/Dialog';
import { SidePanel } from '../components/SidePanel';
import { type CanvasHandle, DesignCanvas } from '../design/DesignCanvas';
import { afterChanges, changeWorkflow } from '../design/edits';
import { Palette } from '../design/Palette';
import { shortStepName } from '../design/palette';
import { STEP_DRAG_TYPE } from '../design/stepDrag';
import styles from './DesignPage.module.css';

export function DesignPage() {
  const dispatch = useAppDispatch();
  const { workflow, source, canvasView, openCount } = useAppSelector((state) => state.design);
  const unsaved = useAppSelector((state) => hasUnsavedChanges(state.design));
  const [path, setPath] = useState(source?.kind === 'file' ? source.path : '');
  const capabilities = useListCapabilitiesQuery({});
  const rules = useReadArtifactTypesQuery();
  const [importWorkflow, imported] = useImportWorkflowMutation();
  const [openTemplate, template] = serviceApi.endpoints.openWorkflowTemplate.useLazyQuery();
  const openingTemplate = template.isFetching ? (template.originalArgs?.templateId ?? null) : null;
  // Number of the newest open request: an older request that ends later is not shown.
  const lastOpen = useRef(0);
  const canvas = useRef<CanvasHandle>(null);
  /** The workflow to open when the user agrees to lose the changes, or null. */
  const [waiting, setWaiting] = useState<{ open: () => void } | null>(null);

  const byName = useMemo(
    () =>
      new Map<string, StepCapability>((capabilities.data ?? []).map((step) => [step.name, step])),
    [capabilities.data],
  );

  /**
   * Show a workflow when it arrives. A failed call shows its error in the
   * message area. When the user changed the open workflow in the meantime,
   * the page asks first.
   */
  function show(call: Promise<WorkflowGraphView>, from: WorkflowSource): Promise<boolean> {
    lastOpen.current += 1;
    const request = lastOpen.current;
    const before = workflow;
    return call.then(
      async (opened) => {
        const design = await dispatch(afterChanges());
        if (request !== lastOpen.current) {
          return false;
        }
        const open = () => {
          dispatch(workflowOpened({ workflow: opened, source: from }));
        };
        if (design.workflow !== before && hasUnsavedChanges(design)) {
          setWaiting({ open });
          return false;
        }
        open();
        return true;
      },
      () => false,
    );
  }

  /** Open at once, or ask first when the open workflow has unsaved changes. */
  function openWhenSaved(open: () => void) {
    if (unsaved) {
      setWaiting({ open });
    } else {
      open();
    }
  }

  function openFile(event: SubmitEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = path.trim();
    if (trimmed !== '') {
      openWhenSaved(() => {
        void show(importWorkflow({ importWorkflowRequest: { path: trimmed } }).unwrap(), {
          kind: 'file',
          path: trimmed,
        });
      });
    }
  }

  function openReadyMade(id: string) {
    openWhenSaved(() => {
      void show(openTemplate({ templateId: id }).unwrap(), { kind: 'template', id });
    });
  }

  function openNew(): Promise<boolean> {
    // One read, without a subscription: a subscribed call runs again after every edit.
    const call = dispatch(
      serviceApi.endpoints.newWorkflow.initiate(undefined, {
        subscribe: false,
        forceRefetch: true,
      }),
    );
    return show(call.unwrap(), { kind: 'new' });
  }

  /** Add a step to the canvas. Without an open workflow, a new one starts with this step. */
  function addStep(operationId: string) {
    if (workflow !== null) {
      canvas.current?.addStep(operationId);
      return;
    }
    void openNew().then((opened) => {
      if (opened) {
        void dispatch(
          changeWorkflow(`Add ${shortStepName(operationId)}`, [
            { kind: 'add_step', operation_id: operationId, ui: { x: 0, y: 0 } },
          ]),
        );
      }
    });
  }

  let content: ReactNode;
  if (capabilities.isError || rules.isError) {
    content = (
      <p className={styles.note}>The list of steps could not be read from the M3Resp service.</p>
    );
  } else if (capabilities.data === undefined || rules.data === undefined) {
    content = <p className={styles.note}>Reading the steps of M3Resp…</p>;
  } else if (workflow === null) {
    content = (
      <div
        className={styles.start}
        onDragOver={(event: DragEvent) => {
          if (event.dataTransfer.types.includes(STEP_DRAG_TYPE)) {
            event.preventDefault();
          }
        }}
        onDrop={(event: DragEvent) => {
          const operationId = event.dataTransfer.getData(STEP_DRAG_TYPE);
          if (operationId !== '') {
            event.preventDefault();
            addStep(operationId);
          }
        }}
      >
        <p className={styles.note}>
          {imported.isLoading || openingTemplate !== null
            ? 'Opening the workflow…'
            : 'Open a workflow file, or a ready-made workflow from the palette, to show its steps. To start with an empty canvas, use New.'}
        </p>
      </div>
    );
  } else {
    content = (
      <DesignCanvas
        key={openCount}
        ref={canvas}
        graph={workflow}
        capabilities={byName}
        rules={rules.data}
        savedView={canvasView}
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
            onAddStep={addStep}
          />
        )}
      </SidePanel>
      <div className={styles.main}>
        <form className={styles.openBar} onSubmit={openFile}>
          <Button
            onClick={() => {
              openWhenSaved(() => {
                void openNew();
              });
            }}
          >
            New
          </Button>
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
          {workflow !== null && <span className={styles.workflowName}>{workflow.name}</span>}
          <span className={styles.unsaved} role="status">
            {unsaved && 'Changes not saved'}
          </span>
        </form>
        <div className={styles.body}>{content}</div>
      </div>
      {waiting !== null && workflow !== null && (
        <Dialog
          title="Open another workflow?"
          onClose={() => {
            setWaiting(null);
          }}
          actions={
            <>
              <Button
                kind="quiet"
                onClick={() => {
                  setWaiting(null);
                }}
              >
                Cancel
              </Button>
              <Button
                kind="primary"
                onClick={() => {
                  setWaiting(null);
                  waiting.open();
                }}
              >
                Open anyway
              </Button>
            </>
          }
        >
          The changes in {workflow.name} are not saved. They are lost when another workflow opens.
        </Dialog>
      )}
    </div>
  );
}
