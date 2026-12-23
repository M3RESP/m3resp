// One step on the canvas, in one of two views:
// - compact: a circle with the step icon and the step name below it; the
//   input dots sit on the left edge of the circle, the output dots on the
//   right edge;
// - detailed: a card with the step name and type in the head, and one row
//   per input and output.
// One thing on the canvas at a time takes the keyboard focus with Tab (see
// useCanvasItem.ts); the canvas component handles the other keys.

import { type DiagramEngine, PortWidget } from '@projectstorm/react-diagrams-core';
import { type CSSProperties, useSyncExternalStore } from 'react';

import { classNames } from '../components/classNames';
import { typeColor } from './artifactTypes';
import type { CanvasStore } from './canvasStore';
import {
  compactDotPlace,
  NODE_SIZE,
  type PortSide,
  type StepNodeModel,
  type StepPortModel,
} from './models';
import styles from './DesignCanvas.module.css';
import { stepIconPath } from './stepIcons';
import { useCanvasItem } from './useCanvasItem';

const MODALITY_CLASS: Record<string, string | undefined> = {
  eit: styles.eit,
  emg: styles.emg,
  ventilator: styles.vent,
};

function portTitle(port: StepPortModel): string {
  const kind = port.side === 'in' ? 'Input' : 'Output';
  const text = `${kind} ${port.artifactName} · ${port.artifactType}`;
  return port.description === '' ? text : `${text}\n${port.description}`;
}

interface DotProps {
  port: StepPortModel;
  engine: DiagramEngine;
  connectingFrom: StepPortModel | null;
  style?: CSSProperties;
}

function PortDot({ port, engine, connectingFrom, style }: DotProps) {
  let state: string | undefined;
  if (connectingFrom !== null && port !== connectingFrom) {
    state = connectingFrom.refusalReason(port) === null ? styles.dotMatch : styles.dotInvalid;
  }
  const shared = port.side === 'shared-in' || port.side === 'shared-out';
  return (
    <PortWidget
      port={port}
      engine={engine}
      className={classNames(
        shared ? styles.sharedDot : styles.dot,
        port.side === 'in' && styles.dotIn,
        state,
      )}
      style={{ ...style, '--port-color': typeColor(port.artifactType) }}
    >
      {!shared && <span className={styles.dotHit} title={portTitle(port)} />}
    </PortWidget>
  );
}

interface StepNodeWidgetProps {
  node: StepNodeModel;
  engine: DiagramEngine;
  store: CanvasStore;
}

export function StepNodeWidget({ node, engine, store }: StepNodeWidgetProps) {
  const { view, connectingFrom } = useSyncExternalStore(store.subscribe, store.getSnapshot);
  const { step, capability } = node;
  const selected = node.isSelected();
  const ins = node.portsOf('in');
  const outs = node.portsOf('out');
  const shared = (['shared-in', 'shared-out'] as PortSide[]).flatMap((side) => node.portsOf(side));
  const iconPath = stepIconPath(step.operation_id, capability?.category);
  const summary = capability?.summary ?? 'M3Resp has no step of this type.';

  const item = useCanvasItem(node, engine, store);

  const icon = (size: number) => (
    <svg
      className={styles.icon}
      width={size}
      height={size}
      viewBox="0 0 20 20"
      fill="none"
      aria-hidden="true"
    >
      <path
        d={iconPath}
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );

  const common = {
    ...item,
    'data-step': step.id,
    'aria-label': `${step.id}: ${summary}`,
    'aria-roledescription': 'step',
  } as const;

  const sharedDots = shared.map((port) => (
    <PortDot
      key={port.getID()}
      port={port}
      engine={engine}
      connectingFrom={null}
      style={
        view === 'compact'
          ? { left: NODE_SIZE.compactWidth / 2, top: NODE_SIZE.compactCircle / 2 }
          : undefined
      }
    />
  ));

  if (view === 'compact') {
    return (
      <div
        {...common}
        className={classNames(
          styles.node,
          styles.compact,
          MODALITY_CLASS[capability?.modality ?? ''],
          selected && styles.selected,
        )}
        title={`${step.id} · ${step.operation_id}`}
      >
        <div className={styles.ring}>{icon(26)}</div>
        {sharedDots}
        {(['in', 'out'] as const).flatMap((side) => {
          const list = side === 'in' ? ins : outs;
          return list.map((port, index) => {
            const place = compactDotPlace(side, index, list.length);
            return (
              <PortDot
                key={port.getID()}
                port={port}
                engine={engine}
                connectingFrom={connectingFrom}
                style={{ left: place.x, top: place.y }}
              />
            );
          });
        })}
        <div className={styles.label}>{step.id.replace(/_/g, '_\u200b')}</div>
      </div>
    );
  }

  const rows = Math.max(ins.length, outs.length);
  return (
    <div
      {...common}
      className={classNames(
        styles.node,
        styles.card,
        MODALITY_CLASS[capability?.modality ?? ''],
        selected && styles.selected,
      )}
    >
      <div className={styles.head} title={`${step.id} · ${step.operation_id}`}>
        <div className={styles.headRow}>
          {icon(16)}
          <span className={styles.stepId}>{step.id}</span>
        </div>
        <div className={styles.operation}>{step.operation_id}</div>
      </div>
      <div className={styles.rows}>
        {sharedDots}
        {Array.from({ length: rows }, (_, index) => {
          const input = ins[index];
          const output = outs[index];
          return (
            <div className={styles.row} key={index}>
              <div className={styles.rowIn}>
                {input !== undefined && (
                  <>
                    <PortDot port={input} engine={engine} connectingFrom={connectingFrom} />
                    <span title={portTitle(input)}>{input.artifactName}</span>
                  </>
                )}
              </div>
              <div className={styles.rowOut}>
                {output !== undefined && (
                  <>
                    <span title={portTitle(output)}>{output.artifactName}</span>
                    <PortDot port={output} engine={engine} connectingFrom={connectingFrom} />
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
