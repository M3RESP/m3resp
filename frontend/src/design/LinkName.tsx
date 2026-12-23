import { useSyncExternalStore } from 'react';

import type { CanvasStore } from './canvasStore';
import styles from './DesignCanvas.module.css';
import { linkEnd, type StepLinkModel } from './models';

/** The name of the data at the middle of its link, in the detailed view. */
export function LinkName({ link, store }: { link: StepLinkModel; store: CanvasStore }) {
  const { view } = useSyncExternalStore(store.subscribe, store.getSnapshot);
  const [first] = link.data;
  if (view !== 'detailed' || first === undefined || linkEnd(link) === null) {
    return null;
  }
  const [from, to] = [link.getFirstPoint(), link.getLastPoint()];
  return (
    <text
      className={styles.linkName}
      x={(from.getX() + to.getX()) / 2}
      y={(from.getY() + to.getY()) / 2 - 5}
    >
      {link.data.length === 1 ? first.output : `${String(link.data.length)} links`}
    </text>
  );
}
