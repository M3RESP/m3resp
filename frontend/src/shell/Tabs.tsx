// The four tabs. 3 · Check opens after a full run of the workflow, and
// 4 · Results opens after the confirm on 3 · Check.

import { useReadSessionQuery } from '../api/generated';
import { useAppDispatch, useAppSelector } from '../app/hooks';
import { TAB_LABELS, TABS, tabOpened, type TabName } from '../app/uiSlice';
import { Icon } from '../components/Icon';
import styles from './Tabs.module.css';

const LOCK_REASONS: Partial<Record<TabName, string>> = {
  check: 'Run the workflow on 2 · Design first',
  results: 'Confirm the quality checks on 3 · Check first',
};

export function Tabs() {
  const dispatch = useAppDispatch();
  const current = useAppSelector((state) => state.ui.tab);
  const { data } = useReadSessionQuery();
  const stages = data?.session.stages;
  const open: Record<TabName, boolean> = {
    prepare: true,
    design: true,
    check: stages?.check_open ?? false,
    results: stages?.results_open ?? false,
  };

  return (
    <div className={styles.tabs} role="tablist" aria-label="Steps of the work">
      {TABS.map((tab) => {
        const locked = !open[tab];
        return (
          <button
            key={tab}
            type="button"
            role="tab"
            id={`tab-${tab}`}
            aria-controls={`view-${tab}`}
            aria-selected={tab === current}
            aria-disabled={locked}
            title={locked ? LOCK_REASONS[tab] : undefined}
            className={styles.tab}
            onClick={() => {
              if (!locked) dispatch(tabOpened(tab));
            }}
          >
            {TAB_LABELS[tab]}
            {locked && <Icon name="lock" size={12} />}
          </button>
        );
      })}
    </div>
  );
}
