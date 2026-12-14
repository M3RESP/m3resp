// The page of the open tab. 1 · Prepare has its own page; the other tabs
// show their name and what the user does on them.

import { useAppSelector } from '../app/hooks';
import { TAB_LABELS, type TabName } from '../app/uiSlice';
import { PreparePage } from './PreparePage';
import styles from './TabView.module.css';

const PURPOSE: Record<Exclude<TabName, 'prepare'>, string> = {
  design: 'Build the workflow from steps, set their parameters, then validate and run it.',
  check: 'Look at the quality of each breath and confirm or change the quality flags.',
  results: 'Read and export the parameters and figures.',
};

export function TabView() {
  const tab = useAppSelector((state) => state.ui.tab);

  return (
    <main
      className={tab === 'prepare' ? styles.page : styles.view}
      id={`view-${tab}`}
      role="tabpanel"
      aria-labelledby={`tab-${tab}`}
    >
      {tab === 'prepare' ? (
        <PreparePage />
      ) : (
        <div className={styles.empty}>
          <h1>{TAB_LABELS[tab]}</h1>
          <p>{PURPOSE[tab]}</p>
        </div>
      )}
    </main>
  );
}
