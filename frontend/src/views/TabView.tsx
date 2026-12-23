// The page of the open tab. 1 · Prepare and 2 · Design have their own
// page; the other tabs show their name and what the user does on them.

import { useAppSelector } from '../app/hooks';
import { TAB_LABELS, type TabName } from '../app/uiSlice';
import { DesignPage } from './DesignPage';
import { PreparePage } from './PreparePage';
import styles from './TabView.module.css';

const PURPOSE: Record<Exclude<TabName, 'prepare' | 'design'>, string> = {
  check: 'Look at the quality of each breath and confirm or change the quality flags.',
  results: 'Read and export the parameters and figures.',
};

export function TabView() {
  const tab = useAppSelector((state) => state.ui.tab);

  return (
    <main
      className={tab === 'prepare' || tab === 'design' ? styles.page : styles.view}
      id={`view-${tab}`}
      role="tabpanel"
      aria-labelledby={`tab-${tab}`}
      tabIndex={-1}
    >
      {tab === 'prepare' && <PreparePage />}
      {tab === 'design' && <DesignPage />}
      {(tab === 'check' || tab === 'results') && (
        <div className={styles.empty}>
          <h1>{TAB_LABELS[tab]}</h1>
          <p>{PURPOSE[tab]}</p>
        </div>
      )}
    </main>
  );
}
