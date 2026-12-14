// 1 · Prepare: a side panel with the steps of the page and the saved
// sequences, and a main column that shows one step at a time with Back and
// Next under it.

import { useRef, useState } from 'react';

import { useListSignalsQuery } from '../api/generated';
import { useAppDispatch } from '../app/hooks';
import { tabOpened } from '../app/uiSlice';
import { HelpTip } from '../components/HelpTip';
import { Pager } from '../components/Pager';
import { PaneStack } from '../components/PaneStack';
import { SidePanel } from '../components/SidePanel';
import { SignalStack } from '../plots/SignalStack';
import styles from './PreparePage.module.css';

const STEPS = [
  {
    name: 'Signals',
    help: 'Load the EIT, EMG and ventilator files of one session and look at their signals.',
  },
  {
    name: 'Synchronization',
    help: 'Line up the clocks of the recordings, so that one time means the same moment in every signal.',
  },
  {
    name: 'Working window',
    help: 'Choose the time ranges to analyse and save them as a sequence. 2 · Design lists the saved sequences under Available data.',
  },
] as const;

export function PreparePage() {
  const dispatch = useAppDispatch();
  const [step, setStep] = useState(0);
  const mainRef = useRef<HTMLDivElement>(null);
  const { data: signals = [], isLoading, isError } = useListSignalsQuery();

  const current = STEPS[step] ?? STEPS[0];
  const next = STEPS[step + 1];

  function show(index: number) {
    setStep(index);
    if (mainRef.current !== null) {
      mainRef.current.scrollTop = 0;
    }
  }

  const stepList = (
    <ol className={styles.steps} aria-label="Steps of 1 · Prepare">
      {STEPS.map((item, index) => (
        <li key={item.name}>
          <button
            type="button"
            className={styles.step}
            aria-current={index === step ? 'step' : undefined}
            onClick={() => {
              show(index);
            }}
          >
            <span className={styles.number}>{index + 1}</span>
            <span className={styles.stepName}>{item.name}</span>
            {index === 0 && signals.length > 0 && (
              <span className={styles.stepMeta}>{signals.length}</span>
            )}
          </button>
        </li>
      ))}
    </ol>
  );

  return (
    <div className={styles.page}>
      <SidePanel label="Session" side="left">
        <PaneStack
          panes={[
            { id: 'steps', title: 'Steps', fit: true, content: stepList },
            {
              id: 'sequences',
              title: 'Saved sequences',
              content: (
                <p className={styles.empty}>
                  No saved sequences yet. Step 3, Working window, saves them.
                </p>
              ),
            },
          ]}
        />
      </SidePanel>

      <div className={styles.main} ref={mainRef}>
        <div className={styles.crumb}>
          <span className={styles.crumbNumber} aria-hidden="true">
            {step + 1}
          </span>
          <h1 className={styles.title}>{current.name}</h1>
          <HelpTip topic={current.name}>{current.help}</HelpTip>
          <span className={styles.crumbPosition}>
            {step + 1} of {STEPS.length}
          </span>
        </div>

        {step === 0 && signals.length > 0 ? (
          <SignalStack title="Signals" signals={signals} syncKey="prepare" />
        ) : (
          <div className={styles.card}>
            {step === 0 ? (
              <>
                <p>{isLoading ? 'Loading the signals…' : 'No signals in this session yet.'}</p>
                {isError && (
                  <p className={styles.error}>The list of signals could not be loaded.</p>
                )}
              </>
            ) : (
              <p>This step needs the recordings of step 1, Signals.</p>
            )}
          </div>
        )}

        <Pager
          position={`Step ${String(step + 1)} of ${String(STEPS.length)} · ${current.name}`}
          hint={
            next === undefined
              ? 'Saved sequences show on 2 · Design under Available data.'
              : `Next: ${next.name}`
          }
          nextLabel={next === undefined ? 'Continue to 2 · Design' : 'Next'}
          onBack={
            step === 0
              ? undefined
              : () => {
                  show(step - 1);
                }
          }
          onNext={() => {
            if (next === undefined) {
              dispatch(tabOpened('design'));
            } else {
              show(step + 1);
            }
          }}
        />
      </div>
    </div>
  );
}
