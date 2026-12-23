// The palette of 2 · Design, in the left side panel:
// - Steps: the steps of M3Resp by modality and category (Operations), and
//   the ready-made workflows (Workflows). A click adds a step to the canvas,
//   and the user can also drag it there;
// - Available data: the data that the steps of the open workflow make.
// Each list has sections per modality; one section is open at a time, and
// a search opens every section with a match.

import { type KeyboardEvent, type ReactNode, useId, useMemo, useState } from 'react';

import {
  type StepCapability,
  useListWorkflowTemplatesQuery,
  type WorkflowGraphView,
} from '../api/generated';
import type { WorkflowSource } from '../app/designSlice';
import { classNames } from '../components/classNames';
import { Icon } from '../components/Icon';
import { PaneStack } from '../components/PaneStack';
import { typeColor } from './artifactTypes';
import {
  availableData,
  type Modality,
  MODALITY_LABELS,
  modalityOf,
  operationGroups,
  shortStepName,
  unavailableReason,
} from './palette';
import styles from './Palette.module.css';
import { STEP_DRAG_TYPE } from './stepDrag';
import { categoryIconPath, stepIconPath } from './stepIcons';

const MODALITY_CLASS: Record<Modality, string | undefined> = {
  eit: styles.eit,
  emg: styles.emg,
  ventilator: styles.vent,
  general: styles.general,
};

function LineIcon({ path, size }: { path: string; size: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path
        d={path}
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function sentenceCase(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1).replaceAll('_', ' ');
}

/**
 * The search text of a list and its open sections. Without a search, one
 * section is open at a time, the first one at the start. During a search,
 * every section is open until the user closes it.
 */
function useSearchList() {
  const [query, setQueryText] = useState('');
  const [open, setOpen] = useState<Modality | 'none' | null>(null);
  const [closedInSearch, setClosedInSearch] = useState<ReadonlySet<Modality>>(new Set());
  const searching = query.trim() !== '';

  function isOpen(modality: Modality, first: Modality | undefined): boolean {
    if (searching) {
      return !closedInSearch.has(modality);
    }
    return open === null ? modality === first : open === modality;
  }

  return {
    query,
    searching,
    isOpen,
    setQuery: (text: string) => {
      setQueryText(text);
      setClosedInSearch(new Set());
    },
    toggle: (modality: Modality, first: Modality | undefined) => {
      const wasOpen = isOpen(modality, first);
      if (searching) {
        const closed = new Set(closedInSearch);
        if (wasOpen) {
          closed.add(modality);
        } else {
          closed.delete(modality);
        }
        setClosedInSearch(closed);
      } else {
        setOpen(wasOpen ? 'none' : modality);
      }
    },
  };
}

interface SectionProps {
  modality: Modality;
  count: number;
  open: boolean;
  onToggle: () => void;
  children: ReactNode;
}

function Section({ modality, count, open, onToggle, children }: SectionProps) {
  const bodyId = useId();
  return (
    <section className={classNames(styles.section, MODALITY_CLASS[modality])}>
      <h3 className={styles.sectionHeading}>
        <button
          type="button"
          className={styles.sectionHead}
          aria-expanded={open}
          aria-controls={bodyId}
          onClick={onToggle}
        >
          <span className={styles.chevron}>
            <Icon name="chevronRight" size={12} />
          </span>
          <span className={styles.dot} aria-hidden="true" />
          {MODALITY_LABELS[modality]}
          <span className={styles.count}>{count}</span>
        </button>
      </h3>
      <div id={bodyId} hidden={!open}>
        {children}
      </div>
    </section>
  );
}

function SearchField({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <input
      className={styles.search}
      type="search"
      placeholder={`${label}…`}
      aria-label={label}
      value={value}
      onChange={(event) => {
        onChange(event.target.value);
      }}
    />
  );
}

type StepsView = 'icons' | 'list';

interface OperationListProps {
  steps: StepCapability[];
  total: number;
  onAdd: (operationId: string) => void;
}

function OperationList({ steps, total, onAdd }: OperationListProps) {
  const [view, setView] = useState<StepsView>('icons');
  const list = useSearchList();
  const { query } = list;
  const groups = useMemo(() => operationGroups(steps, query), [steps, query]);

  return (
    <div className={styles.panel}>
      <div className={styles.searchRow}>
        <SearchField
          label={`Search ${String(total)} steps`}
          value={query}
          onChange={list.setQuery}
        />
        <div className={styles.viewSwitch} role="group" aria-label="View of the steps">
          {(['icons', 'list'] as const).map((option) => (
            <button
              key={option}
              type="button"
              aria-pressed={view === option}
              onClick={() => {
                setView(option);
              }}
            >
              {option === 'icons' ? 'Icons' : 'List'}
            </button>
          ))}
        </div>
      </div>
      <div className={styles.scroll}>
        {groups.length === 0 && <p className={styles.empty}>No step matches “{query.trim()}”.</p>}
        {groups.map((group) => {
          const first = groups[0]?.modality;
          return (
            <Section
              key={group.modality}
              modality={group.modality}
              count={group.count}
              open={list.isOpen(group.modality, first)}
              onToggle={() => {
                list.toggle(group.modality, first);
              }}
            >
              {group.categories.map((category) => (
                <div key={category.name} className={styles.category}>
                  <div className={styles.categoryHead}>
                    <span className={styles.categoryIcon}>
                      <LineIcon path={categoryIconPath(category.name)} size={15} />
                    </span>
                    <span className={styles.categoryName}>{sentenceCase(category.name)}</span>
                    <span className={styles.count}>{category.steps.length}</span>
                  </div>
                  <ul className={view === 'icons' ? styles.grid : styles.list}>
                    {category.steps.map((step) => {
                      const reason = unavailableReason(step);
                      return (
                        <li key={step.name}>
                          <button
                            type="button"
                            className={classNames(
                              styles.step,
                              view === 'icons' ? styles.tile : styles.row,
                              reason !== null && styles.unavailable,
                            )}
                            title={reason === null ? step.summary : `${step.summary}\n${reason}`}
                            draggable
                            onDragStart={(event) => {
                              event.dataTransfer.setData(STEP_DRAG_TYPE, step.name);
                              event.dataTransfer.effectAllowed = 'copy';
                            }}
                            onClick={() => {
                              onAdd(step.name);
                            }}
                          >
                            {view === 'icons' ? (
                              <>
                                <span className={styles.stepIcon}>
                                  <LineIcon
                                    path={stepIconPath(step.name, step.category)}
                                    size={18}
                                  />
                                </span>
                                <span className={styles.tileName}>{shortStepName(step.name)}</span>
                              </>
                            ) : (
                              <>
                                <span className={styles.rowName}>{shortStepName(step.name)}</span>
                                <span className={styles.rowSummary}>{step.summary}</span>
                              </>
                            )}
                            {reason !== null && <span className={styles.missing}>{reason}</span>}
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </Section>
          );
        })}
      </div>
    </div>
  );
}

interface TemplateListProps {
  source: WorkflowSource | null;
  opening: string | null;
  onOpen: (id: string) => void;
}

function TemplateList({ source, opening, onOpen }: TemplateListProps) {
  const templates = useListWorkflowTemplatesQuery();

  if (templates.isError) {
    return <p className={styles.empty}>The ready-made workflows could not be read.</p>;
  }
  if (templates.data === undefined) {
    return <p className={styles.empty}>Reading the ready-made workflows…</p>;
  }
  return (
    <div className={styles.scroll}>
      <p className={styles.intro}>
        Open a ready-made workflow as a start. It takes the place of the workflow on the canvas.
      </p>
      <ul className={styles.templates}>
        {templates.data.map((template) => {
          const isOpen = source?.kind === 'template' && source.id === template.id;
          return (
            <li key={template.id}>
              <button
                type="button"
                className={styles.template}
                aria-current={isOpen ? 'true' : undefined}
                aria-busy={opening === template.id}
                aria-disabled={opening !== null}
                onClick={() => {
                  if (opening === null) {
                    onOpen(template.id);
                  }
                }}
              >
                <span className={styles.templateHead}>
                  <span className={styles.swatches} aria-hidden="true">
                    {template.modalities.map((modality) => (
                      <span key={modality} className={MODALITY_CLASS[modalityOf(modality)]} />
                    ))}
                  </span>
                  <span className={styles.templateName}>{template.name}</span>
                  <span className={styles.count}>
                    {opening === template.id
                      ? 'Opening…'
                      : isOpen
                        ? 'Open'
                        : `${String(template.step_count)} steps`}
                  </span>
                </span>
                <span className={styles.templateText}>{template.description}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

const STEP_TABS = [
  { id: 'operations', label: 'Operations' },
  { id: 'workflows', label: 'Workflows' },
] as const;

type StepTab = (typeof STEP_TABS)[number]['id'];

interface StepsPartProps {
  steps: StepCapability[];
  total: number;
  templates: TemplateListProps;
  onAdd: (operationId: string) => void;
}

function StepsPart({ steps, total, templates, onAdd }: StepsPartProps) {
  const baseId = useId();
  const [tab, setTab] = useState<StepTab>('operations');

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') {
      return;
    }
    event.preventDefault();
    const next = tab === 'operations' ? 'workflows' : 'operations';
    setTab(next);
    document.getElementById(`${baseId}-${next}-tab`)?.focus();
  }

  return (
    <div className={styles.panel}>
      <div className={styles.tabs} role="tablist" aria-label="Steps" onKeyDown={onKeyDown}>
        {STEP_TABS.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            id={`${baseId}-${item.id}-tab`}
            className={styles.tab}
            aria-selected={tab === item.id}
            aria-controls={`${baseId}-${item.id}`}
            tabIndex={tab === item.id ? 0 : -1}
            onClick={() => {
              setTab(item.id);
            }}
          >
            {item.label}
          </button>
        ))}
      </div>
      {STEP_TABS.map((item) => (
        <div
          key={item.id}
          id={`${baseId}-${item.id}`}
          className={styles.tabPanel}
          role="tabpanel"
          aria-labelledby={`${baseId}-${item.id}-tab`}
          hidden={tab !== item.id}
        >
          {item.id === 'operations' ? (
            <OperationList steps={steps} total={total} onAdd={onAdd} />
          ) : (
            <TemplateList {...templates} />
          )}
        </div>
      ))}
    </div>
  );
}

function DataList({
  workflow,
  capabilities,
}: {
  workflow: WorkflowGraphView;
  capabilities: ReadonlyMap<string, StepCapability>;
}) {
  const list = useSearchList();
  const { query } = list;
  const groups = useMemo(
    () => availableData(workflow, capabilities, query),
    [workflow, capabilities, query],
  );

  return (
    <div className={styles.panel}>
      <div className={styles.searchRow}>
        <SearchField label="Search data" value={query} onChange={list.setQuery} />
      </div>
      <div className={styles.scroll}>
        {groups.length === 0 && (
          <p className={styles.empty}>
            {list.searching
              ? `No data matches “${query.trim()}”.`
              : 'The steps of this workflow make no data to show.'}
          </p>
        )}
        {groups.map((group) => {
          const first = groups[0]?.modality;
          return (
            <Section
              key={group.modality}
              modality={group.modality}
              count={group.count}
              open={list.isOpen(group.modality, first)}
              onToggle={() => {
                list.toggle(group.modality, first);
              }}
            >
              {group.steps.map((step) => (
                <div key={step.id}>
                  <div className={styles.dataStep}>{step.id}</div>
                  <ul className={styles.list}>
                    {step.items.map((item) => (
                      <li
                        key={item.name}
                        className={styles.dataRow}
                        title={`${item.name} · ${item.type}\n${item.description}`}
                      >
                        <span
                          className={styles.typeDot}
                          style={{ background: typeColor(item.type) }}
                          aria-hidden="true"
                        />
                        <span className={styles.rowName}>{item.name}</span>
                        <span className={styles.dataType}>{item.type}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </Section>
          );
        })}
      </div>
    </div>
  );
}

interface PaletteProps {
  steps: StepCapability[];
  capabilities: ReadonlyMap<string, StepCapability>;
  workflow: WorkflowGraphView | null;
  source: WorkflowSource | null;
  /** The ready-made workflow that is opening, or null. */
  openingTemplate: string | null;
  onOpenTemplate: (id: string) => void;
  onAddStep: (operationId: string) => void;
}

export function Palette({
  steps,
  capabilities,
  workflow,
  source,
  openingTemplate,
  onOpenTemplate,
  onAddStep,
}: PaletteProps) {
  const dataCount = useMemo(
    () =>
      workflow === null
        ? 0
        : availableData(workflow, capabilities, '').reduce((sum, group) => sum + group.count, 0),
    [workflow, capabilities],
  );
  const stepCount = useMemo(
    () => operationGroups(steps, '').reduce((sum, group) => sum + group.count, 0),
    [steps],
  );

  return (
    <PaneStack
      panes={[
        {
          id: 'steps',
          title: 'Steps',
          share: 65,
          count: String(stepCount),
          content: (
            <StepsPart
              steps={steps}
              total={stepCount}
              onAdd={onAddStep}
              templates={{ source, opening: openingTemplate, onOpen: onOpenTemplate }}
            />
          ),
        },
        {
          id: 'data',
          title: 'Available data',
          share: 35,
          count: String(dataCount),
          content:
            workflow === null ? (
              <p className={styles.empty}>
                No data yet. Open a workflow to see the data that its steps make.
              </p>
            ) : (
              <DataList workflow={workflow} capabilities={capabilities} />
            ),
        },
      ]}
    />
  );
}
