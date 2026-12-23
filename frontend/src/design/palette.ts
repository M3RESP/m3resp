// The content of the palette of 2 · Design: the steps of M3Resp by modality
// and category, and the data that the steps of the open workflow make.

import type { StepCapability, WorkflowGraphView } from '../api/generated';

export type Modality = 'eit' | 'emg' | 'ventilator' | 'general';

export const MODALITIES: readonly Modality[] = ['eit', 'emg', 'ventilator', 'general'];

export const MODALITY_LABELS: Record<Modality, string> = {
  eit: 'EIT',
  emg: 'EMG',
  ventilator: 'Ventilator',
  general: 'General',
};

/** Order of the step categories in the palette; other categories follow by name. */
const CATEGORY_ORDER = [
  'loading',
  'preprocessing',
  'baseline',
  'detection',
  'roi',
  'features',
  'parameters',
  'quality',
  'synchronization',
  'reducer',
  'export',
];

/** Data type of the shared session, which the palette leaves out. */
const SESSION_TYPE = 'm3session';

/** The palette group of a step modality; a step of all modalities is "general". */
export function modalityOf(modality: string | null | undefined): Modality {
  return modality === 'eit' || modality === 'emg' || modality === 'ventilator'
    ? modality
    : 'general';
}

/** The step name without its modality, for example "mdn_filter" for "eit.mdn_filter". */
export function shortStepName(operationId: string): string {
  return operationId.slice(operationId.indexOf('.') + 1);
}

/** Why a step cannot be used, or null when it can. */
export function unavailableReason(step: StepCapability): string | null {
  if (step.capability !== 'missing_optional_dependency') {
    return null;
  }
  const packages = step.optional_packages;
  if (packages.length === 0) {
    return 'Needs a Python package that is not installed.';
  }
  const noun = packages.length === 1 ? 'package' : 'packages';
  return `Needs the Python ${noun} ${packages.join(', ')}, not installed.`;
}

function matches(query: string, ...texts: (string | null | undefined)[]): boolean {
  const wanted = query.trim().toLowerCase();
  return wanted === '' || texts.some((text) => text?.toLowerCase().includes(wanted) === true);
}

function categoryRank(category: string): number {
  const index = CATEGORY_ORDER.indexOf(category);
  return index === -1 ? CATEGORY_ORDER.length : index;
}

export interface OperationCategory {
  name: string;
  steps: StepCapability[];
}

export interface OperationGroup {
  modality: Modality;
  count: number;
  categories: OperationCategory[];
}

/**
 * The steps that match the search text, by modality and then by category.
 * Replaced steps are left out; a workflow that uses one still opens.
 *
 * @param steps All steps of M3Resp.
 * @param query Search text: part of the name, the summary or the category.
 */
export function operationGroups(steps: StepCapability[], query: string): OperationGroup[] {
  const groups: OperationGroup[] = [];
  for (const modality of MODALITIES) {
    const byCategory = new Map<string, StepCapability[]>();
    for (const step of steps) {
      const category = step.category ?? 'other';
      if (
        step.capability === 'deprecated' ||
        modalityOf(step.modality) !== modality ||
        !matches(query, step.name, step.summary, category)
      ) {
        continue;
      }
      byCategory.set(category, [...(byCategory.get(category) ?? []), step]);
    }
    const categories = [...byCategory.entries()]
      .map(([name, members]) => ({ name, steps: members }))
      .sort((a, b) => categoryRank(a.name) - categoryRank(b.name) || a.name.localeCompare(b.name));
    const count = categories.reduce((sum, category) => sum + category.steps.length, 0);
    if (count > 0) {
      groups.push({ modality, count, categories });
    }
  }
  return groups;
}

export interface DataItem {
  /** Name of the data in the workflow: the name that later steps read. */
  name: string;
  type: string;
  description: string;
}

export interface DataGroup {
  modality: Modality;
  count: number;
  steps: { id: string; items: DataItem[] }[];
}

/**
 * The data that the steps of a workflow make, by modality and then by step,
 * in the run order. Only results are listed: no session data and no
 * temporary objects of outside packages.
 *
 * @param workflow The open workflow.
 * @param capabilities The steps of M3Resp, by name.
 * @param query Search text: part of the data name, its type or the step name.
 */
export function availableData(
  workflow: WorkflowGraphView,
  capabilities: ReadonlyMap<string, StepCapability>,
  query: string,
): DataGroup[] {
  const groups = new Map<Modality, DataGroup>();
  for (const step of [...workflow.nodes].sort((a, b) => a.position - b.position)) {
    const capability = capabilities.get(step.operation_id);
    const items = (capability?.output_artifacts ?? [])
      .filter(
        (artifact) =>
          artifact.public &&
          !artifact.compatibility_only &&
          artifact.artifact_type !== SESSION_TYPE,
      )
      .map((artifact) => ({
        name: step.outputs[artifact.name] ?? artifact.name,
        type: artifact.artifact_type,
        description: artifact.description,
      }))
      .filter((item) => matches(query, item.name, item.type, step.id));
    if (items.length === 0) {
      continue;
    }
    const modality = modalityOf(capability?.modality);
    const group = groups.get(modality) ?? { modality, count: 0, steps: [] };
    group.steps.push({ id: step.id, items });
    group.count += items.length;
    groups.set(modality, group);
  }
  return MODALITIES.flatMap((modality) => groups.get(modality) ?? []);
}
