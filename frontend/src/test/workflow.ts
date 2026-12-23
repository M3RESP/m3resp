// A small workflow graph and its steps for the tests of 2 · Design.

import type {
  ArtifactTypeRules,
  GraphEdgeView,
  GraphNodeView,
  StepArtifactView,
  StepCapability,
  WorkflowGraphView,
  WorkflowTemplate,
} from '../api/generated';

export const RULES: ArtifactTypeRules = {
  any_type: 'any',
  accepted: {
    signal: ['eit_impedance_waveform', 'eit_pixel_signal'],
    breaths: ['breath_event_list', 'interval_data'],
  },
};

export function artifact(
  name: string,
  type: string,
  extra: Partial<StepArtifactView> = {},
): StepArtifactView {
  return {
    name,
    artifact_type: type,
    required: true,
    default_context_key: null,
    description: `The ${name}.`,
    unit: null,
    axes: null,
    shape_hint: null,
    public: true,
    compatibility_only: false,
    ...extra,
  };
}

export function capability(
  name: string,
  inputs: StepArtifactView[],
  outputs: StepArtifactView[],
): StepCapability {
  return {
    name,
    summary: `Summary of ${name}.`,
    description: '',
    modality: name.split('.')[0] ?? null,
    category: 'preprocessing',
    parameters: [],
    parameters_reviewed: true,
    input_artifacts: inputs,
    output_artifacts: outputs,
    alternatives: [],
    optional_packages: [],
    resource_profile: null,
    version: null,
    deprecated_since: null,
    capability: 'available',
  };
}

export const CAPABILITIES: StepCapability[] = [
  capability(
    'eit.load',
    [artifact('session', 'm3session')],
    [artifact('raw_eit', 'eit_pixel_signal')],
  ),
  capability(
    'eit.mdn_filter',
    [artifact('signal', 'eit_pixel_signal'), artifact('session', 'm3session')],
    [
      artifact('filtered_eit', 'eit_pixel_signal'),
      artifact('filter_captures', 'diagnostic_summary', { public: false }),
    ],
  ),
  capability(
    'eit.detect_breaths',
    [artifact('signal', 'signal'), artifact('breaths', 'breaths')],
    [artifact('breath_intervals', 'interval_data')],
  ),
];

export function capabilityMap(): Map<string, StepCapability> {
  return new Map(CAPABILITIES.map((step) => [step.name, step]));
}

function node(id: string, operation: string, position: number): GraphNodeView {
  return {
    id,
    operation_id: operation,
    position,
    inputs: {},
    parameters: {},
    outputs: {},
    ui: {},
  };
}

function edge(
  source: string,
  sourceHandle: string,
  target: string,
  targetHandle: string,
  kind: GraphEdgeView['kind'] = 'artifact',
): GraphEdgeView {
  return {
    source_node: source,
    source_handle: sourceHandle,
    target_node: target,
    target_handle: targetHandle,
    context_key: kind === 'session' ? targetHandle : sourceHandle,
    kind,
  };
}

/** load → filter → breaths, and two session data from load to breaths. */
export function smallGraph(): WorkflowGraphView {
  return {
    name: 'small',
    schema_version: 1,
    description: '',
    inputs: {},
    metadata: {},
    execution: { error_policy: 'fail_fast', seed: null },
    outputs: {
      dir: null,
      mode: null,
      timestamped: true,
      summary_json: true,
      event_csvs: true,
      parameters_csv: false,
      postprocessing: false,
      structured_export: false,
      figures: false,
      checksums: false,
    },
    experiment: {
      subject_id: null,
      mode: null,
      timepoint: null,
      run_identifier: null,
      selection: 'selected',
    },
    root: '/data',
    nodes: [
      node('load', 'eit.load', 0),
      node('filter', 'eit.mdn_filter', 1),
      node('breaths', 'eit.detect_breaths', 2),
    ],
    edges: [
      edge('load', 'raw_eit', 'filter', 'signal'),
      edge('filter', 'filtered_eit', 'breaths', 'signal'),
      edge('load', 'session.raw.eit', 'breaths', 'session.raw.eit', 'session'),
      edge('load', 'session.signals', 'breaths', 'session.signals', 'session'),
    ],
  };
}

export const TEMPLATES: WorkflowTemplate[] = [
  {
    id: 'eit',
    name: 'eit-full',
    description: 'Full EIT analysis.',
    modalities: ['eit'],
    step_count: 14,
  },
];
