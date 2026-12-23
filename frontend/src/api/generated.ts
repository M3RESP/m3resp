import { baseApi as api } from './base';
export const addTagTypes = [
  'capabilities',
  'graph',
  'system',
  'session',
  'signals',
  'signal_points',
  'workflows',
] as const;
const injectedRtkApi = api
  .enhanceEndpoints({
    addTagTypes,
  })
  .injectEndpoints({
    endpoints: (build) => ({
      readArtifactTypes: build.query<ReadArtifactTypesApiResponse, ReadArtifactTypesApiArg>({
        query: () => ({ url: `/api/artifact-types` }),
        providesTags: ['capabilities'],
      }),
      listCapabilities: build.query<ListCapabilitiesApiResponse, ListCapabilitiesApiArg>({
        query: (queryArg) => ({
          url: `/api/capabilities`,
          params: {
            prefix: queryArg.prefix,
          },
        }),
        providesTags: ['capabilities'],
      }),
      readCapability: build.query<ReadCapabilityApiResponse, ReadCapabilityApiArg>({
        query: (queryArg) => ({
          url: `/api/capabilities/${queryArg.operationId}`,
        }),
        providesTags: ['capabilities'],
      }),
      compileGraph: build.mutation<CompileGraphApiResponse, CompileGraphApiArg>({
        query: (queryArg) => ({
          url: `/api/graph/compile`,
          method: 'POST',
          body: queryArg.compileGraphRequest,
        }),
        invalidatesTags: ['graph'],
      }),
      editGraph: build.mutation<EditGraphApiResponse, EditGraphApiArg>({
        query: (queryArg) => ({
          url: `/api/graph/edit`,
          method: 'POST',
          body: queryArg.editGraphRequest,
        }),
        invalidatesTags: ['graph'],
      }),
      importWorkflow: build.mutation<ImportWorkflowApiResponse, ImportWorkflowApiArg>({
        query: (queryArg) => ({
          url: `/api/graph/import`,
          method: 'POST',
          body: queryArg.importWorkflowRequest,
        }),
        invalidatesTags: ['graph'],
      }),
      newWorkflow: build.query<NewWorkflowApiResponse, NewWorkflowApiArg>({
        query: () => ({ url: `/api/graph/new` }),
        providesTags: ['graph'],
      }),
      validateGraph: build.mutation<ValidateGraphApiResponse, ValidateGraphApiArg>({
        query: (queryArg) => ({
          url: `/api/graph/validate`,
          method: 'POST',
          body: queryArg.validateGraphRequest,
        }),
        invalidatesTags: ['graph'],
      }),
      health: build.query<HealthApiResponse, HealthApiArg>({
        query: () => ({ url: `/api/health` }),
        providesTags: ['system'],
      }),
      readSession: build.query<ReadSessionApiResponse, ReadSessionApiArg>({
        query: () => ({ url: `/api/session` }),
        providesTags: ['session'],
      }),
      updateDetails: build.mutation<UpdateDetailsApiResponse, UpdateDetailsApiArg>({
        query: (queryArg) => ({
          url: `/api/session/details`,
          method: 'PUT',
          body: queryArg.sessionDetails,
        }),
        invalidatesTags: ['session'],
      }),
      loadSession: build.mutation<LoadSessionApiResponse, LoadSessionApiArg>({
        query: (queryArg) => ({
          url: `/api/session/load`,
          method: 'POST',
          body: queryArg.loadSessionRequest,
        }),
        invalidatesTags: ['session', 'signals'],
      }),
      newSession: build.mutation<NewSessionApiResponse, NewSessionApiArg>({
        query: () => ({ url: `/api/session/new`, method: 'POST' }),
        invalidatesTags: ['session', 'signals'],
      }),
      saveSession: build.mutation<SaveSessionApiResponse, SaveSessionApiArg>({
        query: (queryArg) => ({
          url: `/api/session/save`,
          method: 'POST',
          body: queryArg.saveSessionRequest,
        }),
        invalidatesTags: ['session'],
      }),
      listSavedSessions: build.query<ListSavedSessionsApiResponse, ListSavedSessionsApiArg>({
        query: () => ({ url: `/api/session/saved` }),
        providesTags: ['session'],
      }),
      listSignals: build.query<ListSignalsApiResponse, ListSignalsApiArg>({
        query: () => ({ url: `/api/signals` }),
        providesTags: ['signals'],
      }),
      readSignal: build.query<ReadSignalApiResponse, ReadSignalApiArg>({
        query: (queryArg) => ({
          url: `/api/signals/${queryArg.modality}/${queryArg.recording}/${queryArg.signal}`,
          params: {
            width: queryArg.width,
            start: queryArg.start,
            end: queryArg.end,
          },
        }),
        providesTags: ['signal_points'],
      }),
      listWorkflowTemplates: build.query<
        ListWorkflowTemplatesApiResponse,
        ListWorkflowTemplatesApiArg
      >({
        query: () => ({ url: `/api/workflows/templates` }),
        providesTags: ['workflows'],
      }),
      openWorkflowTemplate: build.query<
        OpenWorkflowTemplateApiResponse,
        OpenWorkflowTemplateApiArg
      >({
        query: (queryArg) => ({
          url: `/api/workflows/templates/${queryArg.templateId}`,
        }),
        providesTags: ['workflows'],
      }),
    }),
    overrideExisting: false,
  });
export { injectedRtkApi as serviceApi };
export type ReadArtifactTypesApiResponse = /** status 200 Successful Response */ ArtifactTypeRules;
export type ReadArtifactTypesApiArg = void;
export type ListCapabilitiesApiResponse = /** status 200 Successful Response */ StepCapability[];
export type ListCapabilitiesApiArg = {
  prefix?: string | null;
};
export type ReadCapabilityApiResponse = /** status 200 Successful Response */ StepCapability;
export type ReadCapabilityApiArg = {
  operationId: string;
};
export type CompileGraphApiResponse = /** status 200 Successful Response */ CompiledWorkflowView;
export type CompileGraphApiArg = {
  compileGraphRequest: CompileGraphRequest;
};
export type EditGraphApiResponse = /** status 200 Successful Response */ EditGraphResult;
export type EditGraphApiArg = {
  editGraphRequest: EditGraphRequest;
};
export type ImportWorkflowApiResponse = /** status 200 Successful Response */ WorkflowGraphView;
export type ImportWorkflowApiArg = {
  importWorkflowRequest: ImportWorkflowRequest;
};
export type NewWorkflowApiResponse = /** status 200 Successful Response */ WorkflowGraphView;
export type NewWorkflowApiArg = void;
export type ValidateGraphApiResponse = /** status 200 Successful Response */ ValidationResult;
export type ValidateGraphApiArg = {
  validateGraphRequest: ValidateGraphRequest;
};
export type HealthApiResponse = /** status 200 Successful Response */ HealthResponse;
export type HealthApiArg = void;
export type ReadSessionApiResponse = /** status 200 Successful Response */ SessionView;
export type ReadSessionApiArg = void;
export type UpdateDetailsApiResponse = /** status 200 Successful Response */ SessionView;
export type UpdateDetailsApiArg = {
  sessionDetails: SessionDetails;
};
export type LoadSessionApiResponse = /** status 200 Successful Response */ SessionView;
export type LoadSessionApiArg = {
  loadSessionRequest: LoadSessionRequest;
};
export type NewSessionApiResponse = /** status 200 Successful Response */ SessionView;
export type NewSessionApiArg = void;
export type SaveSessionApiResponse = /** status 200 Successful Response */ SessionView;
export type SaveSessionApiArg = {
  saveSessionRequest: SaveSessionRequest;
};
export type ListSavedSessionsApiResponse = /** status 200 Successful Response */ SavedSession[];
export type ListSavedSessionsApiArg = void;
export type ListSignalsApiResponse = /** status 200 Successful Response */ SignalInfo[];
export type ListSignalsApiArg = void;
export type ReadSignalApiResponse = /** status 200 Successful Response */ SignalTrace;
export type ReadSignalApiArg = {
  modality: 'eit' | 'emg' | 'ventilator';
  recording: string;
  signal: string;
  /** Plot width in pixel columns. */
  width: number;
  /** Start of the time range, in seconds. */
  start?: number | null;
  /** End of the time range, in seconds. */
  end?: number | null;
};
export type ListWorkflowTemplatesApiResponse =
  /** status 200 Successful Response */ WorkflowTemplate[];
export type ListWorkflowTemplatesApiArg = void;
export type OpenWorkflowTemplateApiResponse =
  /** status 200 Successful Response */ WorkflowGraphView;
export type OpenWorkflowTemplateApiArg = {
  templateId: string;
};
export type ArtifactTypeRules = {
  accepted: {
    [key: string]: string[];
  };
  any_type: string;
};
export type ErrorResponse = {
  code: string;
  hint: string | null;
  log_id: string | null;
  message: string;
  recoverable: boolean;
  severity: 'error' | 'fatal';
  step_id: string | null;
};
export type StepArtifactView = {
  artifact_type: string;
  axes: string[] | null;
  compatibility_only: boolean;
  default_context_key: string | null;
  description: string;
  name: string;
  public: boolean;
  required: boolean;
  shape_hint: string | null;
  unit: string | null;
};
export type StepParameterView = {
  advanced: boolean;
  allow_list: boolean;
  choices: unknown[] | null;
  default: unknown;
  description: string;
  maximum: number | null;
  minimum: number | null;
  name: string;
  path_kind: string | null;
  required: boolean;
  unit: string | null;
  value_type: 'boolean' | 'integer' | 'number' | 'string' | 'path' | 'choice' | 'mapping' | 'list';
};
export type StepCapability = {
  alternatives: string[];
  capability: 'available' | 'missing_optional_dependency' | 'deprecated';
  category: string | null;
  deprecated_since: string | null;
  description: string;
  input_artifacts: StepArtifactView[];
  modality: string | null;
  name: string;
  optional_packages: string[];
  output_artifacts: StepArtifactView[];
  parameters: StepParameterView[];
  parameters_reviewed: boolean;
  resource_profile: string | null;
  summary: string;
  version: string | null;
};
export type CompiledStepView = {
  category: string | null;
  id: string;
  input_artifacts: StepArtifactView[];
  input_bindings: {
    [key: string]: string;
  };
  modality: string | null;
  operation_id: string;
  optional_packages: string[];
  output_artifacts: StepArtifactView[];
  output_bindings: {
    [key: string]: string;
  };
  parameters: {
    [key: string]: unknown;
  };
  position: number;
  summary: string;
};
export type CompiledWorkflowView = {
  name: string;
  schema_version: number | null;
  steps: CompiledStepView[];
};
export type GraphEdgeView = {
  context_key: string;
  kind: 'artifact' | 'session' | 'spec_input';
  source_handle: string;
  source_node: string;
  target_handle: string;
  target_node: string;
};
export type ExecutionSettings = {
  error_policy: 'fail_fast';
  seed: number | null;
};
export type ExperimentSettings = {
  mode: string | null;
  run_identifier: string | null;
  selection: string;
  subject_id: string | null;
  timepoint: string | null;
};
export type GraphNodeView = {
  id: string;
  inputs: {
    [key: string]: string | null;
  };
  operation_id: string;
  outputs: {
    [key: string]: string;
  };
  parameters: {
    [key: string]: unknown;
  };
  position: number;
  ui: {
    [key: string]: unknown;
  };
};
export type OutputSettings = {
  checksums: boolean;
  dir: string | null;
  event_csvs: boolean;
  figures: boolean;
  mode: ('automatic' | 'explicit' | 'none') | null;
  parameters_csv: boolean;
  postprocessing: boolean;
  structured_export: boolean;
  summary_json: boolean;
  timestamped: boolean;
};
export type WorkflowGraphView = {
  description: string;
  edges: GraphEdgeView[];
  execution: ExecutionSettings;
  experiment: ExperimentSettings;
  inputs: {
    [key: string]: unknown;
  };
  metadata: {
    [key: string]: unknown;
  };
  name: string;
  nodes: GraphNodeView[];
  outputs: OutputSettings;
  root: string;
  schema_version: number | null;
  ui: {
    [key: string]: unknown;
  };
};
export type CompileGraphRequest = {
  graph: WorkflowGraphView;
};
export type LinkChangeView = {
  after: string | null;
  before: string | null;
  input: string;
  step_id: string;
};
export type DiagnosticView = {
  code: string;
  document_path: string | null;
  message: string;
  operation_id: string | null;
  severity: 'error' | 'warning' | 'info';
  step_id: string | null;
  step_position: number | null;
  suggestion: string | null;
};
export type ValidationResult = {
  is_valid: boolean;
  readiness: DiagnosticView[];
  structural: DiagnosticView[];
};
export type EditGraphResult = {
  changed_links: LinkChangeView[];
  graph: WorkflowGraphView;
  new_step_id: string | null;
  validation: ValidationResult;
};
export type AddStepEdit = {
  after?: string | null;
  kind: 'add_step';
  operation_id: string;
  ui?: {
    [key: string]: unknown;
  };
};
export type LinkEdit = {
  input: string;
  kind: 'link';
  output: string;
  source: string;
  target: string;
};
export type RemoveStepsEdit = {
  kind: 'remove_steps';
  step_ids: string[];
};
export type RenameStepEdit = {
  kind: 'rename_step';
  new_id: string;
  step_id: string;
};
export type SetParametersEdit = {
  kind: 'set_parameters';
  reset?: string[];
  step_id: string;
  values?: {
    [key: string]: unknown;
  };
};
export type SetWorkflowEdit = {
  description?: string | null;
  execution?: ExecutionSettings | null;
  experiment?: ExperimentSettings | null;
  inputs?: {
    [key: string]: unknown;
  } | null;
  kind: 'set_workflow';
  name?: string | null;
  outputs?: OutputSettings | null;
};
export type UnlinkEdit = {
  input: string;
  kind: 'unlink';
  target: string;
};
export type EditGraphRequest = {
  edit:
    | ({
        kind: 'add_step';
      } & AddStepEdit)
    | ({
        kind: 'link';
      } & LinkEdit)
    | ({
        kind: 'remove_steps';
      } & RemoveStepsEdit)
    | ({
        kind: 'rename_step';
      } & RenameStepEdit)
    | ({
        kind: 'set_parameters';
      } & SetParametersEdit)
    | ({
        kind: 'set_workflow';
      } & SetWorkflowEdit)
    | ({
        kind: 'unlink';
      } & UnlinkEdit);
  graph: WorkflowGraphView;
};
export type ImportWorkflowRequest = {
  path: string;
};
export type ValidateGraphRequest = {
  graph: WorkflowGraphView;
  readiness?: boolean;
};
export type HealthResponse = {
  status: 'ok';
  version: string;
};
export type SessionDetails = {
  body_position: ('supine' | 'prone' | 'semi_recumbent' | 'lateral' | 'dynamic' | 'other') | null;
  mode: string;
  notes: string;
  recording_id: string;
  session_state: ('baseline' | 'intervention' | 'recovery' | 'other') | null;
  subject_id: string;
  subject_type: 'adult' | 'neonate';
  timepoint: string;
};
export type SessionStages = {
  check_open: boolean;
  results_open: boolean;
};
export type SessionRecord = {
  created: string;
  details: SessionDetails;
  format: 'm3resp-session';
  format_version: number;
  id: string;
  saved: string | null;
  stages: SessionStages;
};
export type SessionView = {
  folder: string | null;
  session: SessionRecord;
  unsaved_changes: boolean;
};
export type LoadSessionRequest = {
  folder: string;
};
export type SaveSessionRequest = {
  folder?: string | null;
};
export type SavedSession = {
  folder: string;
  id: string;
  saved: string | null;
  subject_id: string;
};
export type SignalInfo = {
  end: number;
  label: string;
  modality: 'eit' | 'emg' | 'ventilator';
  recording: string;
  sample_frequency: number | null;
  samples: number;
  signal: string;
  start: number;
  unit: string;
};
export type SignalTrace = {
  downsampled: boolean;
  end: number;
  info: SignalInfo;
  start: number;
  time: number[];
  values: (number | null)[];
};
export type WorkflowTemplate = {
  description: string;
  id: string;
  modalities: string[];
  name: string;
  step_count: number;
};
export const {
  useReadArtifactTypesQuery,
  useListCapabilitiesQuery,
  useReadCapabilityQuery,
  useCompileGraphMutation,
  useEditGraphMutation,
  useImportWorkflowMutation,
  useNewWorkflowQuery,
  useValidateGraphMutation,
  useHealthQuery,
  useReadSessionQuery,
  useUpdateDetailsMutation,
  useLoadSessionMutation,
  useNewSessionMutation,
  useSaveSessionMutation,
  useListSavedSessionsQuery,
  useListSignalsQuery,
  useReadSignalQuery,
  useListWorkflowTemplatesQuery,
  useOpenWorkflowTemplateQuery,
} = injectedRtkApi;
