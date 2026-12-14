import { baseApi as api } from './base';
export const addTagTypes = ['system', 'session', 'signals', 'signal_points'] as const;
const injectedRtkApi = api
  .enhanceEndpoints({
    addTagTypes,
  })
  .injectEndpoints({
    endpoints: (build) => ({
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
    }),
    overrideExisting: false,
  });
export { injectedRtkApi as serviceApi };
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
export type HealthResponse = {
  status: 'ok';
  version: string;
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
export const {
  useHealthQuery,
  useReadSessionQuery,
  useUpdateDetailsMutation,
  useLoadSessionMutation,
  useNewSessionMutation,
  useSaveSessionMutation,
  useListSavedSessionsQuery,
  useListSignalsQuery,
  useReadSignalQuery,
} = injectedRtkApi;
