// The one error format of the M3Resp service, and the error of a call that
// got no answer.

import type { FetchBaseQueryError } from '@reduxjs/toolkit/query';

import type { ErrorResponse } from './generated';

export type { ErrorResponse };

const NO_ANSWER: ErrorResponse = {
  code: 'no_answer',
  message: 'The M3Resp service does not answer.',
  severity: 'error',
  recoverable: true,
  step_id: null,
  hint: 'Check that "m3resp gui" still runs, then try again.',
  log_id: null,
};

function isErrorResponse(value: unknown): value is ErrorResponse {
  return (
    typeof value === 'object' &&
    value !== null &&
    typeof (value as { code?: unknown }).code === 'string' &&
    typeof (value as { message?: unknown }).message === 'string'
  );
}

/** Turn the error of a failed call into the one error format. */
export function toErrorResponse(error: unknown): ErrorResponse {
  const data = (error as Partial<FetchBaseQueryError> | undefined)?.data;
  return isErrorResponse(data) ? data : NO_ANSWER;
}
