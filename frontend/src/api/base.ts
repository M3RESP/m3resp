// Base of the calls to the M3Resp service (RTK Query).
//
// All calls go to /api on the same address as the interface, and each call
// carries the access key of this tab. The address is written in full,
// because the Request class of Node (used by the tests) refuses a relative
// address. The calls themselves are in generated.ts, made from openapi.json
// by `npm run generate:api`.

import { createApi, fetchBaseQuery } from '@reduxjs/toolkit/query/react';

import { getToken, TOKEN_HEADER } from './token';

export const baseApi = createApi({
  reducerPath: 'service',
  tagTypes: ['system', 'session'],
  baseQuery: fetchBaseQuery({
    baseUrl: window.location.origin,
    prepareHeaders: (headers) => {
      const token = getToken();
      if (token !== null) {
        headers.set(TOKEN_HEADER, token);
      }
      return headers;
    },
  }),
  endpoints: () => ({}),
});
