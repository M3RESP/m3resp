// Vite builds the interface into the Python package, so the wheel ships it.
// During development, `npm run dev` serves the interface on port 5173 and
// sends every /api call to the M3Resp service started with `m3resp gui`.
import { fileURLToPath } from 'node:url';

import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

const SERVICE = 'http://127.0.0.1:43121';

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: fileURLToPath(new URL('../src/m3resp/gui/static', import.meta.url)),
    emptyOutDir: true,
  },
  server: {
    proxy: {
      '/api': { target: SERVICE, ws: true },
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
  },
});
