# M3Resp interface

The source code of the M3Resp web interface: React and TypeScript, built with Vite. `m3resp gui` serves the built files and opens them in the web browser.

```bash
npm ci              # install the packages once
npm run dev         # development server on port 5173; needs `m3resp gui --no-browser`
npm run build       # build into ../src/m3resp/gui/static/
npm test            # Vitest
npm run lint        # ESLint
npm run typecheck   # TypeScript
```

The developer guide page "M3Resp Stage 4" (`docs/developer/stage4.md`) describes the tools, the folders and the rules of the interface.
