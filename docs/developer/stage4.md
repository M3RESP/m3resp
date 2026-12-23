# M3Resp Stage 4

Stage 4 builds the M3Resp interface: a local web page for researchers who prepare recordings, design a workflow, check the quality and read the results without Python code. The interface talks to a small local service, and the service calls the M3Resp engine. Python scripts, `m3resp run` and the interface therefore give the same results.

## How M3Resp opens

`m3resp gui` starts the service on `127.0.0.1` and opens the interface as a tab in the default web browser. The recordings stay on the computer of the user.

```bash
pip install "m3resp[gui]"
m3resp gui
```

The service uses port 43121. When this port is in use, it takes a free port. At each start, the service makes a new random access key and puts it in the start address, for example `http://127.0.0.1:43121/?token=...`. The interface keeps the key for the life of the tab and sends it with every call in the `X-M3Resp-Token` header. The service refuses calls without the key, so other programs and web pages on the same computer cannot read the session. It also refuses calls to a host name other than `127.0.0.1` or `localhost`.

The service keeps the saved sessions and its log file in `~/M3Resp`; `--data-dir` sets another folder. Each saved session is a folder with a `session.json` file. An error that the service did not expect goes to the log file `logs/m3resp_gui.log` with a short log id, and the interface shows that id.

An installed launcher (Tauri 2) will start the same service for users who do not use Python.

## The four tabs

| Tab | What the user does |
|---|---|
| 1 · Prepare | Load the EIT, EMG and ventilator files, merge file sections, look at the raw signals, synchronize the recordings and choose the working windows |
| 2 · Design | Build the workflow on a canvas of steps and links, set the parameters, validate and run it |
| 3 · Check | Look at the quality of each breath and each result, and confirm or change the quality flags |
| 4 · Results | Read and export the parameters and figures |

3 · Check comes before 4 · Results: the user confirms the quality before the numbers show. These four tabs replace the three sections (data preparation, workflow design, results review) of {doc}`stage3`.

## Tools

| Part | Tool |
|---|---|
| Science engine | Python: NumPy, SciPy, pandas, pydantic |
| Service | FastAPI, run by uvicorn |
| Interface | React and TypeScript, built with Vite |
| State of the interface | Redux Toolkit; RTK Query for the calls to the service |
| Workflow canvas | `@projectstorm/react-diagrams` (MIT licence) |
| Signal plots | uPlot |
| Static figures | Matplotlib, drawn by the service |
| Tests | pytest for the service; Vitest and React Testing Library for the interface |
| Launcher | Tauri 2, with the service packed by PyInstaller |

All tools are free and open source.

## Folders

| Folder | Contents |
|---|---|
| `src/m3resp/gui/` | The service: `app.py` (the FastAPI application), `server.py` (start, port, browser), `access.py` (access key), `models.py` (the shape of each answer and request), `errors.py` (the error format), `session_store.py` (the open session and the session folders), `signal_store.py` (the signals that the plots show), `demo.py` (synthetic signals to check the plots), `openapi.py` (writes the description of the calls), `routes/` (the calls, one module per part of the interface) |
| `src/m3resp/gui/static/` | The built interface. `npm run build` writes it; git does not keep it. The wheel ships it. |
| `frontend/` | The source code of the interface: `src/components/` (parts used on every tab), `src/plots/` (signal plots), `src/views/` (the pages of the tabs), `src/shell/` (top bar, menus, messages). `openapi.json` describes the calls of the service; `src/api/generated.ts` holds the TypeScript types and the call functions that come from it. |
| `tests/gui/` | Tests of the service |

All calls of the service start with `/api`. The built interface is served at `/`.

## Rules for the service

The service is thin: it turns a call of the interface into a call of the engine, and the result of the engine into JSON.

- The modules under `src/m3resp/gui/` do not import `m3resp.adapters`, `eitprocessing` or `resurfemg`. `tests/gui/test_import_boundary.py` checks this.
- The interface gets steps, parameters, units, limits and warnings from the step registry. TypeScript code holds no science, no default values, no units and no limits.
- Only JSON data goes to the interface. Signals go through a separate call that returns a downsampled preview.

## Errors

Every failed call answers with the same JSON fields: `code` (a short fixed name such as `session_not_found`), `message` and `hint` in plain language, `severity`, `recoverable`, `step_id` and `log_id`. The interface shows the message and the hint in the message area at the bottom right.

## Change a workflow

2 · Design changes a workflow through one call, `POST /api/graph/edit`. The request holds the workflow graph and one change: `add_step`, `remove_steps`, `link`, `unlink`, `set_parameters`, `rename_step` or `set_workflow`. The answer holds the new graph, its problems, the id of a new step, and the inputs that now get their data from another step. If a change is not possible, the call answers with status 409 and the code `edit_refused`.

The rules are in `m3resp.workflows.graph_edit`, so Python code can use the same functions:

- The name of the data and the order of the steps make the links: an input reads the data that the latest earlier step wrote under this name. `add_step` and `link` therefore also choose the place of a step in the order.
- An output of a new step whose name is in use gets a number, for example `baseline_2`.
- A new link to a step that runs earlier than its source changes the order. The steps that depend on it move along.
- A change is refused when another step would get different data by it. Session data is the exception: for example, the breath detection reads the latest processed EMG, so it follows an envelope step that moves behind the ECG removal. The answer lists such changes.

`GET /api/graph/new` gives a workflow without steps. The button "New" uses it.

In the front end, `design/edits.ts` sends the changes one after the other, because each change starts from the workflow of the answer before. The store (`app/designSlice.ts`) keeps the open workflow, the workflow as it was opened, and the last 100 changes for undo and redo. A change of the picture (places, notes, arrows and boxes), undo and redo stay in the store and make no call.

The canvas (`design/DesignCanvas.tsx`) draws the workflow of the store. After a change, `design/diagram.ts` adds, removes and renews only the steps and links that are different, so the zoom, the selection and the keyboard focus stay.

A workflow file keeps the picture under `metadata.ui`: `nodes` with the place of each step, `notes`, `arrows` and `groups` (the boxes). A step in a box has the id of the box as `group` in its entry. The picture has no effect on a run. `WorkflowGraph.ui` holds the entries other than `nodes`, also those that the interface does not know. The functions that read and change the picture are in `design/picture.ts`.

- A box has a name and holds steps. A closed box shows as one card, with one line for all links to the same step or box. An open box shows as a frame around its steps. When a box opens, the steps to the right of it and below it make space. The entry `space` of the box holds how far each of them moved, and they go back when the box closes. A step that the user moved in between keeps its new place. If one of these steps would cover another step when it goes back, all of them stay where they are.
- A step that is dropped inside the frame of an open box joins the box.
- The ready-made workflows open with their steps in closed boxes.
- A step without a place in the file gets one when the workflow opens. The other steps keep their places.
- Of two notes, arrows or boxes with the same id, the canvas shows the first one. The other one stays in the file.

"Arrange" (`design/arrange.ts`) puts each step to the right of the steps that it reads data from. EIT, EMG, ventilator and general steps each get their own band. Within a column, it looks for the order with few crossing links, few links behind a step, and a small picture height. The result is the same each time. Notes and arrows keep their places.

| To do this | With the mouse | With the keyboard |
|---|---|---|
| Add a step | Click or drag it from the palette; double-click the empty canvas | "Add a step" in the toolbar |
| Link two steps | Drag from an output dot to an input dot or to a step | Shift + F10 on the step, "Link to…" |
| Add a step with a link | Drag from an output dot to the empty canvas | Shift + F10, "Add a step after this…" |
| Remove a link | Click it and press Delete, or right-click it | Shift + F10, "Remove a link…" |
| Select more steps | Shift + click, or draw a rectangle around them | Shift + arrow keys |
| Remove steps, notes or arrows | Select them, then press Delete | Delete |
| Move a step, note, arrow or box | Drag it; drag an open box at its name | Alt + arrow keys; a step goes over the steps in its way |
| Go to another step | Click it | Arrow keys; they follow the links |
| Write a note, draw an arrow | "Note" and "Arrow" in the toolbar; double-click a note to change its text | "Note" and "Arrow" in the toolbar; Enter on a note |
| Put steps into a box | Select them, then "Pack" in the toolbar | Shift + F10, "Pack … steps into a box" |
| Open or close a box | "Open" or "Close" on the box | Enter on a closed box; Shift + F10 on a step, "Close …" |
| Rename a box, or take it away | Right-click it | Shift + F10 on the closed box |
| Undo, redo | Toolbar | Ctrl + Z, Ctrl + Y |

## Signal plots

The signal plots draw with uPlot. A plot gets at most two points per pixel column of the time range, the smallest and the largest value (`m3resp.visualization.downsample_min_max`). The call is `GET /api/signals/{modality}/{recording}/{signal}?width=&start=&end=`. A 30-minute EMG recording at 2048 Hz has 3.7 million samples, and a plot 1500 pixels wide gets 3000 points. Spikes and artefacts stay visible. When the time range has at most two samples per column, the answer holds all samples. `GET /api/signals` lists the signals of the open session.

The plots of one stack share the time window and the cursor line. Drag across a plot to zoom in on a range. Ctrl-scroll zooms around the pointer. The −, + and reset buttons above the stack zoom out, zoom in and show the whole recording. The x axis moves at once, and the plots ask for new points 120 ms after the last zoom step.

To check the plots before file loading exists, start the service with synthetic signals: a 30-minute diaphragm EMG at 2048 Hz and an airway pressure at 100 Hz. They show on 1 · Prepare.

```bash
M3RESP_GUI_DEMO=1 m3resp gui
```

A new or loaded session has no signals.

## Shared page parts

The parts in `frontend/src/components/` work the same on every tab:

- `SidePanel` is a panel at the left or right edge of a page, with a label and an arrow button that closes it to a narrow strip.
- `PaneStack` holds the parts of a side panel, one above the other. A click on the head of a part opens or closes it. To change the heights of two open parts, drag the bar between them. You can also give the bar the keyboard focus and press the up or down arrow. A double-click or Enter gives the two parts the same height.
- `HelpTip` is a "?" next to a title. Its text shows while the mouse is on it or while it has the keyboard focus, and Escape closes it. Screen readers read the text as the description of the "?".
- `Pager` is the Back / Next bar under the steps of a page.

1 · Prepare uses all four: the Session panel with the parts Steps and Saved sequences, a "?" next to the title of each step, and Back / Next under the open step.

## Change a call of the service

The TypeScript types and call functions of the interface come from the description of the calls (the OpenAPI schema). After a change of a call or of a class in `models.py`, make them again:

```bash
python -m m3resp.gui.openapi frontend/openapi.json
cd frontend && npm run generate:api
```

A test fails when `frontend/openapi.json` does not match the service, and CI fails when `src/api/generated.ts` does not match `openapi.json`.

## Work on the interface

Install Node.js 22 or newer. Then install the packages of the interface once:

```bash
cd frontend
npm ci
```

To see a change at once, run the service and the Vite development server side by side:

```bash
m3resp gui --no-browser      # terminal 1: prints the start address with the access key
cd frontend && npm run dev   # terminal 2: serves the interface on port 5173
```

Open `http://localhost:5173/?token=<key>` with the key from terminal 1. The development server sends every `/api` call to the service on port 43121.

Before a commit, run the same checks as CI:

```bash
cd frontend
npm run typecheck
npm run lint
npm run format:check
npm test
npm run build
```

The pre-commit hooks run Prettier and ESLint on the changed files in `frontend/`. They need `npm ci` in `frontend/` first.
