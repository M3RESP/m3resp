# Stage 3 GUI mockup

A static HTML mockup of the Stage 3 desktop GUI, with four tabs: 1 · Prepare, 2 · Design, 3 · Check and 4 · Results. It shows the planned workflow before the real GUI exists. The page opens straight from disk over `file://` and needs no server. The browser keeps the session (see "Session" below), so a reload opens the same session again.

## Open it

```bash
open tools/mockup_tool/stage3_gui_mockup.html        # macOS
xdg-open tools/mockup_tool/stage3_gui_mockup.html    # Linux
```

A double-click on the file also works.

`stage3_gui_mockup.html` links the files under `src/`, so the mockup is a folder. To give it to someone, send the whole `tools/mockup_tool/` folder or a zip of it. The HTML file alone shows an empty page.

The M3RESP logo in the top bar uses the font Orbitron ExtraBold. The font file and its license (SIL Open Font License 1.1) are in `src/fonts/`, so the logo looks the same without an internet connection.

The colours come from the documentation website (PyData Sphinx Theme with the M3Resp teal and orange): white (`#ffffff`) for the cards, panels and top bar, light grays (`#eceef0`, `#f3f4f5`) for the page and the fields, gray `#d1d5da` for the lines, `#222832` for text, `#48566b` and `#78828f` for secondary text, teal (`#0b7591`) as the accent, orange (`#ee9040`) for primary buttons under the pointer and for notes, and green (`#00843f`) for selections (the current step, the chosen file, sections and picked steps). The grays `#48566b` to `#9ca4af` mark the EIT ROI curves and the step types on 2 · Design. `src/css/base.css` holds them as tokens at the top of the file. On 2 · Design, the toolbar, the zoom control, the welcome card background, the menus and the pop-ups are frosted glass: the canvas shows through them, blurred, and the canvas scrolls under the toolbar. Browsers without the blur, and systems set to reduce transparency, show solid panels. The mockup has a light and a dark mode, both with the colours of the documentation website. It opens in the mode of the system; the sun or moon button in the top bar switches the mode, and the browser keeps the choice (`src/js/core/theme.js`). All corners use one scale: 2 px for small data marks, 4 px for controls, 8 px for cards, panels and pop-ups, 12 px for dialogs, and full round for chips and switches. All icons are line icons from `src/js/prepare/icons.js`; an element with `data-icon="name"` gets its icon when the page opens. Uppercase is kept for the panel heads; all other labels use sentence case. The modality colours are blue for EIT (`#276be9`), orange for EMG (`#ee9040`) and violet for the ventilator (`#8045e5`); the signals of one modality use shades near its colour. The text font is Roboto; its file and license (SIL Open Font License 1.1) are in `src/fonts/` as well.

## Session

The session is all the work on the four tabs: the files, sections, signals and offsets of 1 · Prepare, the working windows and saved sequences, the graph of 2 · Design with its settings, run state and run log, and the open state of 3 · Check and 4 · Results. Its name is the start time, for example `2026-10-15_142233`, and shows in the ☰ menu and under Run on 4 · Results.

The browser keeps a copy of the session (`localStorage`, key `m3resp-mockup-session`) every 3 s and when the page closes, so a reload opens the same session. The ☰ menu left of the logo shows the session name and start time, and three actions (`src/js/core/session.js`):

- New: starts a new session. The page goes back to its start state.
- Save: writes the session to `m3resp_session_<name>.json`.
- Load…: reads a saved session file and opens it. A file of another kind gives a message and changes nothing.

Files added with "Add files…" come back with their name and their example signal. The browser also keeps the choice "Show this card when 2 · Design opens", outside the session.

## Real and illustrative parts

These parts come from m3resp itself:

- The default graph on 2 · Design follows `examples/*/multimodal-full.pipeline.yaml`: 15 of its 45 steps.
- The step list of the palette, and the summaries, parameters, units, limits, choices and ports in the help box, the Inspector and the node window, come from the step registry (`describe_steps()`). The file `src/js/data/step-info.js` holds them; see "Step list from the registry" below.
- The EIT global impedance, the minute image and the dynamic images from 3.0 to 13.0 s on 1 · Prepare are computed from the `.bin` recording under `data/source/synthetic/` with `eitprocessing.datahandling.loading.load_eit_data`. The ROI curves, the other dynamic images and all EIT files after the first are illustrative: they come from the global impedance and the minute image.
- 3 · Check and 4 · Results show the output files of a past `multimodal-full-summary` run (`run_manifest.json`, `parameter_results.csv`, `quality_flags.csv` and others).

These parts are illustrative:

- EMG and ventilator waveforms, quality flag numbers, and the data previews on 2 · Design (in the node window and in Available data). The previews use the example signals of 1 · Prepare and values made from them. A change of a setting changes the example values, but the change does not show the real effect of that setting.
- The run on 2 · Design. The steps run one after the other with a fixed time each. A step fails when none of its inputs is linked; `emg_ecg_gating` always gives the warning seen in a real run.
- The ports of the 15 steps on the default graph come from a hand-written list (`STEP_DEFS` in `graph-data.js`). For many EIT steps this list has a named signal input where the registry reads the signal through the session. Steps added from the palette get the registry ports.
- The two entries under Recent on the welcome card, and the greyed-out step `emg.ecg_wavelet_denoising` (an example of a missing optional package).

## What each tab does

**1 · Prepare.** Load a file per modality ("Load file…" opens a real file picker), set the raw synchronization offsets, and cut a working window out of the recording. Named sequences of time windows go into a library that 2 · Design can use.

- The side panel uses the parts of the Design palette: Session details (subject, recording, mode, time point, body position, session state, notes and the loaded data), Steps and Saved sequences. Steps lists 1 Signals with one row per modality under it, 2 Synchronization and 3 Working window. "Add modality" opens a small form under the modality rows. Under 3 Working window, the links "Recordings · Windows · Save" open that part of the card.
- Back and Next sit in a bar of their own at the bottom of the main column, on 1 · Prepare, 3 · Check and 4 · Results. The bar comes after the last card of the page. It shows the step (for example "Step 5 of 5 · Working window") and the name of the next step.
- The main column shows one section at a time: the one chosen in Steps. A title line names it ("1 Signals › EIT, 1 of 5"); Back and Next go through the sections in order, and the last Next opens 2 · Design.
- Times are seconds everywhere: "4.0 s", ranges "4.0–22.0 s" (`src/js/prepare/time-format.js`).
- Each modality card has the same toolbar: channel chips or tools on the left, and the time range (−, range, +, reset) on the right. The "?" button lists the mouse actions. The help text of each part of the page sits behind a "?" next to its title (Files, Signals or Channels, the plot titles, Raw synchronization, Check alignment and Working window): the mouse over it, or a click on it, opens the text. "+ Add signal" in the EMG Files block and "Display" on the EIT card open small panels.
- EIT, EMG and ventilator files (`src/js/prepare/file-merge.js`, used by `eit-files.js`, `emg-files.js` and `vent-files.js`): "Add files…" adds one example file to the card and "Add folder…" adds two, each with an example signal; the × on a file removes it. A drag on the lane of a file selects a section. A drag on a section slides it along the file, and a drag on its edge changes its length (arrow keys move a selected section by 0.1 s, with Shift by 1.0 s), and its × removes it. The sections look like the windows of the working window. Each of these cards has three parts (`src/js/prepare/mod-parts.js`): 1 Files, 2 Merge and 3 Review. A click on the head of a part opens or closes it, and the head shows a summary: the number of files and sections, the merge state ("not merged yet" in orange, or "merged"), and the recording that Review shows. Merge sets the order of the sections, and "Merge sections" joins them into one recording. Merge needs two or more files: with one file, the Merge part and its link in the side panel are greyed out and stay closed, and "Show" and the synchronization rows have no merged recording. After "Merge sections", Files and Merge close and Review opens; a later change of the sections opens Merge again. The Review head holds "Show", the display tools and the zoom. In the side panel, "Files · Merge · Review" under each modality opens that part and scrolls to it. On the EMG card, the signal chips and "+ Add signal" sit in the Files part: each ticked signal shows on the file lanes (its envelope, ECG removed, one row per signal) and in the EMG plots below (raw).
- EIT details: "Show" in the EIT toolbar chooses the recording that the global and ROI plots, the dynamic image and the minute image show: one of the files, or the merged recording (with dashed lines at the joins). A click on a file name or on the merged preview chooses it too. "Show" in the EMG and ventilator toolbars does the same for their plots. The ventilator channel chips sit in its Files block: each ticked channel shows on the file lanes, one row per channel, and in the plots below.
- Synchronization: "Reference modality" chooses the ventilator, EIT or EMG recording as the reference; each other recording is a bar on its time line. Each row chooses its recording ("Recording": one of the loaded files of that card, or the merged recording of its sections). "Merge sections" on a card sets its row to the merged recording, and a row whose file or sections are removed goes back to file 1. Each row also chooses its signal ("Signal": EIT global impedance or ROI 1 to 4; one of the loaded EMG signals, as its envelope with the ECG removed) and the reference signal it is compared with ("Compared with"; defaults: ventilator Volume with EIT global impedance, ventilator P_aw with the EMG envelope, EIT global impedance with the EMG envelope). A new reference moves each typed offset to the new time line, so the alignment stays. An empty offset field uses the estimate, the cross-correlation of these two signals over the times where both recordings have data; a new choice gives a new estimate. "Estimate" goes back to it, and "Match" gives the correlation at the offset in use. A drag on a bar other than the reference moves that recording along the time line, and the arrow keys move a clicked bar by 0.1 s (with Shift 1.0 s); the offset field shows the new value. "Check alignment" draws the reference signals that the rows are compared with, the other signals at their offsets (EMG raw, with its ECG) and the ticked ventilator signals on one time line with the breath starts as dashed lines. It shows the whole reference recording at first, and a lane is empty where its recording has no data. It has the same time-range controls as the modality cards: −, +, reset, a drag across the lanes to zoom in on a range, and Ctrl-scroll. The working window has the same "Recording" lists (a change in one place changes both), plus "None", which leaves a modality out of the working window and of the saved sequence and uses the same offsets. Its time line is the reference recording, so its length follows that recording; windows without a sequence move inside a shorter recording.
- The example ventilator and EMG signals follow the breaths of the real EIT recording, and the EMG file starts 2.0 s before the ventilator, so the estimate has a real offset to find.
- The working window has three numbered parts, like the modality cards: 1 Recordings (the recording of each modality), 2 Windows (the time fields and the "Add" buttons, then "Selected windows", then the lanes) and 3 Save (the sequence name, "Save as new sequence" and Saved sequences). A closed part shows a summary in its head. The "Add" buttons carry the same colour marks as the bands on the lanes: green for a kept window, red hatched for a removed span. A save uses only the coloured windows. After the save they turn grey and are locked: they cannot be moved, resized or switched between keep and remove, and their row shows the name of their sequence. New windows are coloured and make the next sequence. The removal of a sequence from Saved sequences unlocks its windows.
- A saved sequence stores its windows, its modalities, the recording of each modality and the synchronization (reference and offsets). A click on a saved sequence, in the side panel or in 3 Save, shows its windows on the lanes in the selection colour. A double-click, or its pencil button, opens it for edit (`src/js/prepare/sequence-edit.js`): a line above the parts says "Editing sequence_1", its windows are coloured and unlocked again, the windows not saved yet are put aside, and 1 Recordings shows the recordings the sequence was saved with. The line also says when the synchronization changed after the save. 3 Save then has "Update sequence_1" (the same sequence, also with a new name), "Save as new sequence" (the old sequence stays as saved) and "Cancel". After each of them, the windows put aside and the recordings from before the edit come back. Only one sequence is open for edit at a time.

**2 · Design.** A node editor over the step registry, after the canvas of Orange Data Mining.

- Each step is a circle in its modality colour, with its own icon and its name under it. Inputs are dots on the left edge, outputs dots on the right edge, and each link shows the name of its data. "Detailed" in the toolbar shows each step as a card with its icon and all port names.
- The palette on the left has two halves. The upper half, Steps, has two tabs: Operations (all registry steps) and Workflows (ready-made chains of steps). The lower half, Available data, lists the data made on the canvas and the sequences saved in 1 · Prepare. Each list has a search box, a switch between icons and a list, and sections that open one at a time. In Operations, each category (Loading, Preprocessing, Detection, ...) has a head with a filled square icon in the modality colour, and its steps sit on a line under that icon. Each step has its own line icon that shows what it does, for example a low-pass curve for `butterworth_filter` or a water drop for `roi_watershed`; the canvas, the help box and the step menu show the same icon (`src/js/design/step-icons.js`).
- The right panel has three parts, from the top: the Inspector, Edge legend (what the link colours, arrows, ports, step colours and run badges mean) and Help (explains the palette item under the mouse). Edge legend and Help are closed at start.
- A click on the head of a part (Steps, Available data, Help, Edge legend, Inspector) closes or opens it. All parts keep their order; a closed part shows only its head. Drag the bar between two open parts to change their sizes; a double-click on the bar makes the two equal. One open part alone fills its panel. The side panels of 1 · Prepare, 3 · Check and 4 · Results work the same way.
- A click on a palette step adds it next to the selected step; a drag puts it where it is dropped. A double-click or right-click on empty canvas opens a quick menu of steps. A link dropped on empty canvas opens the same menu with only the steps that take that data type, and the new step arrives connected. A link dropped on a step with several matching inputs asks which input to use.
- A click on a step shows its parameters in the Inspector. A double-click opens the node window: parameters on the left, a preview of an output and the linked inputs on the right. Each output has its own plot, with a title, axis labels and units: a signal over time (EIT global impedance in a.u., EMGdi in µV, P_aw in cmH₂O, flow in L/s, volume in mL), events as lines on the signal, one value per breath or manoeuvre, a pass or flag per breath, a 32 × 32 EIT pixel image with a colour bar, a frequency curve, or a list of values. Settings and file names show a short text. With "Apply automatically" on, each change goes to the step at once; with it off, changes wait for "Apply".
- The preview of the node window has two views. "This step" shows the output of the step. With "Show the input in grey" on, the input of the step is drawn in grey behind the output, so you can see what a filter removes; the option is available when the input and the output have a plot with the same axes and different values. "Steps up to here" follows the links back to the loaders and shows the data after each step, one row per step, in pipeline order. A step with more than one linked input gets one group of rows per input. A click on the name of a step opens its window.
- The Debugger (Generic · Debugging) shows the results that the pipeline has calculated up to one step. Link any output of a step to its input; a Debugger added while a step is selected is linked to that step at once. The link is dashed, because the Debugger feeds no step, and the run and Validate skip it. The node has the status of the linked step. Its window has two tables. "Results so far" lists every output of the steps up to the linked step, with its size and a summary of its values; the rows of the linked step have a green background, and a click on a row shows all its values (for example the time product of each breath). "Steps that ran" lists the steps in run order with their operation, status, settings and warnings. The two tables have the same column widths, so their columns line up, and a line separates the steps. Rows of steps that have not run say so. "Copy as text" and "Save as JSON" give the same report.
- A line plot shows a cursor under the mouse with the time and the value. All line plots of one node window that have the same x axis show the cursor at the same time.
- "▶ Run workflow" runs the steps in graph order with a progress ring on each step and a line per step in the Run log. Badges show done, warning, failed and out of date. A change of a setting or a link makes the step and every step after it out of date; with "Auto-run" on, those steps run again at once. "Validate" fills the Problems list without a run, and a click on a problem shows its step.
- Steps never land on top of each other. A new step goes to the nearest free place, an opened workflow pushes the other steps aside, and a dropped step slides to a free place. A workflow from the Workflows tab arrives as one box; a click opens it, and "Pack" on its frame closes it again.
- "⇶ Arrange" puts the steps in columns by graph order, with one lane per modality. In the detailed view, the space after each column is wide enough for the longest data name on its links. "New or open…" opens the welcome card: empty canvas, open a pipeline file, the multimodal-full example, recent files.
- ✎ adds a note and ↗ draws an arrow on the canvas. Notes and arrows move and zoom with the canvas.
- Hold Space and drag with the left mouse button to move the view. While Space is down, a press on a step, a link or a note moves the view too.
- "?" in the zoom controls lists the mouse and key actions.

**3 · Check.** The quality checks and the report of the run, in the same frame as 1 · Prepare: a side panel on the left and one part at a time in the main column, with Back and Next. The tab opens after the first run of the whole workflow on 2 · Design ("▶ Run workflow") that goes to its end; a stopped run keeps it locked.

- Side panel: Run (pipeline, status, steps, run time, run id), Report (1 Quality checks with one row per modality, 2 Run log, 3 Provenance, 4 Confirm) and Legend. The dot of a modality row is green when all its checks passed, yellow when only info checks have fails, red when a warning or error check has fails.
- Quality checks: one card per modality; "1 Quality checks" shows all of them. Each card lists its checks with failed ones first: result dot, plain name and code name, passed share as a bar, status, severity. "To review" hides the checks that passed. EIT has no checks in this run and says so.
- A click on a check opens its details: what it checks, its rule, the signal, the step that produced it and its parameters, one square per breath or occlusion, and a table of the failed ones. "Show in 1 · Prepare" opens the modality card zoomed on that breath; "Find step in 2 · Design" finds the step in the Operations list. The pass counts are those of the run; the values of single breaths are example values.
- Run log: a filter by modality and the time of each step as a bar. Provenance ends with "Rerun after a change": the steps a parameter change makes out of date, and "Rerun 4 steps".
- 4 Confirm, the last step: what confirming means and why 4 · Results needs it, the counts still open (passed, to review, warnings) per modality, and "Confirm and open 4 · Results".

**4 · Results.** The values, plots and files of the run, in the same frame as 3 · Check. The tab opens after the confirm on 3 · Check.

- Side panel: Run (session, pipeline, run id, time of the confirm), Results (1 Summary, 2 Values and 3 Plots with one row per modality, 4 Files) and Legend.
- 1 Summary: one card per modality (EIT, EMG, Ventilator, Session) with its main values. A value per breath has a small bar per breath. The foot of each card gives the checks to review, the number of breaths that failed a check and "Open in 3 · Check". A click on a value opens it in 2 Values.
- 2 Values: one card per modality with a search field and modality chips. Each row gives the plain name and the code name, one bar per breath, the value with its unit, and a yellow mark with the number of breaths that failed a quality check. A click opens the details: what the value is, the step, its settings, the file and key that hold it, the failed checks with a link to each, one bar per breath with the limit of its check, and a table of the breaths. "Show in 1 · Prepare" and "Find step in 2 · Design" work as on 3 · Check.
- 3 Plots: a grid of plots per modality. "saved" plots are the figures of the run; "drawn" plots come from the saved values: the EMGdi envelope with the 19 breath peaks and their onset to offset, time under baseline per breath against its limit, the two Pocc criteria against their limits, and the two lung masks. A click opens a plot at full width with its controls.
- 4 Files: the output folder, each file with what it holds, its rows and size, "Copy folder path", "Open folder", "Download all (.zip)" and "New run in 2 · Design".
- The run values come from the run; the values of single breaths are example values with the same mean as the run. 3 · Check and 4 · Results use the same breaths, so a breath that failed a check is the same breath on both tabs.

## Step list from the registry

`src/js/data/step-info.js` holds the name, summary, modality, category, inputs, outputs, parameters and optional packages of every registered step. Make it again after a change to the step registry. Run this from the repository root, in the environment where m3resp is installed:

```bash
.venv/bin/python tools/mockup_tool/export_step_info.py
```

## Developing

Edit the files under `src/`; `stage3_gui_mockup.html` is made from them by `build.js`, so changes made by hand in that file are lost at the next build. The HTML file links the CSS and JS files, so after a change to `src/css/` or `src/js/` a browser reload is enough. Run the build after a change to `src/html/`, or after adding, removing or moving a source file:

```bash
node build.js
```

`build.js` uses only Node built-ins. It writes the `<link>` and `<script src>` tags in the order of its file lists and copies `src/html/**` into the page. The scripts are classic scripts that share one global scope, so the order of `JS_FILES` matters: code that runs while a file loads can use only what earlier files declared. Code that runs later, after a click for example, can use any file.

```
src/
  css/     base, prepare (four files), design, popover, results, check
  html/    one file per tab: shell, prepare, design, check, results
  js/data/ eit-frame-data.js, review-figures.js (data as global variables),
           step-info.js (made by export_step_info.py)
  js/core/ tabs.js: tab switching, the locked tabs, the Check → Results gate
           theme.js: light and dark mode
  js/design/
    graph-data.js       default graph, step data helpers, node geometry
    selection.js        multi-select and box select
    step-icons.js       line icons of the categories and the steps
    canvas-zoom.js      zoom, drawing of nodes, Compact / Detailed switch
    node-drag.js        node drag, links, workflow groups
    layout.js           free places, push aside, glide animation
    arrange.js          "Arrange"
    annotations.js      notes and arrows
    canvas-pan.js       Space + drag moves the view
    palette-common.js   parts shared by the three palette lists
    palette-panel.js    adding a step, the Available data panel
    help-box.js         help box in the right panel
    palette-panes.js    parts of every side panel: open and close, sizes
    toolbox.js          the Operations tab
    preview-plots.js    plot of each step output: title, axes, labels and units
    data-preview.js     data previews
    param-form.js       parameter form of the Inspector and the node window
    node-window.js      node window
    debugger.js         Debugger step: the results calculated up to a step
    workflow-blocks.js  the Workflows tab, inserting a workflow
    connections.js      links by drag, clear and load, Inspector
    quick-menu.js       quick menu and link chooser
    canvas-keys.js      the canvas with the keyboard: arrow keys, Enter, Delete, Alt+arrows, Shift+F10
    run-state.js        run, Auto-run, Validate, Problems, Run log
    welcome.js          welcome card
  js/check/ check-data.js (the checks of the run), check-page.js (side panel, cards, details)
  js/results/ results-data.js (values, plots, files of the run), results-page.js (side panel, parts, details, plots)
  js/prepare/  code of 1 · Prepare
```

The page uses classic scripts and loads its data as `.js` files that declare global variables, because browsers block `fetch()` and `type="module"` scripts over `file://`.

The generated `stage3_gui_mockup.html` is committed, so the mockup opens without a build.

### Checking a change

The mockup has no test suite. Check that the page shows no console errors, and that the tabs you did not change render the same DOM as before:

```bash
node build.js
google-chrome --headless=new --disable-gpu --dump-dom \
  "file://$PWD/stage3_gui_mockup.html" > /tmp/after.html
```

Make the same dump before the change and compare the two. Remove `<script>`, `<style>`, `<link>` and comment nodes from both first, so the comparison looks at the rendered content only. For 2 · Design, click through the changed feature in a browser.
