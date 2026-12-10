// ---- Debugger: a step of the GUI that shows the results the pipeline has
// calculated up to the step linked to its input. Its window has two tables:
//   Results so far: every output of the steps up to the linked step, with
//     its size and a summary of its values. The rows of the linked step have
//     a green background. A click on a row shows all its values.
//   Steps that ran: the steps in run order, with operation, status,
//     settings and warnings.
// Both tables have the same column widths (DBG_COLS), so their columns line
// up. Each step is one group of rows, with a line between the groups.
// "Copy as text" and "Save as JSON" give the same report. The values come
// from the example data of the plots (js/design/preview-plots.js). ----

const DBG_STATUS = {ok:'Done', warn:'Done, with a warning', stale:'Out of date', pending:'Not run yet', running:'Running', error:'Failed'};
// a step with one of these states has results in the session
const DBG_HAS_RESULTS = ['ok', 'warn', 'stale'];

// the step and output linked to the input of Debugger `n`, or null
function debuggerSource(n){
  const e = EDGES.find(x=> x.dst===n.id);
  const src = e && NODES.find(x=> x.id===e.src);
  return src ? {src, key: e.srcKey || e.key} : null;
}

// ---- numbers ----
const dbgVal = (v, u)=> `${pvNum(v)}${u ? ' '+u : ''}`;
// the quantity in an axis label: "Impedance (a.u.)" gives "Impedance"
function dbgQty(label){ return (label || '').replace(/\s*\([^()]*\)\s*$/, ''); }
function dbgStats(vals){
  const v = Array.from(vals).filter(x=> !isNaN(x));
  const n = v.length, mean = v.reduce((a, b)=> a+b, 0)/n;
  const sd = Math.sqrt(v.reduce((a, b)=> a+(b-mean)*(b-mean), 0)/Math.max(1, n-1));
  return {n, mean, sd, min: Math.min(...v), max: Math.max(...v)};
}
function dbgPlain(html){ const d = document.createElement('div'); d.innerHTML = html; return d.textContent.trim(); }
function dbgFirstTimes(ts){ return ts.slice(0, 4).map(t=> pvNum(t)).join(', ') + (ts.length>4 ? ', …' : ''); }

// one line of summary for one part of a plot ({kind, ...} of pvPartsOf)
function dbgPartSummary(p){
  if(p.kind==='lines'){
    const u = pvUnit(p.yLabel), q = dbgQty(p.yLabel), v = Array.from(p.s.v);
    if(/^(Frequency|Time shift)/.test(p.xLabel || '')){
      const k = v.indexOf(Math.max(...v));
      return `${q}: highest at ${dbgVal(p.s.t[k], pvUnit(p.xLabel))}`;
    }
    if(p.marks.length) return `${p.marks.length} events, at ${dbgFirstTimes(p.marks)} s`;
    if(p.bands) return `${p.bands} time intervals marked`;
    const s = dbgStats(v);
    return `${q}: mean ${dbgVal(s.mean, u)}, range ${pvNum(s.min)} to ${dbgVal(s.max, u)}`;
  }
  if(p.kind==='stems'){
    const u = pvUnit(p.yLabel), s = dbgStats(p.vals);
    return `${dbgQty(p.yLabel)}: mean ${dbgVal(s.mean, u)}, range ${pvNum(s.min)} to ${dbgVal(s.max, u)}`;
  }
  if(p.kind==='flags'){
    const yes = p.ok.filter(Boolean).length;
    return `${yes} ${p.yes.toLowerCase()}, ${p.ok.length-yes} ${p.no.toLowerCase()}`;
  }
  if(p.kind==='map'){
    const v = Array.from(p.vals).filter(x=> !isNaN(x));
    if(p.binary) return `${v.filter(x=> x===1).length} of ${v.length} chest pixels in the mask`;
    const s = dbgStats(v), u = pvUnit(p.label);
    return `${dbgQty(p.label)}: mean ${dbgVal(s.mean, u)}, range ${pvNum(s.min)} to ${dbgVal(s.max, u)}`;
  }
  if(p.kind==='values') return p.rows.map(r=> `${r.label}: ${r.value}${r.unit ? ' '+r.unit : ''}`).join('; ');
  if(p.kind==='text') return dbgPlain(p.text);
  return '';
}

// all values of one part, as a small table
function dbgTable(head, rows){
  return `<table class="dbg-values"><thead><tr>${head.map(h=> `<th>${h}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r=> `<tr>${r.map(c=> `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
function dbgStatsTable(s, u){
  return dbgTable(['Mean', 'Standard deviation', 'Minimum', 'Maximum', 'Values'],
    [[dbgVal(s.mean, u), dbgVal(s.sd, u), dbgVal(s.min, u), dbgVal(s.max, u), String(s.n)]]);
}
function dbgPartDetail(p){
  if(p.kind==='lines'){
    const u = pvUnit(p.yLabel);
    if(p.marks.length) return dbgTable(['Number', 'Time (s)'], p.marks.map((t, i)=> [String(i+1), pvNum(t)]));
    const head = `<div class="dbg-part">${dbgQty(p.yLabel)}, ${pvNum(p.x[0])} to ${dbgVal(p.x[1], pvUnit(p.xLabel) || 's')}</div>`;
    return head + dbgStatsTable(dbgStats(p.s.v), u);
  }
  if(p.kind==='stems'){
    const u = pvUnit(p.yLabel), s = dbgStats(p.vals);
    return dbgTable([p.xLabel, p.yLabel], p.vals.map((v, i)=> [String(p.from+i), pvNum(v)]))
      + `<div class="dbg-part">Mean ${dbgVal(s.mean, u)}, standard deviation ${dbgVal(s.sd, u)}</div>`;
  }
  if(p.kind==='flags') return dbgTable([p.xLabel, 'Result'], p.ok.map((ok, i)=> [String(i+1), ok ? p.yes : `<span class="dbg-flag">${p.no}</span>`]));
  if(p.kind==='map'){
    const v = Array.from(p.vals).filter(x=> !isNaN(x));
    if(p.binary) return dbgTable(['Pixels in the mask', 'Pixels outside the mask', 'Chest pixels'],
      [[String(v.filter(x=> x===1).length), String(v.filter(x=> x!==1).length), String(v.length)]]);
    return `<div class="dbg-part">${dbgQty(p.label)} over the chest pixels</div>` + dbgStatsTable(dbgStats(v), pvUnit(p.label));
  }
  if(p.kind==='values') return dbgTable(['Value', 'Result'], p.rows.map(r=> [r.label, `${r.value}${r.unit ? ' '+r.unit : ''}`]));
  if(p.kind==='text') return `<div class="dbg-part">${p.text}</div>`;
  return '';
}

// ---- the report ----
// {link, steps:[{n, num, status}], results:[row]} for Debugger `n`, or null
// when nothing is linked to it
function debuggerReport(n){
  const link = debuggerSource(n);
  if(!link) return null;
  const path = upstreamSteps(link.src.id, link.key, new Set());
  const steps = path.map((r, i)=> ({n: r.n, num: i+1, status: nodeStatus(r.n)}));
  const results = [];
  steps.forEach(s=>{
    previewOuts(s.n).forEach(([key, type])=>{
      const {pv, parts} = pvPartsOf(key, type, s.n.op, settingsSeed(s.n));
      results.push({
        step: s, key, type,
        title: dbgPlain(pv.title), size: pv.summary, parts,
        summary: parts.map(dbgPartSummary).filter(Boolean),
        has: DBG_HAS_RESULTS.includes(s.status),
        isNew: s.n.id===link.src.id,
      });
    });
  });
  return {link, steps, results};
}
function dbgSettingsText(n){
  const p = Object.entries(n.params || {});
  return p.length ? p.map(([k, v])=> `${k} = ${v}`).join(', ') : 'default settings';
}
function dbgWarnings(n){ return PROBLEMS.filter(p=> p.node===n.id).map(p=> `${p.title ? p.title+': ' : ''}${dbgPlain(p.msg)}`); }

// ---- the window ----
const DBG_COLS = '<colgroup><col class="dbg-c-step"><col class="dbg-c-out"><col class="dbg-c-size"><col></colgroup>';
function dbgStepCell(s, span, isNew){
  return `<td class="dbg-step"${span>1 ? ` rowspan="${span}"` : ''}>
    <div class="dbg-step-in"><span class="dbg-num">${s.num}</span><button type="button" class="dbg-open" data-open="${escHtml(s.n.id)}" title="Open the window of ${escHtml(s.n.id)}${isNew ? ' (new at this step)' : ''}">${escHtml(s.n.id)}</button></div>
    ${s.status==='stale' ? '<span class="dbg-stale">out of date</span>' : ''}
  </td>`;
}
function debuggerBodyHtml(n, st){
  const rep = debuggerReport(n);
  if(!rep) return {
    html: `<div class="dbg-main"><div class="nw-empty">Link an output of a step to the input of this Debugger. The Debugger then shows the results that the pipeline has calculated up to that step.</div></div>`,
    info: 'not linked',
  };
  const notRun = rep.steps.filter(s=> !DBG_HAS_RESULTS.includes(s.status)).length;
  const stale = rep.steps.filter(s=> s.status==='stale').length;
  // one group of rows for each step: its outputs, and the values of the
  // outputs that are open
  const groups = rep.steps.map(s=>{
    const res = rep.results.filter(r=> r.step===s);
    const span = res.length + res.filter(r=> r.has && st.open.has(s.n.id+'|'+r.key)).length;
    const isNew = s.n.id===rep.link.src.id;
    let rows = '';
    res.forEach((r, i)=>{
      const k = s.n.id+'|'+r.key, open = r.has && st.open.has(k);
      const values = r.has ? r.summary.map(t=> `<div>${escHtml(t)}</div>`).join('')
        : `<span class="dbg-none">${DBG_STATUS[s.status]}</span>`;
      rows += `<tr class="dbg-row${r.has ? ' has' : ''}${open ? ' open' : ''}" data-k="${escHtml(k)}"${r.has ? ' title="Click to show all values"' : ''}>
        ${i===0 ? dbgStepCell(s, span, isNew) : ''}
        <td><div class="dbg-out"><span class="dbg-caret">${r.has ? (open ? '▾' : '▸') : ''}</span><div><code>${escHtml(r.key)}</code><span class="dbg-desc">${escHtml(r.title)}</span></div></div></td>
        <td class="dbg-size">${r.has ? escHtml(r.size) : ''}</td>
        <td class="dbg-sum">${values}</td>
      </tr>`;
      if(open) rows += `<tr class="dbg-detail-row"><td colspan="3"><div class="dbg-detail">${r.parts.map(dbgPartDetail).join('')}</div></td></tr>`;
    });
    return `<tbody class="dbg-group${isNew ? ' new' : ''}">${rows}</tbody>`;
  }).join('');
  const stepRows = rep.steps.map(s=>{
    const w = dbgWarnings(s.n), settings = dbgSettingsText(s.n);
    return `<tbody class="dbg-group${s.n.id===rep.link.src.id ? ' new' : ''}"><tr>
      ${dbgStepCell(s, 1, s.n.id===rep.link.src.id)}
      <td><code class="dbg-op">${escHtml(s.n.op)}</code></td>
      <td><span class="dbg-status" data-status="${s.status}">${DBG_STATUS[s.status]}</span></td>
      <td><div class="dbg-settings${s.n.params && Object.keys(s.n.params).length ? '' : ' none'}">${escHtml(settings)}</div>${w.map(t=> `<div class="dbg-warn">${escHtml(t)}</div>`).join('')}</td>
    </tr></tbody>`;
  }).join('');
  const notes = [];
  if(notRun) notes.push(`${notRun} step${notRun===1 ? ' has' : 's have'} no results yet. Run the workflow to fill ${notRun===1 ? 'its' : 'their'} rows.`);
  if(stale) notes.push(`${stale} step${stale===1 ? ' is' : 's are'} out of date: ${stale===1 ? 'its' : 'their'} rows show the results of the last run.`);
  const nRes = rep.results.filter(r=> r.has).length;
  return {
    html: `<div class="dbg-main">
      <div class="dbg-intro">Results after <b>${escHtml(rep.link.src.id)}</b><span class="nw-arrow">·</span>linked output <code>${escHtml(rep.link.key)}</code></div>
      ${notes.map(t=> `<p class="dbg-note">${t}</p>`).join('')}
      <div class="nw-section">Results so far</div>
      <table class="dbg-table dbg-results">${DBG_COLS}
        <thead><tr><th>Step</th><th>Output</th><th>Size</th><th>Values</th></tr></thead>
        ${groups}
      </table>
      <div class="nw-section">Steps that ran, in run order</div>
      <table class="dbg-table dbg-steps">${DBG_COLS}
        <thead><tr><th>Step</th><th>Operation</th><th>Status</th><th>Settings and warnings</th></tr></thead>
        ${stepRows}
      </table>
      <p class="data-viz-note">Example data: the mockup has no backend.</p>
    </div>`,
    info: `${nRes} result${nRes===1 ? '' : 's'} from ${rep.steps.length} step${rep.steps.length===1 ? '' : 's'}`,
  };
}
function renderDebuggerWindow(id){
  const st = NODE_WINDOWS.get(id), n = NODES.find(x=> x.id===id);
  const body = st && st.el.querySelector('.dbg-body');
  if(!body || !n) return;
  const scroll = (body.querySelector('.dbg-main') || {}).scrollTop || 0;
  const b = debuggerBodyHtml(n, st);
  const linked = !!debuggerSource(n);
  body.innerHTML = b.html + `<div class="nw-foot">
      <button class="tb-btn dbg-copy" type="button"${linked ? '' : ' disabled'}>Copy as text</button>
      <button class="tb-btn dbg-save" type="button"${linked ? '' : ' disabled'}>Save as JSON</button>
      <span class="nw-info">${escHtml(b.info)}</span>
    </div>`;
  const main = body.querySelector('.dbg-main');
  if(main) main.scrollTop = scroll;
}
// every open Debugger window shows the current state of the steps
function refreshDebuggerWindows(){
  if(typeof NODE_WINDOWS==='undefined') return;
  NODE_WINDOWS.forEach((_, id)=>{ if(isDebugger(NODES.find(x=> x.id===id))) renderDebuggerWindow(id); });
}

// ---- copy and save ----
function debuggerJson(n){
  const rep = debuggerReport(n);
  return {
    debugger: n.id,
    after: {step: rep.link.src.id, output: rep.link.key},
    note: 'Example data from the GUI mockup.',
    steps: rep.steps.map(s=> ({number: s.num, step: s.n.id, operation: s.n.op, status: DBG_STATUS[s.status],
      settings: s.n.params || {}, warnings: dbgWarnings(s.n)})),
    results: rep.results.map(r=> ({step: r.step.n.id, output: r.key, type: r.type, description: r.title,
      new_at_this_step: r.isNew, status: DBG_STATUS[r.step.status],
      size: r.has ? r.size : null, values: r.has ? r.summary : []})),
  };
}
function debuggerText(n){
  const j = debuggerJson(n);
  const lines = [`Results after ${j.after.step} (linked output ${j.after.output})`, '', ['Step', 'Output', 'Size', 'Values'].join('\t')];
  j.results.forEach(r=> lines.push([r.step, r.output, r.size || r.status, r.values.join('; ')].join('\t')));
  lines.push('', ['Number', 'Step', 'Status', 'Warnings'].join('\t'));
  j.steps.forEach(s=> lines.push([s.number, s.step, s.status, s.warnings.join('; ')].join('\t')));
  return lines.join('\n');
}
function onDebuggerClick(id, e){
  const st = NODE_WINDOWS.get(id), n = NODES.find(x=> x.id===id);
  if(!isDebugger(n)) return false;
  const open = e.target.closest('.dbg-open[data-open]');
  if(open){ openNodeWindow(open.dataset.open); return true; }
  const copy = e.target.closest('.dbg-copy');
  if(copy){
    const done = ()=> showEdgeNote(copy, 'The report is copied.');
    if(navigator.clipboard) navigator.clipboard.writeText(debuggerText(n)).then(done, ()=> showEdgeNote(copy, 'The browser did not allow the copy.'));
    return true;
  }
  const save = e.target.closest('.dbg-save');
  if(save){
    const blob = new Blob([JSON.stringify(debuggerJson(n), null, 2)], {type:'application/json'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${n.id}_after_${debuggerSource(n).src.id}.json`;
    a.click();
    setTimeout(()=> URL.revokeObjectURL(a.href), 1000);
    return true;
  }
  const row = e.target.closest('.dbg-row.has[data-k]');
  if(row){
    const k = row.dataset.k;
    if(st.open.has(k)) st.open.delete(k); else st.open.add(k);
    renderDebuggerWindow(id);
    return true;
  }
  return false;
}
