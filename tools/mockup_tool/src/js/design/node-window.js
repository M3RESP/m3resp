// ---- node window: the settings of a step next to a preview of its output ----
// A double-click on a step, or "Open window" in the Inspector, opens it, as
// a widget window in Orange. Several windows can be open at once; each one
// moves by its title bar. With "Apply automatically" on, a change goes to the
// step at once; with it off, changes wait for "Apply".
// The preview has two views. "This step" shows the output of the step; the
// option "Show the input in grey" draws the input of the step behind it.
// "Steps up to here" shows the data after each earlier step, from the
// loaders down to this step, in pipeline order.
const NODE_WINDOWS = new Map();   // node id -> {el, draft, auto, out, view, ghost, open}
let nodeWindowZ = 400;

const STATUS_TEXT = {pending:'Not run', running:'Running…', ok:'Done', warn:'Done, with a warning', error:'Failed', stale:'Out of date'};

// outputs worth a preview (the session is shared by all steps)
function previewOuts(n){ return n.outs.filter(([, type])=> type!=='m3session'); }
function settingsSeed(n){ return JSON.stringify(n.params || {}); }

function nodeWindowInputsHtml(n){
  const ins = n.ins.filter(([name])=>name!=='session');
  if(!ins.length) return '<div class="nw-in none">This step reads only the session.</div>';
  return ins.map(([name, type])=>{
    const e = EDGES.find(x=>x.dst===n.id && x.key===name);
    const from = e ? `<b>${escHtml(e.src)}</b> · ${escHtml(e.srcKey || name)}` : '<span class="nw-missing">not linked</span>';
    return `<div class="nw-in"><span class="type-dot" style="background:${tc(type)}"></span><code>${escHtml(name)}</code><span class="nw-arrow">←</span>${from}</div>`;
  }).join('');
}
function nodeWindowPreviewHtml(n, st){
  const outs = previewOuts(n);
  if(!outs.length) return {html:'<div class="nw-empty">This step has no output to preview.</div>', summary:''};
  const [key, type] = outs.find(o=>o[0]===st.out) || outs[0];
  const picker = outs.length>1
    ? `<div class="nw-outs">${outs.map(([k, t])=>`<button type="button" data-out="${escHtml(k)}" class="${k===key?'on':''}"><span class="type-dot" style="background:${tc(t)}"></span>${escHtml(k)}</button>`).join('')}</div>`
    : `<div class="nw-outs single"><span class="type-dot" style="background:${tc(type)}"></span><code>${escHtml(key)}</code><span class="nw-type">${escHtml(type)}</span></div>`;
  const history = st.view==='history';
  const gh = history ? null : inputGhosts(n, key, type);
  const ghostOn = !!(gh && st.ghost && gh.status==='ok');
  const ghostTip = !gh ? '' : gh.status==='noinput' ? 'No step is linked to the input of this step.'
    : gh.status==='none' ? 'The input of this step has no plot with the same axes.'
    : gh.status==='same' ? 'In this example, the input and the output have the same values.' : '';
  const bar = `<div class="nw-view">
      <div class="tb-seg small" role="group" aria-label="Preview">
        <button type="button" data-view="step" class="${history?'':'on'}">This step</button>
        <button type="button" data-view="history" class="${history?'on':''}">Steps up to here</button>
      </div>
      ${history ? '' : `<label class="pf-check nw-ghost-check"${ghostTip ? ` title="${escHtml(ghostTip)}"` : ''}><input type="checkbox" class="nw-ghost"${ghostOn?' checked':''}${gh.status==='ok'?'':' disabled'}> Show the input in grey</label>`}
    </div>`;
  if(history){
    const h = historyHtml(n, key);
    return {html: bar + picker + h.html, summary: h.summary};
  }
  const prev = PV_GHOSTS;
  PV_GHOSTS = ghostOn ? gh.ghosts : null;
  let pv;
  try{ pv = keyPreview(key, type, n.id, n.op, settingsSeed(n)); } finally{ PV_GHOSTS = prev; }
  const ghostNote = ghostOn ? `<p class="nw-ghost-note"><span class="nw-ghost-swatch"></span><span>Grey: the input of this step, ${gh.from.map(f=> `<code>${escHtml(f.key)}</code> from <b>${escHtml(f.id)}</b>`).join(' and ')}.</span></p>` : '';
  return {html: bar + picker + ghostNote + `<div class="nw-plot">${pv.html}</div>`, summary: `${key}: ${pv.summary}`};
}

// the output type of a step output, from its list of outputs
function outType(n, key){ return (n.outs.find(o=> o[0]===key) || [])[1] || ''; }
// The input lines that can go behind the output: lines of an input of the
// step with the same y label and the same x range as a line of the output.
// status: 'ok' (at least one differs from the output), 'same', 'none', or
// 'noinput' (no linked input).
function inputGhosts(n, key, type){
  if(!EDGES.some(e=> e.dst===n.id)) return {ghosts:[], from:[], status:'noinput'};
  const outLines = pvLinesOf(key, type, n.op, settingsSeed(n));
  const ghosts = [], from = [];
  EDGES.filter(e=> e.dst===n.id).forEach(e=>{
    const src = NODES.find(x=> x.id===e.src);
    if(!src) return;
    const k = e.srcKey || e.key;
    let differs = false;
    pvLinesOf(k, outType(src, k), src.op, settingsSeed(src)).forEach(g=>{
      const o = outLines.find(l=> l.yLabel===g.yLabel && l.x[0]===g.x[0] && l.x[1]===g.x[1]);
      if(!o) return;
      ghosts.push(g);
      const a = Array.from(o.s.v), b = Array.from(g.s.v);
      if(a.length!==b.length || a.some((v, i)=> Math.abs(v-b[i]) > 1e-9*(1+Math.abs(v)))) differs = true;
    });
    if(differs) from.push({id:src.id, key:k});
  });
  return {ghosts, from, status: !ghosts.length ? 'none' : from.length ? 'ok' : 'same'};
}

// the steps that lead to step `id`, in pipeline order, ending with `id`
// itself: [{n, key}], key being the output that goes on to the next step
function upstreamSteps(id, key, seen){
  if(seen.has(id)) return [];
  seen.add(id);
  const n = NODES.find(x=> x.id===id);
  if(!n) return [];
  const rows = EDGES.filter(e=> e.dst===id).flatMap(e=> upstreamSteps(e.src, e.srcKey || e.key, seen));
  rows.push({n, key});
  return rows;
}
// "Steps up to here": one row per step with its plot, the plots smaller.
// A step with more than one linked input gets one group per input.
function historyHtml(n, key){
  const seen = new Set([n.id]);
  const groups = EDGES.filter(e=> e.dst===n.id)
    .map(e=> ({e, rows: upstreamSteps(e.src, e.srcKey || e.key, seen)}))
    .filter(g=> g.rows.length);
  let k = 0;
  const row = (r, current)=>{
    const pv = outputPlot(r.key, outType(r.n, r.key), r.n.op, settingsSeed(r.n));
    k++;
    return `<div class="nw-hist-row${current ? ' current' : ''}">
      <button type="button" class="nw-hist-head"${current ? ' disabled' : ` data-open="${escHtml(r.n.id)}" title="Open the window of ${escHtml(r.n.id)}"`}>
        <span class="nw-hist-num">${k}</span>
        <span class="tb-icon nw-hist-icon mod-${r.n.mod}">${nodeIconSvg(r.n, 13)}</span>
        <b>${escHtml(r.n.id)}</b><code>${escHtml(r.key)}</code>
        ${current ? '<span class="nw-hist-here">this step</span>' : ''}
      </button>
      <div class="nw-hist-title">${pv.title}</div>
      <div class="data-viz-plot">${pv.html}</div>
    </div>`;
  };
  const html = pvCompact(()=>{
    const many = groups.length > 1;
    let out = groups.map(g=>{
      const src = NODES.find(x=> x.id===g.e.src);
      const mod = (MODALITIES.find(m=> m.mod===src.mod) || {}).label || src.mod;
      const head = many ? `<div class="nw-hist-group">Input from <b>${escHtml(src.id)}</b> (${escHtml(mod)})</div>` : '';
      return head + g.rows.map(r=> row(r, false)).join('');
    }).join('');
    if(many) out += '<div class="nw-hist-group">This step</div>';
    return out + row({n, key}, true);
  });
  const note = groups.length ? '' : '<p class="nw-hist-none">No step is linked to the input of this step, so this is the first step of its line.</p>';
  return {
    html: `${note}<div class="nw-history pv-sync">${html}</div>
      <p class="data-viz-note">Example data: the mockup has no backend. Move the mouse over a plot to see the same time in all plots. Click the name of a step to open its window.</p>`,
    summary: `${k} step${k===1 ? '' : 's'} up to ${n.id}`,
  };
}

function nodeWindowHeadHtml(n){
  return `<div class="nw-head">
      <span class="tb-icon nw-icon mod-${n.mod}">${nodeIconSvg(n, 15)}</span>
      <div class="nw-title"><b>${escHtml(n.id)}</b><code>${escHtml(n.op)}</code></div>
      <span class="nw-status"></span>
      <button class="nw-close" type="button" title="Close (Esc)" aria-label="Close">${prepIcon('close', 14)}</button>
    </div>`;
}
function renderNodeWindow(id){
  const st = NODE_WINDOWS.get(id), n = NODES.find(x=>x.id===id);
  if(!st || !n) return;
  if(isDebugger(n)){
    // the window of a Debugger: js/design/debugger.js
    st.el.innerHTML = nodeWindowHeadHtml(n) + '<div class="dbg-body"></div>';
    renderDebuggerWindow(id);
    updateNodeWindowStatus(id);
    return;
  }
  const values = {...(n.params||{}), ...st.draft};
  st.el.innerHTML = `
    ${nodeWindowHeadHtml(n)}
    <div class="nw-body">
      <div class="nw-side">
        <p class="nw-summary">${escHtml(nodeSummary(n))}</p>
        <div class="nw-section">Settings</div>
        <div class="nw-form">${paramFormHtml(n, values)}</div>
      </div>
      <div class="nw-main">
        <div class="nw-preview"></div>
        <div class="nw-section">Inputs</div>
        <div class="nw-inputs">${nodeWindowInputsHtml(n)}</div>
      </div>
    </div>
    <div class="nw-foot">
      <label class="pf-check"><input type="checkbox" class="nw-auto"${st.auto?' checked':''}> Apply automatically</label>
      <button class="tb-btn nw-apply" type="button">Apply</button>
      <span class="nw-info"></span>
    </div>`;
  renderNodeWindowPreview(id);
  updateNodeWindowStatus(id);
}
// the parts that change after an Apply or a run: preview, footer
function renderNodeWindowPreview(id){
  const st = NODE_WINDOWS.get(id), n = NODES.find(x=>x.id===id);
  if(!st || !n) return;
  if(isDebugger(n)){ renderDebuggerWindow(id); return; }
  const pv = nodeWindowPreviewHtml(n, st);
  st.el.querySelector('.nw-preview').innerHTML = pv.html;
  // "Steps up to here" makes the window taller; it stays on the screen
  st.el.classList.toggle('tall', st.view==='history');
  const over = st.el.offsetTop + st.el.offsetHeight - (window.innerHeight - 8);
  if(over > 0) st.el.style.top = Math.max(8, st.el.offsetTop - over)+'px';
  const pending = Object.keys(st.draft).length;
  const apply = st.el.querySelector('.nw-apply');
  apply.disabled = st.auto || !pending;
  apply.classList.toggle('primary', !st.auto && pending>0);
  st.el.querySelector('.nw-info').textContent = pending && !st.auto
    ? `${pending} change${pending===1?'':'s'} not applied`
    : pv.summary;
}
function updateNodeWindowStatus(id){
  const st = NODE_WINDOWS.get(id), n = NODES.find(x=>x.id===id);
  if(!st || !n) return;
  const el = st.el.querySelector('.nw-status');
  el.textContent = STATUS_TEXT[nodeStatus(n)];
  el.dataset.status = nodeStatus(n);
}
// another view changed the node: draw the form and the preview again
function refreshNodeWindow(id){
  if(NODE_WINDOWS.has(id)) renderNodeWindow(id);
}

function applyNodeWindow(id){
  const st = NODE_WINDOWS.get(id);
  if(!st || !Object.keys(st.draft).length) return;
  const values = st.draft;
  st.draft = {};
  commitParams(id, values, 'win');
  renderNodeWindowPreview(id);
}
function focusNodeWindow(id){
  const st = NODE_WINDOWS.get(id);
  if(!st) return;
  st.el.style.zIndex = ++nodeWindowZ;
}
function closeNodeWindow(id){
  const st = NODE_WINDOWS.get(id);
  if(!st) return;
  st.el.remove();
  NODE_WINDOWS.delete(id);
}
// windows of steps that are no longer on the canvas close
function pruneNodeWindows(){
  [...NODE_WINDOWS.keys()].forEach(id=>{ if(!NODES.some(n=>n.id===id)) closeNodeWindow(id); });
}

function openNodeWindow(id){
  const n = NODES.find(x=>x.id===id);
  if(!n) return;
  if(NODE_WINDOWS.has(id)){ focusNodeWindow(id); return; }
  const el = document.createElement('div');
  el.className = 'node-window';
  el.tabIndex = -1;
  el.setAttribute('role', 'dialog');
  el.setAttribute('aria-label', isDebugger(n) ? `Debugger ${id}` : `Settings of ${id}`);
  if(isDebugger(n)) el.classList.add('debugger');
  const st = {el, draft:{}, auto:true, out:(previewOuts(n)[0]||[])[0], view:'step', ghost:false, open:new Set()};
  NODE_WINDOWS.set(id, st);
  document.body.appendChild(el);
  renderNodeWindow(id);
  // over the canvas; every next window a little lower and to the right
  const wrap = document.getElementById('canvasWrap').getBoundingClientRect();
  const k = (NODE_WINDOWS.size-1) % 6;
  const left = wrap.left + (wrap.width-el.offsetWidth)/2 + k*28;
  const top = wrap.top + 30 + k*28;
  el.style.left = Math.max(8, Math.min(left, window.innerWidth-el.offsetWidth-8))+'px';
  el.style.top = Math.max(8, Math.min(top, window.innerHeight-el.offsetHeight-8))+'px';
  focusNodeWindow(id);
  el.focus();

  el.addEventListener('mousedown', e=>{
    focusNodeWindow(id);
    const head = e.target.closest('.nw-head');
    if(!head || e.target.closest('button') || e.button!==0) return;
    // move the window by its title bar
    e.preventDefault();
    const sx = e.clientX - el.offsetLeft, sy = e.clientY - el.offsetTop;
    const move = ev=>{
      el.style.left = Math.max(0, Math.min(ev.clientX-sx, window.innerWidth-80))+'px';
      el.style.top = Math.max(0, Math.min(ev.clientY-sy, window.innerHeight-40))+'px';
    };
    const up = ()=>{ document.removeEventListener('mousemove', move); document.removeEventListener('mouseup', up); };
    document.addEventListener('mousemove', move);
    document.addEventListener('mouseup', up);
  });
  el.addEventListener('keydown', e=>{
    if(e.key==='Escape'){ e.stopPropagation(); closeNodeWindow(id); }
  });
  el.addEventListener('click', e=>{
    if(e.target.closest('.nw-close')){ closeNodeWindow(id); return; }
    if(e.target.closest('.nw-apply')){ applyNodeWindow(id); return; }
    if(onDebuggerClick(id, e)) return;
    const outBtn = e.target.closest('.nw-outs button[data-out]');
    if(outBtn){ st.out = outBtn.dataset.out; renderNodeWindowPreview(id); return; }
    const viewBtn = e.target.closest('.nw-view button[data-view]');
    if(viewBtn){ st.view = viewBtn.dataset.view; renderNodeWindowPreview(id); return; }
    const histBtn = e.target.closest('.nw-hist-head[data-open]');
    if(histBtn){ openNodeWindow(histBtn.dataset.open); return; }
    onNodeWindowField(id, e);
  });
  el.addEventListener('change', e=>{
    if(e.target.classList.contains('nw-auto')){
      st.auto = e.target.checked;
      if(st.auto) applyNodeWindow(id); else renderNodeWindowPreview(id);
      return;
    }
    if(e.target.classList.contains('nw-ghost')){ st.ghost = e.target.checked; renderNodeWindowPreview(id); return; }
    onNodeWindowField(id, e);
  });
}
function onNodeWindowField(id, e){
  const st = NODE_WINDOWS.get(id), n = NODES.find(x=>x.id===id);
  const r = st && n && e.target.closest('.nw-form') && readParamEvent(n, e);
  if(!r) return;
  st.draft[r[0]] = r[1];
  if(st.auto) applyNodeWindow(id); else renderNodeWindowPreview(id);
}
