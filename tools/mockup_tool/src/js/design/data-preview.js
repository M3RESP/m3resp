// ================= "Available data" preview pop-up =================
// A click on an item of Available data opens a pop-up with the plot of that
// output (js/design/preview-plots.js), or with the signals of a saved
// sequence.
let dataVizOverlay = null;
function ensureDataVizOverlay(){
  if(dataVizOverlay) return dataVizOverlay;
  const overlay = document.createElement('div');
  overlay.className = 'data-viz-overlay';
  overlay.innerHTML = `
    <div class="data-viz-card" role="dialog">
      <div class="data-viz-head">
        <span class="dvtitle" id="dvTitle"></span>
        <span class="dvsub" id="dvSub"></span>
        <button class="data-viz-close" id="dvClose" title="Close" aria-label="Close">${prepIcon('close', 14)}</button>
      </div>
      <div class="data-viz-body" id="dvBody"></div>
    </div>`;
  document.body.appendChild(overlay);
  overlay.addEventListener('click', e=>{ if(e.target===overlay) closeDataViz(); });
  overlay.querySelector('#dvClose').addEventListener('click', closeDataViz);
  document.addEventListener('keydown', e=>{ if(e.key==='Escape') closeDataViz(); });
  dataVizOverlay = overlay;
  return overlay;
}
function closeDataViz(){
  if(dataVizOverlay) dataVizOverlay.classList.remove('on');
}

function seededRand(seedStr){
  let s=0; for(let i=0;i<seedStr.length;i++) s=(s*31+seedStr.charCodeAt(i))>>>0;
  return ()=>{ s=(s*1103515245+12345)>>>0; return (s>>>8)/0x1000000; };
}

// Preview of one output: {html, summary}: a title, the plot of
// js/design/preview-plots.js and a note on the example data. `seed` is a
// text made from the step's settings, so a change of a setting changes the
// example values.
function keyPreview(key, type, nodeId, op, seed){
  const pv = outputPlot(key, type, op, seed);
  return {
    summary: pv.summary,
    html: `<div class="pv-title">${pv.title}</div>
      <div class="data-viz-plot">${pv.html}</div>
      <p class="data-viz-note">Example data: the mockup has no backend. The plot shows what <code>${escHtml(key)}</code> holds after <b>${escHtml(op)}</b> runs.</p>`,
  };
}
function renderKeyPreview(key, type, nodeId, op){
  return keyPreview(key, type, nodeId, op).html;
}

// the windows of a saved sequence, one after the other, per modality
function renderSequencePreview(seq){
  const lanes = [
    {label:'EIT impedance (a.u.)', color:'var(--eit)', fn:eitOverviewAt},
    {label:'EMGdi (µV)', color:'var(--emg)', fn:(t, i)=> pvEmg(t, i)},
    {label:'P_aw (cmH₂O)', color:'var(--vent)', fn:t=>VENT_CHANNELS[0].fn(ventPhase(t))},
  ];
  const sorted=[...seq.windows].sort((a,b)=>a.start-b.start);
  // the times where one window ends and the next starts
  const joins = [];
  sorted.slice(0, -1).forEach((w, i)=> joins.push({t:(i ? joins[i-1].t : 0) + w.end - w.start, color:'var(--text-faint)'}));
  let html = `<div class="pv-title">Saved sequence: ${sorted.length} window${sorted.length===1?'':'s'} joined in time order</div><div class="pv-sync">`;
  lanes.forEach((l, k)=>{
    const t=[], v=[];
    let t0 = 0;
    sorted.forEach(w=>{
      const n=Math.max(8, Math.round((w.end-w.start)*20));
      for(let i=0;i<n;i++){ const tt = w.start+(i/n)*(w.end-w.start); t.push(t0 + tt - w.start); v.push(l.fn(tt, i)); }
      t0 += w.end - w.start;
    });
    html += `<div class="data-viz-plot pv-lane">${pvLines({series:[{t, v, color:l.color}], yLabel:l.label, h:130,
      xLabel: k===lanes.length-1 ? 'Time in the sequence (s)' : '',
      marks: joins})}</div>`;
  });
  html += `</div><p class="data-viz-note">The grey lines are the joins between two windows. Total length: ${fmtDuration(seq.total)}.</p>`;
  return html;
}

function openDataViz(opts){
  const overlay = ensureDataVizOverlay();
  const title = overlay.querySelector('#dvTitle');
  const sub = overlay.querySelector('#dvSub');
  const body = overlay.querySelector('#dvBody');
  if(opts.kind==='sequence'){
    title.textContent = opts.seq.name;
    sub.textContent = 'saved sequence';
    body.innerHTML = renderSequencePreview(opts.seq);
  } else {
    title.textContent = opts.key;
    sub.innerHTML = `<span class="type-chip">${opts.type}</span>`;
    body.innerHTML = `<div class="data-viz-meta">from <b>${opts.node}</b> · <code>${opts.op}</code></div>` + renderKeyPreview(opts.key, opts.type, opts.node, opts.op);
  }
  overlay.classList.add('on');
}

// ---- clicking a saved sequence in "Available data" drops it on the canvas
// as a source node, the way a real "load this prepared sequence" step would ----
function loadSequenceAsNode(seqId){
  const sequences = (typeof SAVED_SEQUENCES!=='undefined') ? SAVED_SEQUENCES : [];
  const seq = sequences.find(s=>s.id===seqId);
  if(!seq) return;
  const existing = nodeById(seq.name);
  if(existing){
    selectNode(existing.id);
    const el = inner.querySelector(`.node[data-id="${existing.id}"]`);
    if(el) el.scrollIntoView({behavior:scrollMotion(), block:'center', inline:'center'});
    return;
  }
  // left of the load steps, in the nearest free place
  const loads = NODES.filter(n=>/^load_/.test(n.id));
  const want = loads.length
    ? {x: Math.min(...loads.map(n=>n.x)) - nodeWidth({}) - 60, y: Math.min(...loads.map(n=>n.y))}
    : {x: 30, y: stagingTop()};
  const spot = findFreeSpot(want.x, want.y, nodeWidth({}), nodeHeight({ins:[], outs:[[]]}));
  const n = {
    id: seq.name, op:'prepare.sequence', mod:'generic',
    x: spot.x, y: spot.y,
    // port is literally named 'sequence' (not the sequence's own name) so it
    // matches load_eit/load_emg/load_ventilator's 'sequence' input exactly —
    // the node id already carries the sequence's unique identity.
    ins: [], outs: [['sequence', 'sequence_bundle']],
    status: 'ok',
  };
  NODES.push(n);

  // A saved sequence is a synchronized multi-modal crop: wire it into every
  // load step that can extract its own channel from it, unless that step
  // already sources from a different sequence (never silently swap it out).
  const wiredTo = [];
  ['load_eit','load_emg','load_ventilator'].forEach(loadId=>{
    const target = nodeById(loadId);
    if(!target || !target.ins.some(([nm])=>nm==='sequence')) return;
    if(EDGES.some(e=>e.dst===loadId && e.key==='sequence')) return;
    EDGES.push({src:n.id, dst:loadId, key:'sequence'});
    wiredTo.push(loadId);
  });

  renderAllNodes();
  drawEdges();
  selectNode(n.id);
  const el = inner.querySelector(`.node[data-id="${n.id}"]`);
  if(el){
    el.scrollIntoView({behavior:scrollMotion(), block:'center', inline:'center'});
    const base = `Loaded "${seq.name}": ${seq.windows.length} window${seq.windows.length===1?'':'s'}, ${fmtDuration(seq.total)}, saved in 1 · Prepare.`;
    showEdgeNote(el, wiredTo.length
      ? `${base} Wired into ${wiredTo.join(', ')}. Each extracts its own channel from the sequence.`
      : `${base} Its load steps already source from another sequence. Drag from its port to switch one manually.`);
  }
}

