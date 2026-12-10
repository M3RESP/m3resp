// ---- saved sequences (SAVED_SEQUENCES itself lives in js/core/tabs.js, which
// loads first — see the note there for why) ----

function defaultSequenceName(){
  return 'sequence_'+(SAVED_SEQUENCES.length+1);
}
(function primeSequenceNameInput(){
  const input = document.getElementById('sequenceNameInput');
  if(input && !input.value) input.value = defaultSequenceName();
})();

let lastSavedSeqId = null;   // the row of the newest sequence lights up once
// one list in the side panel and one in "3 Save" of the working window
const SEQ_LISTS = [
  {list:'savedSequencesList', count:'savedSequencesCount', countText:n=> n ? String(n) : '',
   empty:()=> `<div class="seq-empty">${prepIcon('seq', 20)}No sequences yet. Save one from the working window; 2 · Design lists it under Available data.</div>`},
  {list:'windowSequencesList', count:'windowSequencesCount', countText:n=> n ? `${n} saved · listed under Available data on 2 · Design` : '',
   empty:()=> '<div class="windows-empty">No sequences yet. "Save as new sequence" adds one here; 2 · Design lists it under Available data.</div>'},
];
// the modalities of a sequence, for example "EIT, ventilator"
function seqModalityText(seq){
  return (seq.modalities || []).map(m=> SLICE_MOD_NAMES[m] || m).join(', ');
}
// a sequence row: a click shows its windows on the lanes, a double-click or
// the pencil opens it for edit (js/prepare/sequence-edit.js)
function seqRow(seq){
  const row = document.createElement('div');
  const editing = seqEdit && seqEdit.seqId===seq.id;
  row.className = 'seq-row' + (seq.id===lastSavedSeqId ? ' is-new' : '') + (editing ? ' is-editing' : '') + (seq.id===focusSeqId ? ' is-focus' : '');
  row.dataset.seq = seq.id;
  row.title = `${seq.name}: ${seq.windows.length} window${seq.windows.length===1?'':'s'}, ${fmtDuration(seq.total)}. Click to show its windows, double-click to edit it.`;
  row.innerHTML = `
    <span class="seq-icon">${prepIcon('seq', 14)}</span>
    <div class="seq-text"><div class="seq-name">${seq.name}${editing ? '<span class="seq-editing-tag">editing</span>' : ''}</div>
      <div class="seq-meta">${seq.windows.length} window${seq.windows.length===1?'':'s'} · ${fmtDuration(seq.total)}${seq.modalities ? ' · '+seqModalityText(seq) : ''}</div></div>
    <button class="tb-btn small icon quiet edit" data-edit-seq title="Edit this sequence" aria-label="Edit ${seq.name}">${prepIcon('note')}</button>
    <button class="tb-btn small icon quiet remove" data-remove-seq title="Remove this sequence" aria-label="Remove ${seq.name}">${prepIcon('close')}</button>`;
  row.querySelector('[data-edit-seq]').addEventListener('click', e=>{ e.stopPropagation(); startSeqEdit(seq.id); });
  row.addEventListener('click', e=>{ if(!e.target.closest('button')) showSequenceWindows(seq.id); });
  row.addEventListener('dblclick', e=>{ if(!e.target.closest('button')) startSeqEdit(seq.id); });
  row.querySelector('[data-remove-seq]').addEventListener('click', ()=> removeSequence(seq.id));
  return row;
}
// the windows of a removed sequence are unlocked and can be saved again
function removeSequence(id){
  if(seqEdit && seqEdit.seqId===id) cancelSeqEdit();
  SAVED_SEQUENCES = SAVED_SEQUENCES.filter(s=>s.id!==id);
  if(focusSeqId===id) focusSeqId = null;
  if(seqEdit){
    // during an edit they join the windows put aside
    windows.filter(w=> w.seqId===id).forEach(w=>{ delete w.seqId; seqEdit.parked.push(w); });
    windows = windows.filter(w=> !seqEdit.parked.includes(w));
  } else {
    windows.forEach(w=>{ if(w.seqId===id) delete w.seqId; });
  }
  renderSavedSequences();
  renderWindows();
}
function renderSavedSequences(){
  SEQ_LISTS.forEach(ids=>{
    const list = document.getElementById(ids.list);
    document.getElementById(ids.count).textContent = ids.countText(SAVED_SEQUENCES.length);
    if(SAVED_SEQUENCES.length===0){
      list.innerHTML = ids.empty();
      return;
    }
    list.innerHTML = '';
    SAVED_SEQUENCES.forEach(seq=> list.appendChild(seqRow(seq)));
  });
  const n = SAVED_SEQUENCES.length;
  document.getElementById('winSaveSummary').textContent = n ? `${n} saved` : 'nothing saved yet';
}
renderSavedSequences();

// a sequence name that no other sequence has, so several saved sequences
// never collide in "Available data"; `ownId` is the sequence that may keep it
function uniqueSequenceName(name, ownId=null){
  let unique = name, i = 2;
  while(SAVED_SEQUENCES.some(s=> s.name===unique && s.id!==ownId)){ unique = name+'_'+i; i++; }
  return unique;
}
// what a save writes: the resolved segments of the windows without a
// sequence (kept spans minus removed spans), the modalities, and the
// recordings and synchronization they were cut from
function sequenceRecord(segs){
  return {
    windows: segs.map(w=>({start:w.start, end:w.end})),
    total: segs.reduce((s,w)=>s+(w.end-w.start), 0),
    modalities: sliceModalities(),
    setup: sliceSetup(),
    savedAt: Date.now(),
  };
}
function showSaveSummary(seq, verb, cutCount){
  const summary = document.getElementById('saveSummary');
  const rows = seq.windows.map((w,idx)=>
    `${idx+1}) ${fmtRange(w.start, w.end)} <span style="color:var(--text-dim);">(${fmtDuration(w.end-w.start)})</span>`
  ).join(' &nbsp;·&nbsp; ');
  summary.innerHTML = `
    <div class="ok-pill">${prepIcon('check', 13)} ${verb} <b>${seq.name}</b></div>
    <div><b>${seq.windows.length}</b> segment${seq.windows.length===1?'':'s'}, <b>${fmtDuration(seq.total)}</b> combined${cutCount?`, after cutting out <b>${cutCount}</b> removed span${cutCount===1?'':'s'}`:''}, concatenated in time order via <code>Sequence.concatenate()</code>. Listed under <b>Available data</b> on <b>2 · Design</b>, alongside any other sequences you save:</div>
    <div style="margin-top:8px;">${rows}</div>`;
  summary.classList.remove('hidden');
}
// "Save as new sequence": a new sequence from the coloured windows, which
// then turn grey and are locked; gives the new sequence
function saveNewSequence(){
  const segs = resolvedSegments();
  if(segs.length===0) return null;
  const cutCount = openCuts().length;
  const nameInput = document.getElementById('sequenceNameInput');
  seqSaveSeq++;
  const seq = {id:'seq'+seqSaveSeq, name: uniqueSequenceName(nameInput.value.trim() || defaultSequenceName()), ...sequenceRecord(segs)};
  SAVED_SEQUENCES.push(seq);
  openWindows().forEach(w=>{ w.seqId = seq.id; });
  lastSavedSeqId = seq.id;
  renderSavedSequences();
  lastSavedSeqId = null;
  renderWindows();
  showSaveSummary(seq, 'Saved as', cutCount);
  nameInput.value = defaultSequenceName();
  return seq;
}
document.getElementById('saveSequenceBtn').addEventListener('click', ()=>{
  if(seqEdit) updateEditedSequence();
  else saveNewSequence();
});

// time axis under the working-window lanes, over the length of the reference recording
function drawSliceAxis(){
  const el=document.getElementById('sliceAxis');
  let out='';
  for(let k=0;k<=6;k++){
    const t=sliceDur()*(k/6);
    out+=`<span>${fmtSec(t)}</span>`;
  }
  el.innerHTML=out;
}
drawSliceAxis();

renderWindows();
