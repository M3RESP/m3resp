// ---- show and edit a saved sequence in the working window ----
// A click on a saved sequence, in the side panel or in "3 Save", shows its
// windows on the lanes. A double-click, or its pencil button, opens it for
// edit: its windows are coloured again and can be moved, resized, added or
// deleted. The windows not saved yet are put aside, and "1 Recordings" shows
// the recordings the sequence was saved with. Three buttons in "3 Save" end
// the edit:
//   Update <name>         writes the windows into the same sequence
//   Save as new sequence  keeps the sequence as it was and adds a new one
//   Cancel                puts the sequence back as it was
// After each of them, the windows put aside and the recordings from before
// the edit come back.

// the sequence open for edit: {seqId, before (its windows as saved),
// parked (the windows put aside), recordings (the recordings before the edit)}
let seqEdit = null;
// the sequence whose windows are shown on the lanes
let focusSeqId = null;

function copyWindows(list){ return list.map(w=>({...w})); }

// the recordings and the synchronization of the working window, stored with
// each saved sequence
function sliceSetup(){
  return {
    sources: {...SYNC_SRC},
    off: {...SLICE_OFF},
    reference: syncRef(),
    offsets: Object.fromEntries(SYNC_MOD_KEYS.map(m=> [m, syncOffsetOf(m)])),
  };
}
// set "1 Recordings" to the stored recordings; a recording that is no longer
// loaded keeps the one in use
function applySliceRecordings(setup){
  if(!setup) return;
  Object.assign(SLICE_OFF, setup.off || {});
  const changed = Object.keys(setup.sources || {}).filter(m=>
    m in SYNC_SRC && setup.sources[m]!==SYNC_SRC[m] && syncSourceChoices(m).some(c=> c.id===setup.sources[m]));
  changed.forEach(m=>{ SYNC_SRC[m] = setup.sources[m]; });
  if(changed.length) changed.forEach(syncSourceChanged);
  else { renderSyncSources(); renderSliceLanes(); }
}
// true when the reference or an offset differs from the one stored with the sequence
function syncChangedSince(seq){
  const st = seq.setup;
  if(!st) return false;
  if(st.reference!==syncRef()) return true;
  return (seq.modalities || []).some(m=> Math.abs((st.offsets?.[m] ?? 0) - syncOffsetOf(m)) > 0.05);
}

// ---- a click: show the windows of a sequence ----
function showSequenceWindows(seqId){
  focusSeqId = focusSeqId===seqId ? null : seqId;
  document.querySelectorAll('.seq-row').forEach(r=> r.classList.toggle('is-focus', r.dataset.seq===focusSeqId));
  if(focusSeqId){
    if(currentSectionId!=='cardWindow') showSection('cardWindow');
    goToModPart('cardWindow', 'windows');
    activeWindowId = sortedWindows().find(w=> w.seqId===focusSeqId)?.id ?? activeWindowId;
  }
  renderWindows();
}

// ---- a double-click: open a sequence for edit ----
function startSeqEdit(seqId){
  const seq = SAVED_SEQUENCES.find(s=> s.id===seqId);
  if(!seq) return;
  if(currentSectionId!=='cardWindow') showSection('cardWindow');
  if(seqEdit){
    goToModPart('cardWindow', 'save');
    if(seqEdit.seqId!==seqId){
      const open = SAVED_SEQUENCES.find(s=> s.id===seqEdit.seqId);
      showEdgeNote(document.getElementById('saveSequenceBtn'), `Finish the edit of ${open ? open.name : 'the open sequence'} first: Update, Save as new sequence or Cancel.`);
    }
    return;
  }
  const own = windows.filter(w=> w.seqId===seqId);
  seqEdit = {seqId, before: copyWindows(own), parked: windows.filter(w=> !isLocked(w)), recordings: sliceSetup()};
  windows = windows.filter(isLocked);
  if(own.length) own.forEach(w=>{ delete w.seqId; });
  else seq.windows.forEach(s=>{ winSeq++; windows.push({id:'w'+winSeq, start:s.start, end:s.end, type:'keep'}); });
  focusSeqId = null;
  activeWindowId = openWindows()[0]?.id ?? null;
  document.getElementById('sequenceNameInput').value = seq.name;
  document.getElementById('saveSummary').classList.add('hidden');
  applySliceRecordings(seq.setup);
  renderWindows();
  renderSavedSequences();
  renderSeqEdit();
  setModPartOpen(document.getElementById('winSave'), true);
  goToModPart('cardWindow', 'windows');
}

// the end of every edit: the windows put aside and the recordings come back
function endSeqEdit(){
  const e = seqEdit;
  seqEdit = null;
  windows = windows.concat(e.parked);
  activeWindowId = e.parked[0]?.id ?? windows[0]?.id ?? null;
  document.getElementById('sequenceNameInput').value = defaultSequenceName();
  applySliceRecordings(e.recordings);
  renderWindows();
  renderSavedSequences();
  renderSeqEdit();
}
function cancelSeqEdit(){
  if(!seqEdit) return;
  windows = windows.filter(isLocked).concat(seqEdit.before);
  endSeqEdit();
}
// "Update <name>": the same sequence (same id and place in the lists) with
// the new windows, name, recordings and synchronization
function updateEditedSequence(){
  const seq = SAVED_SEQUENCES.find(s=> s.id===seqEdit.seqId);
  const segs = resolvedSegments();
  if(!seq || segs.length===0) return;
  const cutCount = openCuts().length;
  const name = uniqueSequenceName(document.getElementById('sequenceNameInput').value.trim() || seq.name, seq.id);
  Object.assign(seq, {name}, sequenceRecord(segs));
  openWindows().forEach(w=>{ w.seqId = seq.id; });
  lastSavedSeqId = seq.id;
  endSeqEdit();
  lastSavedSeqId = null;
  showSaveSummary(seq, 'Updated', cutCount);
}
// "Save as new sequence" during an edit: the edited windows make a new
// sequence, and the open sequence keeps its windows as saved (with new ids,
// as the edited windows keep theirs)
function saveEditAsNew(){
  const seq = saveNewSequence();
  if(!seq) return;
  windows = windows.concat(seqEdit.before.map(w=>{ winSeq++; return {...w, id:'w'+winSeq}; }));
  lastSavedSeqId = seq.id;
  endSeqEdit();
  lastSavedSeqId = null;
  showSaveSummary(seq, 'Saved as', 0);
}

// the edit line above the parts, and the buttons of "3 Save"
function renderSeqEdit(){
  const bar = document.getElementById('seqEditBar');
  const seq = seqEdit && SAVED_SEQUENCES.find(s=> s.id===seqEdit.seqId);
  bar.hidden = !seq;
  document.getElementById('cardWindow').classList.toggle('is-seq-editing', !!seq);
  document.getElementById('saveAsNewSeqBtn').hidden = !seq;
  document.getElementById('cancelSeqEditBtn').hidden = !seq;
  if(!seq) return;
  document.getElementById('seqEditText').innerHTML = `Editing <b>${seq.name}</b>. The windows not saved yet are put aside until the edit ends.`
    + (syncChangedSince(seq) ? ' <span class="seq-edit-warn">The synchronization changed after the save; Update uses the synchronization as it is now.</span>' : '');
}
document.getElementById('saveAsNewSeqBtn').addEventListener('click', saveEditAsNew);
document.getElementById('cancelSeqEditBtn').addEventListener('click', cancelSeqEdit);
