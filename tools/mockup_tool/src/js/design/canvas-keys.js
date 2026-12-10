// ---- the canvas with the keyboard ----
// The canvas is one Tab stop: Tab goes to the step last used, Tab again goes on
// to the next part of the page. On the canvas:
//   arrow keys            go to the nearest step, note or arrow in that direction
//   Enter                 show the step in the Inspector (open a packed workflow;
//                         start typing in a note)
//   Shift+Enter           open the step window
//   Delete                remove the step, note or arrow
//   Alt+arrow keys        move it by 20 px (Shift+Alt: 100 px)
//   Shift+F10, Menu key   quick menu: the steps that take the data of this step;
//                         the chosen step is added to the right and linked
//   Escape                go back to the canvas toolbar
// With nothing on the canvas, the canvas itself takes the Tab stop, and
// Shift+F10 opens the quick menu to add a first step.
const KEY_MOVE_PX = 20, KEY_MOVE_BIG_PX = 100;
const CANVAS_ITEM_SEL = '.node[data-id], .annot-note[data-id], .annot-arrow[data-id]';
let canvasKeyItem = null;      // 'node:<id>', 'note:<id>' or 'arrow:<id>'
let keyMenuAt = 0;             // time of the last Shift+F10 or Menu key

function canvasItemEls(){ return [...inner.querySelectorAll(CANVAS_ITEM_SEL)]; }
function canvasItemKey(el){
  const kind = el.classList.contains('node') ? 'node' : el.classList.contains('annot-note') ? 'note' : 'arrow';
  return kind+':'+el.dataset.id;
}
function canvasItemEl(key){
  if(!key) return null;
  const i = key.indexOf(':');
  const cls = {node:'.node', note:'.annot-note', arrow:'.annot-arrow'}[key.slice(0, i)];
  return inner.querySelector(`${cls}[data-id="${CSS.escape(key.slice(i+1))}"]`);
}

// One item has tabindex 0, all others -1. The parts inside a step or a note
// (remove button, text of a note) are left out of the Tab order: the keys
// above do their work. `restore` puts the focus back on the canvas after a
// redraw took away the focused element.
function syncCanvasTabStop(restore){
  const els = canvasItemEls();
  let cur = canvasItemEl(canvasKeyItem);
  if(!cur){
    const selId = insp.dataset.selected;
    cur = (selId && inner.querySelector(`.node[data-id="${CSS.escape(selId)}"]`)) || els[0] || null;
    canvasKeyItem = cur ? canvasItemKey(cur) : null;
  }
  els.forEach(el=>{
    el.tabIndex = el===cur ? 0 : -1;
    el.querySelectorAll('button, [contenteditable]').forEach(b=> b.tabIndex = -1);
    if(el.classList.contains('annot-note')){
      const text = el.querySelector('.annot-text').textContent.trim();
      el.setAttribute('aria-label', text ? `Note: ${text}` : 'Empty note');
    } else if(el.classList.contains('annot-arrow')){
      el.setAttribute('aria-label', 'Arrow');
    }
  });
  if(cur) canvasScrollEl.removeAttribute('tabindex'); else canvasScrollEl.tabIndex = 0;
  if(restore && !inner.contains(document.activeElement)) (cur || canvasScrollEl).focus({preventScroll:true});
}
function focusCanvasItem(el){
  if(!el) return;
  canvasKeyItem = canvasItemKey(el);
  syncCanvasTabStop();
  el.focus();
}
function focusAddedStep(n){
  focusCanvasItem(inner.querySelector(`.node[data-id="${CSS.escape(n.id)}"]`));
}

// a click or a Tab on an item makes it the Tab stop
canvasScrollEl.addEventListener('focusin', e=>{
  const el = e.target.closest && e.target.closest(CANVAS_ITEM_SEL);
  if(el && canvasItemKey(el)!==canvasKeyItem){ canvasKeyItem = canvasItemKey(el); syncCanvasTabStop(); }
});

// ---- the nearest item in the direction of an arrow key ----
function rectCentre(el){
  const r = el.getBoundingClientRect();
  return {x: r.left + r.width/2, y: r.top + r.height/2};
}
function canvasNeighbour(el, dx, dy){
  const c = rectCentre(el);
  let best = null, bestScore = Infinity;
  canvasItemEls().forEach(o=>{
    if(o===el) return;
    const p = rectCentre(o);
    const along = (p.x-c.x)*dx + (p.y-c.y)*dy;            // distance in the key direction
    if(along <= 1) return;
    const across = dx ? Math.abs(p.y-c.y) : Math.abs(p.x-c.x);
    const score = along + 2*across;                       // items in line come first
    if(score < bestScore){ bestScore = score; best = o; }
  });
  return best;
}
// the item that gets the focus when `el` is removed: the nearest other one
function canvasNearest(el){
  const c = rectCentre(el);
  let best = null, bestD = Infinity;
  canvasItemEls().forEach(o=>{
    if(o===el) return;
    const p = rectCentre(o), d = Math.hypot(p.x-c.x, p.y-c.y);
    if(d < bestD){ bestD = d; best = o; }
  });
  return best;
}

// ---- actions ----
function activateCanvasItem(el, shift){
  const id = el.dataset.id;
  if(el.classList.contains('annot-note')){
    const text = el.querySelector('.annot-text');
    text.focus();
    getSelection().selectAllChildren(text);
    getSelection().collapseToEnd();
    return;
  }
  if(el.classList.contains('annot-arrow')){ selectAnnot(id); return; }
  const n = nodeById(id);
  if(!n) return;
  if(n.isGroup){
    canvasKeyItem = 'node:'+n.group.members[0];
    setGroupCollapsed(n.group, false);
    return;
  }
  if(shift){ openNodeWindow(id); return; }
  clearMultiSelect();
  selectNode(id);
}
function deleteCanvasItem(el){
  const id = el.dataset.id;
  const next = canvasNearest(el);
  canvasKeyItem = next ? canvasItemKey(next) : null;
  if(el.classList.contains('annot-note') || el.classList.contains('annot-arrow')){ removeAnnot(id); return; }
  const n = nodeById(id);
  if(!n) return;
  if(multiSelected.has(id)) deleteMultiSelected();
  else if(n.isGroup) removeGroup(n.group);
  else removeNode(id);
}
function moveCanvasItem(el, dx, dy, big){
  const d = big ? KEY_MOVE_BIG_PX : KEY_MOVE_PX;
  const id = el.dataset.id;
  const mx = dx*d, my = dy*d;
  if(el.classList.contains('annot-note') || el.classList.contains('annot-arrow')){
    const a = annotById(id);
    if(a.kind==='note'){ a.x = Math.max(0, a.x+mx); a.y = Math.max(0, a.y+my); }
    else { a.x1 += mx; a.y1 += my; a.x2 += mx; a.y2 += my; }
    renderAnnotations();
  } else {
    const n = nodeById(id);
    if(!n) return;
    // a packed workflow carries its steps along, as with the mouse
    const moved = n.isGroup ? [n.group, ...n.group.members.map(m=>NODES.find(x=>x.id===m)).filter(Boolean)] : [n];
    const sx = Math.max(mx, -n.x), sy = Math.max(my, -n.y);
    moved.forEach(o=>{ o.x += sx; o.y += sy; });
    renderAllNodes();
    drawEdges();
  }
  updateCanvasSize();
  const now = canvasItemEl(canvasKeyItem);
  if(now) now.scrollIntoView({block:'nearest', inline:'nearest'});
}
// the quick menu at a step lists the steps that take one of its outputs; a step
// with several outputs first asks which one
function openQuickMenuByKey(el){
  keyMenuAt = Date.now();
  const back = el || canvasScrollEl;
  const r = back.getBoundingClientRect();
  const n = el && el.classList.contains('node') ? nodeById(el.dataset.id) : null;
  if(!n || !n.outs.length){
    // the new step goes in the middle of the visible canvas
    const cx = r.left + Math.min(r.width, canvasScrollEl.clientWidth)/2;
    const cy = r.top + Math.min(r.height, canvasScrollEl.clientHeight)/2;
    openQuickMenu({clientX: el ? r.right : cx, clientY: el ? r.top : cy,
      at: el ? undefined : canvasPoint({clientX:cx, clientY:cy}), onAdded: focusAddedStep, returnFocus: back});
    return;
  }
  // the new step goes to the right of the selected step
  if(!n.isGroup){ clearMultiSelect(); selectNode(n.id); }
  const fromPort = ([name, type])=> openQuickMenu({clientX: r.right, clientY: r.top,
    from: {nodeId:n.id, side:'out', portName:name, type}, onAdded: focusAddedStep, returnFocus: back});
  if(n.outs.length===1){ fromPort(n.outs[0]); return; }
  openPickList({
    clientX: r.right, clientY: r.top,
    headHtml: `Which output of <b>${escHtml(n.label || n.id)}</b>?`,
    search: null,
    getItems: ()=> n.outs.map(([name, type])=>({value:name, title:`${name} · ${type}`,
      html: `<span class="type-dot" style="background:${tc(type)}"></span><span class="pl-name">${escHtml(name)}</span><span class="pl-meta">${escHtml(type)}</span>`})),
    emptyText: ()=> '',
    onPick: name=> fromPort(n.outs.find(p=>p[0]===name)),
    onClose: ()=> back.focus(),
  });
}

canvasScrollEl.addEventListener('keydown', e=>{
  if(isTypingTarget(e.target)) return;
  const el = e.target.closest(CANVAS_ITEM_SEL);
  if(!el && e.target!==canvasScrollEl) return;
  const dir = {ArrowLeft:[-1, 0], ArrowRight:[1, 0], ArrowUp:[0, -1], ArrowDown:[0, 1]}[e.key];
  if(e.key==='ContextMenu' || (e.key==='F10' && e.shiftKey)){
    e.preventDefault();
    openQuickMenuByKey(el);
  } else if(!el){
    return;
  } else if(dir){
    e.preventDefault();
    if(e.altKey) moveCanvasItem(el, dir[0], dir[1], e.shiftKey);
    else focusCanvasItem(canvasNeighbour(el, dir[0], dir[1]));
  } else if(e.key==='Enter'){
    e.preventDefault();
    activateCanvasItem(el, e.shiftKey);
  } else if(e.key==='Delete' || e.key==='Backspace'){
    e.preventDefault();
    e.stopPropagation();
    deleteCanvasItem(el);
  } else if(e.key==='Escape' && !annotMode && multiSelected.size===0){
    document.querySelector('#view-design .canvas-toolbar button').focus();
  }
});
// the browser also sends a context-menu event for Shift+F10 and the Menu key:
// the quick menu is already open, so the browser menu stays closed
canvasScrollEl.addEventListener('contextmenu', e=>{
  if(Date.now()-keyMenuAt < 1000){ e.preventDefault(); e.stopPropagation(); }
}, true);
// Escape in the text of a note goes back to the note
inner.addEventListener('keydown', e=>{
  if(e.key!=='Escape' || !e.target.closest('.annot-text')) return;
  const note = e.target.closest('.annot-note');
  e.stopPropagation();
  focusCanvasItem(note);
});

syncCanvasTabStop();
