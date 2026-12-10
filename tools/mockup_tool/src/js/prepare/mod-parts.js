// ================= the numbered parts of a card =================
// The EIT, EMG and ventilator cards each have three parts, in the order of
// the work: 1 Files (load files and choose sections), 2 Merge (order the
// sections and join them) and 3 Review (the plots of one file or of the
// merged recording). The working window has 1 Recordings (the recording of
// each modality), 2 Windows (the spans to keep or to remove) and 3 Save (the
// sequence name and the saved sequences). A click on the head of a part
// opens or closes it; the buttons, lists and help marks in a head keep their
// own action. A closed part shows a one-line summary in its head.
// js/prepare/file-merge.js opens and closes the parts when the state changes,
// and the links in the side panel, under each modality and under
// 3 Working window, open one part (js/prepare/sidebar.js).

// the controls in a part head that do not open or close the part
const MOD_PART_CONTROLS = 'button:not(.mod-part-toggle), select, input, label, .help-tip, .menu-wrap, .tb-seg';

function modPartIsOpen(part){ return !part.classList.contains('collapsed'); }

function setModPartOpen(part, open){
  if(!part) return;
  part.classList.toggle('collapsed', !open);
  const toggle = part.querySelector(':scope > .mod-part-head .mod-part-toggle');
  const title = part.querySelector(':scope > .mod-part-head .mod-part-title').textContent;
  toggle.setAttribute('aria-expanded', String(open));
  toggle.setAttribute('aria-label', `${open ? 'Close' : 'Open'} ${title}`);
  toggle.title = `${open ? 'Close' : 'Open'} this part`;
}

// open one part of a card and scroll the main column to it
function goToModPart(cardId, name){
  const part = document.getElementById(cardId)?.querySelector(`.mod-part[data-part="${name}"]`);
  if(!part || part.classList.contains('off')) return;
  setModPartOpen(part, true);
  part.scrollIntoView({block:'start', behavior:scrollMotion()});
}

document.querySelectorAll('#view-prepare .mod-part').forEach(part=>{
  const head = part.querySelector(':scope > .mod-part-head');
  head.querySelector('.mod-part-toggle').innerHTML = prepIcon('chevron-down');
  head.addEventListener('click', e=>{
    if(e.target.closest(MOD_PART_CONTROLS)) return;
    if(part.classList.contains('off')) return;   // Merge with one file (file-merge.js)
    setModPartOpen(part, !modPartIsOpen(part));
  });
  setModPartOpen(part, true);
});
