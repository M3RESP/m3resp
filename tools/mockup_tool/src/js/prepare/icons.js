// ---- small line icons for the whole mockup ----
// Same drawing rules as the step icons on 2 · Design: a 20 × 20 grid, round
// line ends, stroke width 1.6, drawn in the text colour of the parent.
// An element with data-icon="name" gets the icon put in front of its text.
const PREP_ICONS = {
  folder:  'M3 6v9a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8a1 1 0 0 0-1-1H9.5L8 5H4a1 1 0 0 0-1 1z',
  save:    'M10 3.5v8.5M6.5 8.5L10 12l3.5-3.5M4 15.5h12',
  start:   'M5 4v12M15 4.5l-7 5.5 7 5.5z',
  back:    'M12.5 4.5L7 10l5.5 5.5',
  play:    'M6.5 4.5l9 5.5-9 5.5z',
  pause:   'M7.5 4.5v11M12.5 4.5v11',
  fwd:     'M7.5 4.5L13 10l-5.5 5.5',
  end:     'M15 4v12M5 4.5l7 5.5-7 5.5z',
  plus:    'M10 4.5v11M4.5 10h11',
  minus:   'M4.5 10h11',
  reset:   'M4.5 10a5.5 5.5 0 1 0 1.7-4M4.5 4.5V8H8',
  close:   'M6 6l8 8M14 6l-8 8',
  help:    'M10 3a7 7 0 1 0 0 14a7 7 0 1 0 0-14M8 8.2a2 2 0 1 1 2.7 1.9c-.5.2-.7.6-.7 1.1v.4M10 14v.1',
  roi:     'M10 3a7 7 0 1 0 0 14a7 7 0 1 0 0-14M3 10h14M10 3v14',
  sliders: 'M4 6.5h12M4 13.5h12M8 4.5v4M12.5 11.5v4',
  whole:   'M3 10h14M6 7l-3 3 3 3M14 7l3 3-3 3',
  check:   'M5 10.5l3 3 7-7',
  seq:     'M3 5h14v10H3zM7.5 5v10M12.5 5v10',
  dot:     'M10 8.5a1.5 1.5 0 1 0 0 3a1.5 1.5 0 1 0 0-3',
  'chevron-down': 'M6 8l4 4 4-4',
  fit:     'M4 7.5V4h3.5M12.5 4H16v3.5M16 12.5V16h-3.5M7.5 16H4v-3.5',
  grid:    'M4 4h5v5H4zM11 4h5v5h-5zM4 11h5v5H4zM11 11h5v5h-5z',
  list:    'M7.5 5.5H16M7.5 10H16M7.5 14.5H16M4 5.5h.01M4 10h.01M4 14.5h.01',
  arrange: 'M3.5 5h4v4h-4zM3.5 11h4v4h-4zM12.5 8h4v4h-4zM7.5 7h2.5v6H7.5M10 10h2.5',
  note:    'M12.5 4.5l3 3L8 15H5v-3zM11 6l3 3',
  arrow:   'M5.5 14.5l9-9M8 5.5h6.5V12',
  trash:   'M4.5 6h11M8 6V4.5h4V6M6 6l.7 9.5h6.6L14 6M8.5 9v4M11.5 9v4',
  compact: 'M10 4a6 6 0 1 0 0 12a6 6 0 1 0 0-12',
  detailed:'M3.5 5h13v10h-13zM3.5 8.5h13',
  external:'M11.5 4.5h4v4M15.5 4.5L9 11M13.5 11.5v4h-9v-9h4',
  alert:   'M10 5v6M10 14.5v.5',
  stop:    'M5.5 5.5h9v9h-9z',
  sun:     'M10 6.5a3.5 3.5 0 1 0 0 7a3.5 3.5 0 1 0 0-7M10 2.5v1.5M10 16v1.5M2.5 10H4M16 10h1.5M4.7 4.7l1 1M14.3 14.3l1 1M4.7 15.3l1-1M14.3 5.7l1-1',
  moon:    'M15.5 12.5A6 6 0 0 1 7.5 4.5a6 6 0 1 0 8 8z',
};
function prepIcon(name, size=14){
  return `<svg width="${size}" height="${size}" viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="${PREP_ICONS[name]}" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}
function placeIcons(root){
  root.querySelectorAll('[data-icon]').forEach(el=>{
    if(el.querySelector(':scope > svg[data-placed]')) return;
    el.insertAdjacentHTML('afterbegin', prepIcon(el.dataset.icon, +(el.dataset.iconSize || 14)).replace('<svg ', '<svg data-placed ' ));
  });
}
placeIcons(document.getElementById('view-prepare'));
placeIcons(document.getElementById('view-design'));
