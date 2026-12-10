// ---- line icons of the steps: one per category (the heads of the
// Operations list) and one per step (the tiles, the nodes, the help box).
// Each icon is one SVG path on a 20 x 20 grid, drawn with a 1.6 px line in
// the modality colour. ----

// one icon per category
const NODE_ICONS = {
  loading:        'M10 3v9M6 8l4 4 4-4M4 13v4h12v-4',
  preprocessing:  'M3 4h14l-5.5 6.5V16l-3 1.5v-7z',
  baseline:       'M2 15h16M2 11c2.5-6 4.5-6 7 0s4.5 6 7 0',
  // a magnifying glass over a small wave
  detection:      'M3 8.5a5.5 5.5 0 1 0 11 0a5.5 5.5 0 1 0-11 0M12.5 12.5L17.5 17.5M5.5 9.5l1.5-2.5 1.5 3 1.5-2.5',
  roi:            'M10 3a7 7 0 1 0 0 14a7 7 0 1 0 0-14M10 3v14M3 10h14',
  // a ruler: shape values of each breath
  features:       'M3 13L13 3l4 4L7 17zM6 10l1.5 1.5M8.5 7.5l1.5 1.5M11 5l1.5 1.5',
  parameters:     'M15 4H5l5 6-5 6h10',
  quality:        'M10 2l6 2.5v5c0 4-3 6.5-6 8-3-1.5-6-4-6-8v-5zM7 10l2 2 4-4',
  synchronization:'M3 7h12M12 4l3 3-3 3M17 13H5M8 10l-3 3 3 3',
  reducer:        'M3 4l7 7 7-7M10 11v6',
  export:         'M10 12V3M6 7l4-4 4 4M4 12v5h12v-5',
  // a bug: the Debugger
  debugging:      'M7.5 6.5a2.5 2.5 0 0 1 5 0M6.5 8h7v4.5a3.5 3.5 0 0 1-7 0zM10 8v8M3 9.5l3.5 1M17 9.5l-3.5 1M3 15.5l3.5-1.5M17 15.5l-3.5-1.5M8 4.5L6.5 3M12 4.5L13.5 3',
  sequence:       'M3 5h14v10H3zM7 5v10M13 5v10',
  workflow:       'M10 3l7 4-7 4-7-4zM3 11l7 4 7-4',
  other:          'M10 6a4 4 0 1 0 0 8a4 4 0 1 0 0-8',
};

// shapes used by more than one step
const ICON_PART = {
  hump:   'M2 16h16M3 16c2.5-14 9.5-14 12 0',     // one EMG breath over its baseline
  dip:    'M2 5h3.5c1.5 0 2 10 4.5 10s3-10 4.5-10H18', // the pressure dip of a Pocc manoeuvre
  lungs:  'M8.5 3v5.5c0 1.5-1 2.5-2 2.5M11.5 3v5.5c0 1.5 1 2.5 2 2.5M8.5 6C5 6.5 3 10.5 3 14.5c0 1.5 1 2.5 2.5 2l3-1.5V8.5M11.5 6c3.5.5 5.5 4.5 5.5 8.5 0 1.5-1 2.5-2.5 2l-3-1.5V8.5',
  grid:   'M2 4h10v10H2zM2 9h10M7 4v10',
  doc:    'M5 2h7l4 4v12H5zM12 2v4h4',
};

// one icon per step, keyed by the step name after the modality: the same
// name has the same icon in each modality. A key with the modality
// ('ventilator.detect_breaths') is for one step only.
const STEP_ICONS = {
  // loading: a file with an arrow into it
  load:                  ICON_PART.doc + 'M10.5 8.5v6M8 12l2.5 2.5L13 12',

  // preprocessing
  butterworth_filter:    'M2 4v13h16M2 6.5h7c2.5 0 3.5 3 5 6S16.5 16 18 16',       // a low-pass response curve
  global_impedance:      ICON_PART.grid + 'M13.5 9h4M15.5 7l2 2-2 2',               // all pixels summed into one signal
  mdn_filter:            'M10 16.5s-6-3.6-6-8a3 3 0 0 1 6-1 3 3 0 0 1 6 1c0 4.4-6 8-6 8zM3 3l14 14', // heart rate removed
  slice:                 'M2 11c1.5-4 3-4 4.5 0s3 4 4.5 0 3-4 4.5 0c.8 2 1.6 2.5 2.5 2M6 3v14M14 3v14', // a time window on the signal
  preprocess:            'M2 16c3 0 4-11 8-11s5 11 8 11M5 14v-3M7.5 14V8M10 14V6.5M12.5 14V8M15 14v-3', // envelope over an EMG burst
  ecg_detect_peaks:      'M2 13h4l1.5-2 1.5 2 1.5-8 1.5 11 1.5-3H18M10.5 1.5v2',   // an ECG beat with its R peak marked
  ecg_gating:            'M2 12h5M13 12h5M7 4h6v12H7zM8.5 12h3',                   // a gate over the ECG peak
  ecg_wavelet_denoising: 'M2 10h3c1 0 1.5-5 2.5-5s1.5 10 2.5 10 1.5-5 2.5-5H18',   // a wavelet
  channels:              'M2 10h5M7 10l4-5h7M7 10h11M7 10l4 5h7',                  // one recording split into channels

  // baseline
  moving_baseline:       'M2 9c2-5 3-5 5 0s3 5 5 0 3-5 6 0M2 15.5c5-1.5 11-1.5 16 0', // a slow line under the signal
  slopesum_baseline:     'M2 16h16M3 13l4-7 2.5 5 3-7 3 6.5 2.5-2',               // sum of the slopes

  // detection
  detect_breaths:        'M2 14c1.5-7 3.5-7 5 0s3.5 7 5 0 3.5-7 5 0M4.5 3v3.5M9.5 3v3.5M14.5 3v3.5', // breaths found and marked
  detect_rates:          'M2 15a8 8 0 0 1 16 0zM10 15l3.5-5.5',                 // a rate dial
  normalize_breaths:     'M2 16h16M5 5v11M10 5v11M15 5v11M5 5h3v2.5H5M10 5h3v2.5h-3M15 5h3v2.5h-3', // breaths as flags on a time line
  pixel_breaths:         'M3 3h6v6H3zM11 3h6v6h-6zM3 11h6v6H3zM11 11h6v6h-6z',   // breath timing per pixel
  onoffpeak_baseline_crossing: ICON_PART.hump + 'M1.5 16a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M13.5 16a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0', // start and end where the breath crosses the baseline
  onoffpeak_slope_extrapolation: ICON_PART.hump + 'M1 16L7 5M17 16l-6-11',        // start and end from the slopes
  peak_indices:          'M2 17l4-5 3 3 4-9 5 11M13 1v3.5M11.5 3l1.5 1.5L14.5 3', // the peak of each breath marked
  detect_pressure_breaths: 'M2 6h2c1 0 1.5 6 3 6s2-6 3-6h1c1 0 1.5 6 3 6s2-6 3-6h1', // dips in the airway pressure
  find_occluded_breaths: ICON_PART.dip,
  pocc_intervals:        ICON_PART.dip + 'M4 2v16M16 2v16',                        // start and end of each manoeuvre

  // regions of the lung image
  roi_amplitude_lungspace: 'M2 2h16v16H2zM6 10c0-2.5 1.5-4 4-4s4 1.5 4 4-1.5 4-4 4-4-1.5-4-4z', // a region in the image
  roi_tiv_lungspace:     ICON_PART.lungs,                                         // the ventilated lung
  roi_filter_by_size:    'M8 12a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0M2 4.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M7 3a1 1 0 1 0 2 0a1 1 0 1 0-2 0M3 10a1 1 0 1 0 2 0a1 1 0 1 0-2 0', // small regions go, the large one stays
  roi_watershed:         'M10 2.5c3 4 5 7 5 9.5a5 5 0 0 1-10 0c0-2.5 2-5.5 5-9.5zM7.5 12.5a2.5 2.5 0 0 0 2.5 2.5', // a water drop

  // features of each breath
  amplitude:             ICON_PART.hump + 'M9 5.5h8M17 5.5V16M15.5 7l1.5-1.5L18.5 7', // height of the breath
  area_under_baseline:   'M2 7h16M3 7c2.5 10 9.5 10 12 0M6 8v3M9 8v5M12 8v3',      // area below the baseline
  pseudo_slope:          'M2 17h16M3 17L16 4M8 12h4V8',                            // a slope
  time_product:          ICON_PART.hump + 'M6 15V9.5M9 15V7M12 15V9.5',            // area above the baseline
  time_to_peak:          ICON_PART.hump + 'M3 3h6M7.5 1.5L9 3l-1.5 1.5M9 3v2',     // time from start to peak

  // parameters
  continuous_tiv:        'M2 10c2-6 4-6 6 0s4 6 6 0M17 4v12M15.5 5.5L17 4l1.5 1.5M15.5 14.5L17 16l1.5-1.5', // breath-to-breath change of impedance
  eeli:                  'M2 4c2 8 4 8 6 0s4 8 6 0 2-4 4-4M2 16h16M3.5 10a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M9.5 10a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0', // level at the end of each expiration
  pixel_tiv:             ICON_PART.grid + 'M16 3v13M14.5 4.5L16 3l1.5 1.5M14.5 14.5L16 16l1.5-1.5', // impedance change per pixel
  respiratory_rate:      'M3 10a7 7 0 1 0 14 0a7 7 0 1 0-14 0M10 6v4l3 2',          // breaths per minute
  pocc_time_product:     ICON_PART.dip + 'M7 6v4.5M10 6v8M13 6v4.5',               // area of the pressure dip

  // quality checks
  detect_extreme_time_products: 'M4 17v-5M8 17v-6M12 17V3M16 17v-4.5M2 7.5h16',  // one value over the limit
  detect_local_high_aub: 'M2 7h12M3 7c2 8 7 8 9 0M16.5 3v7M16.5 13.5v1',           // too much area below the baseline
  evaluate_bell_curve_error: 'M2 16h16M2 15.5c4 0 5-11 8-11s4 11 8 11',             // a bell curve
  evaluate_event_timing: 'M2 6h16M2 14h16M6 3v6M13 3v6M6.5 11v6M13 11v6',          // events of two sources side by side
  evaluate_respiratory_rates: 'M2 15a8 8 0 0 1 16 0zM10 15l-3.5-5.5M10 15l3.5-5.5', // two rates on one dial
  interpeak_dist:        'M2 17l3-10 3 10M12 17l3-10 3 10M5 3h10M6.5 1.5L5 3l1.5 1.5M13.5 1.5L15 3l-1.5 1.5', // distance between peaks
  percentage_under_baseline: 'M3 6a2 2 0 1 0 4 0a2 2 0 1 0-4 0M13 14a2 2 0 1 0 4 0a2 2 0 1 0-4 0M16 4L4 16', // a percent sign
  remove_invalid_breaths: 'M2 16c2-11 6-11 8 0M12.5 6l5 5M17.5 6l-5 5',            // a breath removed
  snr_pseudo:            'M2 8c2-5 4-5 6 0s4 5 6 0 3-5 4-3M2 15l1.5-1 1.5 1 1.5-1 1.5 1 1.5-1 1.5 1 1.5-1 1.5 1 1.5-1 1.5 1', // signal above the noise
  detect_non_consecutive_manoeuvres: 'M2 15h16M4 15V8M8 15V8M16 15V8M10.5 8.5l3 3M13.5 8.5l-3 3', // a missing manoeuvre in the row
  pocc_quality:          'M2 4h3c1.5 0 2 10 4 10s1.5-5 3-7M12 14l2 2 4-5',          // a good upslope

  // reduce, synchronize, export
  interval_cv:           'M3 6v8M8 6v8M16 6v8M3 10h13M8 3h8',                       // spread of interval lengths
  sync_raw:              'M2 7h11M7 13h11M13 4v6M7 10v6',                           // two signals cut at the offset
  apply_estimated_offset: 'M2 6h11M10 3l3 3-3 3M7 14h11M7 11v6',                    // one signal moved by the offset
  estimate_offset:       'M2 8h16v5H2zM5 8v2M8 8v3M11 8v2M14 8v3',                 // a ruler for the time gap
  debugger:              'M7.5 6.5a2.5 2.5 0 0 1 5 0M6.5 8h7v4.5a3.5 3.5 0 0 1-7 0zM10 8v8M3 9.5l3.5 1M17 9.5l-3.5 1M3 15.5l3.5-1.5M17 15.5l-3.5-1.5M8 4.5L6.5 3M12 4.5L13.5 3',     // a bug
  json_file:             'M7 3c-2 0-2 1-2 3s-1 4-2 4c1 0 2 2 2 4s0 3 2 3M13 3c2 0 2 1 2 3s1 4 2 4c-1 0-2 2-2 4s0 3-2 3', // braces of a JSON file
  rotarc_result:         ICON_PART.doc + 'M8 15v-3M10.5 15V9M13 15v-5',            // a file with a result chart
  scalar_file:           ICON_PART.doc + 'M9 9.5l2-1.5V15',                         // a file with one number
  session_summary:       'M2 5h6l2 2h8v10H2zM6 11h8M6 14h5',                       // a folder with the session
};

function iconSvg(d, size, cls){
  return `<svg class="${cls || 'cnode-icon'}" width="${size}" height="${size}" viewBox="0 0 20 20" fill="none" aria-hidden="true">
    <path d="${d}" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}
function categoryIconSvg(cat, size){ return iconSvg(NODE_ICONS[cat] || NODE_ICONS.other, size); }
// the icon of step `op`; a step without its own icon has the icon of its category
function stepIconSvg(op, size){
  const own = STEP_ICONS[op] || STEP_ICONS[stepShortName(op)];
  if(own) return iconSvg(own, size);
  return categoryIconSvg((STEP_INFO[op] && STEP_INFO[op].category) || 'other', size);
}
function nodeIconSvg(n, size){
  if(n.isGroup || n.op==='prepare.sequence') return categoryIconSvg(nodeCategory(n), size || 26);
  return stepIconSvg(n.op, size || 26);
}
