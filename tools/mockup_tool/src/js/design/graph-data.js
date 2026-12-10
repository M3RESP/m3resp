// ---- the operations of the palette: every step of the real registry ----
// STEP_INFO (js/data/step-info.js) is exported from the m3resp step registry.
// The palette groups its steps by modality and then by category.
const MODALITIES = [
  {mod:'eit', key:'eit', label:'EIT'},
  {mod:'emg', key:'emg', label:'EMG'},
  {mod:'vent', key:'ventilator', label:'Ventilator'},
  {mod:'generic', key:'generic', label:'Generic'},
];
const CATEGORY_ORDER = ['loading','preprocessing','baseline','detection','roi','features','parameters',
  'quality','synchronization','reducer','export','debugging','other'];
// Example of a step whose optional package is missing: the palette shows it
// greyed out and it cannot be added.
const MOCK_UNAVAILABLE = new Set(['emg.ecg_wavelet_denoising']);

// modality of a step as used for node colours ('eit', 'emg', 'vent', 'generic')
function stepMod(op){
  const info = STEP_INFO[op];
  const key = info ? info.modality : op.split('.')[0];
  const m = MODALITIES.find(x=>x.key===key);
  return m ? m.mod : 'generic';
}
// short name of a step, without its modality prefix
function stepShortName(op){ return op.slice(op.indexOf('.')+1); }

// Ports of the steps on the default canvas graph. Steps not listed here take
// their ports from STEP_INFO.
const STEP_DEFS = {"eit.load":{"ins":[["sequence","sequence_bundle"]],"outs":[["raw_eit","eit_pixel_signal"],["raw_global_impedance","eit_global_impedance"],["eit_sequence","eit_sequence"]]},"eit.mdn_filter":{"ins":[["signal","eit_pixel_signal"],["respiratory_rate_hz","scalar_metric"],["heart_rate_hz","scalar_metric"]],"outs":[["filtered_eit","eit_pixel_signal"],["filter_captures","diagnostic_summary"],["filtered_eit_signal","signal"]]},"eit.butterworth_filter":{"ins":[["signal","eit_pixel_signal"],["eit_sequence","eit_sequence"]],"outs":[["filtered_eit","eit_pixel_signal"],["filter_captures","diagnostic_summary"]]},"eit.global_impedance":{"ins":[["signal","eit_pixel_signal"],["eit_sequence","eit_sequence"]],"outs":[["global_impedance","eit_global_impedance"]]},"eit.slice":{"ins":[["signal","any"]],"outs":[["result","any"]]},"eit.detect_breaths":{"ins":[["signal","eit_global_impedance"]],"outs":[["breath_intervals","interval_collection"],["breath_detector","eit_breath_detector"]]},"eit.detect_rates":{"ins":[["signal","eit_pixel_signal"],["session","m3session"]],"outs":[["respiratory_rate_hz","scalar_metric"],["heart_rate_hz","scalar_metric"],["rate_detector","eit_rate_detector"]]},"eit.pixel_breaths":{"ins":[["eit_data","eit_pixel_signal"],["timing_data","eit_global_impedance"],["eit_sequence","eit_sequence"]],"outs":[["pixel_breaths","eit_sparse_data"],["pixel_breath_timing_result","parameter_result"]]},"eit.roi_watershed":{"ins":[["eit_data","eit_pixel_signal"],["timing_data","eit_global_impedance"],["session","m3session"]],"outs":[["watershed_lungspace_mask","roi_mask"],["watershed_captures","diagnostic_summary"],["watershed_lungspace_result","parameter_result"]]},"eit.roi_filter_by_size":{"ins":[["mask","roi_mask"],["session","m3session"]],"outs":[["size_filtered_roi_mask","roi_mask"],["size_filtered_roi_result","parameter_result"]]},"eit.continuous_tiv":{"ins":[["signal","eit_global_impedance"],["eit_sequence","eit_sequence"],["breath_detector","eit_breath_detector"]],"outs":[["continuous_tiv","eit_sparse_data"]]},"eit.eeli":{"ins":[["signal","eit_global_impedance"],["eit_sequence","eit_sequence"],["breath_detector","eit_breath_detector"]],"outs":[["eeli","eit_sparse_data"],["eeli_result","parameter_result"]]},"emg.load":{"ins":[["sequence","sequence_bundle"]],"outs":[["emg_recording","emg_recording"],["raw_emg_signals","signal_list"]]},"emg.preprocess":{"ins":[["session","m3session"]],"outs":[["processed_emg","emg_processed_bundle"]]},"emg.ecg_gating":{"ins":[["session","m3session"],["processed_emg","emg_processed_bundle"],["ecg_peak_indices","index_array"]],"outs":[["ecg_gated_emg","signal_array"],["processed_emg_after_ecg","emg_processed_bundle"],["ecg_gated_signal","signal"]]},"emg.ecg_wavelet_denoising":{"ins":[["session","m3session"],["processed_emg","emg_processed_bundle"],["ecg_peak_indices","index_array"]],"outs":[["ecg_wavelet_cleaned_emg","signal_array"],["processed_emg_after_ecg","emg_processed_bundle"],["ecg_wavelet_cleaned_signal","signal"]]},"emg.detect_breaths":{"ins":[["session","m3session"]],"outs":[["emg_breath_events","breath_event_list"]]},"emg.peak_indices":{"ins":[["events","breath_event_list"],["processed_emg","emg_processed_bundle"]],"outs":[["peak_indices","index_array"]]},"emg.onoffpeak_baseline_crossing":{"ins":[["processed_emg","emg_processed_bundle"],["baseline","signal_array"],["peak_indices","index_array"]],"outs":[["start_indices","index_array"],["end_indices","index_array"],["start_end_validity","boolean_array"]]},"emg.time_product":{"ins":[["processed_emg","emg_processed_bundle"],["start_indices","index_array"],["end_indices","index_array"]],"outs":[["time_product","array"]]},"emg.amplitude":{"ins":[["processed_emg","emg_processed_bundle"],["peak_indices","index_array"],["baseline","signal_array"]],"outs":[["amplitude","array"]]},"emg.pseudo_slope":{"ins":[["processed_emg","emg_processed_bundle"],["start_indices","index_array"],["end_indices","index_array"]],"outs":[["pseudo_slope","array"]]},"emg.snr_pseudo":{"ins":[["session","m3session"],["processed_emg","emg_processed_bundle"],["peak_indices","index_array"]],"outs":[["snr_pseudo","array"],["snr_pseudo_results","parameter_result_list"],["snr_pseudo_flags","quality_flag_list"]]},"emg.evaluate_bell_curve_error":{"ins":[["session","m3session"],["peak_indices","index_array"],["start_indices","index_array"]],"outs":[["evaluate_bell_curve_error","array"],["evaluate_bell_curve_error_results","parameter_result_list"],["evaluate_bell_curve_error_flags","quality_flag_list"]]},"emg.detect_local_high_aub":{"ins":[["session","m3session"],["area_under_baseline","array"],["peak_indices","index_array"]],"outs":[["detect_local_high_aub","boolean_array"],["detect_local_high_aub_flags","quality_flag_list"],["detect_local_high_aub_threshold_result","parameter_result"]]},"ventilator.load":{"ins":[["sequence","sequence_bundle"]],"outs":[["ventilator_raw","ventilator_recording"]]},"ventilator.channels":{"ins":[["ventilator_raw","ventilator_recording"]],"outs":[["ventilator_signals","ventilator_channel_bundle"]]},"ventilator.detect_breaths":{"ins":[["ventilator_signals","ventilator_channel_bundle"]],"outs":[["ventilator_breath_indices","index_array"]]},"ventilator.find_occluded_breaths":{"ins":[["ventilator_signals","ventilator_channel_bundle"]],"outs":[["pocc_indices","index_array"]]},"ventilator.respiratory_rate":{"ins":[["ventilator_breath_indices","index_array"],["ventilator_signals","ventilator_channel_bundle"]],"outs":[["ventilator_respiratory_rate","scalar_metric"]]},"ventilator.pocc_time_product":{"ins":[["session","m3session"],["ventilator_signals","ventilator_channel_bundle"],["pocc_start_indices","index_array"]],"outs":[["pocc_time_products","array"],["pocc_time_product_result","parameter_result"]]},"session.sync_raw":{"ins":[["session","m3session"]],"outs":[["sync_summary","sync_summary"]]},"sync.estimate_offset":{"ins":[["session","m3session"]],"outs":[["estimated_offset_seconds","scalar_metric"],["offset_estimation","diagnostic_summary"]]},"export.session_summary":{"ins":[["session","m3session"]],"outs":[["output_dir","directory_path"]]},"export.json_file":{"ins":[["payload","mapping"]],"outs":[["json_path","file_path"]]}};
// Steps of the GUI itself, next to the registry steps in the palette.
// Compile and the run skip them, and they change no data. The Debugger
// shows the results that the pipeline has calculated up to the step linked
// to its input (js/design/debugger.js).
Object.assign(STEP_INFO, {
  'debug.debugger': {
    summary: 'Show the results that the pipeline has calculated up to the linked step.',
    modality: 'generic', category: 'debugging',
    ins: [['step', 'any']], outs: [], params: [], reads: [], writes: [],
  },
});
function isDebugger(n){ return !!n && n.op==='debug.debugger'; }

// [name, artifact type] lists of the inputs and outputs a new node gets
function stepPorts(op){
  if(STEP_DEFS[op]) return STEP_DEFS[op];
  const info = STEP_INFO[op];
  return info ? {ins: info.ins, outs: info.outs} : {ins:[], outs:[]};
}

// ---- node graph: real steps from examples/multimodal_full/multimodal-full.pipeline.yaml ----
// Edge colour = artifact-type FAMILY, deliberately independent of the modality
// colours (--eit, --emg, --vent, --custom) used for node borders and the
// palette. On this particular graph the "signal-like" family happens to only
// ever appear on EIT/EMG/vent-flavoured signal types, so it can look like
// colour-by-modality by coincidence — it isn't: index/event, mask, result and
// generic/session types cut across all three modalities and always render in
// their own family colour regardless of which modality produced them.
const TYPE_COLOR = {
  // signal-like: continuous/raw signal data
  eit_pixel_signal:'var(--type-signal)', eit_global_impedance:'var(--type-signal)', eit_sequence:'var(--type-signal)',
  eit_sparse_data:'var(--type-signal)', signal:'var(--type-signal)', signal_array:'var(--type-signal)',
  signal_list:'var(--type-signal)', emg_recording:'var(--type-signal)', boolean_array:'var(--type-signal)',
  // index/event-like: detected events, indices, detectors, quality flags
  index_array:'var(--type-index)', interval_collection:'var(--type-index)', breath_event_list:'var(--type-index)',
  eit_breath_detector:'var(--type-index)', eit_rate_detector:'var(--type-index)', quality_flag_list:'var(--type-index)',
  // mask-like: spatial ROI selections
  roi_mask:'var(--type-mask)',
  // result-like / scalar: computed numeric outputs
  scalar_metric:'var(--type-result)', array:'var(--type-result)', parameter_result:'var(--type-result)',
  parameter_result_list:'var(--type-result)', diagnostic_summary:'var(--type-result)',
  // bundle: multi-signal containers (kept in the signal family — they carry signals, just several at once)
  emg_processed_bundle:'var(--type-signal)', ventilator_channel_bundle:'var(--type-signal)', ventilator_recording:'var(--type-signal)',
  // a saved Prepare sequence: a synchronized multi-modal crop a load step can pull its own channel from
  sequence_bundle:'var(--type-signal)',
  // generic/session/path: plumbing, never scientific data itself
  sync_summary:'var(--generic)', m3session:'var(--generic)', directory_path:'var(--generic)',
  file_path:'var(--generic)', mapping:'var(--generic)',
};
function tc(t){return TYPE_COLOR[t] || 'var(--text-faint)';}

// ---- shared data: the parts of the M3Session that a step reads and writes
// directly (session_reads / session_writes in the step registry), for
// example "processed.emg" or "events.emg_breaths" ----
function sharedData(op){
  const info = STEP_INFO[op];
  return {reads: (info && info.reads) || [], writes: (info && info.writes) || []};
}
// each part of the session in plain words (from the M3Session fields)
const SHARED_DATA_TEXT = {
  'raw':                          'the loaded recordings',
  'raw.eit':                      'the loaded EIT recording',
  'raw.emg':                      'the loaded EMG recording',
  'raw.ventilator':               'the loaded ventilator recording',
  'processed.emg':                'the preprocessed EMG',
  'signals':                      'signals used by the EIT, EMG and ventilator steps',
  'start_times':                  'the start time of each recording on the shared clock',
  'sync_methods':                 'how each recording was aligned in time',
  'events':                       'all detected events',
  'events.ecg_peaks':             'the ECG peaks',
  'events.emg_breaths':           'the EMG breaths',
  'events.eit_breaths':           'the EIT breaths',
  'events.ventilator_breaths':    'the ventilator breaths',
  'events.pocc_breaths':          'the occlusion breaths',
  'interval_data':                'values per breath, such as TIV and EELI',
  'pixel_masks':                  'the EIT pixel masks (lung regions)',
  'quality':                      'the quality flags',
  'parameter_results':            'the computed parameters',
  'parameters.raw_alignment':     'the alignment of the raw recordings',
  'parameters.offset_estimation': 'the estimated time offset',
  'processing_history':           'the list of steps that ran',
};
function sharedDataText(name){ return SHARED_DATA_TEXT[name] || name; }
// a write of "events" covers a read of "events.emg_breaths", and the reverse
function sharedNamesMatch(a, b){ return a===b || a.startsWith(b+'.') || b.startsWith(a+'.'); }
// the shared data that one step writes and a later step reads
function sharedLinkNames(srcOp, dstOp){
  const reads = sharedData(dstOp).reads;
  return sharedData(srcOp).writes.filter(w=> reads.some(r=> sharedNamesMatch(w, r)));
}

const NODES = [
  {id:'load_eit', op:'eit.load', mod:'eit', x:30, y:40, ins:[['sequence','sequence_bundle']], outs:[['raw_eit','eit_pixel_signal']], status:'ok'},
  {id:'load_emg', op:'emg.load', mod:'emg', x:30, y:320, ins:[['sequence','sequence_bundle']], outs:[['emg_recording','emg_recording']], status:'ok'},
  {id:'load_ventilator', op:'ventilator.load', mod:'vent', x:30, y:600, ins:[['sequence','sequence_bundle']], outs:[['ventilator_raw','ventilator_recording']], status:'ok'},

  {id:'mdn_filter', op:'eit.mdn_filter', mod:'eit', x:626, y:40, ins:[['signal','eit_pixel_signal']], outs:[['filtered_eit','eit_pixel_signal']], status:'ok'},
  {id:'global_impedance', op:'eit.global_impedance', mod:'eit', x:924, y:40, ins:[['signal','eit_pixel_signal']], outs:[['global_impedance','eit_global_impedance']], status:'ok'},
  {id:'detect_breaths_eit', op:'eit.detect_breaths', mod:'eit', x:1222, y:40, ins:[['signal','eit_global_impedance']], outs:[['breath_intervals','interval_collection']], status:'ok'},
  {id:'continuous_tiv', op:'eit.continuous_tiv', mod:'eit', x:1520, y:40, ins:[['signal','eit_global_impedance']], outs:[['continuous_tiv','eit_sparse_data']], status:'pending'},

  {id:'emg_preprocess', op:'emg.preprocess', mod:'emg', x:626, y:320, ins:[['session','m3session']], outs:[['processed_emg','emg_processed_bundle']], status:'ok'},
  {id:'emg_ecg_gating', op:'emg.ecg_gating', mod:'emg', x:924, y:320, ins:[['processed_emg','emg_processed_bundle']], outs:[['ecg_gated_emg','signal_array']], status:'warn'},
  {id:'emg_detect_breaths', op:'emg.detect_breaths', mod:'emg', x:1222, y:320, ins:[['session','m3session']], outs:[['emg_breath_events','breath_event_list']], status:'ok'},
  {id:'emg_time_product', op:'emg.time_product', mod:'emg', x:1520, y:320, ins:[['processed_emg','emg_processed_bundle']], outs:[['time_product','array']], status:'pending'},

  {id:'vent_channels', op:'ventilator.channels', mod:'vent', x:626, y:600, ins:[['ventilator_raw','ventilator_recording']], outs:[['ventilator_signals','ventilator_channel_bundle']], status:'ok'},
  {id:'vent_detect_breaths', op:'ventilator.detect_breaths', mod:'vent', x:924, y:600, ins:[['ventilator_signals','ventilator_channel_bundle']], outs:[['ventilator_breath_indices','index_array']], status:'ok'},
  {id:'vent_respiratory_rate', op:'ventilator.respiratory_rate', mod:'vent', x:1222, y:600, ins:[['ventilator_breath_indices','index_array']], outs:[['ventilator_respiratory_rate','scalar_metric']], status:'pending'},

  {id:'export_session_summary', op:'export.session_summary', mod:'generic', x:1818, y:320, ins:[['session','m3session']], outs:[['output_dir','directory_path']], status:'pending'},
];

const EDGES = [
  // load_* -> first processing step: an explicit named binding (source and
  // destination port names differ per the real step registry, but the type
  // matches — eit_pixel_signal / emg_recording / ventilator_recording — so
  // this is a real drawn wire, not an implicit session dependency).
  // `key` is always the *destination* input port and `srcKey` the source output
  // port; where they differ, both have to be spelled out or the edge has no dot
  // to attach to at one end.
  {src:'load_eit', dst:'mdn_filter', key:'signal', srcKey:'raw_eit'},
  {src:'mdn_filter', dst:'global_impedance', key:'signal', srcKey:'filtered_eit'},
  {src:'global_impedance', dst:'detect_breaths_eit', key:'signal', srcKey:'global_impedance'},
  {src:'detect_breaths_eit', dst:'continuous_tiv', key:'signal', srcKey:'breath_intervals'},
  {src:'load_emg', dst:'emg_preprocess', key:'session', srcKey:'emg_recording'},
  {src:'emg_preprocess', dst:'emg_ecg_gating', key:'processed_emg', srcKey:'processed_emg'},
  {src:'emg_ecg_gating', dst:'emg_detect_breaths', key:'session', srcKey:'ecg_gated_emg', session:true},
  {src:'emg_detect_breaths', dst:'emg_time_product', key:'processed_emg', srcKey:'emg_breath_events'},
  {src:'load_ventilator', dst:'vent_channels', key:'ventilator_raw', srcKey:'ventilator_raw'},
  {src:'vent_channels', dst:'vent_detect_breaths', key:'ventilator_signals', srcKey:'ventilator_signals'},
  {src:'vent_detect_breaths', dst:'vent_respiratory_rate', key:'ventilator_breath_indices', srcKey:'ventilator_breath_indices'},
  {src:'continuous_tiv', dst:'export_session_summary', key:'session', srcKey:'continuous_tiv', session:true},
  {src:'emg_time_product', dst:'export_session_summary', key:'session', srcKey:'time_product', session:true},
  {src:'vent_respiratory_rate', dst:'export_session_summary', key:'session', srcKey:'ventilator_respiratory_rate', session:true},
];

// Snapshot of the starting graph, taken before anything on the canvas can be
// touched, so "Auto layout" has something real to restore rather than just
// re-arranging whatever happens to be there.
const DEFAULT_NODES = JSON.parse(JSON.stringify(NODES));
const DEFAULT_EDGES = JSON.parse(JSON.stringify(EDGES));

// Geometry mirrored from the .node rules in css/popover.css, so every port
// position is a pure function of node.x / node.y. Nothing here reads the DOM:
// an edge drawn before the canvas has ever been laid out (the design tab starts
// hidden) is just as correct as one drawn mid-drag, and moving a node only
// needs drawEdges().
const NODE_W = 208, PORT_H = 18, HEAD_H = 48;
const NODE_BORDER = 1;              // .node border-width, inside the border-box
const PORTS_PAD_TOP = 6, PORTS_PAD_BOT = 8;   // .node-ports padding
const ARROW_LEN = 9, ARROW_W = 4.5; // direction marker drawn at the input port
const PORT_R = 6;                   // port dots straddle the node border, radius incl. ring
const EDGE_LABEL_CHAR_W = 5.8;      // width of one character of a link label (10.5 px font)

// Two ways to draw a node. 'compact' is a circle with the step name under it,
// with the input dots on the left arc and the output dots on the right arc.
// 'detailed' is the card that lists every port by name. The geometry below
// follows the .node.compact rules in css/popover.css.
let NODE_VIEW = 'compact';
const CNODE_W = 132;                // width of the node box (circle + name)
const CNODE_D = 60;                 // circle diameter
const CNODE_LABEL_GAP = 6, CNODE_LABEL_H = 30;
const CNODE_PORT_R = CNODE_D/2 + 1; // dots sit on the circle edge
const CPORT_R = 4.5;                // radius of a compact port dot
const CPORT_MAX_STEP = 26;          // degrees between two dots on one arc
const CPORT_MAX_SPREAD = 76;        // degrees, all dots of one side together

// category of a node ('loading', 'detection', ...), from the step registry
function nodeCategory(n){
  if(n.isGroup) return 'workflow';
  if(n.op==='prepare.sequence') return 'sequence';
  return (STEP_INFO[n.op] && STEP_INFO[n.op].category) || 'other';
}

// Node positions are stored for the view on screen. Compact nodes are smaller,
// so the compact layout is the detailed one shrunk by COMPACT_SCALE; switching
// views scales all positions, so the arrangement stays the same.
const COMPACT_SCALE = 0.62;
function scaleLayout(f){
  NODES.forEach(n=>{ n.x = Math.round(n.x*f); n.y = Math.round(n.y*f); });
  GROUPS.forEach(g=>{ g.x = Math.round(g.x*f); g.y = Math.round(g.y*f); });
  // notes keep their size (it holds text); their places and arrows scale
  ANNOTATIONS.forEach(a=>{
    if(a.kind==='note'){ a.x = Math.round(a.x*f); a.y = Math.round(a.y*f); }
    else { a.x1 = Math.round(a.x1*f); a.y1 = Math.round(a.y1*f); a.x2 = Math.round(a.x2*f); a.y2 = Math.round(a.y2*f); }
  });
}
function nodeWidth(n){ return NODE_VIEW==='compact' ? CNODE_W : NODE_W; }
// top of the free area under the graph, where new nodes are placed
function stagingTop(){
  const floor = NODE_VIEW==='compact' ? Math.round(480*COMPACT_SCALE) : 480;
  // the compact gap leaves room for the frame of an opened workflow group
  return Math.max(...NODES.map(n=>n.y+nodeHeight(n)), floor) + (NODE_VIEW==='compact' ? 64 : 40);
}
// position of port dot `idx` of `count` on one side, relative to the node box
function compactPortOffset(side, idx, count){
  const step = count>1 ? Math.min(CPORT_MAX_STEP, CPORT_MAX_SPREAD/(count-1)) : 0;
  const a = (idx-(count-1)/2)*step*Math.PI/180;
  const dx = Math.cos(a)*CNODE_PORT_R, dy = Math.sin(a)*CNODE_PORT_R;
  return {x: CNODE_W/2 + (side==='out' ? dx : -dx), y: CNODE_D/2 + dy};
}
// ---- workflow groups -------------------------------------------------------
// A block inserted from the Workflows tab stays addressable as one unit: the
// member steps are ordinary NODES, and a GROUP records which ones belong
// together. Collapsed, the group draws as a single box exposing only the ports
// that cross its boundary (its inputs and outputs); expanded, the members are
// drawn normally inside a transparent frame. Nothing about the underlying graph
// changes — collapsing is purely a view over the same nodes and edges.
const GROUPS = [];
// Notes and arrows on the canvas (js/design/annotations.js):
// {id, kind:'note', x, y, w, h, text} or {id, kind:'arrow', x1, y1, x2, y2}
const ANNOTATIONS = [];
// the box around each note and arrow, for the canvas size and "fit"
function annotationRects(){
  return ANNOTATIONS.map(a=> a.kind==='note'
    ? {x:a.x, y:a.y, w:a.w, h:a.h}
    : {x:Math.min(a.x1, a.x2), y:Math.min(a.y1, a.y2), w:Math.abs(a.x2-a.x1), h:Math.abs(a.y2-a.y1)});
}
function groupOfNode(id){ return GROUPS.find(g=>g.members.includes(id)); }
function collapsedGroupOf(id){ const g = groupOfNode(id); return g && g.collapsed ? g : null; }
function groupById(id){ return GROUPS.find(g=>g.id===id); }
function isInternalEdge(g, e){ return g.members.includes(e.src) && g.members.includes(e.dst); }
// the default graph above is written in detailed-layout positions
if(NODE_VIEW==='compact') scaleLayout(COMPACT_SCALE);

// Ports that cross the group boundary: every member input not fed from inside,
// and every member output not consumed inside.
function computeGroupPorts(g){
  const internal = EDGES.filter(e=>isInternalEdge(g,e));
  const ins = [], outs = [];
  g.inMap = {}; g.outMap = {};
  const label = (map, port, nodeId)=> map[port]===undefined ? port : `${nodeId}.${port}`;
  g.members.forEach(id=>{
    const n = NODES.find(x=>x.id===id);
    if(!n) return;
    n.ins.forEach(([port,type])=>{
      if(internal.some(e=>e.dst===id && e.key===port)) return;
      const lb = label(g.inMap, port, id);
      g.inMap[lb] = {node:id, port};
      ins.push([lb, type]);
    });
    n.outs.forEach(([port,type])=>{
      if(internal.some(e=>e.src===id && (e.srcKey||e.key)===port && g.members.includes(e.dst))) return;
      const lb = label(g.outMap, port, id);
      g.outMap[lb] = {node:id, port};
      outs.push([lb, type]);
    });
  });
  return {ins, outs};
}
// run state of a closed group, from the states of its steps
function groupStatus(g){
  const st = g.members.map(id=>(NODES.find(n=>n.id===id)||{}).status || 'pending');
  for(const s of ['running','error','warn','stale','pending']) if(st.includes(s)) return s;
  return st.length ? 'ok' : 'pending';
}
// the stand-in node drawn while a group is collapsed
function groupVirtualNode(g){
  const {ins, outs} = computeGroupPorts(g);
  return {
    id: g.id, op: `workflow · ${g.members.length} steps`, mod: g.mod,
    x: g.x, y: g.y, ins, outs, status: groupStatus(g),
    isGroup: true, group: g, label: g.name,
  };
}
// port lookup has to see collapsed groups too, or edges can't find their ends
function nodeById(id){
  const n = NODES.find(x=>x.id===id);
  if(n) return n;
  const g = groupById(id);
  return g && g.collapsed ? groupVirtualNode(g) : undefined;
}
// map a member endpoint onto the collapsed group's boundary port
function edgeEndpoint(nodeId, side, portName){
  const g = collapsedGroupOf(nodeId);
  if(!g) return {id:nodeId, port:portName};
  computeGroupPorts(g);
  const map = side==='in' ? g.inMap : g.outMap;
  const lb = Object.keys(map).find(k=> map[k].node===nodeId && map[k].port===portName);
  return {id:g.id, port:lb||null, group:g};
}
function nodeHeight(n){
  if(NODE_VIEW==='compact') return CNODE_D + CNODE_LABEL_GAP + CNODE_LABEL_H;
  const rows = Math.max(n.ins.length, n.outs.length, 1);
  return NODE_BORDER*2 + HEAD_H + PORTS_PAD_TOP + rows*PORT_H + PORTS_PAD_BOT;
}
// centre of the port dot on row `idx`, in canvas coordinates
function portY(n, idx){
  return n.y + NODE_BORDER + HEAD_H + PORTS_PAD_TOP + idx*PORT_H + PORT_H/2;
}
// Entry dots straddle the left border, exit dots the right one, so an edge that
// lands on node.x / node.x+NODE_W lands on the centre of its circle.
function portPoint(nodeId, side, portName, idx){
  const n = nodeById(nodeId);
  if(!n) return null;
  if(NODE_VIEW==='compact'){
    const list = side==='out' ? n.outs : n.ins;
    const off = compactPortOffset(side, Math.max(idx,0), idx>=0 ? list.length : 1);
    return {x: n.x+off.x, y: n.y+off.y};
  }
  return {
    x: side==='out' ? n.x+NODE_W : n.x,
    // idx<0 only for a port that no longer exists on the node — aim at the head
    // so the edge is still attached to something visible rather than to (0,0)
    y: idx>=0 ? portY(n, idx) : n.y + NODE_BORDER + HEAD_H/2,
  };
}
function updateStepCountPill(){
  const pill=document.getElementById('stepCountPill');
  if(pill){
    pill.textContent = `${NODES.length}/45`;
    pill.title = `${NODES.length} of 45 steps shown · multimodal-full.pipeline.yaml`;
  }
}
function updateCanvasSize(){
  const notes = annotationRects();
  const maxX = Math.max(...NODES.map(n=>n.x+nodeWidth(n)), ...notes.map(r=>r.x+r.w), 900);
  const maxY = Math.max(...NODES.map(n=>n.y+nodeHeight(n)), ...notes.map(r=>r.y+r.h), 480);
  inner.style.width = (maxX+60)+'px';
  inner.style.height = (maxY+40)+'px';
  syncCanvasFootprint();
}

const inner = document.getElementById('canvasInner');
const svg = document.getElementById('edgesSvg');

