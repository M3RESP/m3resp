// ---- plots of the step outputs, for the node window and the Available data
// pop-up. Each output gets a title and a plot with axis labels and units:
// a signal over time, events on a signal, one value per breath, a pass or
// flag per breath, an EIT pixel image, a frequency curve, or a short list of
// values. The data are examples: the signals of 1 · Prepare (EIT global
// impedance, EMGdi, ventilator channels) and values made from them.
// A line plot over time shows a cursor under the mouse with the time and the
// value; all line plots with the same x axis in one .pv-sync box follow it. ----

const PV_W = 520;          // width of one plot, in SVG units
const PV_DUR = 30;         // s of signal in a time plot
const PV_N = 600;          // points of a line
const EMG_UV = 25;         // µV per unit of the example EMG
const PV_EIT_WIN = 7;      // smoothing (points on each side) of the EIT after the default filter

let PV_COMPACT = false;    // smaller plots: the column of "Steps up to here"
let PV_GHOSTS = null;      // input lines drawn in grey behind the output: [{yLabel, x, s}]
let PV_CAPTURE = null;     // when a list, each plot adds what it shows to it: {kind, ...}

// ---- axes ----
// round tick values between lo and hi, about n of them; `int` gives whole
// numbers only (breath and manoeuvre numbers)
function pvTicks(lo, hi, n, int=false){
  if(!(hi>lo)) hi = lo + 1;
  const raw = (hi-lo)/(n||4), p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw/p;
  let step = (m<1.5 ? 1 : m<3 ? 2 : m<7 ? 5 : 10)*p;
  if(int) step = Math.max(1, Math.round(step));
  const dec = Math.max(0, -Math.floor(Math.log10(step)+1e-9));
  const vals = [];
  for(let v=Math.ceil(lo/step-1e-9)*step; v<=hi+step*1e-6; v+=step) vals.push(+v.toFixed(10));
  return {vals, labels: vals.map(v=> v.toFixed(dec).replace('-', '−'))};
}
// the range of some values with a small margin; `zero` keeps 0 in the range
function pvRange(vals, {zero=false, pad=0.08}={}){
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if(zero){ lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  const span = (hi-lo) || Math.abs(hi) || 1;
  return [zero && lo===0 ? 0 : lo - span*pad, zero && hi===0 ? 0 : hi + span*pad];
}
// one chart: frame, grid, ticks and axis labels; draw(sx, sy) adds the marks
// `cursor` ({t, v}: the main line) adds the time-and-value cursor
function pvChart({h=180, x, y, xLabel, yLabel, xTicks, yTicks, draw, left=58, label='', cursor=null}){
  if(PV_COMPACT) h = Math.max(96, Math.round(h*0.62));
  const R = 12, T = 10, B = 38, w = PV_W;
  const pw = w-left-R, ph = h-T-B;
  const sx = v=> left + (v-x[0])/((x[1]-x[0])||1)*pw;
  const sy = v=> T + (1-(v-y[0])/((y[1]-y[0])||1))*ph;
  const xt = xTicks || pvTicks(x[0], x[1], 6), yt = yTicks || pvTicks(y[0], y[1], 4);
  let g = '';
  yt.vals.forEach((v, i)=>{
    if(v<y[0]-1e-9 || v>y[1]+1e-9) return;
    const yy = sy(v).toFixed(1);
    g += `<line class="pv-grid" x1="${left}" x2="${w-R}" y1="${yy}" y2="${yy}"/>`
       + `<text class="pv-tick" x="${left-6}" y="${(+yy+3.5).toFixed(1)}" text-anchor="end">${yt.labels[i]}</text>`;
  });
  xt.vals.forEach((v, i)=>{
    if(v<x[0]-1e-9 || v>x[1]+1e-9) return;
    const xx = sx(v).toFixed(1);
    g += `<line class="pv-axis" x1="${xx}" x2="${xx}" y1="${T+ph}" y2="${T+ph+4}"/>`
       + `<text class="pv-tick" x="${xx}" y="${T+ph+15}" text-anchor="middle">${xt.labels[i]}</text>`;
  });
  const clip = 'pvc' + Math.random().toString(36).slice(2, 8);
  let data = '';
  if(cursor){
    // the main line at 300 points or fewer, for the value under the cursor
    const step = Math.max(1, Math.ceil(cursor.t.length/300)), ct = [], cv = [];
    for(let i=0;i<cursor.t.length;i+=step){ ct.push(+cursor.t[i].toPrecision(5)); cv.push(+cursor.v[i].toPrecision(4)); }
    const isTime = !xLabel || /^Time( \(s\)| in)/.test(xLabel);
    data = ` data-x0="${x[0]}" data-x1="${x[1]}" data-left="${left}" data-pw="${pw}" data-top="${T}" data-ph="${ph}"`
      + ` data-xkind="${isTime ? 'time' : escHtml(xLabel)}" data-xunit="${isTime ? 's' : escHtml(pvUnit(xLabel))}"`
      + ` data-yunit="${escHtml(pvUnit(yLabel))}" data-t="${ct.join(',')}" data-v="${cv.join(',')}"`;
  }
  return `<svg class="pv-chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${escHtml(label || yLabel || '')}"${data}>
    <defs><clipPath id="${clip}"><rect x="${left}" y="${T-2}" width="${pw}" height="${ph+4}"/></clipPath></defs>
    ${g}
    <g clip-path="url(#${clip})">${draw(sx, sy, {left, top:T, pw, ph})}</g>
    <line class="pv-axis" x1="${left}" x2="${left}" y1="${T}" y2="${T+ph}"/>
    <line class="pv-axis" x1="${left}" x2="${w-R}" y1="${T+ph}" y2="${T+ph}"/>
    ${xLabel ? `<text class="pv-label" x="${left+pw/2}" y="${h-5}" text-anchor="middle">${xLabel}</text>` : ''}
    ${yLabel ? `<text class="pv-label" transform="translate(13 ${T+ph/2}) rotate(-90)" text-anchor="middle">${yLabel}</text>` : ''}
    ${cursor ? '<g class="pv-cursor"></g>' : ''}
  </svg>`;
}
// the unit in an axis label: "Impedance (a.u.)" gives "a.u."
function pvUnit(label){ const m = /\(([^()]*)\)\s*$/.exec(label || ''); return m && m[1]!=='–' ? m[1] : ''; }
// a number with 3 significant digits and a real minus sign
function pvNum(v){
  const a = Math.abs(v);
  return (a>=100 ? v.toFixed(0) : a>=10 ? v.toFixed(1) : a>=1 ? v.toFixed(2) : v.toFixed(3)).replace('-', '−');
}
function pvPolyline(t, v, sx, sy, color, extra=''){
  let pts = '';
  for(let i=0;i<t.length;i++) pts += `${sx(t[i]).toFixed(1)},${sy(v[i]).toFixed(1)} `;
  return `<polyline points="${pts.trim()}" fill="none" stroke="${color}" stroke-width="1.5" stroke-linejoin="round" ${extra}/>`;
}

// ---- kinds of plot ----
// lines over time. series: [{t, v, color, dash}]; marks: [{t, color}] as
// vertical lines; bands: [{a, b}] as shaded spans. A line of PV_GHOSTS with
// the same y label and x range (the input of the step) is drawn in grey
// behind the others.
function pvLines({series, yLabel, xLabel='Time (s)', x, h, marks=[], bands=[], markColor='var(--crit)', zero=false}){
  const xr = x || [series[0].t[0], series[0].t[series[0].t.length-1]];
  if(PV_CAPTURE) PV_CAPTURE.push({kind:'lines', yLabel, xLabel, x:xr, s:series[0], marks:marks.map(m=> m.t), bands:bands.length});
  const ghosts = (PV_GHOSTS || []).filter(g=> g.yLabel===yLabel && g.x[0]===xr[0] && g.x[1]===xr[1]).map(g=> g.s);
  const all = series.concat(ghosts).flatMap(s=> Array.from(s.v));
  return pvChart({h, x:xr, y:pvRange(all, {zero}), xLabel, yLabel, cursor:series[0], draw:(sx, sy, f)=>
    bands.map(b=> `<rect class="pv-band" x="${sx(b.a).toFixed(1)}" y="${f.top}" width="${Math.max(1, sx(b.b)-sx(b.a)).toFixed(1)}" height="${f.ph}"/>`).join('')
    + ghosts.map(s=> pvPolyline(s.t, s.v, sx, sy, 'var(--text-faint)', 'class="pv-ghost"')).join('')
    + series.map(s=> pvPolyline(s.t, s.v, sx, sy, s.color, s.dash ? `stroke-dasharray="${s.dash}"` : '')).join('')
    + marks.map(m=> `<line x1="${sx(m.t).toFixed(1)}" x2="${sx(m.t).toFixed(1)}" y1="${f.top}" y2="${f.top+f.ph}" stroke="${m.color || markColor}" stroke-width="1.5"/>`).join('')
  });
}
// one value per breath (or per manoeuvre, or per level), as stems with dots
function pvStems({vals, yLabel, xLabel='Breath number', color, zero=true, from=1}){
  if(PV_CAPTURE) PV_CAPTURE.push({kind:'stems', vals, yLabel, xLabel, from});
  const n = vals.length;
  const yr = pvRange(vals, {zero});
  const base = yr[0]<=0 && yr[1]>=0 ? 0 : yr[0];
  return pvChart({x:[from-0.6, from+n-0.4], y:yr, xLabel, yLabel,
    xTicks: pvTicks(from, from+n-1, Math.min(n, 8), true),
    draw:(sx, sy)=> vals.map((v, i)=>{
      const xx = sx(from+i).toFixed(1);
      return `<line x1="${xx}" x2="${xx}" y1="${sy(base).toFixed(1)}" y2="${sy(v).toFixed(1)}" stroke="${color}" stroke-width="2"/>`
        + `<circle cx="${xx}" cy="${sy(v).toFixed(1)}" r="3.5" fill="${color}"/>`;
    }).join('')});
}
// a pass or a flag per breath: dots on two rows
function pvFlags({ok, xLabel='Breath number', yes='Passed', no='Flagged'}){
  if(PV_CAPTURE) PV_CAPTURE.push({kind:'flags', ok, xLabel, yes, no});
  const n = ok.length;
  return pvChart({h:130, x:[0.4, n+0.6], y:[-0.6, 1.6], xLabel, yLabel:'Result', left:84,
    xTicks: pvTicks(1, n, Math.min(n, 8), true),
    yTicks: {vals:[0, 1], labels:[no, yes]},
    label: `${yes} or ${no.toLowerCase()} per item`,
    draw:(sx, sy)=> ok.map((good, i)=>
      `<circle cx="${sx(i+1).toFixed(1)}" cy="${sy(good?1:0).toFixed(1)}" r="5" fill="${good ? 'var(--ok)' : 'var(--crit)'}"/>`).join('')});
}
// an EIT image of 32 x 32 pixels with a colour bar. vals: one value per
// pixel, NaN outside the chest; binary: a mask in one colour
function pvMap({vals, label, binary=false}){
  if(PV_CAPTURE) PV_CAPTURE.push({kind:'map', vals, label, binary});
  const G = EIT.grid, px = PV_COMPACT ? 3 : 5, L = 58, T = 10, S = G*px;
  const fin = Array.from(vals).filter(v=> !isNaN(v));
  const lo = binary ? 0 : Math.min(...fin), hi = binary ? 1 : Math.max(...fin);
  let cells = '';
  for(let i=0;i<vals.length;i++){
    const v = vals[i];
    if(isNaN(v)) continue;
    const col = binary ? (v ? 'var(--type-mask)' : 'var(--surface)') : eitColor((v-lo)/((hi-lo)||1));
    cells += `<rect x="${L + (i%G)*px}" y="${T + Math.floor(i/G)*px}" width="${px}" height="${px}" fill="${col}"/>`;
  }
  const ticks = [1, 8, 16, 24, 32];
  let axes = ticks.map(k=> `<text class="pv-tick" x="${L + (k-0.5)*px}" y="${T+S+14}" text-anchor="middle">${k}</text>`
    + `<text class="pv-tick" x="${L-6}" y="${T + (k-0.5)*px + 3.5}" text-anchor="end">${k}</text>`).join('');
  axes += `<text class="pv-label" x="${L+S/2}" y="${T+S+32}" text-anchor="middle">Pixel column</text>`
        + `<text class="pv-label" transform="translate(16 ${T+S/2}) rotate(-90)" text-anchor="middle">Pixel row</text>`;
  // colour bar, or a key for a mask
  const bx = L + S + 40;
  let bar;
  if(binary){
    bar = `<rect x="${bx}" y="${T+40}" width="14" height="14" fill="var(--type-mask)"/><text class="pv-tick" x="${bx+20}" y="${T+51}">in the mask</text>`
        + `<rect x="${bx}" y="${T+64}" width="14" height="14" fill="var(--surface)" stroke="var(--border)"/><text class="pv-tick" x="${bx+20}" y="${T+75}">outside the mask</text>`
        + `<text class="pv-tick" x="${bx}" y="${T+99}">blank: outside the chest</text>`;
  } else {
    const stops = [0, 0.25, 0.5, 0.75, 1].map(f=> `<stop offset="${f}" stop-color="${eitColor(1-f)}"/>`).join('');
    const gid = 'pvg' + Math.random().toString(36).slice(2, 8);
    const yt = pvTicks(lo, hi, 4);
    bar = `<defs><linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">${stops}</linearGradient></defs>`
        + `<rect x="${bx}" y="${T}" width="14" height="${S}" fill="url(#${gid})" stroke="var(--border)"/>`
        + yt.vals.map((v, i)=>{ const yy = T + (1-(v-lo)/((hi-lo)||1))*S; return (yy<T-1 || yy>T+S+1) ? '' :
            `<line class="pv-axis" x1="${bx+14}" x2="${bx+18}" y1="${yy.toFixed(1)}" y2="${yy.toFixed(1)}"/><text class="pv-tick" x="${bx+21}" y="${(yy+3.5).toFixed(1)}">${yt.labels[i]}</text>`; }).join('')
        + `<text class="pv-label" transform="translate(${bx+64} ${T+S/2}) rotate(-90)" text-anchor="middle">${label}</text>`;
  }
  return `<svg class="pv-chart" viewBox="0 0 ${PV_W} ${S+T+42}" role="img" aria-label="${escHtml(label)}">
    <rect x="${L}" y="${T}" width="${S}" height="${S}" fill="none" stroke="var(--border)"/>${cells}${axes}${bar}</svg>`;
}
// a short list of values with their units
function pvValues(rows){
  if(PV_CAPTURE) PV_CAPTURE.push({kind:'values', rows});
  return `<div class="pv-values">${rows.map(r=> `<div class="pv-value">
    <span class="pv-value-label">${r.label}</span>
    <span class="pv-value-num">${r.value}${r.unit ? `<span class="pv-value-unit">${r.unit}</span>` : ''}</span>
  </div>`).join('')}</div>`;
}
function pvText(text){
  if(PV_CAPTURE) PV_CAPTURE.push({kind:'text', text});
  return `<div class="pv-text">${text}</div>`;
}

// ---- example data ----
function pvTimes(dur=PV_DUR, n=PV_N){ return Array.from({length:n}, (_, i)=> i/(n-1)*dur); }
const pvEit = t=> eitOverviewAt(t);
// EMGdi in µV at reference time t
const pvEmg = (t, i, ecg=true)=> EMG_UV*emgRawAt(t - EMG_TRUE_OFFSET, i, EMG_MUSCLES.di, 0, ecg);
const pvVent = id=> { const c = VENT_CHANNELS.find(c=> c.id===id); return t=> c.fn(ventPhase(t)); };
// a moving average of `win` points on each side
function pvSmooth(v, win){
  if(!win) return v;
  return v.map((_, i)=>{ let s=0, c=0; for(let j=Math.max(0, i-win); j<=Math.min(v.length-1, i+win); j++){ s+=v[j]; c++; } return s/c; });
}
// the EMG envelope (RMS over 0.25 s) and its moving baseline, on PV_N points
let PV_ENV = null;
function pvEnvelope(){
  if(PV_ENV) return PV_ENV;
  const fs = 200, n = PV_DUR*fs, half = 25;
  const sq = new Float64Array(n+1);
  for(let i=0;i<n;i++){ const v = pvEmg(i/fs, i, false); sq[i+1] = sq[i] + v*v; }
  const env = [], t = pvTimes();
  t.forEach(tt=>{
    const k = Math.round(tt*fs), a = Math.max(0, k-half), b = Math.min(n, k+half);
    env.push(Math.sqrt((sq[b]-sq[a])/Math.max(1, b-a)));
  });
  // baseline: the 33rd percentile over 7.5 s
  const w = Math.round(7.5/PV_DUR*PV_N/2);
  const base = env.map((_, i)=>{
    const part = env.slice(Math.max(0, i-w), i+w+1).sort((p, q)=> p-q);
    return part[Math.floor(part.length*0.33)];
  });
  PV_ENV = {t, env, base};
  return PV_ENV;
}
// breaths in the plot: start, peak and end in s, from the breath clock
function pvBreaths(){
  const s = breathStarts().filter(b=> b < PV_DUR);
  return s.slice(0, -1).map((a, i)=>{ const len = s[i+1]-a; return {start:a, peak:a+0.25*len, end:a+0.5*len, len}; });
}
// values per breath from the envelope: amplitude, time product, time to peak
function pvBreathFeatures(){
  const {t, env, base} = pvEnvelope(), dt = t[1]-t[0];
  return pvBreaths().map(b=>{
    let amp = 0, tp = 0, tpk = 0, aub = 0;
    t.forEach((tt, i)=>{
      if(tt<b.start || tt>=b.start+b.len) return;
      const d = env[i]-base[i];
      if(tt<=b.end){
        if(d>amp){ amp = d; tpk = tt-b.start; }
        if(d>0) tp += d*dt;
      }
      if(d<0) aub += -d*dt;     // below the baseline anywhere in the breath
    });
    return {amp, tp, tpk, aub, slope: amp/Math.max(tpk, 0.05)};
  });
}
// an example value per breath near `mid`, spread by `spread` (a fraction)
function pvPerItem(n, mid, spread, rnd){ return Array.from({length:n}, ()=> mid*(1 + (rnd()*2-1)*spread)); }
// occlusion manoeuvres: three breaths with a pressure dip
const PV_POCC = [1, 4, 6];        // breath numbers, counted from 0
function pvPaw(withPocc){
  const b = breathStarts(), paw = pvVent('paw');
  return t=>{
    if(withPocc){
      const k = b.findIndex((s, i)=> t>=s && t<b[i+1]);
      if(PV_POCC.includes(k)){ const f = (t-b[k])/(b[k+1]-b[k]); return 5 - 11*Math.sin(Math.PI*Math.min(1, f/0.6)) * (f<0.6 ? 1 : 0); }
    }
    return paw(t);
  };
}
function pvPoccTimes(){ const b = breathStarts(); return PV_POCC.map(k=> ({start:b[k], end:b[k]+0.6*(b[k+1]-b[k])})); }
// a lung mask from the real EIT minute image: pixels above `frac` of the peak
function pvMinute(){ return Array.from(REAL_MINUTE, (v, i)=> EIT.mask[i]==='1' ? v : NaN); }
function pvMask(frac){ return pvMinute().map(v=> isNaN(v) ? NaN : (v >= frac ? 1 : 0)); }

// ---- the plot of each output ----
function pvSignal(title, kind, rnd, win){
  const t = pvTimes();
  if(kind==='eit') return {title, summary:`${PV_DUR} s shown`,
    html: pvLines({series:[{t, v:pvSmooth(t.map(pvEit), win), color:'var(--eit)'}], yLabel:'Impedance (a.u.)'})};
  // raw EMG: with ECG and a slow drift of the baseline, which the
  // preprocessing filter removes
  const drift = kind==='emg-raw' ? tt=> 8*Math.sin(2*Math.PI*0.3*tt) + 4*Math.sin(2*Math.PI*0.07*tt+1) : ()=> 0;
  if(kind==='emg' || kind==='emg-raw' || kind==='emg-clean') return {title, summary:`${PV_DUR} s shown`,
    html: pvLines({series:[{t, v:t.map((tt, i)=> pvEmg(tt, i*3, kind!=='emg-clean') + drift(tt)), color:'var(--emg)'}], yLabel:'EMGdi (µV)'})};
}
function pvVentStack(title, ids=['paw', 'flow', 'volume']){
  const t = pvTimes();
  const label = {paw:'P_aw (cmH₂O)', flow:'Flow (L/s)', volume:'Volume (mL)'};
  return {title, summary:`${ids.length} channels, ${PV_DUR} s shown`,
    html: ids.map((id, k)=> pvLines({series:[{t, v:t.map(pvVent(id)), color:'var(--vent)'}], yLabel:label[id], h:130,
      xLabel: k===ids.length-1 ? 'Time (s)' : ''})).join('')};
}
// the EMG envelope, with the baseline (dashed) when showBase is set
function pvEnvPlot({marks=[], bands=[], showBase=false, markColor}={}){
  const {t, env, base} = pvEnvelope();
  const series = [{t, v:env, color:'var(--emg)'}];
  if(showBase) series.push({t, v:base, color:'var(--text-dim)', dash:'5 3'});
  return pvLines({series, yLabel:'EMG envelope (µV)', marks, bands, markColor, zero:true});
}

function outputPlot(key, type, op, seed){
  const rnd = seededRand(seed ? key+'|'+seed : key);
  const win = seed ? Math.floor(seededRand(seed)()*6) : 0;
  const prefix = (op||'').split('.')[0];
  const short = stepShortName(op||'');
  const breaths = pvBreaths(), nb = breaths.length;
  const feats = ()=> pvBreathFeatures();
  const flagsOf = (n, pass=0.85)=> Array.from({length:n}, ()=> rnd() < pass);
  const t = pvTimes();
  const one = (title, html, summary)=> ({title, html, summary});

  switch(key){
    // EIT signals
    case 'raw_eit': case 'raw_pixel_impedance_signal':
      return pvSignal('Raw EIT data: global impedance (sum of all pixels)', 'eit', rnd, 0);
    case 'raw_global_impedance': case 'raw_global_impedance_signal':
      return pvSignal('Raw global impedance', 'eit', rnd, 0);
    case 'eit_sequence':
      return pvSignal('EIT sequence: global impedance', 'eit', rnd, 0);
    case 'result':
      return pvSignal('EIT signal in the kept time window: global impedance', 'eit', rnd, 0);
    case 'filtered_eit': case 'filtered_eit_signal':
      return pvSignal(`EIT after the ${short==='mdn_filter' ? 'MDN filter (heart rate removed)' : 'Butterworth filter'}: global impedance`, 'eit', rnd, 3+win);
    case 'global_impedance':
      return pvSignal('Global impedance (sum of all pixels)', 'eit', rnd, PV_EIT_WIN);
    case 'filter_captures': {
      const f = pvTimes(5, 300);
      const gain = short==='mdn_filter'
        ? f.map(x=> 1 - 0.97*Math.exp(-Math.pow((x-1.2)/0.12, 2)) - 0.9*Math.exp(-Math.pow((x-2.4)/0.12, 2)))
        : f.map(x=> 1/Math.sqrt(1 + Math.pow(x/1.0, 8)));
      return one('Frequency response of the filter',
        pvLines({series:[{t:f, v:gain, color:'var(--eit)'}], xLabel:'Frequency (Hz)', yLabel:'Gain', zero:true}),
        short==='mdn_filter' ? 'stop band at the heart rate (1.2 Hz)' : 'low-pass, 1 Hz');
    }
    case 'rate_captures': {
      const f = pvTimes(3, 300);
      const p = f.map(x=> Math.exp(-Math.pow((x-EIT.rate/60)/0.03, 2)) + 0.18*Math.exp(-Math.pow((x-1.2)/0.04, 2)) + 0.02);
      return one('Power spectrum of the global impedance (green: breathing rate, red: heart rate)',
        pvLines({series:[{t:f, v:p, color:'var(--eit)'}], xLabel:'Frequency (Hz)', yLabel:'Power (a.u.)', zero:true,
          marks:[{t:EIT.rate/60, color:'var(--ok)'}, {t:1.2, color:'var(--crit)'}]}),
        'peaks at the breathing rate and the heart rate');
    }
    case 'breath_intervals': {
      const b = breathStarts().filter(x=> x<PV_DUR);
      return one(`Breaths found in the global impedance (${b.length-1})`,
        pvLines({series:[{t, v:pvSmooth(t.map(pvEit), PV_EIT_WIN), color:'var(--eit)'}], yLabel:'Impedance (a.u.)',
          bands: b.slice(0, -1).map((a, i)=> ({a, b:b[i+1]})).filter((_, i)=> i%2===0),
          marks: b.map(x=> ({t:x}))}),
        `${b.length-1} breaths`);
    }
    case 'breath_detector': case 'rate_detector':
      return one('Settings of the detection', pvText('The settings of the detection, kept for the next steps. This output holds no signal.'), 'settings');
    case 'respiratory_rate_hz': case 'respiratory_rate_result':
      return one('Respiratory rate from EIT', pvValues([{label:'Respiratory rate', value:(EIT.rate/60).toFixed(3), unit:'Hz'}, {label:'Breaths per minute', value:EIT.rate.toFixed(1), unit:'/min'}]), `${(EIT.rate/60).toFixed(3)} Hz`);
    case 'heart_rate_hz': case 'heart_rate_result':
      return one('Heart rate from EIT', pvValues([{label:'Heart rate', value:'1.200', unit:'Hz'}, {label:'Beats per minute', value:'72', unit:'/min'}]), '1.200 Hz');
    case 'continuous_tiv': {
      const v = breaths.map(b=>{ let lo=Infinity, hi=-Infinity; for(let x=b.start; x<b.start+b.len; x+=0.05){ const y=pvEit(x); lo=Math.min(lo, y); hi=Math.max(hi, y); } return hi-lo; });
      return one('Tidal impedance variation (TIV) per breath', pvStems({vals:v, yLabel:'TIV (a.u.)', color:'var(--eit)'}), `${v.length} breaths`);
    }
    case 'eeli': case 'eeli_result': {
      const v = breaths.map(b=> pvEit(b.start));
      return one('End-expiratory lung impedance (EELI) per breath', pvStems({vals:v, yLabel:'EELI (a.u.)', color:'var(--eit)', zero:false}), `${v.length} breaths`);
    }
    case 'pixel_tiv_result':
      return one('TIV per pixel', pvMap({vals:pvMinute().map(v=> v*100), label:'Pixel TIV (a.u.)'}), '32 × 32 pixels');
    case 'pixel_breaths': case 'pixel_breath_timing_result': {
      const v = pvMinute().map((m, i)=> isNaN(m) || m<0.15 ? NaN : 0.05*(Math.floor(i/EIT.grid)-12) + 0.1*(rnd()-0.5));
      return one('Delay of end-inspiration per pixel, against the global signal', pvMap({vals:v, label:'Delay (s)'}), 'lung pixels only');
    }
    case 'watershed_lungspace_mask': case 'watershed_lungspace_result':
    case 'size_filtered_roi_mask': case 'size_filtered_roi_result':
    case 'tiv_lungspace_result': case 'amplitude_lungspace_result': {
      const frac = {watershed:0.12, size:0.2, tiv:0.2, amplitude:0.1}[key.split('_')[0]] || 0.2;
      const m = pvMask(frac), n = m.filter(v=> v===1).length;
      return one(`Lung-space mask (${n} of ${EIT.nelem} pixels)`, pvMap({vals:m, label:'Mask', binary:true}), `${n} pixels in the mask`);
    }
    case 'watershed_captures': case 'tiv_lungspace_captures':
      return one('Mean pixel TIV: the image the mask comes from', pvMap({vals:pvMinute().map(v=> v*100), label:'Pixel TIV (a.u.)'}), '32 × 32 pixels');
    case 'amplitude_lungspace_captures':
      return one('Mean pixel amplitude: the image the mask comes from', pvMap({vals:pvMinute().map(v=> v*120), label:'Pixel amplitude (a.u.)'}), '32 × 32 pixels');

    // EMG signals
    case 'emg_recording': case 'raw_emg_signals':
      return pvSignal('Raw EMG of the diaphragm (EMGdi), with ECG and baseline drift', 'emg-raw', rnd);
    case 'emg_slice':
      return pvSignal('EMGdi in the kept time window', 'emg-raw', rnd);
    case 'processed_emg': case 'processed_emg_after_ecg': {
      const clean = key==='processed_emg_after_ecg';
      const {env} = pvEnvelope();
      return one(clean ? 'Processed EMG after ECG removal: filtered signal and envelope' : 'Processed EMG: filtered signal and envelope',
        pvLines({series:[{t, v:t.map((tt, i)=> pvEmg(tt, i*3, !clean)), color:'var(--emg)'}], yLabel:'EMGdi (µV)', h:140, xLabel:''})
        + pvLines({series:[{t, v:env, color:'var(--emg)'}], yLabel:'Envelope (µV)', h:140, zero:true}),
        `2 signals, ${PV_DUR} s shown`);
    }
    case 'ecg_gated_emg': case 'ecg_gated_signal':
      return pvSignal('EMGdi after ECG gating', 'emg-clean', rnd);
    case 'ecg_wavelet_cleaned_emg': case 'ecg_wavelet_cleaned_signal':
      return pvSignal('EMGdi after wavelet ECG removal', 'emg-clean', rnd);
    case 'ecg_peak_indices': case 'ecg_peak_events': case 'ecg_gate_mask_result': case 'wavelet_gate_mask_result': {
      const t5 = pvTimes(5, 1000);
      const peaks = []; for(let k=0;k<12;k++){ const r = (k+0.12)/(EMG_HR/60) + EMG_TRUE_OFFSET; if(r>=0 && r<=5) peaks.push(r); }
      const gates = key.includes('mask');
      return one(gates ? 'ECG gates on the EMG (first 5 s)' : `ECG peaks found in the EMG (${peaks.length} in the first 5 s)`,
        pvLines({series:[{t:t5, v:t5.map((tt, i)=> pvEmg(tt, i)), color:'var(--emg)'}], yLabel:'EMGdi (µV)', x:[0, 5],
          marks: gates ? [] : peaks.map(p=> ({t:p})), bands: gates ? peaks.map(p=> ({a:p-0.04, b:p+0.08})) : []}),
        `${EMG_HR} peaks per minute`);
    }
    case 'ecg_peak_count_result':
      return one('Number of ECG peaks', pvValues([{label:'ECG peaks', value:String(EMG_HR), unit:'in 60 s'}, {label:'Heart rate', value:String(EMG_HR), unit:'/min'}]), `${EMG_HR} peaks`);
    case 'wavelet_decomposition_result': {
      const v = [1, 2, 3, 4, 5, 6].map(l=> 40*Math.exp(-Math.pow(l-3.2, 2)/2)*(0.9+0.2*rnd()));
      return one('Energy per wavelet level', pvStems({vals:v, xLabel:'Wavelet level', yLabel:'Energy (µV²)', color:'var(--emg)'}), '6 levels');
    }
    case 'wavelet_thresholds_result': {
      const v = [1, 2, 3, 4, 5, 6].map(l=> 6/l*(0.9+0.2*rnd()));
      return one('Threshold per wavelet level', pvStems({vals:v, xLabel:'Wavelet level', yLabel:'Threshold (µV)', color:'var(--emg)'}), '6 levels');
    }
    case 'baseline': case 'baseline_signal':
      return one(`EMG envelope with its ${short==='slopesum_baseline' ? 'slope-sum' : 'moving'} baseline (dashed)`, pvEnvPlot({showBase:true}), `${PV_DUR} s shown`);
    case 'baseline_running_mean_signal': case 'baseline_running_std_signal': {
      const {base} = pvEnvelope(), std = key.includes('std');
      return one(std ? 'Running standard deviation of the baseline' : 'Running mean of the baseline',
        pvLines({series:[{t, v: std ? pvSmooth(base.map((b, i)=> Math.abs(pvEnvelope().env[i]-b)), 20) : pvSmooth(base, 20), color:'var(--emg)'}],
          yLabel: std ? 'Std (µV)' : 'Mean (µV)', zero:true}), `${PV_DUR} s shown`);
    }
    case 'emg_breath_events':
      return one(`EMG breaths found (${nb})`, pvEnvPlot({bands: breaths.map(b=> ({a:b.start, b:b.end})), marks: breaths.map(b=> ({t:b.peak}))}), `${nb} breaths`);
    case 'peak_indices':
      return one(`Peak of each EMG breath (${nb})`, pvEnvPlot({marks: breaths.map(b=> ({t:b.peak}))}), `${nb} peaks`);
    case 'start_indices':
      return one(`Start of each EMG breath (${nb})`, pvEnvPlot({showBase:true, marks: breaths.map(b=> ({t:b.start, color:'var(--ok)'}))}), `${nb} starts`);
    case 'end_indices':
      return one(`End of each EMG breath (${nb})`, pvEnvPlot({showBase:true, marks: breaths.map(b=> ({t:b.end}))}), `${nb} ends`);
    case 'onoffpeak_slope_result':
      return one(`Start (green) and end (red) of each EMG breath (${nb})`, pvEnvPlot({showBase:true,
        marks: breaths.flatMap(b=> [{t:b.start, color:'var(--ok)'}, {t:b.end}])}), `${nb} breaths`);
    case 'start_end_validity': case 'start_end_validity_flags':
      return one('Start and end found for each breath', pvFlags({ok:flagsOf(nb, 0.9), yes:'Valid', no:'Not valid'}), `${nb} breaths`);
    case 'time_product':
      return one('Time product per EMG breath (area above the baseline)', pvStems({vals:feats().map(f=> f.tp), yLabel:'Time product (µV·s)', color:'var(--emg)'}), `${nb} breaths`);
    case 'amplitude':
      return one('Amplitude per EMG breath (peak above the baseline)', pvStems({vals:feats().map(f=> f.amp), yLabel:'Amplitude (µV)', color:'var(--emg)'}), `${nb} breaths`);
    case 'pseudo_slope':
      return one('Pseudo-slope per EMG breath (amplitude / time to peak)', pvStems({vals:feats().map(f=> f.slope), yLabel:'Slope (µV/s)', color:'var(--emg)'}), `${nb} breaths`);
    case 'time_to_peak':
      return one('Time to peak per EMG breath', pvStems({vals:feats().map(f=> f.tpk), yLabel:'Time to peak (s)', color:'var(--emg)'}), `${nb} breaths`);
    case 'area_under_baseline':
      return one('Area under the baseline per EMG breath', pvStems({vals:feats().map(f=> f.aub), yLabel:'AUB (µV·s)', color:'var(--emg)'}), `${nb} breaths`);
    case 'snr_pseudo': case 'snr_pseudo_results':
      return one('Pseudo signal-to-noise ratio per EMG breath', pvStems({vals:pvPerItem(nb, 9, 0.35, rnd), yLabel:'Pseudo SNR (–)', color:'var(--emg)'}), `${nb} breaths`);
    case 'evaluate_bell_curve_error': case 'evaluate_bell_curve_error_results':
      return one('Bell-curve error per EMG breath', pvStems({vals:pvPerItem(nb, 12, 0.6, rnd), yLabel:'Error (%)', color:'var(--emg)'}), `${nb} breaths`);
    case 'percentage_under_baseline_results':
      return one('Time under the baseline per EMG breath', pvStems({vals:pvPerItem(nb, 8, 0.7, rnd), yLabel:'Under baseline (%)', color:'var(--emg)'}), `${nb} breaths`);
    case 'evaluate_event_timing_results':
      return one('Timing difference per breath: EMG minus ventilator', pvStems({vals:Array.from({length:nb}, ()=> (rnd()-0.4)*0.3), yLabel:'Difference (s)', color:'var(--emg)'}), `${nb} breaths`);
    case 'evaluate_event_timing_unmatched_count':
      return one('Breaths without a match', pvValues([{label:'EMG breaths without a ventilator breath', value:'1'}]), '1 breath');
    case 'snr_pseudo_flags': case 'evaluate_bell_curve_error_flags': case 'percentage_under_baseline_flags':
    case 'evaluate_event_timing_flags': case 'detect_local_high_aub': case 'detect_local_high_aub_flags':
    case 'detect_extreme_time_products': case 'detect_extreme_time_products_flags':
      return one(`Quality check per EMG breath: ${short.replace(/_/g, ' ')}`, pvFlags({ok:flagsOf(nb)}), `${nb} breaths`);
    case 'valid_breaths':
      return one('Breaths kept after the quality checks', pvFlags({ok:flagsOf(nb), yes:'Kept', no:'Removed'}), `${nb} breaths`);
    case 'detect_local_high_aub_threshold_result':
      return one('Threshold of the area under the baseline', pvValues([{label:'Threshold', value:(feats().reduce((a, f)=> a+f.aub, 0)/nb*2).toFixed(2), unit:'µV·s'}]), 'one value');
    case 'detect_extreme_time_products_bounds_result': {
      const tp = feats().map(f=> f.tp), m = tp.reduce((a, b)=> a+b, 0)/tp.length;
      return one('Limits of a normal time product', pvValues([{label:'Lower limit', value:(m*0.4).toFixed(2), unit:'µV·s'}, {label:'Upper limit', value:(m*1.8).toFixed(2), unit:'µV·s'}]), 'two values');
    }
    case 'evaluate_respiratory_rates_result':
      return one('Respiratory rate: EMG against ventilator', pvValues([{label:'EMG', value:(60/(breaths.reduce((a, b)=> a+b.len, 0)/nb)).toFixed(1), unit:'/min'}, {label:'Ventilator', value:(60/(breaths.reduce((a, b)=> a+b.len, 0)/nb)).toFixed(1), unit:'/min'}, {label:'Difference', value:'0.0', unit:'%'}]), 'rates agree');
    case 'evaluate_respiratory_rates_flag': case 'interpeak_dist_flag': case 'interpeak_dist':
      return one('Result of the quality check', pvValues([{label:'Check', value:'Passed'}]), 'passed');
    case 'interpeak_dist_result':
      return one('ECG-to-EMG interpeak distance ratio', pvValues([{label:'Median ratio', value:'2.4', unit:'(–)'}, {label:'Limit', value:'≥ 1.1', unit:'(–)'}]), 'ratio 2.4');
    case 'respiratory_rate':
      return one('Respiratory rate from the EMG breaths', pvValues([{label:'Respiratory rate', value:(60/(breaths.reduce((a, b)=> a+b.len, 0)/nb)).toFixed(1), unit:'/min'}]), 'one value');

    // ventilator
    case 'ventilator_raw': return pvVentStack('Raw ventilator recording');
    case 'ventilator_signals': return pvVentStack('Ventilator channels');
    case 'ventilator_breath_indices': {
      const b = breathStarts().filter(x=> x<PV_DUR);
      const pressure = short==='detect_pressure_breaths';
      return one(`Start of each ventilator breath (${b.length})`,
        pvLines({series:[{t, v:t.map(pvVent(pressure ? 'paw' : 'volume')), color:'var(--vent)'}], yLabel: pressure ? 'P_aw (cmH₂O)' : 'Volume (mL)', marks:b.map(x=> ({t:x}))}),
        `${b.length} breaths`);
    }
    case 'pocc_indices': case 'pocc_start_indices': case 'pocc_end_indices': case 'pocc_events': {
      const p = pvPoccTimes(), paw = pvPaw(true);
      const marks = key==='pocc_end_indices' ? p.map(o=> ({t:o.end})) : key==='pocc_start_indices' ? p.map(o=> ({t:o.start, color:'var(--ok)'})) : [];
      const title = key==='pocc_end_indices' ? `End of each occlusion manoeuvre (${p.length})`
        : key==='pocc_start_indices' ? `Start of each occlusion manoeuvre (${p.length})`
        : `Occlusion manoeuvres (Pocc) found (${p.length})`;
      return one(title,
        pvLines({series:[{t, v:t.map(paw), color:'var(--vent)'}], yLabel:'P_aw (cmH₂O)', marks, bands: marks.length ? [] : p.map(o=> ({a:o.start, b:o.end}))}),
        `${p.length} manoeuvres`);
    }
    case 'pressure_baseline':
      return one('Airway pressure with its baseline (dashed)', pvLines({series:[{t, v:t.map(pvPaw(true)), color:'var(--vent)'}, {t, v:t.map(()=> 5), color:'var(--text-dim)', dash:'5 3'}], yLabel:'P_aw (cmH₂O)'}), 'baseline 5 cmH₂O');
    case 'pocc_interval_validity':
      return one('Start and end found for each manoeuvre', pvFlags({ok:[true, true, true], xLabel:'Manoeuvre number', yes:'Valid', no:'Not valid'}), '3 manoeuvres');
    case 'pocc_time_products': {
      const v = pvPerItem(PV_POCC.length, 4.2, 0.2, rnd);
      return one('Pressure-time product (PTP) per occlusion manoeuvre', pvStems({vals:v, xLabel:'Manoeuvre number', yLabel:'PTP (cmH₂O·s)', color:'var(--vent)'}), `${v.length} manoeuvres`);
    }
    case 'pocc_time_product_result':
      return one('Pressure-time product (PTP) of the occlusion manoeuvres', pvValues([{label:'Mean PTP', value:'4.2', unit:'cmH₂O·s'}, {label:'Manoeuvres', value:String(PV_POCC.length)}]), 'mean 4.2 cmH₂O·s');
    case 'ventilator_respiratory_rate':
      return one('Respiratory rate from the ventilator breaths', pvValues([{label:'Respiratory rate', value:(60/(breaths.reduce((a, b)=> a+b.len, 0)/nb)).toFixed(1), unit:'/min'}]), 'one value');
    case 'detect_non_consecutive_manoeuvres': case 'detect_non_consecutive_manoeuvres_flags':
      return one('Each manoeuvre separated by normal breaths', pvFlags({ok:[true, true, true], xLabel:'Manoeuvre number'}), '3 manoeuvres');
    case 'pocc_quality': case 'pocc_quality_flags':
      return one('Quality of each occlusion manoeuvre', pvFlags({ok:[true, true, false], xLabel:'Manoeuvre number'}), '3 manoeuvres');
    case 'pocc_quality_results':
      return one('Pressure upslope of each occlusion manoeuvre', pvStems({vals:pvPerItem(3, 18, 0.25, rnd), xLabel:'Manoeuvre number', yLabel:'Upslope (cmH₂O/s)', color:'var(--vent)'}), '3 manoeuvres');

    // synchronization, reducers, export
    case 'estimated_offset_seconds':
      return one('Time offset of the EMG against the ventilator', pvValues([{label:'Offset', value:EMG_TRUE_OFFSET.toFixed(2).replace('-', '−'), unit:'s'}]), `${EMG_TRUE_OFFSET.toFixed(2)} s`);
    case 'offset_estimation': {
      const lag = pvTimes(10, 400).map(x=> x-5);
      return one('Cross-correlation of the two signals against the time shift',
        pvLines({series:[{t:lag, v:lag.map(x=> Math.cos(2*Math.PI*(x-EMG_TRUE_OFFSET)/4.3)*Math.exp(-Math.pow((x-EMG_TRUE_OFFSET)/4, 2))), color:'var(--accent)'}],
          xLabel:'Time shift (s)', yLabel:'Correlation (–)', marks:[{t:EMG_TRUE_OFFSET, color:'var(--ok)'}]}),
        `best shift ${EMG_TRUE_OFFSET.toFixed(1)} s`);
    }
    case 'sync_summary':
      return one('Time offsets applied to the recordings', pvValues([{label:'EIT', value:'0.00', unit:'s'}, {label:'EMG', value:EMG_TRUE_OFFSET.toFixed(2).replace('-', '−'), unit:'s'}, {label:'Ventilator (reference)', value:'0.00', unit:'s'}]), '3 recordings');
    case 'cv': case 'mean': case 'std': case 'n': {
      const len = breaths.map(b=> b.len), m = len.reduce((a, b)=> a+b, 0)/len.length;
      const sd = Math.sqrt(len.reduce((a, b)=> a+(b-m)*(b-m), 0)/(len.length-1));
      return one('Variation of the breath lengths', pvValues([{label:'Coefficient of variation', value:(sd/m).toFixed(3), unit:'(–)'}, {label:'Mean length', value:m.toFixed(2), unit:'s'}, {label:'Standard deviation', value:sd.toFixed(2), unit:'s'}, {label:'Number of breaths', value:String(len.length)}]), `CV ${(sd/m).toFixed(3)}`);
    }
    case 'json_path': case 'result_path':
      return one('Written file', pvText(`The path of the file this step writes, for example <code>results/${short}.json</code>.`), 'a file');
    case 'output_dir':
      return one('Folder with the session summary', pvText('The folder this step writes: a JSON summary, one CSV file per event list, and the parameters.'), 'a folder');
    case 'slopesum_baseline_native_detail':
      return one('Details of the slope-sum baseline', pvText('The window, the percentile and the slope sums of the baseline, kept for the report.'), 'details');
  }

  // outputs without their own plot: by the kind of data
  const fam = tc(type);
  if(fam==='var(--type-signal)'){
    if(prefix==='emg') return pvSignal('EMG signal', 'emg', rnd);
    if(prefix==='ventilator') return pvVentStack('Ventilator signals');
    return pvSignal('EIT signal: global impedance', 'eit', rnd, win);
  }
  if(fam==='var(--type-index)') return one(`Breaths found (${nb})`, pvEnvPlot({marks: breaths.map(b=> ({t:b.start}))}), `${nb} events`);
  if(fam==='var(--type-result)') return one('Value per breath', pvStems({vals:pvPerItem(nb, 1, 0.3, rnd), yLabel:'Value (a.u.)', color:'var(--accent)'}), `${nb} breaths`);
  return one('No plot', pvText(`<code>${escHtml(key)}</code> (${escHtml(type)}) holds settings or file names: there is no signal to plot.`), 'no plot');
}

// what the plot of one output shows: {pv, parts}, pv being the plot
// ({title, html, summary}) and parts the list of {kind, ...} of its plots
function pvPartsOf(key, type, op, seed){
  const prev = PV_CAPTURE;
  PV_CAPTURE = [];
  try{ const pv = outputPlot(key, type, op, seed); return {pv, parts: PV_CAPTURE}; }
  finally{ PV_CAPTURE = prev; }
}
// the line plots of one output: [{yLabel, x, s, ...}], s being the main line
function pvLinesOf(key, type, op, seed){ return pvPartsOf(key, type, op, seed).parts.filter(p=> p.kind==='lines'); }
// a plot (or a list of plots) drawn smaller
function pvCompact(fn){
  const prev = PV_COMPACT;
  PV_COMPACT = true;
  try{ return fn(); } finally{ PV_COMPACT = prev; }
}

// ---- the cursor: a vertical line with the x value and the value of the
// main line, on every line plot of the box with the same x axis ----
function pvCursorAt(svg, x){
  const g = svg.querySelector('.pv-cursor');
  if(!g) return;
  const d = svg.dataset, x0 = +d.x0, x1 = +d.x1;
  if(x==null || x<x0 || x>x1){ g.innerHTML = ''; return; }
  if(!svg._pv) svg._pv = {t: d.t.split(',').map(Number), v: d.v.split(',').map(Number)};
  const {t, v} = svg._pv;
  let k = 0;
  for(let i=1;i<t.length;i++) if(Math.abs(t[i]-x) < Math.abs(t[k]-x)) k = i;
  const left = +d.left, pw = +d.pw, top = +d.top, ph = +d.ph;
  const xx = (left + (x-x0)/((x1-x0)||1)*pw).toFixed(1);
  const right = +xx > left + pw*0.6;
  const text = `${pvNum(x)}${d.xunit ? ' '+d.xunit : ''}: ${pvNum(v[k])}${d.yunit ? ' '+d.yunit : ''}`;
  g.innerHTML = `<line class="pv-cursor-line" x1="${xx}" x2="${xx}" y1="${top}" y2="${top+ph}"/>`
    + `<text class="pv-cursor-text" x="${right ? +xx-6 : +xx+6}" y="${top+11}" text-anchor="${right ? 'end' : 'start'}">${text}</text>`;
}
let PV_CURSOR_BOX = null;
function pvCursorClear(){
  if(PV_CURSOR_BOX) PV_CURSOR_BOX.querySelectorAll('.pv-cursor').forEach(g=> g.innerHTML = '');
  PV_CURSOR_BOX = null;
}
document.addEventListener('mousemove', e=>{
  const svg = e.target.closest ? e.target.closest('svg.pv-chart[data-x0]') : null;
  if(!svg){ pvCursorClear(); return; }
  const box = svg.closest('.pv-sync') || svg.parentElement;
  if(box!==PV_CURSOR_BOX){ pvCursorClear(); PV_CURSOR_BOX = box; }
  const p = svg.createSVGPoint();
  p.x = e.clientX; p.y = e.clientY;
  const q = p.matrixTransform(svg.getScreenCTM().inverse());
  const d = svg.dataset, f = (q.x - d.left)/d.pw;
  const x = f<0 || f>1 ? null : +d.x0 + f*(d.x1-d.x0);
  box.querySelectorAll(`svg.pv-chart[data-xkind="${CSS.escape(d.xkind)}"]`).forEach(s=> pvCursorAt(s, x));
});
