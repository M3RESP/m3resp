// Line icons of the workflow steps: one per category and one per step. Each
// icon is one SVG path on a 20 × 20 grid, drawn with a 1.6 px line in the
// colour of the modality. A step without its own icon has the icon of its
// category.

const CATEGORY_ICONS: Record<string, string> = {
  loading: 'M10 3v9M6 8l4 4 4-4M4 13v4h12v-4',
  preprocessing: 'M3 4h14l-5.5 6.5V16l-3 1.5v-7z',
  baseline: 'M2 15h16M2 11c2.5-6 4.5-6 7 0s4.5 6 7 0',
  detection:
    'M3 8.5a5.5 5.5 0 1 0 11 0a5.5 5.5 0 1 0-11 0M12.5 12.5L17.5 17.5M5.5 9.5l1.5-2.5 1.5 3 1.5-2.5',
  roi: 'M10 3a7 7 0 1 0 0 14a7 7 0 1 0 0-14M10 3v14M3 10h14',
  features: 'M3 13L13 3l4 4L7 17zM6 10l1.5 1.5M8.5 7.5l1.5 1.5M11 5l1.5 1.5',
  parameters: 'M15 4H5l5 6-5 6h10',
  quality: 'M10 2l6 2.5v5c0 4-3 6.5-6 8-3-1.5-6-4-6-8v-5zM7 10l2 2 4-4',
  synchronization: 'M3 7h12M12 4l3 3-3 3M17 13H5M8 10l-3 3 3 3',
  reducer: 'M3 4l7 7 7-7M10 11v6',
  export: 'M10 12V3M6 7l4-4 4 4M4 12v5h12v-5',
  other: 'M10 6a4 4 0 1 0 0 8a4 4 0 1 0 0-8',
};

const PART = {
  hump: 'M2 16h16M3 16c2.5-14 9.5-14 12 0',
  dip: 'M2 5h3.5c1.5 0 2 10 4.5 10s3-10 4.5-10H18',
  lungs:
    'M8.5 3v5.5c0 1.5-1 2.5-2 2.5M11.5 3v5.5c0 1.5 1 2.5 2 2.5M8.5 6C5 6.5 3 10.5 3 14.5c0 1.5 1 2.5 2.5 2l3-1.5V8.5M11.5 6c3.5.5 5.5 4.5 5.5 8.5 0 1.5-1 2.5-2.5 2l-3-1.5V8.5',
  grid: 'M2 4h10v10H2zM2 9h10M7 4v10',
  doc: 'M5 2h7l4 4v12H5zM12 2v4h4',
};

// Keyed by the step name after the modality, so the same name has the same
// icon in each modality.
const STEP_ICONS: Record<string, string> = {
  load: PART.doc + 'M10.5 8.5v6M8 12l2.5 2.5L13 12',
  butterworth_filter: 'M2 4v13h16M2 6.5h7c2.5 0 3.5 3 5 6S16.5 16 18 16',
  global_impedance: PART.grid + 'M13.5 9h4M15.5 7l2 2-2 2',
  mdn_filter: 'M10 16.5s-6-3.6-6-8a3 3 0 0 1 6-1 3 3 0 0 1 6 1c0 4.4-6 8-6 8zM3 3l14 14',
  slice: 'M2 11c1.5-4 3-4 4.5 0s3 4 4.5 0 3-4 4.5 0c.8 2 1.6 2.5 2.5 2M6 3v14M14 3v14',
  preprocess: 'M2 16c3 0 4-11 8-11s5 11 8 11M5 14v-3M7.5 14V8M10 14V6.5M12.5 14V8M15 14v-3',
  ecg_detect_peaks: 'M2 13h4l1.5-2 1.5 2 1.5-8 1.5 11 1.5-3H18M10.5 1.5v2',
  ecg_gating: 'M2 12h5M13 12h5M7 4h6v12H7zM8.5 12h3',
  ecg_wavelet_denoising: 'M2 10h3c1 0 1.5-5 2.5-5s1.5 10 2.5 10 1.5-5 2.5-5H18',
  channels: 'M2 10h5M7 10l4-5h7M7 10h11M7 10l4 5h7',
  moving_baseline: 'M2 9c2-5 3-5 5 0s3 5 5 0 3-5 6 0M2 15.5c5-1.5 11-1.5 16 0',
  slopesum_baseline: 'M2 16h16M3 13l4-7 2.5 5 3-7 3 6.5 2.5-2',
  detect_breaths: 'M2 14c1.5-7 3.5-7 5 0s3.5 7 5 0 3.5-7 5 0M4.5 3v3.5M9.5 3v3.5M14.5 3v3.5',
  detect_rates: 'M2 15a8 8 0 0 1 16 0zM10 15l3.5-5.5',
  normalize_breaths: 'M2 16h16M5 5v11M10 5v11M15 5v11M5 5h3v2.5H5M10 5h3v2.5h-3M15 5h3v2.5h-3',
  pixel_breaths: 'M3 3h6v6H3zM11 3h6v6h-6zM3 11h6v6H3zM11 11h6v6h-6z',
  onoffpeak_baseline_crossing:
    PART.hump +
    'M1.5 16a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M13.5 16a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0',
  onoffpeak_slope_extrapolation: PART.hump + 'M1 16L7 5M17 16l-6-11',
  peak_indices: 'M2 17l4-5 3 3 4-9 5 11M13 1v3.5M11.5 3l1.5 1.5L14.5 3',
  detect_pressure_breaths: 'M2 6h2c1 0 1.5 6 3 6s2-6 3-6h1c1 0 1.5 6 3 6s2-6 3-6h1',
  find_occluded_breaths: PART.dip,
  pocc_intervals: PART.dip + 'M4 2v16M16 2v16',
  roi_amplitude_lungspace: 'M2 2h16v16H2zM6 10c0-2.5 1.5-4 4-4s4 1.5 4 4-1.5 4-4 4-4-1.5-4-4z',
  roi_tiv_lungspace: PART.lungs,
  roi_filter_by_size:
    'M8 12a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0M2 4.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M7 3a1 1 0 1 0 2 0a1 1 0 1 0-2 0M3 10a1 1 0 1 0 2 0a1 1 0 1 0-2 0',
  roi_watershed:
    'M10 2.5c3 4 5 7 5 9.5a5 5 0 0 1-10 0c0-2.5 2-5.5 5-9.5zM7.5 12.5a2.5 2.5 0 0 0 2.5 2.5',
  amplitude: PART.hump + 'M9 5.5h8M17 5.5V16M15.5 7l1.5-1.5L18.5 7',
  area_under_baseline: 'M2 7h16M3 7c2.5 10 9.5 10 12 0M6 8v3M9 8v5M12 8v3',
  pseudo_slope: 'M2 17h16M3 17L16 4M8 12h4V8',
  time_product: PART.hump + 'M6 15V9.5M9 15V7M12 15V9.5',
  time_to_peak: PART.hump + 'M3 3h6M7.5 1.5L9 3l-1.5 1.5M9 3v2',
  continuous_tiv: 'M2 10c2-6 4-6 6 0s4 6 6 0M17 4v12M15.5 5.5L17 4l1.5 1.5M15.5 14.5L17 16l1.5-1.5',
  eeli: 'M2 4c2 8 4 8 6 0s4 8 6 0 2-4 4-4M2 16h16M3.5 10a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M9.5 10a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0',
  pixel_tiv: PART.grid + 'M16 3v13M14.5 4.5L16 3l1.5 1.5M14.5 14.5L16 16l1.5-1.5',
  respiratory_rate: 'M3 10a7 7 0 1 0 14 0a7 7 0 1 0-14 0M10 6v4l3 2',
  pocc_time_product: PART.dip + 'M7 6v4.5M10 6v8M13 6v4.5',
  detect_extreme_time_products: 'M4 17v-5M8 17v-6M12 17V3M16 17v-4.5M2 7.5h16',
  detect_local_high_aub: 'M2 7h12M3 7c2 8 7 8 9 0M16.5 3v7M16.5 13.5v1',
  evaluate_bell_curve_error: 'M2 16h16M2 15.5c4 0 5-11 8-11s4 11 8 11',
  evaluate_event_timing: 'M2 6h16M2 14h16M6 3v6M13 3v6M6.5 11v6M13 11v6',
  evaluate_respiratory_rates: 'M2 15a8 8 0 0 1 16 0zM10 15l-3.5-5.5M10 15l3.5-5.5',
  interpeak_dist:
    'M2 17l3-10 3 10M12 17l3-10 3 10M5 3h10M6.5 1.5L5 3l1.5 1.5M13.5 1.5L15 3l-1.5 1.5',
  percentage_under_baseline:
    'M3 6a2 2 0 1 0 4 0a2 2 0 1 0-4 0M13 14a2 2 0 1 0 4 0a2 2 0 1 0-4 0M16 4L4 16',
  remove_invalid_breaths: 'M2 16c2-11 6-11 8 0M12.5 6l5 5M17.5 6l-5 5',
  snr_pseudo:
    'M2 8c2-5 4-5 6 0s4 5 6 0 3-5 4-3M2 15l1.5-1 1.5 1 1.5-1 1.5 1 1.5-1 1.5 1 1.5-1 1.5 1 1.5-1 1.5 1',
  detect_non_consecutive_manoeuvres: 'M2 15h16M4 15V8M8 15V8M16 15V8M10.5 8.5l3 3M13.5 8.5l-3 3',
  pocc_quality: 'M2 4h3c1.5 0 2 10 4 10s1.5-5 3-7M12 14l2 2 4-5',
  interval_cv: 'M3 6v8M8 6v8M16 6v8M3 10h13M8 3h8',
  sync_raw: 'M2 7h11M7 13h11M13 4v6M7 10v6',
  apply_estimated_offset: 'M2 6h11M10 3l3 3-3 3M7 14h11M7 11v6',
  estimate_offset: 'M2 8h16v5H2zM5 8v2M8 8v3M11 8v2M14 8v3',
  json_file:
    'M7 3c-2 0-2 1-2 3s-1 4-2 4c1 0 2 2 2 4s0 3 2 3M13 3c2 0 2 1 2 3s1 4 2 4c-1 0-2 2-2 4s0 3-2 3',
  rotarc_result: PART.doc + 'M8 15v-3M10.5 15V9M13 15v-5',
  scalar_file: PART.doc + 'M9 9.5l2-1.5V15',
  session_summary: 'M2 5h6l2 2h8v10H2zM6 11h8M6 14h5',
};

/** The icon path of a step: its own icon, else the icon of its category. */
export function stepIconPath(operationId: string, category: string | null | undefined): string {
  const shortName = operationId.slice(operationId.indexOf('.') + 1);
  return STEP_ICONS[shortName] ?? CATEGORY_ICONS[category ?? 'other'] ?? CATEGORY_ICONS.other ?? '';
}

/** The icon path of a step category. */
export function categoryIconPath(category: string): string {
  return CATEGORY_ICONS[category] ?? CATEGORY_ICONS.other ?? '';
}
