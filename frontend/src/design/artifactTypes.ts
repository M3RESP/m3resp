// Data types of the step inputs and outputs: the colour family of each type,
// and the rule that tells whether an output fits an input.

import type { ArtifactTypeRules } from '../api/generated';

/** Colour families of the data types. A port and its link use the family colour. */
export type TypeFamily = 'signal' | 'index' | 'mask' | 'result' | 'plumbing';

const FAMILY_OF_TYPE: Record<string, TypeFamily> = {
  // continuous signals and containers of signals
  signal: 'signal',
  signal_array: 'signal',
  signal_list: 'signal',
  eit_pixel_signal: 'signal',
  eit_impedance_waveform: 'signal',
  emg_recording: 'signal',
  emg_processed_bundle: 'signal',
  ventilator_recording: 'signal',
  ventilator_channel_bundle: 'signal',
  recording_list: 'signal',
  boolean_array: 'signal',
  // detected events and breaths, indices, detectors, quality flags
  breaths: 'index',
  breath_event_list: 'index',
  event_list: 'index',
  interval_data: 'index',
  pixel_breaths: 'index',
  index_array: 'index',
  onoff_result: 'index',
  eit_breath_detector: 'index',
  eit_rate_detector: 'index',
  quality_flag: 'index',
  quality_flag_list: 'index',
  // regions of the EIT image
  pixel_mask: 'mask',
  // numbers and results
  array: 'result',
  count: 'result',
  scalar_metric: 'result',
  boolean_metric: 'result',
  parameter_result: 'result',
  parameter_result_list: 'result',
  diagnostic_summary: 'result',
  eit_slice_summary: 'result',
  emg_slice_summary: 'result',
  ventilator_slice_summary: 'result',
  // session, paths and settings: they carry no measured data
  m3session: 'plumbing',
  sync_summary: 'plumbing',
  mapping: 'plumbing',
  file_path: 'plumbing',
  directory_path: 'plumbing',
  spec_experiment_config: 'plumbing',
  spec_outputs_config: 'plumbing',
};

/** The colour family of a data type; an unknown type counts as plumbing. */
export function typeFamily(type: string): TypeFamily {
  return FAMILY_OF_TYPE[type] ?? 'plumbing';
}

/** The CSS colour of a data type. */
export function typeColor(type: string): string {
  const family = typeFamily(type);
  return family === 'plumbing' ? 'var(--generic)' : `var(--type-${family})`;
}

/**
 * True when an output of type `output` can be linked to an input of type
 * `input`: the types are the same, one of them takes any data, or the input
 * is a group type that takes the output type.
 */
export function typeFits(output: string, input: string, rules: ArtifactTypeRules): boolean {
  if (output === input || output === rules.any_type || input === rules.any_type) {
    return true;
  }
  return rules.accepted[input]?.includes(output) ?? false;
}
