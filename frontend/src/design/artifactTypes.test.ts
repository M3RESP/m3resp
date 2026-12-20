import { describe, expect, it } from 'vitest';

import { RULES } from '../test/workflow';
import { typeColor, typeFamily, typeFits } from './artifactTypes';

describe('typeFamily and typeColor', () => {
  it('give each known type its family colour', () => {
    expect(typeFamily('eit_pixel_signal')).toBe('signal');
    expect(typeFamily('breaths')).toBe('index');
    expect(typeFamily('pixel_mask')).toBe('mask');
    expect(typeFamily('scalar_metric')).toBe('result');
    expect(typeColor('eit_pixel_signal')).toBe('var(--type-signal)');
    expect(typeColor('interval_data')).toBe('var(--type-index)');
  });

  it('show the session, settings and unknown types in the grey colour', () => {
    expect(typeFamily('m3session')).toBe('plumbing');
    expect(typeFamily('a_new_type')).toBe('plumbing');
    expect(typeColor('m3session')).toBe('var(--generic)');
    expect(typeColor('a_new_type')).toBe('var(--generic)');
  });
});

describe('typeFits', () => {
  it('accepts the same type and the "any" type on either side', () => {
    expect(typeFits('breaths', 'breaths', RULES)).toBe(true);
    expect(typeFits('any', 'breaths', RULES)).toBe(true);
    expect(typeFits('breaths', 'any', RULES)).toBe(true);
  });

  it('accepts a type that a group input takes', () => {
    expect(typeFits('eit_pixel_signal', 'signal', RULES)).toBe(true);
    expect(typeFits('interval_data', 'breaths', RULES)).toBe(true);
  });

  it('refuses a type that does not fit', () => {
    expect(typeFits('eit_pixel_signal', 'breaths', RULES)).toBe(false);
    // A group input takes its members, but a member input does not take the group.
    expect(typeFits('signal', 'eit_pixel_signal', RULES)).toBe(false);
    expect(typeFits('pixel_mask', 'scalar_metric', RULES)).toBe(false);
  });
});
