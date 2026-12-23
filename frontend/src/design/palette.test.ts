import { describe, expect, it } from 'vitest';

import { artifact, capability, capabilityMap, CAPABILITIES, smallGraph } from '../test/workflow';
import { availableData, modalityOf, operationGroups, unavailableReason } from './palette';

describe('operationGroups', () => {
  const steps = [
    ...CAPABILITIES,
    { ...capability('emg.load', [], []), category: 'loading' },
    { ...capability('sync.raw_modalities', [], []), modality: null, category: 'synchronization' },
    { ...capability('eit.old_filter', [], []), capability: 'deprecated' as const },
  ];

  it('groups the steps by modality, then by category in the order of the analysis', () => {
    const groups = operationGroups(steps, '');

    expect(groups.map((group) => group.modality)).toEqual(['eit', 'emg', 'general']);
    expect(groups[0]?.count).toBe(3);
    expect(groups[0]?.categories.map((category) => category.name)).toEqual(['preprocessing']);
    expect(groups[2]?.categories[0]?.steps.map((step) => step.name)).toEqual([
      'sync.raw_modalities',
    ]);
  });

  it('leaves out replaced steps', () => {
    const names = operationGroups(steps, '').flatMap((group) =>
      group.categories.flatMap((category) => category.steps.map((step) => step.name)),
    );
    expect(names).not.toContain('eit.old_filter');
  });

  it('finds steps by name, summary and category, without case', () => {
    expect(operationGroups(steps, 'MDN')[0]?.categories[0]?.steps.map((s) => s.name)).toEqual([
      'eit.mdn_filter',
    ]);
    expect(operationGroups(steps, 'summary of emg').map((group) => group.modality)).toEqual([
      'emg',
    ]);
    expect(operationGroups(steps, 'synchron').map((group) => group.modality)).toEqual(['general']);
    expect(operationGroups(steps, 'no such step')).toEqual([]);
  });
});

describe('modalityOf and unavailableReason', () => {
  it('puts a step of all modalities under general', () => {
    expect(modalityOf('ventilator')).toBe('ventilator');
    expect(modalityOf(null)).toBe('general');
    expect(modalityOf('other')).toBe('general');
  });

  it('names the missing packages', () => {
    const step = capability('eit.load', [], []);
    expect(unavailableReason(step)).toBeNull();
    expect(
      unavailableReason({
        ...step,
        capability: 'missing_optional_dependency',
        optional_packages: ['eitprocessing'],
      }),
    ).toBe('Needs the Python package eitprocessing, not installed.');
    expect(
      unavailableReason({
        ...step,
        capability: 'missing_optional_dependency',
        optional_packages: ['a', 'b'],
      }),
    ).toBe('Needs the Python packages a, b, not installed.');
  });
});

describe('availableData', () => {
  it('lists the results of each step in run order, with the names of the workflow', () => {
    const graph = smallGraph();
    const filter = graph.nodes[1];
    if (filter !== undefined) {
      filter.outputs = { filtered_eit: 'clean_eit' };
    }

    const groups = availableData(graph, capabilityMap(), '');

    expect(groups).toHaveLength(1);
    expect(groups[0]?.count).toBe(3);
    expect(groups[0]?.steps.map((step) => [step.id, step.items.map((item) => item.name)])).toEqual([
      ['load', ['raw_eit']],
      ['filter', ['clean_eit']],
      ['breaths', ['breath_intervals']],
    ]);
  });

  it('leaves out session data and temporary objects', () => {
    const steps = capabilityMap();
    steps.set(
      'eit.load',
      capability(
        'eit.load',
        [],
        [
          artifact('raw_eit', 'eit_pixel_signal'),
          artifact('session_out', 'm3session'),
          artifact('adapter_object', 'any', { compatibility_only: true }),
        ],
      ),
    );

    const names = availableData(smallGraph(), steps, '').flatMap((group) =>
      group.steps.flatMap((step) => step.items.map((item) => item.name)),
    );
    expect(names).toEqual(['raw_eit', 'filtered_eit', 'breath_intervals']);
  });

  it('finds data by name, type and step', () => {
    const find = (query: string) =>
      availableData(smallGraph(), capabilityMap(), query).flatMap((group) =>
        group.steps.flatMap((step) => step.items.map((item) => item.name)),
      );

    expect(find('FILTERED')).toEqual(['filtered_eit']);
    expect(find('interval_data')).toEqual(['breath_intervals']);
    expect(find('load')).toEqual(['raw_eit']);
  });
});
