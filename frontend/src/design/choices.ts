// The entries of the lists that open on the canvas: the steps to add, the
// inputs that an output can go to, and the links of a step.

import type { ArtifactTypeRules, StepCapability } from '../api/generated';
import { typeColor, typeFits } from './artifactTypes';
import type { DataLink, StepNodeModel, StepPortModel } from './models';
import type { WorkflowEdit } from './edits';
import { MODALITY_LABELS, operationGroups, shortStepName, unavailableReason } from './palette';
import type { PickItem } from './PickList';

/** An entry with the change that it makes. */
export interface EditItem extends PickItem {
  edit: WorkflowEdit;
  /** What the change does, for the undo button. */
  change: string;
}

/** The first input of a step type that takes the data, or null. A required input comes first. */
export function inputFor(
  step: StepCapability,
  artifactType: string,
  rules: ArtifactTypeRules,
): string | null {
  const fitting = step.input_artifacts.filter(
    (input) => input.public && typeFits(artifactType, input.artifact_type, rules),
  );
  return (fitting.find((input) => input.required) ?? fitting[0])?.name ?? null;
}

/**
 * The steps that the user can add.
 *
 * @param steps All steps of M3Resp.
 * @param accepts Leaves out the steps for which it gives false.
 */
export function stepItems(
  steps: StepCapability[],
  accepts: (step: StepCapability) => boolean = () => true,
): PickItem[] {
  return operationGroups(steps.filter(accepts), '').flatMap((group) =>
    group.categories.flatMap((category) =>
      category.steps.map((step) => ({
        id: step.name,
        label: shortStepName(step.name),
        detail: unavailableReason(step) ?? step.summary,
        group: `${MODALITY_LABELS[group.modality]} · ${category.name.replaceAll('_', ' ')}`,
        search: `${step.name} ${step.summary} ${category.name}`,
      })),
    ),
  );
}

function linkItem(output: StepPortModel, input: StepPortModel, showOutput: boolean): EditItem {
  const present = input.linkedOutput();
  const details = [
    showOutput ? `gives ${output.artifactName}` : null,
    present === null ? null : `replaces the link from ${present.source}`,
  ].filter((text) => text !== null);
  const source = output.getStep().step.id;
  const target = input.getStep().step.id;
  return {
    id: `${output.artifactName}\u0000${target}\u0000${input.artifactName}`,
    label: `${target} · ${input.artifactName}`,
    detail: details.join(', '),
    color: typeColor(output.artifactType),
    edit: {
      kind: 'link',
      source,
      output: output.artifactName,
      target,
      input: input.artifactName,
    },
    change: `Link ${source} to ${target}`,
  };
}

/** The links that can go from the outputs to the inputs of the given steps. */
export function linkItems(outputs: StepPortModel[], targets: Iterable<StepNodeModel>): EditItem[] {
  const inputs = [...targets].flatMap((node) => node.portsOf('in'));
  return outputs.flatMap((output) =>
    inputs
      .filter((input) => output.refusalReason(input) === null && !output.givesTo(input))
      .map((input) => linkItem(output, input, outputs.length > 1)),
  );
}

/** Why an output that the user drops on a step makes no link. */
export function dropRefusal(
  output: StepPortModel,
  node: StepNodeModel,
  rules: ArtifactTypeRules,
): string {
  const name = node.step.id;
  const inputs = node.portsOf('in');
  if (inputs.some((input) => output.givesTo(input))) {
    return `${name} already takes ${output.artifactName} from ${output.getStep().step.id}.`;
  }
  const fitting = inputs.find((input) => typeFits(output.artifactType, input.artifactType, rules));
  return (
    (fitting === undefined ? null : output.refusalReason(fitting)) ??
    `${name} has no input that takes ${output.artifactName} (${output.artifactType}).`
  );
}

/** The change that takes a link away. */
export function unlinkItem(link: DataLink): EditItem {
  return {
    id: `${link.target}\u0000${link.input}`,
    label: `${link.source} → ${link.target}`,
    detail: `${link.output} to ${link.input}`,
    color: typeColor(link.artifactType),
    edit: { kind: 'unlink', target: link.target, input: link.input },
    change: `Remove the link to ${link.target}`,
  };
}

/** The links to and from a step. */
export function unlinkItems(node: StepNodeModel, links: readonly DataLink[]): EditItem[] {
  const { id } = node.step;
  return [
    ...links.filter((link) => link.target === id),
    ...links.filter((link) => link.source === id),
  ].map(unlinkItem);
}
