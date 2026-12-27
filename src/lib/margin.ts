/** 95% margins for accuracy measured on a limited number of examples. */

const Z = 1.959964;

/** Half-width of the interval around one accuracy. */
export function margin(accuracy: number, n: number): number {
  return Z * Math.sqrt((accuracy * (1 - accuracy)) / n);
}

/** Half-width of the interval around the gap between two accuracies. */
export function gapMargin(a: number, b: number, n: number): number {
  return Z * Math.sqrt((a * (1 - a) + b * (1 - b)) / n);
}

/** Examples needed before a gap this size stands clear of chance. */
export function examplesNeeded(a: number, b: number): number {
  return Math.ceil((Z ** 2 * (a * (1 - a) + b * (1 - b))) / (a - b) ** 2);
}
