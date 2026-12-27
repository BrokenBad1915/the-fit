/** SVG paths for a fitted curve and its one-standard-deviation band. */
export function trace(
  xs: ArrayLike<number>,
  mean: ArrayLike<number>,
  sd: ArrayLike<number>,
  px: (x: number) => number,
  py: (y: number) => number,
): { line: string; band: string } {
  const upper: string[] = [];
  const lower: string[] = [];
  const middle: string[] = [];
  for (let i = 0; i < xs.length; i++) {
    const x = px(xs[i]!).toFixed(1);
    middle.push(`${x} ${py(mean[i]!).toFixed(1)}`);
    upper.push(`${x} ${py(mean[i]! + sd[i]!).toFixed(1)}`);
    lower.push(`${x} ${py(mean[i]! - sd[i]!).toFixed(1)}`);
  }
  return { line: `M${middle.join('L')}`, band: `M${upper.join('L')}L${lower.reverse().join('L')}Z` };
}
