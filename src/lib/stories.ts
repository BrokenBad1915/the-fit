/** Entries you can take apart yourself. The slug is the page under /work/. */
export const STORIES = {
  hurricane: 'Run the damage detector in your browser',
  prompts: 'See how many reviews it takes to pick a winner',
  perfect: 'Break the labels the way we did',
  bigger: 'Compare the two training runs',
  baskets: 'Find patterns in random baskets',
} as const;

export type Story = keyof typeof STORIES;
export const SLUGS = Object.keys(STORIES) as [Story, ...Story[]];
