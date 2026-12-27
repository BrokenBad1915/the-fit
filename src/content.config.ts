import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { SLUGS } from './lib/stories';

/** One file is one observation: something that happened, and how sure of myself I was. */
const entries = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/entries' }),
  schema: z.object({
    title: z.string(),
    label: z.string(),
    date: z.coerce.date(),
    period: z.string(),
    kind: z.enum(['work', 'project', 'failure', 'study']),
    confidence: z.number().min(0).max(1),
    /** The hands-on page that goes with it, if there is one. */
    story: z.enum(SLUGS).optional(),
  }),
});

/** The learning log. Files starting with an underscore are ignored. */
const log = defineCollection({
  loader: glob({ pattern: '**/[^_]*.md', base: './src/content/log' }),
  schema: z.object({
    title: z.string(),
    /** Any field at all. A new name gets its own curve on the page. */
    field: z.string(),
    date: z.coerce.date(),
    confidence: z.number().min(0).max(1),
  }),
});

export const collections = { entries, log };
