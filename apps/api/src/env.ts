import type { AiBinding } from './providers';
import type { Quota } from './quota';

/** Bindings and variables available to the Worker. Secrets are set with `wrangler secret put`. */
export interface Env {
  ASSETS: Fetcher;
  QUOTA: DurableObjectNamespace<Quota>;

  /** Answers to the access form and the day's count of each pass. See `access.ts` and `migrations/`. */
  DB: D1Database;

  /** Workers AI, through the binding declared in `wrangler.jsonc`. It has no key. */
  AI?: AiBinding;

  /** Keys of the providers reached over HTTP (secrets). */
  GROQ_API_KEY?: string;
  OPENROUTER_API_KEY?: string;

  /**
   * Model ids (plain variables). Kept in configuration because providers rename and retire models often.
   * A provider is used only when there is a way to reach it and its model id is set.
   */
  GROQ_MODEL?: string;
  WORKERS_AI_MODEL?: string;
  OPENROUTER_MODEL?: string;

  /**
   * Requests one visitor may make per UTC day, and the ceiling for all visitors
   * together. Whole numbers; zero means "allow nothing".
   */
  DAILY_LIMIT_PER_VISITOR?: string;
  DAILY_LIMIT_TOTAL?: string;

  /** Messages one access pass allows per UTC day. A whole number; zero stops new replies. */
  DAILY_MESSAGES_PER_PASS?: string;
  /** Access forms one network may send per UTC day (5 unless set). */
  DAILY_FORMS_PER_NETWORK?: string;
}
