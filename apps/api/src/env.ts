import type { Quota } from './quota';

/** Bindings and variables available to the Worker. Secrets are set with `wrangler secret put`. */
export interface Env {
  ASSETS: Fetcher;
  QUOTA: DurableObjectNamespace<Quota>;

  /** Provider credentials (secrets). A provider is used only when its key and its model are both set. */
  GROQ_API_KEY?: string;
  CLOUDFLARE_ACCOUNT_ID?: string;
  CLOUDFLARE_AI_TOKEN?: string;
  OPENROUTER_API_KEY?: string;

  /** Model ids (plain variables). Kept in configuration because providers rename and retire models often. */
  GROQ_MODEL?: string;
  WORKERS_AI_MODEL?: string;
  OPENROUTER_MODEL?: string;

  /** Requests one visitor may make per UTC day, and the ceiling for all visitors together. */
  DAILY_LIMIT_PER_VISITOR?: string;
  DAILY_LIMIT_TOTAL?: string;

  /** Mixed into the visitor hash so stored counters cannot be linked back to an IP address. */
  QUOTA_SALT?: string;
}
