/**
 * Stand-in for the `cloudflare:workers` module, which only exists inside the
 * Workers runtime. With it, the Worker's own logic (routing, quota counting)
 * can be unit tested in Node against a fake storage object.
 */
export class DurableObject<Env = unknown> {
  protected ctx: unknown;
  protected env: Env;

  constructor(ctx: unknown, env: Env) {
    this.ctx = ctx;
    this.env = env;
  }
}
