/**
 * The part of Node's built-in SQLite that the database stand-in uses (`stubs/d1.ts`). The Worker's types
 * know nothing about Node, so it is declared here, as `raw.d.ts` does for `?raw` imports.
 */
declare module 'node:sqlite' {
  export interface StatementSync {
    run(...values: unknown[]): { changes: number | bigint; lastInsertRowid: number | bigint };
    get(...values: unknown[]): unknown;
    all(...values: unknown[]): unknown[];
  }
  export class DatabaseSync {
    constructor(location: string);
    exec(sql: string): void;
    prepare(sql: string): StatementSync;
  }
}
