/**
 * A stand-in for a D1 database, backed by Node's built-in SQLite and created from the real migration, so
 * the queries in `access.ts` run against a real SQL engine. Only what the Worker uses is implemented.
 */
import { DatabaseSync } from 'node:sqlite';
import accessSchema from '../../migrations/0001_access.sql?raw';

export function fakeD1() {
  const sqlite = new DatabaseSync(':memory:');
  sqlite.exec(accessSchema);

  const statement = (sql: string, values: unknown[] = []) => ({
    bind: (...bound: unknown[]) => statement(sql, bound),
    async first<T>(): Promise<T | null> {
      return (sqlite.prepare(sql).get(...values) as T | undefined) ?? null;
    },
    async run() {
      const { changes } = sqlite.prepare(sql).run(...values);
      return { success: true, meta: { changes: Number(changes) } };
    },
    async all<T>() {
      return { success: true, results: sqlite.prepare(sql).all(...values) as T[] };
    },
  });

  return { db: { prepare: (sql: string) => statement(sql) } as unknown as D1Database, sqlite };
}
