-- Answers to the access form, one row per pass.
--
-- The pass itself is never stored: only a SHA-256 hash of it, so a copy of this table cannot be used to
-- send messages. Rows are deleted by a daily scheduled job once `created_at` is more than 365 days old,
-- or at once when the visitor deletes them from the app.
CREATE TABLE access (
  pass_hash TEXT PRIMARY KEY,
  email TEXT NOT NULL,
  heard_from TEXT NOT NULL,
  wants_to_test TEXT NOT NULL,
  -- ISO time of the form, in UTC.
  created_at TEXT NOT NULL,
  -- The UTC day the two counts below belong to. A new day starts them again from zero.
  day TEXT NOT NULL,
  -- Replies served to this pass on `day`.
  replies INTEGER NOT NULL DEFAULT 0,
  -- Memory extractions served on `day`. Each reply allows one.
  extractions INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

CREATE INDEX access_created_at ON access (created_at);
