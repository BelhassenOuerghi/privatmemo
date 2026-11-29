/**
 * Whether the sentence model can read a text.
 *
 * Its vocabulary is English, written in Latin letters. Text in another script reaches it as
 * a row of unknown tokens, and then unrelated sentences look alike: in the calibration, every
 * unrelated pair in Russian, Arabic and Japanese passed the recall gate (section 4 of
 * `calibration/REPORT.md`). Such text is matched by words instead, which works in any script.
 *
 * This looks at the script, not the language. German or French passes, and is recalled
 * poorly rather than wrongly, because stored statements are kept in English and nothing
 * unrelated passed against English memories.
 */
export function readableByModel(text: string): boolean {
  const letters = text.match(/\p{L}/gu) ?? [];
  // Numbers, punctuation or emoji alone give the model nothing to work with.
  if (letters.length === 0) return false;
  const latin = letters.filter((letter) => /\p{Script=Latin}/u.test(letter)).length;
  // A name or a word in another script inside an English sentence does not disqualify it.
  return latin / letters.length >= 0.9;
}
