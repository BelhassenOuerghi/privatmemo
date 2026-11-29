/**
 * Whether the sentence model can read a text.
 *
 * Its vocabulary is English, written in Latin letters. Text in another script reaches it as
 * a row of unknown tokens, and then unrelated sentences look alike: in the calibration, every
 * unrelated pair in Russian, Arabic and Japanese passed the recall gate (section 4 of
 * `calibration/REPORT.md`). Such text is matched by words instead.
 *
 * The rule counts words, so a name or a place in another script inside an English sentence
 * ("I live in 東京") does not disqualify it: the model sees one unknown word among known ones.
 * The share of two thirds is a judgement, not a measured value.
 *
 * It looks at the script, not the language. German or French passes, and is recalled poorly
 * rather than wrongly, because stored statements are kept in English and nothing unrelated
 * passed against English memories.
 */
export function readableByModel(text: string): boolean {
  // A word is a run of letters, with apostrophes and hyphens allowed inside it.
  const words = text.match(/[\p{L}\p{M}]+(?:['’-][\p{L}\p{M}]+)*/gu) ?? [];
  // Numbers, punctuation or emoji alone give the model nothing to work with.
  if (words.length === 0) return false;
  const latin = words.filter((word) => /^[\p{Script=Latin}\p{M}'’-]+$/u.test(word)).length;
  return latin / words.length >= 2 / 3;
}
