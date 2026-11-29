# @privatmemo/core

The PrivatMemo memory engine. Pure TypeScript with no DOM and no network access, so it runs the same in the browser, in a Worker and in tests.

## What is in it

| Module            | What it does                                                                                          |
| ----------------- | ----------------------------------------------------------------------------------------------------- |
| `types.ts`        | `Memory`, `MemoryCandidate`, `Persona` and chat message types                                         |
| `extract.ts`      | Rule-based extraction of memories from a user message, and the `salience` gate                        |
| `llmExtract.ts`   | The prompt for LLM-based extraction, and tolerant parsing of the model's JSON answer                  |
| `embed.ts`        | The `Embedder` interface and `HashingEmbedder`, a lexical embedder that needs no model download       |
| `scoring.ts`      | Cosine similarity, recency, retention ("is this memory fading?") and the combined score               |
| `retrieve.ts`     | Ranks memories for a query by relevance, recency and importance                                       |
| `reconcile.ts`    | Merges new candidates into what is known: reinforce repeats, replace contradictions, keep the old one |
| `prompt.ts`       | Builds the messages sent to the model, with a per-part token breakdown for the Memory Inspector       |
| `exportFormat.ts` | The versioned export file: creation and validation                                                    |
| `sse.ts`          | The streaming protocol shared by the browser, the API and model providers                             |
| `demo.ts`         | Scripted replies for when no model is reachable                                                       |
| `personas.ts`     | The starter companions                                                                                |

## How a memory is scored for recall

```
score = 0.5 × relevance + 0.2 × recency + 0.3 × importance
```

- **Relevance** is the cosine similarity between the message and the memory. Below a threshold the memory is not eligible at all, however recent or important it is.
- **Recency** halves every 30 days since the memory was learned or last recalled.
- **Importance** is set when the memory is extracted.

The weights are hand-set. Learning them from data is on the roadmap, and until then they are a documented baseline, not a tuned result.

## Known limits

- The rule-based extractor covers common English first-person phrasings only, and it is cautious by design: when a sentence is ambiguous (an idiom, a condition, small talk) it keeps nothing, because a wrong memory is worse than a missing one. Slots such as name, location and employer are only filled from a named value. It is the fallback and the baseline; the LLM extractor is the main path when a model is available.
- `HashingEmbedder` matches words and spelling, not meaning: "physician" and "doctor" are unrelated to it. A neural sentence embedder that runs in the browser is a separate piece of work.
