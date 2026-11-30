# Model card: a learned ranker for conversation turns

**Non-commercial use only.** The weights were fitted on LoCoMo, which is licensed CC BY-NC 4.0. The MIT licence of this repository's code does not cover them.

## What it is

A linear ranker with four inputs and one weight each. For a question and one turn of a conversation, it adds up the turn's BM25 score, its similarity to the question by a sentence model (all-MiniLM-L6-v2) and by word hashing, and a recency term, each times its weight. Turns are ranked by the sum. The weights were fitted by logistic regression. They are in [`weights.json`](weights.json).

The three similarity scores are standardised within each question before they are weighted: the mean over the conversation's turns is subtracted and the result divided by the standard deviation. Recency is used as it is, between 0 and 1.

A turn is scored with the name of its speaker in front, as in "Ada: I joined a choir yesterday". The weights are for that presentation. Fitted on the bare text they come out differently; both are in the results.

## What it is for

Research: finding out what weights data gives to the signals the app's memory engine combines by hand, whether a combination beats the best single signal, and how much of that is the learning. See [`RESULTS.md`](RESULTS.md).

## What it is not for

- **It is not used by the app, and should not be dropped into it.** The app ranks short statements extracted from messages, each with an importance. This ranker was fitted on whole conversation turns, with no importance. Whether its weights carry over is an open question that needs data of the app's own kind.
- **Not for commercial use**, as said above.
- **Not for other languages.** The data is English, and the sentence model is an English model.

## Data

[LoCoMo](https://github.com/snap-research/locomo) (Maharana et al., 2024): ten long conversations between two people, with questions that each name the turns holding their answer. 1533 answerable questions were used for fitting and evaluation; the questions about things that did not happen were left out of fitting. The conversations were written by language models playing two characters and checked by people, so they are tidier than real chat.

## Evaluation

Leave one conversation out: each conversation is scored by a ranker fitted on the other nine. Five seeds for the sampling of turns that do not hold the answer. Intervals take the ten conversations as the units.

[`RESULTS.md`](RESULTS.md) has the figures. In short: the ranker finds more than BM25, the best single method, from the top 4 on. Most of that gain is already there when the standardised scores of BM25 and the sentence model are simply added, with nothing fitted; the learning adds a little at the top 10 and nothing at the top 4. On the bare text the gain over BM25 is about half and borderline.

## Limits

- **One choice behind these weights was made on this data.** The benchmark put the speaker's name in front of each turn after seeing its first results, and the features inherit that. The results report both presentations for that reason.
- Ten conversations, from one dataset, of one style. The intervals say how much the result varies between these ten; they do not say how it would do on a different kind of conversation.
- The weights in `weights.json` are fitted on all ten conversations and are not themselves evaluated. The held-out results are the estimate of how they do.
- Recency gets a small negative weight here, and the result hardly depends on it. That is a fact about this dataset, where a turn that holds an answer is slightly more often an old one, and not a finding about what people want from a companion.
