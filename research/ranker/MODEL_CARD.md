# Model card: a learned ranker for conversation turns

## What it is

A linear ranker with four inputs and one weight each. For a question and one turn of a conversation, it adds up the turn's BM25 score, its similarity to the question by a sentence model (all-MiniLM-L6-v2) and by word hashing, and a recency term, each times its weight. Turns are ranked by the sum. The weights were fitted by logistic regression. They are in [`weights.json`](weights.json).

The three similarity scores are standardised within each question before they are weighted: the mean over the conversation's turns is subtracted and the result divided by the standard deviation. Recency is used as it is, between 0 and 1.

## What it is for

Research: finding out what weights data gives to the signals the app's memory engine combines by hand, and whether a learned combination beats the best single signal. See [`RESULTS.md`](RESULTS.md).

## What it is not for

- **It is not used by the app, and should not be dropped into it.** The app ranks short statements extracted from messages, each with an importance. This ranker was fitted on whole conversation turns, with no importance. Whether its weights carry over is an open question that needs data of the app's own kind.
- **Not for commercial use.** It was fitted on LoCoMo, which is licensed CC BY-NC 4.0.
- **Not for other languages.** The data is English, and the sentence model is an English model.

## Data

[LoCoMo](https://github.com/snap-research/locomo) (Maharana et al., 2024): ten long conversations between two people, with questions that each name the turns holding their answer. 1533 answerable questions were used for fitting and evaluation; the questions about things that did not happen were left out of fitting. The conversations were written by language models playing two characters and checked by people, so they are tidier than real chat.

## Evaluation

Leave one conversation out: each conversation is scored by a ranker fitted on the other nine. Five seeds for the sampling of turns that do not hold the answer. Intervals take the ten conversations as the units. The figures, the comparison with BM25 and with the app's hand-set weights, the contribution of each input, and two checks that should come out empty are in [`RESULTS.md`](RESULTS.md).

## Limits

- Ten conversations, from one dataset, of one style. The intervals say how much the result varies between these ten; they do not say how it would do on a different kind of conversation.
- The weights in `weights.json` are fitted on all ten conversations and are not themselves evaluated. The held-out results are the estimate of how they do.
- Recency gets no positive weight here. That is a fact about this dataset, where an answer is as likely to be in an old turn as in a recent one, and not a finding about what people want from a companion.
