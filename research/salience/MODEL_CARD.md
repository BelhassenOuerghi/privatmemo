# Model card: a classifier for what is worth remembering

**Non-commercial use only.** The weights were fitted on LoCoMo, which is licensed CC BY-NC 4.0. The MIT licence of this repository's code does not cover them.

**It is not used by the app.** On the data it was measured on, it is not shown to be a better gate than the hand-written score the app has, at the share of messages that score lets through. See below.

## What it is

A linear classifier with one weight per dimension of a sentence vector, 384 in all, and an intercept. For a piece of text it takes the vector that the app's sentence model gives (all-MiniLM-L6-v2 in its 8-bit quantised export, mean pooled and normalised), multiplies it with the weights and adds the intercept. The higher the result, the more likely the text holds something worth remembering. The weights were fitted by logistic regression. They are in [`weights.json`](weights.json), with a threshold above which a text passes.

## What it was for

The app sends a message to a model that extracts memories only if a hand-written score says it is worth sending, because that call is slow and counts against a daily quota. The classifier was trained to see whether it would be a better gate. It needs nothing the app does not already compute: the app makes the sentence vector for every message anyway.

## What it was fitted on

[LoCoMo](https://github.com/snap-research/locomo) (Maharana et al., 2024): ten long conversations between two characters, 5882 turns. The dataset comes with short statements about each speaker, written by a language model session by session, and each statement names the turn it was taken from. A turn that is cited counts as worth remembering; four in ten are.

That label is another extractor's choice, not the app's. The app's extractor needs a model provider to run.

## Evaluation

Leave one conversation out: each conversation is scored by a classifier fitted on the other nine. Intervals take the ten conversations as the units. [`RESULTS.md`](RESULTS.md) has the figures. In short:

- It ranks turns better than the app's hand-written score, by a margin that is established at the regularisation it was fitted with. With much stronger regularisation it is behind; the report has the table.
- It does not rank better than the length of a turn alone: a classifier that is given only the number of words does as well, because cited turns are longer. The vector does carry something the length does not, and a classifier on both ranks best.
- As a gate, at the share of turns the app's gate lets through, it is not shown to let more of the cited turns through, or fewer. Neither is any of the other classifiers that were tried.
- Set to let through fewer turns, it lets more of the cited ones through than the hand-written score can: established at three turns in ten, borderline at two, four and five in ten. The classifier on the vector and the length is ahead at all four. The hand-written score has eight values and cannot be set anywhere between one turn in nine and six in ten.

## Limits

- The labels come from statements a language model wrote about both sides of a chat between two characters. Whether they match what the app's extractor would keep from what a person tells a companion is not known.
- Ten conversations, from one dataset, of one style.
- It does better on conversations it has seen than on ones it has not. The held-out figures are the ones to go by.
- English only, as the sentence model and the data are.
- The weights in `weights.json` are fitted on all ten conversations and are not themselves evaluated.
