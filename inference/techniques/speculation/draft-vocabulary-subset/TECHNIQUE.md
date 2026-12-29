# Drafting with part of the output head

Let the drafter score only the most frequent tokens, using those rows of the model's own output head, while verification
keeps the full vocabulary.

## The problem

A small drafter that shares the model's output head may spend most of its time there: a head has 100,000 to 250,000
rows, and each drafted token reads them all. Most text uses a fraction of them.

## When it helps

- The output head is a large part of the drafter's time, as in a one-layer drafter with the full head.
- The traffic is known, and a subset has been checked on it in all of its languages.

## When it does not

- Traffic in many languages, or unknown traffic: see the figures below.
- The drafter is dominated by something else, or drafting is already cheap next to verification.

## How it works

**Choose rows.** Count the tokens the model emits on a broad mix of prompts. Take the S most frequent, and always add
the special tokens it emits: end of turn, tool markers. Without counts, the lowest ids are a rough guess for
vocabularies built by merging, and they are weakest for languages that were merged late.

**Gather, don't convert.** Copy or index those rows with their stored bytes and scales. The drafter returns an index,
and `rows[index]` is the token. With rows in ascending order, ties go to the same token as with the full head.

**Why the text stays right.** Only the full model accepts tokens. If its choice is in the subset, a gathered row gives
the same logit as the full head. If not, the draft is simply wrong.

**Choose the size by measuring rounds.** Coverage misleads, because one miss ends the round. Compare tokens per
millisecond at several sizes, on prompts that were not used for counting.

**Adapt.** The subset can be chosen again between rounds from the tokens emitted lately, with the counts kept on the
GPU.

## Port it to your engine

The engine supplies the head's row format, token statistics, and a drafter that can use an index list or a copy of the
rows.

Preserve:

- verification over the full head;
- rows byte for byte, with unique ascending ids;
- held-out prompts in several languages as the judge, never a benchmark's own prompts.

Reference: [subset.py](code/subset.py) (plain Python: choosing, mapping, cost, `choose_size`),
[device_drafting.py](../hidden-state-drafters/code/device_drafting.py) (mapping draft ids to target ids on the GPU),
[test_device_rounds.py](../../../../tests/test_device_rounds.py).

## What was measured

One engine, with 98,304 of 248,320 rows chosen from mostly English output. The GPU, model and round times are not
recorded.

- Its benchmark score for decoding rose by 12%, but tokens per round on fresh prompts fell: Chinese 2.66 to 1.85,
  Japanese 2.60 to 2.02, Russian 2.66 to 1.90, German 2.68 to 2.45.
- The subset covered over 99% of the emitted tokens. Cutting it to 49,152 and 32,768 rows still lowered tokens per round
  on a long summary from 3.54 to 2.83 and 2.38, which cost more than the smaller head saved.
- In one engine, the lowest quarter of the ids took German from 2.33 to 1.87 tokens per round.

## Sources

- [VocabTrim: Vocabulary Pruning for Efficient Speculative Decoding in LLMs](https://arxiv.org/abs/2506.22694): drafting
  over a reduced vocabulary.
- crit's own work: choosing the size by measured rounds and choosing the rows again while running.
