"""The canvases a fixed text is scored in, for a model that writes a canvas of tokens together (a denoising model):
which tokens of the text such a canvas shows and which it replaces by noise, once for the engine that scores a text
(score path "denoise") and for the reference it is compared with, so both read the same canvases.

A score's targets, from its first one on, are cut into canvases of the model's canvas length. The sequence before a
canvas is read as a prompt is. The canvas holds the text's tokens with a fixed share of them replaced by tokens drawn
uniformly from the vocabulary, one pass denoises it (no conditioning on an earlier pass), and each target scores the
log-probability of the text's own token at its position. The last canvas is whole as every canvas a model decodes is:
its positions past the text hold noise. A position's draw is keyed by the position alone (crit_core.draws), so it does
not depend on the canvas length or on what else is scored.

schedule() reads when a reply's own canvases settle, from the checkpoint's generation_config.json: what an engine
denoises by, and what Eval checks its replies against."""

from crit_core.draws import USER, uniform

PATH = "denoise"       # the score path of these canvases
SHARE = 0.5            # the share of a canvas's tokens replaced by noise
PURPOSE = USER + 1     # the draws' purpose: stream 0 says whether a position is replaced, stream 1 by which token


# What a generation_config.json leaves unset (transformers' defaults): the most passes a canvas takes, the temperatures
# its last and first pass read their logits at, the passes before whose most likely tokens must be the settling one's,
# and the mean entropy (in nats, at the pass's temperature) the settling pass stays below.
SCHEDULE = {"max_denoising_steps": 48, "t_min": 0.4, "t_max": 0.8, "stability_threshold": 1,
            "confidence_threshold": 0.005}


def schedule(generation):
    """SCHEDULE with what the generation config `generation` (a dict) states laid over it."""
    return {key: type(default)(default if generation.get(key) is None else generation[key])
            for key, default in SCHEDULE.items()}


def temperature(rule, index):
    """The temperature of pass `index`, 1 to max_denoising_steps, of a schedule: t_max at the first, a step short of
    t_min at the last."""
    passes = rule["max_denoising_steps"]
    return rule["t_min"] + (rule["t_max"] - rule["t_min"]) * ((passes - index + 1) / passes)


def noised(ids, start, length, vocabulary, share=SHARE):
    """The canvas over positions start .. start + length of the text `ids`: its tokens, `share` of them and every
    position past the text replaced by uniform draws from 0 .. vocabulary."""
    return [ids[at] if at < len(ids) and uniform(0, at, 0, PURPOSE) >= share
            else int(uniform(0, at, 1, PURPOSE) * vocabulary) for at in range(start, start + length)]


def canvases(first_target, tokens, length):
    """[(start, targets)] of a score of a text of `tokens` tokens from first_target on: each canvas's first position
    and how many of its positions are targets."""
    return [(start, min(length, tokens - start)) for start in range(first_target, tokens, length)]
