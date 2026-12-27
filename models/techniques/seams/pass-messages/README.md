# pass-messages

Later passes of a loop start again from the rows before it, and their layers take messages of the pass before, each joined to a layer's inputs by a learned gate.

## How it works

The seam of a loop whose later passes start again from the row and the summaries before the span. Each of their layers
takes messages from the pass before: one attention over that pass's own summaries and last row (the residual's `mix`) by
four learned queries a layer (the query, key, value and FFN messages), each joined to its input by a gate,

    gate(x, m) = (1 - tanh(forget(g))) * x + tanh(gain(g)) * m,   g = down([rms(x), rms(m)])

It runs over [block-attention](../../residuals/block-attention/README.md), whose blocks the span starts and ends with.
Each pass of a looped layer is a layer application of its own, with its own KV and convolution windows
([loop.py](../../../core/model-template/code/loop.py)).

## Use it

A layout names it as its `loop`'s `block` (`pass-messages`); the model plugin mounts
[code/pass_messages.py](code/pass_messages.py) as its source `pass_messages`. What it reads is in
[entry.json](entry.json) (`reads`).
