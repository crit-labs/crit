# damp

A learned gate a pass damps what a loop's pass changes: the row after it is the row before it and a share of the difference.

## How it works

With `x` the row a pass starts from and `y` the row its last layer leaves, the row after the pass is

    x + share * (y - x),   share = sigmoid(w . x / rms(x) + b)

a number a token, by the pass's own `w` and `b`. Every pass of the span is damped, the first included.

## Use it

A layout names it as its `loop`'s `block` (`damp`); the model plugin mounts [code/damp.py](code/damp.py) as its
source `damp`. Its key `gates` is the gates' tensor prefix under the decoder's
(`loop_damp_gates.`), a pass's at `<gates><pass>.weight` and `.bias`. What it reads is in [entry.json](entry.json) (`reads`).
