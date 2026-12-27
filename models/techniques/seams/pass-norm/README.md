# pass-norm

The decoder's final norm between the passes of a loop: a pass reads the row the pass before would have given the head.

## How it works

Between two passes of a loop the running row becomes `x = norm(x)`, by the residual's final norm: the weight the head's
row is normed with. The last pass's row takes it where every decoder does, ahead of the head.

## Use it

A layout names it as its `loop`'s `block` (`pass-norm`); the model plugin mounts [code/pass_norm.py](code/pass_norm.py) as its
source `pass_norm`. Its key `unless` names the config key that switches the norm off where it
is true. What it reads is in [entry.json](entry.json) (`reads`).
