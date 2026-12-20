# normed-sandwich

A model technique of the [muse-glimmer-model](../../README.md) package ([a family's own pieces](../../../README.md#a-familys-own-pieces)):
the library's [sandwich](../../../../techniques/residuals/sandwich/README.md) residual (each block between two norms)
with three changes:

- the embedding rows pass an RMSNorm without a weight before layer 0;
- the norms after each block take their own epsilon (`post_eps`, the config key `post_norm_eps`);
- the final norm's weights are plain (offset 0) where the layer norms are zero-centred (`norm_offset` 1).

| File | What it holds |
| --- | --- |
| [entry.json](entry.json) | Its id, the residual it provides and what its code reads |
| [code/normed_sandwich.py](code/normed_sandwich.py) | The residual class and its registry (`RESIDUALS`) |
