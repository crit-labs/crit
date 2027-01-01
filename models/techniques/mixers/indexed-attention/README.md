# indexed-attention

Block-sparse attention: an indexer scores the complete blocks of positions before a token and the token reads its best ones within a budget, and its own block.

## How it works

Block-sparse softmax attention: an indexer picks the KV blocks each token reads.

The sequence's positions lie in blocks of `block` positions from position 0. A token at position p reads the
complete blocks an indexer picks for it, up to budget / block of them, and the block it lies in (its tail), so a
token with no more complete blocks than that reads every position up to its own: plain causal attention below
the budget. The indexer projects each token's row to index queries (several heads) and one raw index key; a
complete block's key is the mean of its positions' raw keys, normed and rotated at the block's first position; a
token scores a block by the sum over its index heads of relu(query . key) / sqrt(dim), queries normed and rotated
at the token's position, and keeps its highest-scoring blocks (crit's canonical choice: ties to the lower block).

Keys: the layers keep one pool of keys only (`pools`), which follows a sequence exactly as its KV does, through steps,
rounds, forks and truncations: a block's key is rewritten whenever its last position is computed again. What a row of
it is depends on where the model can resume a sequence:

- A model with recurrent layers (Qwen4) resumes only where its states stand. There the pool holds a row a block, its
  key (the kv_cache plugin's `kv:stride`), and the raw keys of the last `block` - 1 positions are a convolution window
  of the recurrence slot's, which steps, rounds, forks and kept places carry as they carry the layers' states. A
  block's mean is the causal convolution of `block` taps of 1 / `block` at its last position, in one launch. The
  blocks are of 2 to 8 positions, as the convolutions' taps are. The draft layer keeps a row a position.
- Another model resumes a sequence at any position, inside a block too, and the raw keys before it must still be there.
  The pool holds a row a position: its raw key, and at a block's last position, once the block is complete, the
  block's key in its place (the raw key of a block's last position is read by nothing else).

With a row a position the mean is the norms'
`stream_sum` of the block's raw keys (the earlier ones read back from the pool); on crit's kernel sparse-indexer,
where the pool holds the keys as written and the norms plugin's `stream_sum` is the kernel core's, `pooled_keys`
gives its bits in one launch, the earlier keys read in place (no gather and no concatenation before the sum). A
token's block list (its picks, then its own block where that one is not complete) comes from the kernel's select
itself where its package names the call in `OWN_BLOCK` (own=), else from its own_block after it.

Selection runs on crit's kernel sparse-indexer where it loads and takes the indexer's shape (the keys read in
place through their slots), else in torch a token at a time, so a token's blocks never depend on the tokens
beside it. A prompt step's tokens are scored in groups whose scores fit `score_bytes` (a token's scores are one
FP32 a block, and the choice works on a wider copy of them: a 4,096-token step over 50,000 blocks would hold
gigabytes at once), which changes no choice: each token's is its own. A captured prompt chunk (Core's prompt
graphs) plans its blocks on the device at the bucket's shapes, from the page table its pool staged, and scores
every block the pool can hold with the kernel (a token's blocks are the ones before it, as in a step), so its
launches are the same whatever the chunk's place in its sequence; without the kernel the model runs its chunks
eager (`captures_prompts`). The attention plugin may read the blocks neighbouring prompt tokens list once for all
of them (`shares_prompt_blocks`: attention-state's device form, where the engine asks its prompt rows no more than
`repeatable`); a prompt row's sums then follow the lists beside it, and `exactness()` says `repeatable`. Where no sequence the engine serves can pass the budget (its KV pool holds no more blocks) the block is
its base: no index keys, no block lists. Otherwise every token's attention reads a block list, below the budget
too, so a row's arithmetic is one whatever shares its step. Config keys (the spec's `config` renames them):
indexer_n_heads, indexer_kv_heads (1), indexer_head_dim, indexer_budget, indexer_compress_ratio; the spec's
`indexer` is the indexer's tensor prefix under the attention's (indexer.).

A technique over this one may set `keeps_own`: a token then always reads its own block, also where the token completes
it, and scores the blocks before it alone.

## Use it

A layout names it as a mixer, an FFN or a `before` block (`indexed-attention`); the model plugin mounts [code/indexed_attention.py](code/indexed_attention.py) as its source `indexed_attention`, beside the sources it imports (attention). What it reads is in [entry.json](entry.json) (`reads`): the tensors after the block's prefix and the config keys, as its code names them.
