"""Vocabulary shortlists of the output head: a fixed set of the vocabulary's rows a head scores instead of all of
them, the rest at -inf.

Every decode step reads the whole output head (vocabulary x hidden), the largest single matrix of a small or MoE
model's step, while nearly all tokens a model emits come from a small share of its vocabulary (FR-Spec: the most
frequent 16K to 32K tokens of a 128K to 250K vocabulary cover most of a generic corpus). A shortlist is those rows
gathered once at load into a matrix of their own, in the head's encoding, which the projections slot multiplies like
any other: the step reads S / V of the head's bytes, and the logits of the other tokens are -inf.

Two heads take one (model-template's options, docs in its README):

    draft_vocab  the draft steps' head (an MTP layer's, a drafter technique's that predicts through the target's head):
                 the target still verifies every draft over its full head, so no published token changes; a draft
                 outside the shortlist is a draft the target rejects, which costs acceptance only.
    head_vocab   the target's own head for the tokens it emits (decode, verify, sampling): a token outside the
                 shortlist can no longer be emitted, so only an engine whose exactness setting is relaxed takes it.

Which rows. The `size` most frequent ids of a token-count file (`vocab_counts`: counts by id, counted from a broad
multilingual, multi-domain corpus unrelated to any benchmark, this module's count_tokens, run as `python shortlist.py MODEL OUT.json TEXT...`), lower ids first on a
tie; without counts the lowest ids, which approximate frequency in a merge-ordered (BPE) vocabulary. The special tokens
(the tokenizer's special added tokens and the configs' end-of-sequence ids) are always in, so stops and turn markers
are always scored. The size is rounded up to a multiple of 128 (the head kernels' row tiles), at most the vocabulary.
"""
import json
import sys
from pathlib import Path

ROWS_MULTIPLE = 128   # a shortlist's rows: whole row tiles of the head kernels


def read_counts(path, vocabulary):
    """Counts by id of a token-count file: a JSON list (count of id i at i), an object {id: count} or one with
    "counts" holding either; ids outside the vocabulary are dropped."""
    found = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(found, dict) and "counts" in found:
        found = found["counts"]
    if isinstance(found, list):
        pairs = enumerate(found)
    elif isinstance(found, dict):
        pairs = ((int(k), v) for k, v in found.items())
    else:
        raise ValueError(f"vocab_counts {path}: a JSON list of counts by id or an object {{id: count}}")
    counts = {}
    for token, count in pairs:
        if not isinstance(count, (int, float)) or count < 0:
            raise ValueError(f"vocab_counts {path}: id {token}'s count {count!r} is no count")
        if 0 <= token < vocabulary and count:
            counts[token] = counts.get(token, 0) + count
    return counts


def special_ids(folder, config=None):
    """The ids a shortlist always keeps: the tokenizer's special added tokens (tokenizer.json's added_tokens,
    tokenizer_config.json's added_tokens_decoder) and the end-of-sequence ids of the config and generation config."""
    ids = set()
    folder = Path(folder) if folder else None

    def read(name):
        if folder is None or not (folder / name).is_file():
            return {}
        try:
            return json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def eos(found):
        value = (found or {}).get("eos_token_id")
        for v in (value if isinstance(value, list) else [value]):
            if isinstance(v, int) and v >= 0:
                ids.add(v)

    for entry in read("tokenizer.json").get("added_tokens") or []:
        if entry.get("special") and isinstance(entry.get("id"), int):
            ids.add(entry["id"])
    for key, entry in (read("tokenizer_config.json").get("added_tokens_decoder") or {}).items():
        if isinstance(entry, dict) and entry.get("special") and str(key).isdigit():
            ids.add(int(key))
    eos(config)
    eos((config or {}).get("text_config"))
    eos(read("generation_config.json"))
    return ids


def shortlist_rows(vocabulary, size, counts=None, required=()):
    """The shortlist's ids, ascending: `size` rounded up to a multiple of ROWS_MULTIPLE (at most the vocabulary), the
    required ids first, then the most counted (lower ids first on a tie), then the lowest ids."""
    if size < 1:
        raise ValueError(f"a shortlist has at least one row, not {size}")
    size = min(-(-size // ROWS_MULTIPLE) * ROWS_MULTIPLE, vocabulary)
    required = sorted({int(t) for t in required if 0 <= int(t) < vocabulary})
    if len(required) > size:
        raise ValueError(f"a shortlist of {size} rows cannot hold the {len(required)} special tokens")
    chosen = set(required)
    ranked = sorted((counts or {}).items(), key=lambda kv: (-kv[1], kv[0]))
    for token, _ in ranked:
        if len(chosen) >= size:
            break
        chosen.add(token)
    token = 0
    while len(chosen) < size:
        chosen.add(token)
        token += 1
    return sorted(chosen)


def gatherable(fmt, tensors, rows):
    """The row-shaped tensors of a stored matrix of `rows` rows, which a row gather takes, or None where its format
    groups rows (FP8 in blocks) and the gather must read its values first."""
    if fmt == "fp8:block":
        return None
    return {k for k, v in tensors.items() if getattr(v, "dim", lambda: 0)() and v.shape[0] == rows}


class Shortlist:
    """A head's shortlist on the device: `ids` (int64, ascending) and `matrix`, the head's rows of those ids as the
    projections slot loaded them. logits(rows, h, groups) gives FP32 logits over the whole vocabulary, -inf off it."""

    def __init__(self, torch, ids, matrix, vocabulary, device):
        self.torch, self.vocabulary, self.matrix = torch, int(vocabulary), matrix
        self.ids = torch.tensor(list(ids), dtype=torch.int64, device=device)
        self.size = int(self.ids.numel())

    def scatter(self, part):
        """[n][S] logits of the shortlist's rows as [n][vocabulary] FP32 logits, -inf off the shortlist."""
        out = self.torch.full((part.shape[0], self.vocabulary), float("-inf"), dtype=self.torch.float32,
                              device=part.device)
        out.index_copy_(1, self.ids, part[:, :self.size].float())
        return out

    def facts(self, source, stored_rows):
        return {"rows": self.size, "of": int(stored_rows), "share": round(self.size / max(stored_rows, 1), 4),
                "source": source}


def count_tokens(model, files, chunk=1 << 20):
    """Counts by id (a list, one count an id of the tokenizer's vocabulary) of the text files `files` tokenized with
    the model folder's tokenizer.json (the `tokenizers` library), read `chunk` characters at a time."""
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    counts = [0] * tokenizer.get_vocab_size(with_added_tokens=True)
    for name in files:
        with open(name, encoding="utf-8", errors="replace") as text:
            while True:
                part = text.read(chunk)
                if not part:
                    break
                for token in tokenizer.encode(part, add_special_tokens=False).ids:
                    if token >= len(counts):
                        counts.extend([0] * (token + 1 - len(counts)))
                    counts[token] += 1
    return counts


def main(argv=None):
    """python shortlist.py MODEL OUT.json TEXT...: the token counts of the texts, for option vocab_counts."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 3:
        print("usage: python shortlist.py MODEL OUT.json TEXT...  (counts by id for option vocab_counts)")
        return 2
    counts = count_tokens(args[0], args[2:])
    Path(args[1]).write_text(json.dumps({"counts": counts, "tokens": sum(counts), "files": len(args) - 2}),
                             encoding="utf-8")
    print(f"{sum(counts)} tokens, {sum(1 for c in counts if c)} distinct ids of {len(counts)}: {args[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
