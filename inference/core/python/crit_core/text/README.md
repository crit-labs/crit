# Text layer (Python)

`crit_core.text` turns chat messages into prompt token ids and generated ids back
into reply text. It renders chat templates the way Hugging Face transformers 5.19
does, tokenizes with the `tokenizers` library, streams text without retraction,
and applies stop ids and stop strings with Core's stop rules. It needs
`tokenizers` and `jinja2` (pinned in CI to 0.23.3 and 3.1.6). Names are
re-exported lazily ([`__init__.py`](__init__.py)): `from crit_core.text import
StopMatcher` loads only the standard library.

```python
from crit_core.text import load_model_text

model = load_model_text("path/to/model", clock=None)       # or a crit_core.files.ModelFiles source
ids = model.encode_chat([{"role": "user", "content": "Hi"}], add_generation_prompt=True, enable_thinking=False)
stream = model.text_stream(ids, stop_strings=["\n\n"])
for chunk in engine_output_chunks:                           # ids produced by an engine
    delta = stream.push(chunk)                               # delta.text, delta.consumed, delta.finish_reason
    if delta.finish_reason:
        break
else:
    delta = stream.finish()                                  # flushes held text; finish_reason "length"
```

## Modules

| Module | Contents |
| --- | --- |
| [errors.py](errors.py) | `TextError(ValueError)` and its subclasses `ModelTextError`, `TemplateError`, `TokenError`; read caps `MAX_FILE_BYTES` and `MAX_CONFIG_BYTES` |
| [tokenizer.py](tokenizer.py) | `Tokenizer`, `AddedToken`, `SPECIAL_TOKEN_NAMES`, `special_tokens_from` |
| [template.py](template.py) | `environment`, `ChatTemplate`, `ChatTemplates`, `template_sources`, `chat_template_sources`, `shipped_template`, `GenerationTag` |
| [messages.py](messages.py) | `openai_messages` (OpenAI chat messages to template messages) |
| [generation.py](generation.py) | `GenerationConfig`, `legacy_eos_ids`, `model_generation_view` |
| [detokenize.py](detokenize.py) | `IncrementalDetokenizer` |
| [prompt_cache.py](prompt_cache.py) | `PromptTokenCache` (standard library only, over a `Tokenizer`) |
| [loops.py](loops.py) | `LoopDetector` (standard library only) |
| [reasoning.py](reasoning.py) | `ReasoningFormat`, `ReasoningSplitter`, `template_reasoning_format` (standard library only) |
| [tools.py](tools.py) | `ToolFormat`, `ToolCallParser`, `ToolReply`, `tool_call_format`, `templates_tool_format`, `call_grammar` (standard library only) |
| [braced.py](braced.py) | The parser of the registered tool-call format `named-braces` (standard library only) |
| [markers.py](markers.py) | `MarkerDecoder`, `TokenText`; delimiter provenance for reasoning and tool parsing |
| [stops.py](stops.py) | `StopMatcher` (standard library only) |
| [stream.py](stream.py) | `TextStream`, `TextDelta` |
| [model.py](model.py) | `load_model_text`, `ModelText`, `TextIdentity` |

## Loading a model

`load_model_text(model, *, clock=datetime.now, split_special_tokens=False, chat_template=None)` takes
a directory path or any `ModelFiles` from [crit_core.files](../files.py); any
other object raises `TypeError`. Every read passes a cap
(`read(name, max_bytes=...)`), so a subclass that overrides `read` must accept
`max_bytes`; one that implements the `_read` and `_names` hooks needs nothing
more. `tokenizer.json` is required; `tokenizer_config.json`,
`special_tokens_map.json`, `chat_template.jinja`, `additional_chat_templates/*.jinja`,
`chat_template.json`, `generation_config.json` and `config.json` are read when
present. A model whose files hold no chat template renders with `chat_template`
(a template source) when given, else with the one crit ships for its family
(below); without either it loads, but `render` raises `ModelTextError`.
`ModelText.template_origin` says which: `model`, `given`, `crit` or None.

`ModelText.identity` records each file read (`FileRecord`), the `crit_core`,
`jinja2` and `tokenizers` versions, a template that is none of the model's files
(`template`: its origin and sha256 by name) and a sha256 over them; callers record
their own render variables (a fixed clock, `enable_thinking`).

Caps are 16 MiB (`MAX_CONFIG_BYTES`) for `config.json` and
`generation_config.json` and 128 MiB (`MAX_FILE_BYTES`) for the others. JSON
files other than `tokenizer.json` follow the strict reader
([jsonfile.py](../jsonfile.py)) and raise `ModelTextError` naming the file.

## Tokenizer

- `Tokenizer.from_bytes`, `from_file` and `from_files(files)`; `backend` is the
  shared read-only `tokenizers.Tokenizer` with truncation and padding off.
  `vocab_size` is max id + 1 including added tokens (ids must be contiguous).
- `added_tokens`, `special_ids`, `special_tokens` and
  `bos_token_id`/`eos_token_id` follow transformers.
- `encode(text, *, add_special_tokens, split_special_tokens=None)`: the keyword
  is required; True applies the post-processor (for example a BOS). Control-token
  text such as `<|im_end|>` is parsed as the control token, as in transformers;
  `split_special_tokens=True` splits it into ordinary pieces. `encode_chat`
  always parses control tokens. `encode_offsets` returns the same ids with each
  token's `(start, end)` character range.
- `decode(ids, *, skip_special_tokens=False)` keeps special tokens by default, as
  transformers does. `clean_up_tokenization_spaces` is not applied.
- `validate`, `decode`, `id_to_token` and the detokenizer raise `TokenError` for
  anything but an integer in `[0, vocab_size)`. `token_to_id` returns None for
  unknown text.

## Prompts that extend a recent one

A conversation's next turn renders the previous prompt plus a short tail, and
encoding the whole prompt again costs time in proportion to its length.
`PromptTokenCache(tokenizer, *, entries=64, max_chars=64 << 20, min_chars=4096,
overlap=64, resync=32, attempts=16)` keeps the ids of recent prompts. `encode(text)`
returns what `encode(text, add_special_tokens=False, split_special_tokens=False)`
returns. For a prompt that starts with a kept one, it backs off `overlap` tokens from
the kept prompt's end, encodes the text from there and keeps the ids before it, but
only when the first `resync` new ids equal the kept ids over the same span; a
tokenizer that marks the first word of any text it encodes (a SentencePiece space
marker) can miss at one token and meet at an earlier one, so up to `attempts`
back-off points one token apart are tried before the whole prompt is encoded. Prompts
under `min_chars` characters are encoded in full and not kept; a prompt that extends a
kept one replaces it, so a conversation holds one entry; eviction is least recently
used within `entries` and `max_chars` characters. `hits`, `misses` and
`resync_failures` count what happened; it is thread-safe.

The splice can differ from a full encode only where a token before the back-off
point depends on text more than `overlap` tokens after it. A comparison over
simulated conversations (40 per tokenizer, 12 turns each, up to 150,000 characters,
tails from 1 character to 2,500 including CJK, emoji, whitespace runs and
control-token text) found no difference from a full encode in 4,320 prompts on nine
tokenizer.json files (seven byte-level BPEs, with and without NFC and regex or digit
pre-splits, a Metaspace BPE and a WordPiece with a lowercasing normalizer) on
`tokenizers` 0.23.3, and the cache took between a tenth and a sixth of the full
encodes' time there. The fixtures in
[test_core_text.py](../../../../../tests/test_core_text.py) (`PromptTokenCacheTests`)
check every turn against a full encode, including tokens that end inside a
character.

`load_model_text(..., prompt_cache=True)` gives the `ModelText` a cache with these
defaults (`ModelText.prompt_tokens`), and `encode_chat` encodes through it.
`ResidentChat` turns it on unless a package sets `prompt_token_cache = False`.

## Replies that loop

A model that falls into repeating itself (quantized engines do, and long reasoning
can) runs to its output cap, holding its pages and a batch lane. `LoopDetector(*,
min_repeats=8, min_tokens=1024, max_period=8192, k=8, candidates=8)` is fed a reply's
tokens (`push`, True once it loops): a period p becomes a candidate when the last `k`
tokens occurred p tokens earlier, and its run counts the consecutive trailing tokens
equal to the token p before them. A run of at least max(min_tokens, min_repeats x p)
is a loop (`period`, `run`). Only exact repetition counts: a list whose items differ
by a number, a passage quoted a few times or varied text is not a loop. Its cost is
O(k + candidates) per token and memory grows with the reply.

`ResidentChat.loop_stop` (None by default) turns it on for a package: True, or a dict
of `LoopDetector` options. The generator's `cancelled()` then also turns true when the
reply loops, and the reply ends with what it streamed and `finish` "stop"; a request
cancelled for real still raises. A grammar-constrained reply is never cut, since crit
serve checks that a reply the engine ended conforms.

## Chat templates

`environment(clock)` builds transformers' sandboxed environment, including the
`{% generation %}` tag, `raise_exception` and `strftime_now` over `clock()`. With
`clock=None`, `strftime_now` is undefined and templates use their own fallback
date, which keeps renders reproducible.

`ChatTemplate(source, *, name, special_tokens, clock)` compiles at construction.
`render(messages, *, tools, documents, add_generation_prompt,
continue_final_message, assistant_spans, **variables)`:

- Variables are the special-token strings overridden by the caller's
  (`enable_thinking`, `date_string`, ...), plus `messages`, `tools`, `documents`
  and `add_generation_prompt`. An empty conversation is refused.
- `continue_final_message` (True, or the field to continue) renders the final
  message open-ended with transformers' tag algorithm. It cannot be combined
  with `add_generation_prompt` or `assistant_spans`.
- A list passed as `assistant_spans` receives the `(start, end)` character spans
  of `{% generation %}` blocks.
- Every failure raises `TemplateError` with the template name and line.
- Output above `MAX_RENDER_CHARS` (2^26 characters) is refused.

`template_sources(files)` discovers templates as transformers does
(`chat_template.jinja`, `additional_chat_templates/`, `tokenizer_config.json`,
legacy `chat_template.json`). `ChatTemplates.select(name=None, *, tools=None)` picks
the named template, else `tool_use` when tools are given and it exists, else
`default`, else raises `ModelTextError`.

Some families publish no chat template: DeepSeek V4 ships a Python encoder,
`encoding_dsv4.py`, instead. A template for such a family is that family's own,
so Core ships none: a package registers it in
[crit_core.registry](../registry.py) (kind `chat_templates`: `config.json`
`model_type` to the template file's path; at run time, or in an entry point of
group `crit_core.chat_templates`), and `shipped_template(model_type)` gives its
file name and source. crit ships DeepSeek V4's with crit-eval's architectures
([deepseek-v4.jinja](https://github.com/crit-labs/crit-eval/blob/main/crit_eval/architectures/templates/deepseek-v4.jinja),
a port of DeepSeek's encoder that renders exactly what `encode_messages` does),
registered when `crit_eval` is imported (crit imports it).
`chat_template_sources(files, chat_template=None)` returns the origin (`model`,
`given`, `crit` for a registered one, or none), sources and registered file name
`load_model_text` renders with; a `chat_template` for a model that carries its
own raises `ModelTextError`.

## Messages

`openai_messages(messages)` returns new dicts for templates: `developer` becomes
`system`; null content becomes `""` and text parts are joined;
`tool_calls[*].function.arguments` given as a JSON string becomes a dict
(`TextError` unless it is an object); `tool_call_id`, `name` and
`reasoning_content` are kept and other keys dropped. With `images=True` every
content becomes a list of parts in order, an `image_url` part as
`{"type": "image", "image": URL, "detail": ...}` for the checkpoint's template;
no URL is fetched. Without it an image part raises `TextError`.

## Generation config

`GenerationConfig.from_files(files, tokenizer=None)` reads
`generation_config.json`, else `config.json` the way transformers'
`from_model_config` does. A field (ids, sampling values, `max_new_tokens`,
`stop_strings`, `raw`) is None unless a file sets it; `sampling_defaults()`
returns only explicit values, never transformers' implicit `top_k=50`.
`stop_token_ids` is the ordered union of `eos_token_ids`, the `eos_token_id` of
both files and their `text_config`, and the tokenizer's eos token. Values are
checked against the native `GenerationConfig`'s ranges (eos ids in `[0, 2^31)`,
a `pad_token_id` of -1 allowed) and against the tokenizer; violations raise
`ModelTextError`.

`legacy_eos_ids(files)` is crit Eval's `stop_ids` rule, used by `crit eval
prepare`: the sorted union of `eos_token_id` at the top level and in
`text_config` of both files.

## Streaming text

`IncrementalDetokenizer(tokenizer, prompt_ids, *, skip_special_tokens=True, context_tokens=5)`
is the reply's decoder: `push(ids)` returns newly stable text, `finish()`
flushes the rest, and the decoder is closed after `finish()` or any error. Each
step decodes a short window starting a few tokens back, so byte-level splits,
SentencePiece byte fallback and leading spaces come out exactly, and text is
never retracted.

- Release: a step releases what the window decodes to beyond the text already
  released, except a trailing run of U+FFFD, which may be an incomplete
  character; that run is held until text follows or `finish()`.
- Prompt: the window is seeded with the prompt's last `context_tokens` ids,
  moved back to a character start. Prompt text is never released; when the
  prompt ends inside a character, the output starts with the character it
  completes.
- Result: for the tokenizer's own encodings, the concatenated results equal
  `decode(prompt + ids)` without the prompt's complete characters, apart from
  the limits below.
- Bounded memory: the window keeps `max(context_tokens, 2)` released ids. After
  16 ids without a clean boundary (`HOLD_LIMIT`) it is cut, and a held U+FFFD
  run is released except its last three characters.
- `anomalies` counts the times already released text changed (a SentencePiece
  byte run that a later byte turns into U+FFFD); decoding then restarts from the
  last clean boundary without repeating released text.

`tokenizers.decoders.DecodeStream` is not used: it re-emits a prefill that ends
mid-character and cannot flush.

`StopMatcher(stop_strings)` (at most 16, each 1 to 256 UTF-8 bytes) applies
Core's rule: the first stop to *complete* wins, ties go to the earliest start,
and only the longest suffix that is a proper prefix of a stop is held back, so
results never depend on chunking. `push(delta)` and `finish()` return releasable
text; `stopped`, `stop_index` and `stop_offset` (characters) describe the match.
`advance(cumulative, final=False)` takes the cumulative text of crit serve's
streaming callback: with stops `["abcd", "bc"]` the text `"abcd"` stops at
`"bc"` whether it arrives at once or in pieces.

`TextStream(tokenizer, prompt_ids, *, stop_strings, stop_token_ids, skip_special_tokens=True, include_stop_str=False)`
processes ids one at a time. A stop id is consumed and never decoded. A stop
string may span tokens and is matched on released text; the token that completes
it is the last consumed token. `TextDelta.consumed` counts the ids of that
`push` belonging to the reply, `finish_reason` is `"stop"` or, from `finish()`,
`"length"`, and `stop` is the matched string or id. `include_stop_str` appends a
matched stop string to the text.

## Reasoning and tool calls

The chat template says how a model writes its thinking and its tool calls, so the format is read from it:
`template_reasoning_format(sources)` and `templates_tool_format(sources)` name the registered format the model's
templates use, or None when they use none (`TextError` when two templates use different ones). A package whose model writes another syntax gives its own `ReasoningFormat` or `ToolFormat` on `ResidentChat`
(`reasoning_format`, `tool_format`), so Core holds no parser for one model.

| Reasoning format | Written as |
| --- | --- |
| `think-tags` | `<think>REASONING</think>REPLY` |
| `thought-channel` | `<\|channel>thought REASONING<channel\|>REPLY` |

| Tool-call format | Written as | `call_grammar` |
| --- | --- | --- |
| `xml-function` | `<tool_call>`, `<function=NAME>`, `<parameter=KEY>`, the value, and their closing tags | yes |
| `json-object` | `<tool_call>{"name": NAME, "arguments": {...}}</tool_call>` | yes |
| `name-args` | `[TOOL_CALLS]NAME[ARGS]{...}`, with no closing marker | yes |
| `named-braces` | `<\|tool_call>call:NAME{key:VALUE,...}<tool_call\|>` | no |

`ReasoningSplitter` splits a streamed reply into reasoning and reply text, `ToolCallParser` splits reply text into
content and complete calls, and `ToolReply` streams a call while the model still writes it. `call_grammar(format,
tools, choice)` writes a format's calls as a [grammar](../../../src/constraints/README.md), which is how crit serve
makes a model call a tool (`tool_choice` "required" or a named function).

### Delimiters by token

`ReasoningSplitter(format, tokenizer=...)`, `ToolCallParser(format, tools,
tokenizer=...)` and `ToolReply(format, request, tokenizer=...)` resolve the format's
opening and closing markers independently. With the default `delimiters="auto"`,
a marker encoded as one special token requires that token id; ordinary tokens
spelling the same text cannot open or close a block. Other markers keep text
matching across chunks. `ReasoningFormat` and `ToolFormat` accept
`delimiters="text"` for formats that explicitly use spelling regardless of ids.
Without a tokenizer, standalone parsers retain their existing text API.

Feed token-aware parsers from `MarkerDecoder(tokenizer, prompt_ids,
markers={id: spelling}, skip_special_tokens=False)`. Its `push(ids)` and `finish()`
return strings and `TokenText(text, token_id)` events. Use the parsers' `token_ids`
maps (`{spelling: id}`) to select the delimiters. One incremental decoder retains
UTF-8 and whitespace context across those events. A decoder that does not release
a selected marker's spelling at its token raises `TextError`. Optional
`stop_token_ids` use `TextStream`'s stop handling. Alternatively, `stream=...` wraps
an existing text stream; its configured stop and decoding options stay in force.
With no selected token delimiters, chunks pass directly through that stream.
`ResidentChat` wraps its model's text stream for both buffered and streaming replies
and checks prompt-opened reasoning by the same token identity rule.

Reasoning text events preserve `TokenText` values for downstream tool parsing;
reasoning content, parsed call bodies and final tool text are plain strings.
Tool body parsers still define their own text syntax and escaping rules.

## Limits

- Templates are trusted like the rest of the checkpoint: the render cap bounds
  neither memory nor time.
- A model that emits U+FFFD itself delays that text until later text or
  `finish()`, at most 16 ids.
- `encode_chat` uses `add_special_tokens=False` like transformers, so a BOS comes
  only from the template (two leading BOS tokens raise `TextError`). Control-token
  text inside messages is parsed as control tokens; filter untrusted messages.
