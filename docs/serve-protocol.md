# jade engine serve protocol (v1)

`jade --serve` keeps the model loaded and talks over stdin/stdout, one message per line, ASCII. stderr carries
logs only. The frontend (Python, OpenAI-compatible HTTP) owns tokenization, the chat template, tool-call and
reasoning parsing; the engine sees only token ids.

## Startup
The engine prints `R ready max_ctx=<n>` once loaded.

## Requests (stdin)

    G id=<req> max=<n> temp=<f> top_p=<f> top_k=<n> seed=<n> stop=<id,id,...> ck=<pos,pos,...> ids=<id,id,...>

- `id`: a request number chosen by the frontend (unsigned).
- `max`: the most tokens to generate.
- `temp`: 0 means greedy. The sampling parameters apply to every generated token.
- `stop`: ids that end the generation (not emitted). The engine always stops at 248046 `<|im_end|>` and
  248044 `<|endoftext|>`.
- `ck`: optional, ascending prompt positions (at most 4) that other sessions' prompts likely share, such as the end
  of the system prompt and tools. The engine keeps a checkpoint at each (below, shared prefixes).
- `img`: optional, the path of an image-rows file (below) for a prompt with images. Without it the ids are all plain
  tokens.
- `ids`: the full prompt. Keys may come in any order; `ids` is always last.

    C id=<req>

Cancel: the engine stops that request after the current verify pass and answers with its `E` line
(reason `cancel`).

Requests are served one at a time in arrival order. A `G` that arrives while another is running waits.

### Images
An image is a run of `248056` `<|image_pad|>` ids in the prompt (between `<|vision_start|>` and `<|vision_end|>`),
one per merged patch. The frontend runs the vision tower and writes its rows to the `img` file, little endian:

    "MLIMG1\0\0"  u32 n_images  u32 2048
    n_images x (u32 gh  u32 gw)            the merged grid; the image's run has gh * gw ids
    sum(gh * gw) x 2048 bf16               the rows, image after image, each row-major over its grid

Image k belongs to the k-th run of pad ids; a count or length that does not match ends the request with
`reason=error`. The engine reads the file when the request starts; the frontend may delete it after the `E` line.
- The rows replace the token embeddings of the run's cells. PLE still reads the pad ids, as the reference model does.
- Positions are M-RoPE (HF `get_rope_index`): text at position p is (p, p, p), image row j of a gh x gw grid starting
  at p is (p, p + j / gw, p + j % gw), and the text after the image continues at p + max(gh, gw).
- Prefix reuse compares the images' content too: a checkpoint is used only if its images are the prompt's.

## Responses (stdout)

    T id=<req> <tok>,<tok>,...

The tokens accepted in one verify pass, in order, written as soon as the pass ends.

    E id=<req> reason=<stop|length|context|cancel|error> reused=<n> prompt=<n> prefill_ms=<f> gen=<n> gen_ms=<f>

The end of a request.
- `reused`: prompt tokens served from a checkpoint.
- `gen`: tokens emitted.
- `context`: the prompt plus the generation reached the engine's context limit.

## Prefix reuse
After every prefill and after every generation the engine checkpoints the recurrent state with its token sequence and
keeps the most recent few checkpoints (LRU; the post-generation checkpoint uses a separate slot so the prefill one
remains available if reasoning is stripped on a later turn). A prompt that extends a checkpoint's tokens (strictly
longer) restores it and prefills only the rest (a checkpoint with images only for a prompt with the same images there).
The frontend needs to do nothing beyond sending the full prompt each time. Keeping the chat template's
rendering of earlier turns byte-stable is what makes reuse hit.

Shared prefixes: for each `ck` position past what it restored (and before the prompt's end, not inside an image), the
engine stops the prefill there and saves a checkpoint into a few slots of their own, apart from the conversations'
LRU. A new session whose prompt starts with those tokens restores it and prefills only its own part (a pi session's
first turn: ~4.2K tokens, of which ~4.15K are the system prompt and tools).

Every checkpoint holds only the recurrent state; the attention K/V below it is the cache's. A checkpoint is used only
while the cache still holds its tokens and was computed with the same prefill cuts (where runs started and ended: the
rounding depends on them). So a request served from a shared prefix gives the ids the same request gives on a fresh
engine (which cuts at the same `ck`). A later turn served from its conversation's checkpoint is cut there too and can
round differently from a fresh run of its whole prompt, as can the same ids sent with other `ck` positions.

## Repeatability
The draft-window policy, the prompt-lookup index and the draft vocabulary start afresh with every `G`, so a request
gives the same `T` ids whatever ran before it (greedy, or sampled with the same `seed`), in this process or a fresh
one. How the ids split into `T` lines (passes) is part of that: it depends only on the request.
