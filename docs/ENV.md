# Settings

Everything is set through environment variables (`./run.sh` and the systemd unit pass them on). The first section is
what you need to run jade; the second is for working on jade itself.

## User settings

| variable | default | meaning |
|---|---|---|
| `JADE_DATA` | `~/jade-data` | where the weights are (and the engine's `requant/` cache, written at first start) |
| `JADE_GGUF` | `UD-Q4_K_XL` | which of unsloth's files to load: `UD-Q4_K_XL` or `UD-Q6_K_XL` (`./setup.sh --gguf`); another file than the default has its own cache, `requant-<file>/` |
| `JADE_PORT` | 8087 with `./run.sh` and the unit (8088 for `server/run.sh`) | listen port (`./run.sh --port`) |
| `JADE_HOST` | `127.0.0.1` | listen address. The server has no authentication: keep it on localhost or put it behind something that has |
| `JADE_MODEL_ID` | `Qwen4-35B-A3B` | the model id `/v1/models` lists and responses carry |
| `QWEN4_MAX_CTX` | 262144 | context length in tokens, 4096 .. 2096128 (rounded up to 1024). Sizes the caches at start; past 256K the K/V cache is stored in 8 bits, past 512K in 4 bits (see the README's Limitations) |
| `JADE_TEMPERATURE`, `JADE_TOP_P`, `JADE_TOP_K` | 1.0 / 0.95 / 20 | sampling for requests that do not set it (the model's generation_config.json) |
| `JADE_READY_TIMEOUT` | 600 | seconds a request waits for a loading engine before failing |
| `JADE_VISION` | 0 | 1: image input on (`./run.sh --vision`; needs `./setup.sh --vision`) |
| `JADE_VISION_DEVICE` | the last CUDA device if the server sees two or more, else `cuda:0` on a GPU of 48 GB or more, else `cpu` | where the vision tower runs, as a torch device (`cuda:1`, `cpu`) |
| `JADE_IMAGE_MAX_PIXELS` | 16777216 | resize budget for images; lower it to spend fewer prompt tokens on big ones (tokens ≈ pixels / 1024) |
| `QWEN4_DF_WEIGHTS` | `orig` | the DFlash2 drafter checkpoint: `orig` (the published one), `ft` (`<data>/dflash2/model-ft.safetensors`, a locally fine-tuned one, if you have it) or a path. It changes speed, not the output distribution |

The other image-input settings are in [VISION.md](VISION.md).

# Developer and benchmark settings

Everything below is for working on jade: benches, quality checks, A/B switches and debugging. Defaults are what the
server runs, unless a row says otherwise. Rows marked *A/B* switch a fast path off to compare against the slower one;
rows marked *debug* or *tool* are off the serving path.

Three groups:

- `JADE_*`: the project and the server. The server also accepts the old `MINILLM_*` names (see "Deprecated names").
- `QWEN4_*`: the engine. They describe the model and its kernels, so they keep their names.
- Flags of the `jade` binary (`jade --help-dev`).

## Engine flags (`jade --help-dev`)

| flag | meaning |
|---|---|
| `--ids 1,2,3` / `--ids @file` | the prompt as token ids (comma-separated; `@file` reads them from a file) |
| `-n N` | tokens to generate (default 128) |
| `-m DIR` | data directory (overrides `JADE_DATA`) |
| `--spec K` | speculative decoding with up to K drafted tokens a pass (at most 15) |
| `--drafter ngram\|dflash\|hybrid` | which drafter `--spec` uses (default ngram) |
| `--serve` | serve protocol v1 on stdin / stdout (`docs/serve-protocol.md`); implies `--spec 15 --drafter hybrid` |
| `--dump` | after the prefill, write the last prompt row's logits (fp32, 248320 values) to `QWEN4_LOGITS_OUT` |
| `--ppl` | perplexity of the prompt under teacher forcing (tool) |
| `--dfeval START` | offline DFlash2 acceptance on the prompt from position START (tool; as `tools/reference/dflash_ref.py`) |
| `-h`, `--help` | usage |

## Project

| variable | default | meaning |
|---|---|---|
| `JADE_BIN` | `../jade` | the binary `bench/*.sh` and `eval/ppl.sh` run (`QWEN4_BIN` is accepted too) |
| `GPU_LOCKED` | unset | set by the bench / eval scripts once they hold `/tmp/minillm-gpu.lock`, so nested scripts do not wait on themselves |

## Engine: model, memory, precision

| variable | default | meaning |
|---|---|---|
| `QWEN4_KV` | by context & free VRAM | K/V cache format: `bf16` (default to 256K), `int8` (to 512K), `q4` (4-bit, Hadamard-rotated, beyond); steps down automatically when physical free VRAM at start cannot fit the default format. On a GPU of 48 GB or more: the most precise format that fits the free VRAM (bf16 to 2M on the RTX PRO 6000) |
| `QWEN4_PLE` | by GPU | where the 11.5 GB PLE table lives: `vram` (default on a GPU of 48 GB or more) or `host` (pinned RAM, read over PCIe; the default on the 5090) |
| `QWEN4_QUANT` | `exp=q4k,rt=q8` | weight precision overrides per group, `group=type,...`; groups `dn attn hcd hcu sh exp lm` take `q4k q5k q6k q8` (`q8`: Q8_0, the one higher type the prefill GEMMs take), `rt` (router) takes `bf16` or `q8`; `""` keeps the file's types. With `JADE_GGUF=UD-Q6_K_XL` the default is `exp=q8,rt=q8`. Requantized matrices are cached in `<data>/requant/` |
| `QWEN4_FP32` | unset | fp32 activations everywhere instead of int8 (A/B; slow) |
| `QWEN4_INT8` | `~0` | int8 activation bitmask: bit 0 on, bit 1 + type per weight type (A/B) |
| `CUDA_MODULE_LOADING` | `EAGER` | set by the engine unless already set: lazy loading stalled a prefill's queued chunks at a kernel's first use |

## Engine: drafter and speculative decoding

| variable | default | meaning |
|---|---|---|
| `QWEN4_DF_WEIGHTS` | `orig` | see User settings. The default stays `orig` so benches compare like for like; greedy output can differ between checkpoints at near-ties (different windows round differently) |
| `QWEN4_DF_VOCAB` | see right | the base draft vocabulary list; default `<data>/dflash2/qwen4-mtp.txt` (installed from `data/`); none: the full vocabulary |
| `QWEN4_DF_FULLVOCAB` | unset | draft over the full vocabulary (A/B; slower) |
| `QWEN4_DF_Q` | `q4d` | precision of the draft block's MLP matrices: `q4d` (4-bit, `k_df_gemv4`) or `q8`; `q4k`/`q5k`/`q6k` requantize every drafter matrix (A/B) |
| `QWEN4_DF_HEADQ` | `q4d` | precision of the draft head copy: `q4d`, `q6k` (the file's type) or `q4k` (A/B) |
| `QWEN4_DF_NOSPLIT` | unset | no split-K in the 4-bit drafter GEMV (A/B) |
| `QWEN4_POL_LEARN` | unset | learn the window cost table from wall-clock time. Off by default: it made output depend on timing |
| `QWEN4_POL_RAW` | unset | use the drafter's stated confidence^1.5 instead of the calibrated rate (A/B) |
| `QWEN4_POL_LOG` | unset | CLI `--spec`: print `POL T ms nkeep` per pass (debug) |
| `QWEN4_DF_LOG` | unset | CLI `--spec`: write every draft (position, anchor, 7 tokens) to this file (debug) |
| `QWEN4_IDS_OUT` | unset | CLI: write the prompt and generated ids, comma-separated, to this file |
| `QWEN4_DF_ANCHORS` | unset | `--dfeval`: draft only at these positions (one per line) |

## Engine: prefill

| variable | default | meaning |
|---|---|---|
| `QWEN4_PREFILL` | 1 | 0: prompts go through 16-row windows instead of the batched path (A/B; ~1.4k tok/s) |
| `QWEN4_PF_CHUNK` | 8192 (4096 past 512K or low free VRAM) | prefill chunk tokens (32 .. 16384); steps down to 4096 / 2048 automatically when physical free VRAM cannot fit two 8192-token lanes |
| `QWEN4_PF_LANES` | 2 | 1: one prefill lane (for profiling; QWEN4_PROF times overlap with two) |
| `QWEN4_PPL_PF` | unset | `--ppl` through the batched prefill path |
| `QWEN4_PPL_T` | 16 | `--ppl` window width on the window path |
| `QWEN4_IDX_FB` | unset | count the prefill indexer's fallback selections (debug) |

## Engine: kernel paths (A/B switches)

| variable | default | meaning |
|---|---|---|
| `QWEN4_NOFUSE` | unset | no multi-op launches: unfused hc step, router GEMV and routing apart, shared and routed experts apart |
| `QWEN4_NOPREFETCH` | unset | dense GEMVs wait for their predecessor before loading weights |
| `QWEN4_MMP` | `1,16` | `lo,hi`: window widths on the persistent tensor-core dense GEMV (`0,0` off) |
| `QWEN4_NOMMA` | unset | dp4a GEMV at every width |
| `QWEN4_MMA_MIN` | 5 | narrowest window on the `mma.sync` int8 GEMV (below it: dp4a) |
| `QWEN4_MMA_TILES` | 128 | fewest 16-row tiles for the tensor-core GEMV |
| `QWEN4_MMA_MAXK` | 8192 | longest K for the tensor-core GEMV |
| `QWEN4_NOMGU` / `QWEN4_NOMDN` | unset | no tensor-core MoE gate/up / down kernel |
| `QWEN4_NOMOE_SMALL` | unset | no `moe_small_k` for T ≤ 4 |
| `QWEN4_CARVE` | driver | L1 / shared-memory carveout percent for every launch (100 measured slower) |

## Engine: measurement and debugging (tools)

| variable | meaning |
|---|---|
| `QWEN4_TBENCH=1` | cost of one verify window per width T (1..16) as a CUDA graph; `QWEN4_TBENCH=T` with `QWEN4_STAMP` / `QWEN4_PROF` for one width |
| `QWEN4_TBENCH_CTX` | TBENCH context length (default 64; 0: the prompt, prefilled; past 4096 the prefix's K/V is tiled) |
| `QWEN4_TBENCH_TEMP` | TBENCH with sampled windows at this temperature |
| `QWEN4_STAMP=1` | with TBENCH: in-graph timeline of one window (a timestamp kernel before every group) |
| `QWEN4_PROF=1` | per-group GPU time with events, uncaptured: per decode step, per prefill, or per TBENCH window |
| `QWEN4_SKIP=a,b` | leave these groups out of the forward (wrong results; measures a group's cost inside the graph) |
| `QWEN4_SYNC=1` | synchronize after every group and name the one that faults |
| `QWEN4_BENCH=1` | single-kernel bandwidth bench (T = 1, 2, 4, 8, 16) |
| `QWEN4_CHECK=1` | int8 vs fp32 per matrix, and the DeltaNet window kernel vs its reference; `QWEN4_CHECK_T` window rows |
| `QWEN4_DF_STAMP=1` | CLI `--spec`: in-graph timeline of one draft block |
| `QWEN4_DF_BENCH=1` | CLI `--spec`: the draft graph alone, its attention parts, its groups |
| `QWEN4_DUMP=file` | the residual after every layer, window path (debug) |
| `QWEN4_TAPS=file` | the DFlash2 taps of every row, `[row][5][2048]` fp32 (drafter training data) |
| `QWEN4_LOGITS_OUT=file` | where `--dump` writes (default `/tmp/jade-logits.bin`) |

Removed in jade (they were off by default and superseded): `QWEN4_MOEK` / `QWEN4_MOECHK` / `QWEN4_MOETRACE` /
`QWEN4_MOEDBG` (the fused one-launch MoE kernel, never faster), `QWEN4_CHAIN` (the one-launch DeltaNet chain, 1-2 ms
slower a window), `QWEN4_NOXREG` / `QWEN4_XR_MIN` (the register-activation GEMV, disabled), `QWEN4_ATT_REF` (the old
attention kernel), `QWEN4_NG_LOG`, `QWEN4_NOFDOWN` (use `QWEN4_NOFUSE`), `QWEN4_DF_NOFUSE`, `QWEN4_DF_DEBUG`.

## Server: the other settings

The server reads `JADE_<NAME>`, else the deprecated `MINILLM_<NAME>`. The engine's `QWEN4_*` variables pass through
to the engine process. The server settings not listed here are in User settings above.

| variable | default | meaning |
|---|---|---|
| `JADE_ENGINE_CMD` | `$JADE_ROOT/jade --serve` | the engine command line (shell-quoted) |
| `JADE_ROOT` | the tree the server lives in | where the default engine binary and `.venv` are |
| `JADE_PYTHON` | `$JADE_ROOT/.venv/bin/python`, else `python3` | the interpreter `server/run.sh` uses |
| `JADE_REF` | `<root>/ref` | the chat template, tokenizer and generation config |
| `JADE_VISION_WEIGHTS` | `$JADE_DATA/vision/visual.safetensors` | tower weights |
| `JADE_VISION_DTYPE` | `bf16` | `bf16` (as the reference) or `fp32` |
| `JADE_VISION_CACHE_MB` | 1024 | cache of encoded images, by content |
| `JADE_VISION_TMP` | `/dev/shm` | where image-row files for the engine go |
| `JADE_IMAGE_MAX_BYTES` | 32 MiB | largest encoded image accepted |

The test engine (`server/mock_engine.py`) reads `MOCK_CTX`, `MOCK_PASS`, `MOCK_PASS_MS`, `MOCK_LOAD_MS`, `MOCK_LOG`,
`MOCK_DIE_ON`.

## Deprecated names

jade was called minillm while it was being built. Since the rename the binary is `jade` (`qwen4` remains as a
symlink), the data directory defaults to `~/jade-data` (`JADE_DATA`), the server's settings are `JADE_*` and its
metrics `jade_*`. The engine's `QWEN4_*` variables keep their names: they describe the model, not the project.

The old names are accepted for one release, with a warning in the server log the first time each is read; remove them from unit files
and profiles now:

| old | new |
|---|---|
| `MINILLM_<NAME>` (every `JADE_*` server setting) | `JADE_<NAME>` |
| `MINILLM_ROOT` (`server/run.sh`) | `JADE_ROOT` |
| `QWEN4_BIN` (bench and eval scripts) | `JADE_BIN` |
| metrics `minillm_*` | `jade_*` (no alias: switch the dashboard and scrape job to `jade_*` when upgrading) |
