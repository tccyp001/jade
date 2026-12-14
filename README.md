# jade

jade runs **Qwen4-35B-A3B on a single NVIDIA RTX 5090** behind an OpenAI-compatible API. It is tuned for one user at
a time, such as a coding agent working through a long session: it keeps the time to each token short rather than
serving many users at once. It is a C/CUDA inference engine with a small Python server in front of it, and no
framework underneath.

- **OpenAI-compatible chat completions**: streaming, tool calls, reasoning (`reasoning_effort`), stop strings, usage
  with cached-token counts. Works with the OpenAI SDKs, the pi coding agent and other OpenAI-compatible clients.
- **Fast single-session decode**: speculative decoding with two drafters, exact sampling (the output distribution is
  the model's own).
- **Fast prompt reading**: tens of thousands of prompt tokens a second, and a multi-turn conversation reads only what
  is new each turn.
- **Long context**: 256K tokens by default, up to 1M.
- **Repeatable**: the same request gives the same output.
- **Optional image input**, on a second GPU or on the CPU. Text needs only the 5090.
- **One command to set up**: `./setup.sh` checks the machine, builds, and downloads the pinned, checksummed weights.

## Requirements

| | |
|---|---|
| GPU | an **NVIDIA RTX 5090** (32 GB, compute capability 12.0) or an **RTX PRO 6000 Blackwell** (96 GB, also 12.0; see below). Other GPUs are not supported. A second GPU is optional, for image input only |
| OS | Linux (x86_64; tested on Ubuntu) |
| Driver | NVIDIA 580 or newer (the open kernel modules, as RTX 50-series cards need) |
| CUDA | the CUDA **13** toolkit (`nvcc`), to build; tested with 13.4 |
| Build tools | gcc with OpenMP, make, curl |
| Python | 3.10 or newer, with `venv` (the server's packages go into `.venv`) |
| Disk | ~50 GB: ~38 GB of weights, plus ~11 GB the engine writes at its first start |
| RAM | 32 GB or more recommended: an 11.5 GB part of the model stays in pinned host memory |

## Quick start

    git clone https://github.com/c4pt0r/jade && cd jade && ./setup.sh

`setup.sh` checks the machine and tells you what is missing and how to fix it, builds `./jade`, creates `.venv` with
the server's packages, and downloads the weights into `~/jade-data` (pinned revisions, sha256-checked, resumable). It
is safe to run again: every step skips what is already done. `./setup.sh --check` only reports, and
`./setup.sh --help` lists the options (`--vision`, `--service`, `--data DIR`, `--from DIR`, `--cuda DIR`).

Then start the server:

    ./run.sh

It listens on `http://127.0.0.1:8087/v1` with the model id `Qwen4-35B-A3B`. The first start converts part of the
weights once (a few minutes); later starts take under a minute. `curl -s http://127.0.0.1:8087/health` answers 200
when it is ready. Try it:

    curl -s http://127.0.0.1:8087/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "Qwen4-35B-A3B",
      "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
      "reasoning_effort": "none"
    }'

### What setup downloads

| | source | size |
|---|---|---|
| the model, Q4_K_XL GGUF in two shards | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), revision `85a5118` | 24.7 + 11.5 GB |
| DFlash2 draft model | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), revision `162f0a5` | 0.8 GB |
| vision tower (`--vision` only) | the `model.visual.*` tensors of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), revision `c93e56b`, fetched by range requests | 0.9 GB |

The tokenizer and chat template ship in `ref/`. Set `HF_TOKEN` if your Hugging Face access needs one, and
`--from DIR` to reuse weights you already have.

## Use it from clients

Any OpenAI-compatible client works: point it at `http://127.0.0.1:8087/v1`, model `Qwen4-35B-A3B`, any API key.

**OpenAI Python SDK**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8087/v1", api_key="local")
stream = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "Explain Python's GIL in two sentences."}],
    reasoning_effort="low",     # none | low | medium | high | xhigh
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

The model's thinking streams separately, as `reasoning_content` deltas. `reasoning_effort: "none"` turns thinking off.

**pi coding agent**: add a provider to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "jade": {
      "baseUrl": "http://127.0.0.1:8087/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": true, "maxTokensField": "max_tokens" },
      "models": [
        {
          "id": "Qwen4-35B-A3B",
          "name": "Qwen4-35B-A3B (jade)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 262144,
          "maxTokens": 16384,
          "thinkingLevelMap": { "off": "none", "minimal": "low", "low": "low", "medium": "medium",
                                "high": "high", "xhigh": "xhigh", "max": "xhigh" }
        }
      ]
    }
  }
}
```

then `pi --model jade/Qwen4-35B-A3B`. With image input on, list `"input": ["text", "image"]`.

**Others**: anything that speaks the OpenAI chat completions API (editor plugins, agent frameworks, `curl`). The
server implements `POST /v1/chat/completions`, `GET /v1/models`, `GET /health` and Prometheus metrics at
`GET /metrics`; [server/README.md](server/README.md) lists every request field it accepts.

## Configuration

`./run.sh` and the service read these from the environment:

| variable | default | |
|---|---|---|
| `JADE_PORT` | 8087 | listen port (also `./run.sh --port`) |
| `JADE_HOST` | 127.0.0.1 | listen address (there is no authentication; see Limitations) |
| `JADE_DATA` | `~/jade-data` | where the weights are |
| `QWEN4_MAX_CTX` | 262144 | context length in tokens, up to 2096128 |
| `JADE_MODEL_ID` | `Qwen4-35B-A3B` | the model id clients use |
| `JADE_TEMPERATURE`, `JADE_TOP_P`, `JADE_TOP_K` | 1.0, 0.95, 20 | sampling for requests that do not set it |
| `JADE_VISION` | 0 | 1: image input on (as `./run.sh --vision`) |

All user settings, with the image-input ones, are in [docs/ENV.md](docs/ENV.md).

## Optional features

### Image input

Off by default. To accept `image_url` parts (data URLs or http(s) URLs):

    ./setup.sh --vision        # adds torch and friends to .venv and the vision tower's weights (0.9 GB)
    ./run.sh --vision

The vision tower runs beside the engine, which fills the 5090: on a second GPU if there is one (50–150 ms an image on
an RTX 3090), else on the CPU (about 1.5 s for a 500-token screenshot). Details: [docs/VISION.md](docs/VISION.md).

### Long context

The default context is 262144 tokens (256K). For more, set `QWEN4_MAX_CTX` before starting, up to 2096128:

    QWEN4_MAX_CTX=1048576 ./run.sh

Past 256K the attention cache is stored in 8 bits, past 512K in 4 bits, which costs a little precision (see
Limitations). At 1M tokens the 5090's memory is nearly full.

### Running as a service

    ./setup.sh --service           # or: ./setup.sh --vision --service

installs [deploy/jade.service](deploy/jade.service) as a systemd unit (with your user, paths and data directory filled
in), enables it at boot and starts it. Follow it with `journalctl -u jade -f`; change settings with
`sudo systemctl edit jade` or by editing the unit. The template is text only on one GPU, with commented lines for
image input and for a locally fine-tuned draft model (`QWEN4_DF_WEIGHTS=ft`, if you have one). jade needs the whole
5090: list any other service that uses the GPU in the unit's `Conflicts=` line.

## Performance

Measured on one machine (RTX 5090, driver 580, CUDA 13.4) on 2026-12-12, with the published draft model. The numbers
depend on the prompts, the draft model and the machine's state (clocks, temperature): read them as one machine's
figures, not guarantees. How they were measured, and the raw data: [docs/BENCHMARKING.md](docs/BENCHMARKING.md),
[bench/results/](bench/results/).

**Generation speed**, tokens/s: greedy, the first 400 generated tokens of 4 prompts per kind, prompt reading excluded.

| kind of reply | tokens/s |
|---|---|
| reasoning (thinking on) | 612 |
| chat | 507 |
| edits (replies that copy from the context) | 1192 |

Without speculative decoding the engine generates 334 tokens/s.

**Prefill** (reading the prompt), tokens/s, with nothing cached, through the server path, 2 runs averaged:

| prompt length | 1K | 4K | 16K | 30K | 64K |
|---|---|---|---|---|---|
| tokens/s | 24.9k | 35.0k | 37.2k | 36.1k | 34.5k |

**Time to first token** of a new pi session whose system prompt and tools the engine has seen before: 35 ms (132 ms
without that cache).

**Long context** (`QWEN4_MAX_CTX=1048576`): prefill of the whole prompt, then 256 generated tokens:

| prompt | prefill | prefill tokens/s | generation tokens/s |
|---|---|---|---|
| 512K tokens | 20.4 s | 25.6k | 512–525 |
| 1M tokens | 49.2 s | 21.3k | 490–614 |

A fact planted in the prompt (a "needle") is found at 109K, 248K, 500K and 1M tokens.

### RTX PRO 6000 Blackwell

The RTX PRO 6000 Blackwell (Server Edition: 188 SMs, 96 GB, 1.6 TB/s) is the same architecture as the 5090
(sm_120) and runs the same kernels; grid sizes follow the device's SM count. `./setup.sh` recognizes it. What its
96 GB changes, on any GPU of 48 GB or more:

- **The PLE table goes into VRAM** (11.5 GB) instead of pinned host memory: no PCIe reads per token, 11.5 GB of RAM
  left free, faster loads. `QWEN4_PLE=host` keeps it in RAM.
- **The K/V cache stays bf16 to the 2M limit**: the engine takes the most precise format that fits the free VRAM
  instead of the 5090's int8 past 256K and 4-bit past 512K. `QWEN4_KV` still overrides.
- **Image input runs on the same GPU** (~3 GB beside the engine) instead of the CPU: a 1920x1080 screenshot and its
  answer take about half a second.
- **A larger model file fits**: `./setup.sh --gguf UD-Q6_K_XL` downloads unsloth's UD-Q6_K_XL (52 GB, pinned and
  checksummed like the default), and `JADE_GGUF=UD-Q6_K_XL ./run.sh` serves it. Its experts are Q6_K; the engine turns
  them into Q8_0 at the first load, since the prefill GEMMs take Q8_0 but not Q6_K (with Q6_K experts prompts read
  ~27x slower). Its embedding and PLE tables are Q8_0 (IQ4_NL in the default file).

Measured on one RTX PRO 6000 Server Edition (driver 595, CUDA 13.2), on a machine sponsored by
[instabox.sh](https://instabox.sh), on 2026-12-13: decode tokens/s as in
Performance above, prefill of a 16K-token prompt, perplexity as in docs/BENCHMARKING.md (lower is better).

| | think | chat | edit | prefill 16K | perplexity | VRAM at 256K / 1M |
|---|---|---|---|---|---|---|
| RTX 5090, UD-Q4_K_XL (for reference) | 612 | 507 | 1192 | ~37k | 4.836 | 32 GB, K/V 4-bit at 1M |
| PRO 6000, UD-Q4_K_XL (default) | 532 | 442 | 1088 | 38.7k | 4.826 | 39 / 54 GiB |
| PRO 6000, UD-Q6_K_XL, Q6_K experts (`QWEN4_QUANT=rt=q8`) | 487 | 381 | 1001 | 1.4k | 4.811 | 57 GiB / – |
| PRO 6000, UD-Q6_K_XL, Q8_0 experts (default for this file) | 469 | 354 | 972 | 41.5k | 4.811 | 64 / 78 GiB |

Decode is about 13% below the 5090, which has more memory bandwidth (1.79 against 1.6 TB/s): at batch 1 the engine is
bandwidth-bound (lm_head reads at ~1.45 TB/s), and the card's extra SMs do not help. With the default file the output
is the same bits as on the unmodified build. A needle test at 1M context (bf16 K/V) found all three facts at 412K and
825K tokens; the 825K-token request took 33 s.

**Best practices on an RTX PRO 6000**

- **For a coding agent, keep the default UD-Q4_K_XL.** It is the fastest, and prompt reading (tens of thousands of
  tokens a second, the cost of every agent turn) is what an agent feels most. Q6_K_XL buys a little quality (perplexity 4.811 against 4.826) for 12–20% of decode speed; prefill stays as fast. Choose it when answers matter more than speed.
- **Use the room for context, not for weights**: `QWEN4_MAX_CTX=1048576 ./run.sh` keeps the K/V cache in bf16 at 1M
  tokens (54 GiB in all), with no precision lost to K/V quantization. Raise the client's context window to match
  (pi: `"contextWindow": 1048576`).
- **Turn image input on**: `./setup.sh --vision` once, then `./run.sh --vision`. It no longer costs CPU time or a
  second GPU.
- **One engine per GPU.** jade is tuned for one session; a second process on the same card halves both. Stop the server
  (or the service) before benches, which take the GPU lock (`/tmp/minillm-gpu.lock`) but do not stop a running server.
- **Power and heat are not the limit**: a decode draws about 350 W of the card's 600 W, idle about 90 W.
- **Disk**: the default file and its cache take ~50 GB; UD-Q6_K_XL adds 52 GB plus its `requant-UD-Q6_K_XL/` cache.
  Keep them in separate data directories (`JADE_DATA`) or the same one: the engine keeps their caches apart.

## Limitations

jade is specialized on purpose, and the specialization has costs:

- **One request at a time.** The engine serves a single session; concurrent requests queue in the server and run one
  after another. There is no batching across sessions, so total throughput for many users is far below what a
  batching server reaches on the same GPU.
- **One model, one quantization.** Only Qwen4-35B-A3B, as unsloth's UD-Q4_K_XL GGUF at pinned revisions (the later
  revision of shard 1 is not verified). Kernels are written for this model's exact shapes; another model or
  quantization needs new code.
- **One GPU: the RTX 5090.** The kernels target sm_120 (TMA bulk copies, `mma.sync` int8, 99 KB of shared memory a
  block, 170 SMs) and assume its 32 GB. jade does not run on older GPUs, and it uses the whole card.
- **Memory.** About 21 GB of VRAM or more for weights and buffers before the K/V cache, plus host RAM for the 11.5 GB
  PLE table, which stays in pinned (page-locked) memory.
- **Long context trades a little quality for memory.** Past 256K the K/V cache is int8 (to 512K) and Hadamard-rotated
  4-bit beyond; this costs a little precision against bf16 K/V, though a fact planted in the
  prompt is still found at 500K and 1M tokens in 6 of 6 trials. At 1M tokens VRAM is tight.
- **Repeatable, but not invariant.** Greedy output repeats exactly for identical requests, but a different draft
  model checkpoint can flip a token where two candidates are nearly tied, and change the continuation from there.
- **Very slightly below the unmodified model's quality**, the cost of 8-bit activations and of re-quantized expert
  weights; the measurements are in docs/BENCHMARKING.md.
- **Image input is optional and off by default.** The vision tower runs in torch beside the engine: on a second GPU if
  there is one (50–150 ms an image on an RTX 3090), else on the CPU (about 1.5 s for a 500-token screenshot), since the
  engine fills the 5090. Text never needs a second GPU.
- **The fine-tuned draft model is not published.** A locally trained one (`QWEN4_DF_WEIGHTS=ft`) decodes ~12.5%
  faster on pi sessions on the reference machine; the public RadixArk checkpoint works, is the default, and is what the
  measurements above use.
- **No authentication.** The server has no API keys or access control; it is meant for localhost.
- **Linux and CUDA 13.x only.**
- **Experimental, single maintainer.** Built in a few days for one machine and one workload; expect rough edges and
  breaking changes.

## How it works

Every choice optimizes the latency of one session. A decode step is a chain of ~500 dependent kernels, launched so
that each loads its weights before waiting on its predecessor, and replayed as one CUDA graph. Int8 tensor-core
kernels make verifying 8 drafted tokens cost less than 2 plain steps (5.2 ms against 2.8 ms for one), so speculative
decoding pays: prompt lookup drafts the edits that copy their context, and a 4-bit DFlash2 block draft model the
rest. Prompts are read as batched tensor-core GEMMs, and checkpoints of earlier prompts (and of shared system
prompts) mean a conversation's next turn reads only what is new. Past 256K tokens the attention cache is quantized and
a sparse indexer picks the blocks each token attends to.

- [docs/DESIGN.md](docs/DESIGN.md): the design ideas, how it got here, what did not work.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the model, decode, speculative decoding, prefill, long context, the
  server.
- [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md): the optimizations, with numbers.

## Development

Working on jade itself. The rules every change follows are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md); the
measurements in [docs/BENCHMARKING.md](docs/BENCHMARKING.md).

**Layout**

    src/          the engine: host modules (jade.h lists them) and CUDA kernels
    server/       the OpenAI-compatible server (Python): chat template, tool calls, reasoning, vision, metrics
    bench/        speed benches (run.sh, run_serve.sh, openai_api.py), their prompts (*.ids), results/
    eval/         perplexity (ppl.sh) and its texts (*.ids)
    tools/        download.sh, fetch_vision.py; reference/: the Python reference implementation the engine is
                  validated against
    data/         small data files download.sh installs (draft vocabulary lists)
    ref/          the checkpoint's HF config, tokenizer and chat template; samples/: example server responses
    deploy/       jade.service (template), Grafana dashboard, scrape config
    docs/         design, architecture, settings, benchmarking, development rules, protocols

**Build and test**

    make                         # ./jade (CUDA=/usr/local/cuda-13.4 by default; make CUDA=/path to override)
    make test                    # server unit tests against a mock engine (no GPU)
    server/run.sh                # the bare server on :8088, without run.sh's checks
    ./jade --help-dev            # the engine's developer modes

**The `.ids` files** in `bench/` and `eval/` are pre-tokenized prompts: comma-separated token ids, fed to the engine
with `./jade --ids @file`. Benches and perplexity runs use them so their results do not depend on the tokenizer or
the chat template. Users never need them.

**Checks** (each takes the GPU lock, `/tmp/minillm-gpu.lock`; stop the service first, as it holds the GPU):

    bench/run_serve.sh           # decode speed: tokens/s per kind of reply
    eval/ppl.sh                  # perplexity, budget +2% over the unmodified weights
    # determinism: two runs of the same prompt must give bit-identical logits (docs/BENCHMARKING.md)

Every setting, including the A/B switches and profiling modes, is in [docs/ENV.md](docs/ENV.md); the engine's
stdin/stdout protocol in [docs/serve-protocol.md](docs/serve-protocol.md); the data directory's layout in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## License and credits

MIT, see [LICENSE](LICENSE). Third-party code and data, and their licenses, are listed in [NOTICE](NOTICE) and
[data/README.md](data/README.md); the server's credits are in [server/README.md](server/README.md#credits). The model
weights are Qwen's Qwen4-35B-A3B (quantized by unsloth) and RadixArk's DFlash2 draft model, under their own licenses.

Thanks to [instabox.sh](https://instabox.sh) for sponsoring the RTX PRO 6000 machine the PRO 6000 support was built and
measured on.
