# Image input: the vision encoder

Image input is optional and off by default; text needs nothing of what follows. With it off the server loads no
vision weights and no torch, and image parts in a request are a 400.

The vision tower runs in PyTorch inside the server process, beside the engine, which fills the RTX 5090 (not the 96 GB RTX PRO 6000):

- **On a second GPU**, if the server sees two or more: 50–150 ms an image on an RTX 3090. About 0.9 GB of VRAM for the
  weights, plus activations that grow with the image.
- **On the same GPU**, if it has 48 GB or more (an RTX PRO 6000): ~3 GB beside the engine; a 1920x1080 screenshot
  (~2K image tokens) and its answer take about half a second.
- **On the CPU** otherwise: about 1.5 s for a 500-token screenshot (bf16), more for larger images.

To turn it on:

    ./setup.sh --vision        # torch, safetensors, Pillow and numpy in .venv, and the tower's weights (0.9 GB)
    ./run.sh --vision          # JADE_VISION=1; the tower picks the second GPU if there is one, else a 48 GB+ GPU, else the CPU

For the systemd unit, `./setup.sh --vision --service` writes the vision settings into it; by hand, see the commented
lines in [deploy/jade.service](../deploy/jade.service).

    client ──image_url──> server/vision.py (fetch, decode, resize, tower on GPU 1 or CPU) ──rows file──> jade --serve (GPU 0)

## Configuration

| setting | default | with a second GPU (unit template) | meaning |
|---|---|---|---|
| `JADE_VISION` / `--vision` | 0 | 1 | load the tower and accept image parts |
| `JADE_VISION_DEVICE` | the last CUDA device when the server sees two or more, else `cuda:0` when that one GPU has 48 GB or more, else `cpu` | `cuda:1` | torch device of the tower. Torch numbers the fastest GPU first, so with a 5090 and a 3090 visible, `cuda:1` is the 3090. With a single 32 GB GPU the tower stays on the CPU: the engine leaves no room beside it. On an RTX PRO 6000 (96 GB) it shares the GPU with the engine (~3 GB). Only the chosen device gets a CUDA context |
| `CUDA_VISIBLE_DEVICES` (server) | `0` in the unit, all with `./run.sh --vision` | `0,1` | the GPUs the server sees; the engine command narrows itself to the 5090 (`env CUDA_VISIBLE_DEVICES=0 .../jade --serve`) |
| `JADE_VISION_WEIGHTS` | `$JADE_DATA/vision/visual.safetensors` | same | the tower's weights (below) |
| `JADE_VISION_DTYPE` | `bf16` | `bf16` | `bf16` as the reference runs; `fp32` is closer to exact (TF32 off in matmuls and the patch convolution) and 4-6x slower |
| `JADE_IMAGE_MAX_PIXELS` | 16777216 | default | the resize budget (the processor's `longest_edge`). Lower it to spend fewer prompt tokens on big images, and less time on the CPU: tokens ≈ pixels / 1024 |
| `JADE_IMAGE_MAX_BYTES` | 33554432 (32 MiB) | default | an image's encoded size at most (data URL or fetched) |
| `JADE_VISION_CACHE_MB` | 1024 | default | tower output kept per image content, LRU by bytes (a chat resends its images every turn) |
| `JADE_VISION_TMP` | `/dev/shm` (else `/tmp`) | default | where the rows files for the engine are written; each is deleted after its request |

The old `MINILLM_*` names of these settings work for one release (docs/ENV.md).

## The model

The tower is HF transformers' `Qwen4MoeVisionModel`, written out in `server/vision.py` with the same ops in the same
order and dtype (bf16 weights; fp32 rotary and position-embedding sums), checked against the reference. From the
checkpoint's `vision_config` (`ref/config.json`):

| parameter | value |
|---|---|
| depth | 27 transformer blocks (pre-LayerNorm, eps 1e-6) |
| hidden size / heads | 1152 / 16 (head dim 72) |
| MLP | 4304, `gelu_pytorch_tanh` |
| patch | 16 x 16 pixels, temporal patch 2 (a still image fills both temporal slots), 3 channels: one Conv3d |
| position embedding | a learned 48 x 48 table (`num_position_embeddings` 2304), resampled bilinearly (align_corners) to the image's patch grid |
| rotary | 2-D (row, column of the patch), theta 10000, on the head dim |
| spatial merge | LayerNorm per patch (1152), then 2 x 2 patches concatenated into one token (4608): Linear 4608 → 4608, GELU, Linear → 2048 (`out_hidden_size`, the language model's width) |
| deepstack | none |
| weights | 333 `model.visual.*` tensors, bf16, 0.89 GB |

Preprocessing (the checkpoint's `Qwen2VLImageProcessorFast`, `preprocessor_config.json`):

1. Decode with Pillow: EXIF orientation applied, transparency composited onto white, RGB.
2. `smart_resize`: height and width rounded to multiples of 32 (patch 16 x merge 2) with the pixel count kept within
   [65536, `JADE_IMAGE_MAX_PIXELS`]; the aspect ratio must be below 200.
3. Resize with torchvision's uint8 bicubic with antialiasing (skipped when the size already fits).
4. Normalize: `(x / 255 - 0.5) / 0.5` (mean = std = 0.5).
5. Cut into 16 x 16 patches in 2 x 2 merge-block order, each repeated over the 2 temporal slots.

Prompt tokens per image = (H / 32) x (W / 32) after the resize: a 1280 x 720 screenshot is 880 tokens, a 3840 x 2160
one 8160, a 256 x 256 image 64.

## How an image reaches the engine

- **Request**: `image_url` parts (`{"type": "image_url", "image_url": {"url": ...}}`; `input_image` and `image` parts
  too) in any message. The URL is a `data:image/...;base64,` URL (PNG, JPEG, WebP, GIF, ...) or an http(s) URL the
  server fetches (30 s timeout). Video and audio parts are a 400.
- **Template**: the chat template writes `<|vision_start|><|image_pad|><|vision_end|>` per image; the server expands
  the single pad (`248056`) to one pad per merged token (`chat.py`, `expand_images`).
- **Tower**: `Vision.rows` encodes each image once (one image at a time on the tower) and caches the rows by
  sha256(encoded bytes, max_pixels).
- **Rows file**: the server writes all of the prompt's image rows into one file and passes `img=<path>` on the `G`
  line (`docs/serve-protocol.md`: header `MLIMG1`, the merged grid of each image, then bf16 rows `[tokens][2048]`).
- **Engine** (`src/image.c`): image k is the k-th run of pad ids; a count or a run length that does not match its grid
  ends the request with `reason=error`. The rows replace the token embeddings of the run's cells (PLE still reads the
  pad ids, as the reference model does). Positions are M-RoPE: text at position p is (p, p, p); image row j of a
  gh x gw grid starting at p is (p, p + j / gw, p + j % gw); the text after it continues at p + max(gh, gw).
  The RoPE table rows of image prompts are rebuilt only when the image layout differs from the last one.
- **Prefix reuse**: checkpoints compare images by content hash, so later turns of a chat with images reuse the prefix
  as text chats do. Shared-prefix positions (`ck=`) are never placed inside an image.
- **Failures**: an unreadable image is a 400; a tower failure is a 500 for that request (the engine is not involved).

pi sends images when the provider's model entry lists `"input": ["text", "image"]`.

## Weights

`visual.safetensors` is the `model.visual.*` tensors of the official checkpoint Qwen/Qwen4-35B-A3B (revision
`c93e56b`), cut out of its shards by HTTP range requests so that the 33 shards (~70 GB) need not be downloaded:

    python3 tools/fetch_vision.py          # -> $JADE_DATA/vision/visual.safetensors, sha256 checked

`tools/download.sh` runs it as part of the full download (`./setup.sh --vision`; without `--vision` it is skipped). (A `mmproj-*.gguf` in the same directory, if present, is
another packaging of the tower and is not used by jade.)
