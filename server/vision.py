"""Image input: loading, the official preprocessing and the Qwen4 vision tower (PyTorch).

The tower is HF transformers' Qwen4MoeVisionModel written out with the same ops in the same order and dtype (bf16
weights, fp32 rotary and position-embedding sums), so its output matches the reference. Preprocessing follows the
checkpoint's Qwen2VLImageProcessorFast: smart_resize to multiples of 32 within [shortest_edge, longest_edge] pixels,
torchvision's bicubic antialiased resize of the uint8 image, (x / 255 - 0.5) / 0.5, 16x16 patches in 2x2 merge-block
order, each repeated over the 2 temporal slots.

The result per image is its merged-patch embeddings [h * w, 2048] (bf16) with the merged grid (h, w): the rows the
language model takes in place of the image's <|image_pad|> tokens, in that order (row-major over the grid).
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import math
import os
import threading
import urllib.request

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from config import env

PATCH, TPATCH, MERGE = 16, 2, 2
FACTOR = PATCH * MERGE
MIN_PIXELS, MAX_PIXELS = 65536, 16777216          # preprocessor_config.json size.shortest_edge / longest_edge
MAX_FETCH = int(env("IMAGE_MAX_BYTES", 32 << 20))   # an image's encoded bytes, at most
Image.MAX_IMAGE_PIXELS = 1 << 28


class ImageError(ValueError):
    """An image the request carries that cannot be read (a 400)."""


def fetch(url: str, timeout: float = 30.0) -> bytes:
    """The encoded bytes of a data: URL (base64) or an http(s) URL."""
    if not isinstance(url, str) or not url:
        raise ImageError("image_url.url must be a non-empty string")
    if url.startswith("data:"):
        head, sep, payload = url.partition(",")
        if not sep or ";base64" not in head:
            raise ImageError("a data: image URL must be base64 (data:image/...;base64,...)")
        try:
            raw = base64.b64decode(payload, validate=False)
        except (binascii.Error, ValueError) as e:
            raise ImageError(f"bad base64 in the image data URL: {e}") from None
    elif url.startswith(("http://", "https://")):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "jade"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read(MAX_FETCH + 1)
        except Exception as e:   # noqa: BLE001 - any fetch failure is the client's image
            raise ImageError(f"cannot fetch the image {url[:200]}: {e}") from None
    else:
        raise ImageError("image_url.url must be a data: URL or an http(s) URL")
    if len(raw) > MAX_FETCH:
        raise ImageError(f"the image is larger than {MAX_FETCH} bytes")
    return raw


def decode(raw: bytes) -> Image.Image:
    """Encoded bytes as an RGB image: EXIF orientation applied, transparency composited onto white (transformers'
    load_image + convert_to_rgb)."""
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)
        if "A" in img.getbands() or img.info.get("transparency") is not None:
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        return img.convert("RGB")
    except Exception as e:   # noqa: BLE001
        raise ImageError(f"cannot decode the image: {e}") from None


def smart_resize(h: int, w: int, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    if max(h, w) / min(h, w) > 200:
        raise ImageError(f"the image's aspect ratio must be below 200, got {max(h, w) / min(h, w):.0f}")
    hb, wb = round(h / FACTOR) * FACTOR, round(w / FACTOR) * FACTOR
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(FACTOR, math.floor(h / beta / FACTOR) * FACTOR)
        wb = max(FACTOR, math.floor(w / beta / FACTOR) * FACTOR)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / FACTOR) * FACTOR
        wb = math.ceil(w * beta / FACTOR) * FACTOR
    return hb, wb


def load_image(url: str) -> Image.Image:
    return decode(fetch(url))


def merged_grid(img: Image.Image, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """The merged (h, w) grid an image gets: its token count is h * w."""
    hb, wb = smart_resize(img.height, img.width, max_pixels=max_pixels)
    return hb // FACTOR, wb // FACTOR


def preprocess(img: Image.Image, max_pixels: int = MAX_PIXELS) -> tuple[torch.Tensor, int, int]:
    """pixel_values [gh * gw, 3 * 2 * 16 * 16] (fp32) and the patch grid (gh, gw)."""
    import numpy as np
    x = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).contiguous()   # [3, H, W] uint8
    hb, wb = smart_resize(x.shape[1], x.shape[2], max_pixels=max_pixels)
    if (hb, wb) != tuple(x.shape[1:]):
        # torchvision's resize_image: uint8 bicubic with antialias runs natively on the CPU
        x = F.interpolate(x[None], size=[hb, wb], mode="bicubic", align_corners=False, antialias=True)[0]
    x = (x.to(torch.float32) - 127.5) / 127.5   # fused rescale + normalize: mean = std = 0.5 * 255
    gh, gw = hb // PATCH, wb // PATCH
    p = x.reshape(3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH).permute(1, 4, 2, 5, 0, 3, 6)
    p = p.unsqueeze(5).expand(-1, -1, -1, -1, -1, TPATCH, -1, -1).reshape(gh * gw, 3 * TPATCH * PATCH * PATCH)
    return p, gh, gw


def _rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), dim=-1)


class VisionTower:
    """The vision tower on one device. encode() is serialized (one image at a time)."""

    def __init__(self, path: str, config: dict, device: str, dtype: torch.dtype = torch.bfloat16):
        from safetensors import safe_open
        vc = config["vision_config"]
        self.depth, self.dim, self.heads = vc["depth"], vc["hidden_size"], vc["num_heads"]
        self.hd = self.dim // self.heads
        self.side = int(vc["num_position_embeddings"] ** 0.5)
        self.out_dim = vc["out_hidden_size"]
        assert vc["patch_size"] == PATCH and vc["temporal_patch_size"] == TPATCH and vc["spatial_merge_size"] == MERGE
        assert vc["hidden_act"] == "gelu_pytorch_tanh" and not vc.get("deepstack_visual_indexes")
        self.device = torch.device(device)
        self.w = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual."):
                    self.w[k[len("model.visual."):]] = f.get_tensor(k).to(self.device, dtype)
        theta = (vc.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        sd = self.hd // 2
        self.inv_freq = (1.0 / theta ** (torch.arange(0, sd, 2, dtype=torch.float) / sd)).to(self.device)
        self.lock = threading.Lock()

    def _ln(self, x, name):
        return F.layer_norm(x, (x.shape[-1],), self.w[name + ".weight"], self.w[name + ".bias"], 1e-6)

    def _lin(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _block_order(self, gh, gw):
        """(row, col) of each patch in 2x2 merge-block order."""
        r = torch.arange(gh, device=self.device)[:, None].expand(gh, gw)
        c = torch.arange(gw, device=self.device)[None, :].expand(gh, gw)
        shape = (gh // MERGE, MERGE, gw // MERGE, MERGE)
        return r.reshape(shape).transpose(1, 2).flatten(), c.reshape(shape).transpose(1, 2).flatten()

    def _pos_embed(self, row, col, gh, gw):
        """The learned 48x48 position table resampled to (gh, gw): bilinear, align_corners."""
        def axis(idx, size):
            src = idx.to(torch.float32) * (self.side - 1) / max(size - 1, 1)
            fl = torch.floor(src)
            off = torch.arange(0, 2, device=self.device)
            taps = (fl.long()[:, None] + off).clamp(0, self.side - 1)
            wts = (1 - (src[:, None] - fl[:, None] - off).abs()).clamp(min=0)
            return taps, wts
        ht, hw = axis(row, gh)
        wt, ww = axis(col, gw)
        idx = (ht[:, :, None] * self.side + wt[:, None, :]).reshape(-1, 4)
        wts = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
        return (F.embedding(idx, self.w["pos_embed.weight"]) * wts[:, :, None]).sum(1)

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        with self.lock:
            n = gh * gw
            x = pixels.to(self.device, self.w["patch_embed.proj.weight"].dtype).view(-1, 3, TPATCH, PATCH, PATCH)
            x = F.conv3d(x, self.w["patch_embed.proj.weight"], self.w["patch_embed.proj.bias"], stride=(TPATCH, PATCH, PATCH))
            x = x.view(-1, self.dim)
            row, col = self._block_order(gh, gw)
            x = x + self._pos_embed(row, col, gh, gw).to(x.dtype)
            freqs = torch.stack([row, col], -1)[..., None].float() * self.inv_freq   # [n, 2, hd / 4]
            freqs = freqs.flatten(1)
            cos = torch.cat([freqs.cos(), freqs.cos()], -1)[:, None, :]
            sin = torch.cat([freqs.sin(), freqs.sin()], -1)[:, None, :]
            for i in range(self.depth):
                b = f"blocks.{i}."
                qkv = self._lin(self._ln(x, b + "norm1"), b + "attn.qkv").reshape(n, 3, self.heads, self.hd)
                q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)
                q = (q.float() * cos + _rotate_half(q.float()) * sin).to(x.dtype)
                k = (k.float() * cos + _rotate_half(k.float()) * sin).to(x.dtype)
                a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                                   scale=self.hd ** -0.5)
                a = a[0].transpose(0, 1).reshape(n, self.dim)
                x = x + self._lin(a, b + "attn.proj")
                hdn = F.gelu(self._lin(self._ln(x, b + "norm2"), b + "mlp.linear_fc1"), approximate="tanh")
                x = x + self._lin(hdn, b + "mlp.linear_fc2")
            x = self._ln(x, "merger.norm").view(-1, self.dim * MERGE * MERGE)
            x = self._lin(F.gelu(self._lin(x, "merger.linear_fc1")), "merger.linear_fc2")
            return x.to(torch.bfloat16)   # [n / 4, out_dim], row-major over the merged grid


BIG_GPU_BYTES = 48 << 30   # a GPU this large (the RTX PRO 6000's 96 GB) holds the engine and the tower together


def pick_device() -> str:
    """JADE_VISION_DEVICE, else the last CUDA device when there are two or more (torch orders the fastest first, so the
    engine has cuda:0 and the tower another card), else cuda:0 when that one GPU has 48 GB or more (the engine takes
    under 60 GB there even at 2M context, the tower ~2 GB), else the CPU: on a 32 GB card the engine fills it, and the
    tower would not fit beside it. Only the chosen device gets a CUDA context."""
    if env("VISION_DEVICE"):
        return env("VISION_DEVICE")
    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    if n >= 2:
        return f"cuda:{n - 1}"
    return "cuda:0" if torch.cuda.get_device_properties(0).total_memory >= BIG_GPU_BYTES else "cpu"


def load_tower(ref_dir: str) -> VisionTower:
    """JADE_VISION_WEIGHTS (the checkpoint's model.visual.* tensors; default <JADE_DATA>/vision/visual.safetensors), on
    pick_device(), computing in JADE_VISION_DTYPE (bf16, as the reference runs, or fp32)."""
    data = os.environ.get("JADE_DATA") or os.path.expanduser("~/jade-data")
    path = env("VISION_WEIGHTS", os.path.join(data, "vision", "visual.safetensors"))
    with open(os.path.join(ref_dir, "config.json")) as f:
        config = json.load(f)
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[env("VISION_DTYPE", "bf16")]
    if dtype == torch.float32:   # true fp32: no TF32 in the matmuls or the patch convolution
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return VisionTower(path, config, pick_device(), dtype)


class Picture:
    """An image of a request: decoded, with the merged grid it gets and the key of its rows in the cache."""

    def __init__(self, img: Image.Image, key: bytes, max_pixels: int):
        self.img, self.key = img, key
        self.gh, self.gw = merged_grid(img, max_pixels)

    @property
    def tokens(self) -> int:
        return self.gh * self.gw


class Vision:
    """Image input for the server: pictures from image URLs, their rows from the tower (cached by content, since a
    chat resends its images every turn), and the rows file the engine reads (docs/serve-protocol.md)."""

    def __init__(self, ref_dir: str):
        import collections
        import hashlib
        self._hash = hashlib.sha256
        self.max_pixels = int(env("IMAGE_MAX_PIXELS", MAX_PIXELS))
        self.tower = load_tower(ref_dir)
        self.cache: "collections.OrderedDict[bytes, torch.Tensor]" = collections.OrderedDict()
        self.cache_bytes, self.cache_max = 0, int(env("VISION_CACHE_MB", 1024)) << 20
        self.cache_lock = threading.Lock()
        self.dir = env("VISION_TMP", "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")

    def picture(self, url: str) -> Picture:
        raw = fetch(url)
        return Picture(decode(raw), self._hash(raw + b"|%d" % self.max_pixels).digest(), self.max_pixels)

    def rows(self, pic: Picture) -> torch.Tensor:
        with self.cache_lock:
            r = self.cache.get(pic.key)
            if r is not None:
                self.cache.move_to_end(pic.key)
                return r
        pixels, gh, gw = preprocess(pic.img, self.max_pixels)
        r = self.tower.encode(pixels, gh, gw).cpu()
        assert r.shape[0] == pic.tokens
        with self.cache_lock:
            if pic.key not in self.cache:
                self.cache[pic.key] = r
                self.cache_bytes += r.numel() * 2
            while self.cache_bytes > self.cache_max and len(self.cache) > 1:
                _, old = self.cache.popitem(last=False)
                self.cache_bytes -= old.numel() * 2
        return r

    def rows_file(self, pics: list[Picture]) -> str:
        """The rows of `pics` in a new file (the caller deletes it)."""
        import struct
        import tempfile
        rows = [self.rows(p) for p in pics]
        fd, path = tempfile.mkstemp(prefix="jade-img-", suffix=".bin", dir=self.dir)
        with os.fdopen(fd, "wb") as f:
            f.write(b"MLIMG1\0\0" + struct.pack("<II", len(pics), self.tower.out_dim))
            for p in pics:
                f.write(struct.pack("<II", p.gh, p.gw))
            for r in rows:
                f.write(r.contiguous().view(torch.int16).numpy().tobytes())
        return path
