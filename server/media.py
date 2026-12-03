"""Image and video input (OpenAI `image_url` / `video_url` parts) → the vision tower's patch bytes, and the expansion of
their prompt placeholders. The rules are zai's serving stack's: the `llm-multimodal` crate of smg @ f23bf087, which
vLLM's Rust frontend runs for this model (vLLM main @ 1b9e16f, rust/Cargo.toml; its Python processor only profiles).

- vision/processors/glm53_flash.rs — geometry (`Params::geometry`: frames aligned to the temporal patch, sides ceil-
  aligned to 28, the pixel budget = token bounds × 2·28·28, a binary search under the cap, content size + zero padding
  on the canvas), the resize (torchvision's antialiased bicubic on the uint8 bytes), the patch layout (`encode`), the
  normalization (`glm_pixel_norm` → `PixelNorm::table_f32`), image / video token budgets (`video_token_budget`).
- registry/glm53_flash.rs — `<|image|>` → N × `<|image|>`; a video's `<|video|>` → per temporal group
  `<|begin_of_image|>` n × `<|image|>` `<|end_of_image|>` + `"{s:.1f} seconds"` (`group_seconds`, else index × the
  seconds a grid); 64 images and 2 videos a request; media in authored order.
- media.rs — the GLM-5 family's video loader (`rate_walk_frame_indices` at 2 fps, at most 2048 frames,
  `numpy_linspace_indices`, `loader_frame_total`, `read_before_the_end`); image decode (EXIF orientation as
  vision/orientation.rs, alpha over white with the integer blend of `composite_over_white` / `apply_transparency`);
  input caps. mp4_metadata.rs — the clip's frame rate and count from the MP4 tables (here also the track rotation,
  which ffmpeg, smg's decoder, applies).

Patch rows are bytes [P, 1176] (per temporal group, per 2×2 merged block row-major, per sub-patch: 3 channels × 2 frames
× 14 × 14), zero past the content; the engine normalizes on device with `Media.norm_table()` (f32, smg's rounding).
Video frames are decoded by NVIDIA DALI on NVDEC (`device="mixed"`: the image's DALI CPU decoder has no H.264);
a clip it cannot decode is a MediaError (HTTP 400). The server calls `Media.items` in worker threads (app.py), off the
event loop; at most MAX_VIDEOS clips are decoded and preprocessed at once, all requests together (NVDEC, ≤ 1 GiB of
sampled frames each). `python server/media.py --selftest [--clip f.mp4 ...]` checks the port against smg's and vLLM's
pinned tests."""
from __future__ import annotations

import base64
import hashlib
import io
import ipaddress
import json
import math
import os
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

IMAGE_ID, VIDEO_ID, BEGIN_IMAGE, END_IMAGE = 154854, 154855, 154830, 154831
PATCH = 1176                                   # bytes a patch row (3 × 2 × 14 × 14)
MAX_IMAGES, MAX_VIDEOS = 64, 2                 # a request (registry `modality_limits`)
LOADER_FPS, LOADER_MAX_FRAMES, FRAMES_PER_GROUP = 2.0, 2048, 2   # the family's loader (registry consts)
MIN_TOKENS, MAX_IMAGE_TOKENS, MAX_VIDEO_TOKENS = 16, 8000, 240_000
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGE_BYTES = VIDEO_BYTES = 256 << 20          # encoded input caps (smg DEFAULT_{IMAGE,VIDEO}_MAX_INPUT_BYTES)
VIDEO_DECODED_BYTES = 1 << 30                  # a clip's sampled RGB frames (DEFAULT_VIDEO_MAX_DECODED_BYTES)
IMAGE_DECODED_BYTES = 512 << 20                # one decoded image (the image crate's allocation limit)
FETCH_TIMEOUT, VIDEO_FETCH_TIMEOUT = 10.0, 30.0   # seconds, connect to last byte (smg DEFAULT_*FETCH_TIMEOUT)
_PNG = b"\x89PNG\r\n\x1a\n"
_VIDEO_SLOTS = threading.BoundedSemaphore(MAX_VIDEOS)   # clips decoded + preprocessed at once, all requests


class MediaError(ValueError):
    """Media the server refuses: HTTP 400."""


# ---------------------------------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class Params:
    """`Params` + `Pixels` of glm53_flash.rs for one modality."""
    patch: int
    merge: int
    temporal: int
    factor: int
    min_pixels: int
    max_pixels: int
    mean: tuple
    std: tuple
    do_resize: bool
    do_rescale: bool
    do_normalize: bool
    rescale: float


def _opt(cfg, key, default):
    v = cfg.get(key)
    return default if v is None else v


def _extra(cfg, key, default):
    """`PreProcessorConfig::extra_usize`: absent → default; a non-negative integer (or an integral float) → it; any
    other value refused (a silent default would move the token geometry)."""
    if key not in cfg:
        return default
    v = cfg[key]
    if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
        return v
    if isinstance(v, float) and 0 <= v <= 0xFFFFFFFF and v == int(v):
        return int(v)
    raise MediaError(f"GLM preprocessor key {key} must be a non-negative integer, got {v!r}")


def video_token_budget(cfg: dict) -> int:
    """A video processor config's `max_image_tokens`; the checkpoint's 240000 when the key is absent or the config is
    an image config used as the fallback."""
    if "video_processor_type" not in cfg or "max_image_tokens" not in cfg:
        return MAX_VIDEO_TOKENS
    return _extra(cfg, "max_image_tokens", MAX_VIDEO_TOKENS)


def params(cfg: dict | None, video: bool) -> Params:
    """`Params::from_config` + `Pixels::from_config` (+ `glm_pixel_norm`'s refusals) of one processor config section."""
    cfg = cfg or {}
    ps = cfg.get("patch_size")
    patch = _opt(ps, "height", 14) if isinstance(ps, dict) else _opt(cfg, "patch_size", 14)
    merge, temporal = _opt(cfg, "merge_size", 2), _opt(cfg, "temporal_patch_size", 2)
    expand = _extra(cfg, "patch_expand_factor", 1)
    if 0 in (patch, merge, temporal, expand):
        raise MediaError("GLM patch, merge, temporal, and expand factors must be positive")
    factor = patch * merge * expand
    ppt = factor * factor * temporal                       # pixels a token
    lo, hi, hi_default = (("min_video_tokens", "max_video_tokens", video_token_budget(cfg)) if video else
                          ("min_image_tokens", "max_image_tokens", MAX_IMAGE_TOKENS))
    min_px = cfg["min_pixels"] if cfg.get("min_pixels") is not None else _extra(cfg, lo, MIN_TOKENS) * ppt
    max_px = cfg["max_pixels"] if cfg.get("max_pixels") is not None else _extra(cfg, hi, hi_default) * ppt
    if min_px == 0 or min_px > max_px:
        raise MediaError("GLM pixel budget must be positive with min <= max")

    def triple(key, default):
        v = cfg.get(key)
        return tuple(float(x) for x in v[:3]) if isinstance(v, list) and len(v) >= 3 else default

    if _opt(cfg, "resample", _opt(cfg, "resampling", 3)) != 3:
        raise MediaError("GLM preprocessing here resizes with the bicubic filter only")
    p = Params(patch, merge, temporal, factor, min_px, max_px, triple("image_mean", CLIP_MEAN),
               triple("image_std", CLIP_STD), bool(_opt(cfg, "do_resize", True)), bool(_opt(cfg, "do_rescale", True)),
               bool(_opt(cfg, "do_normalize", True)), float(_opt(cfg, "rescale_factor", 1.0 / 255.0)))
    bad_norm = p.do_normalize and (not all(math.isfinite(x) for x in p.mean + p.std) or 0.0 in p.std)
    if not math.isfinite(p.rescale) or (p.do_rescale and p.rescale == 0.0) or bad_norm:
        raise MediaError("invalid GLM pixel rescale or normalization values")
    if not np.isfinite(_norm_table(p)).all():
        raise MediaError("GLM pixel transform overflow")
    return p


def _norm_table(p: Params) -> np.ndarray:
    """`pixel_norm` → `PixelNorm::table_f32`: f32 `(byte · scale − offset[c]) / divisor[c]`; with rescale and normalize
    both on, offset = f32(mean) · f32(1 / rescale) and divisor = f32(std) · f32(1 / rescale) (the reference's fused
    rounding)."""
    f = np.float32
    if p.do_rescale and p.do_normalize:
        into = f(1.0 / p.rescale)
        scale, off, div = f(1.0), np.array(p.mean, f) * into, np.array(p.std, f) * into
    elif p.do_rescale:
        scale, off, div = f(p.rescale), np.zeros(3, f), np.ones(3, f)
    elif p.do_normalize:
        scale, off, div = f(1.0), np.array(p.mean, f), np.array(p.std, f)
    else:
        scale, off, div = f(1.0), np.zeros(3, f), np.ones(3, f)
    with np.errstate(all="ignore"):
        return (np.arange(256, dtype=f)[None, :] * scale - off[:, None]) / div[:, None]


# The checkpoint's processor_config.json (nvidia/GLM-5.3-Flash-FP4-Local @ 76348ddb): the pure functions' default.
_SECTION = {"do_rescale": True, "patch_expand_factor": 1, "merge_size": 2, "image_mean": list(CLIP_MEAN),
            "image_std": list(CLIP_STD), "temporal_patch_size": 2, "patch_size": 14, "min_image_tokens": 16}
CHECKPOINT = {"image_processor": dict(_SECTION, max_image_tokens=8000),
              "video_processor": dict(_SECTION, video_processor_type="Glm5NextVideoProcessor",
                                      max_image_tokens=240000, fps=2)}


def _resolve(cfg, video: bool) -> Params:
    if isinstance(cfg, Params):
        return cfg
    if cfg is None:
        cfg = CHECKPOINT["video_processor" if video else "image_processor"]
    return params(cfg, video)


# ------------------------------------------------------------------------------------------------------ geometry
def _round_half_to_even(x: float) -> float:
    """transforms.rs `round_half_to_even` (Rust's `round` is half away from zero; an exact half goes to even)."""
    fl = math.floor(x)
    r = fl + 1.0 if x - fl >= 0.5 else float(fl)
    if abs(x - fl - 0.5) < 1e-9 and int(r) % 2 != 0:
        return r - 1.0
    return r


def geometry(frames: int, height: int, width: int, video: bool, cfg=None):
    """`Params::geometry`: ((target_h, target_w), (content_h, content_w)) for `frames` frames of height × width;
    `cfg` is a processor config section (dict), a Params, or None for the checkpoint's."""
    p = _resolve(cfg, video)
    if frames == 0 or height == 0 or width == 0:
        raise MediaError("GLM dimensions must be positive")
    if max(height, width) / min(height, width) > 200.0:
        raise MediaError(f"GLM aspect ratio must be below 200:1, got {height}x{width}")
    f = p.factor

    def align(v):
        return -(-v // f) * f

    n = max(int(_round_half_to_even(frames / p.temporal)) * p.temporal, p.temporal)
    th, tw = align(height), align(width)
    if n * th * tw < p.min_pixels:
        scale = math.sqrt(p.min_pixels / (float(frames) * float(height) * float(width)))
        th, tw = align(max(math.ceil(height * scale), 1)), align(max(math.ceil(width * scale), 1))
    if n * th * tw > p.max_pixels:
        if n * f * f > p.max_pixels:
            raise MediaError("GLM max_pixels is smaller than one aligned patch")
        low, high, best = 1, height, (f, f)
        while low <= high:
            ch = low + (high - low) // 2
            cand = (align(ch), align(max(width * ch // height, 1)))
            if n * cand[0] * cand[1] <= p.max_pixels:
                best, low = cand, ch + 1
            else:
                high = ch - 1
        th, tw = best
    scale = min(th / height, tw / width)
    if frames * height * width >= p.min_pixels:
        scale = min(scale, 1.0)
    return (th, tw), (min(max(math.floor(height * scale), 1), th), min(max(math.floor(width * scale), 1), tw))


def _input_geometry(p: Params, frames: int, height: int, width: int):
    """`Params::input_geometry`: the budget search under do_resize, else the source itself (on the factor)."""
    if p.do_resize:
        g = geometry(frames, height, width, False, p)
    else:
        if height == 0 or width == 0:
            raise MediaError("GLM dimensions must be positive")
        g = ((height, width), (height, width))
    if g[0][0] % p.factor or g[0][1] % p.factor:
        raise MediaError("GLM canvas is not aligned to the configured factor")
    return g


# ------------------------------------------------------------------------------------------------ pixels → patches
def _resize(frames: np.ndarray, h: int, w: int) -> np.ndarray:
    """[N, H, W, 3] uint8 → [N, h, w, 3]: torchvision's antialiased bicubic on the uint8 tensor, the CPU kernel the
    reference processors run (smg `resize_bicubic_torch_aa_rgb`; pinned in the selftest)."""
    import torch
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as F
    t = torch.from_numpy(np.require(frames, np.uint8, ["C", "W"])).permute(0, 3, 1, 2).contiguous()
    out = F.resize(t, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True)
    assert out.dtype == torch.uint8
    return out.permute(0, 2, 3, 1).contiguous().numpy()


def preprocess_frames(frames, video: bool, cfg=None):
    """`encode`: frames (H×W×3 uint8, one for an image) → (patches uint8 [t·h·w, 3·T·14·14], (t, h, w)). Per
    temporal group of T frames (a frame past the clip's end repeats the last; an image is its frame T times), per
    merged block row-major, per sub-patch (merge_h, merge_w): channel, frame, 14 rows × 14; zero past the content."""
    p = _resolve(cfg, video)
    if not len(frames):
        raise MediaError("no frames")
    if not video and len(frames) != 1:
        raise MediaError("an image is one frame")
    h, w = frames[0].shape[:2]
    for fr in frames:
        if fr.dtype != np.uint8 or fr.ndim != 3 or fr.shape[2] != 3:
            raise MediaError("frames must be H x W x 3 uint8")
        if fr.shape[:2] != (h, w):
            raise MediaError("GLM video frames must have identical dimensions")
    n, T, ps, m = len(frames), p.temporal, p.patch, p.merge
    (th, tw), (ch, cw) = _input_geometry(p, n if video else T, h, w)
    gh, gw, groups = th // ps, tw // ps, -(-n // T)
    per = gh * gw
    out = np.empty((groups * per, 3 * T * ps * ps), np.uint8)
    canvas = np.zeros((T, th, tw, 3), np.uint8)    # the padding is never written: zero bytes
    resize = p.do_resize and (h, w) != (ch, cw)
    chunk = 16 * T                                 # frames resized in one torch call
    for c0 in range(0, n, chunk):
        part = np.stack(frames[c0:c0 + chunk])
        if resize:
            part = _resize(part, ch, cw)
        for g0 in range(0, len(part), T):
            grp, g = part[g0:g0 + T], (c0 + g0) // T
            for t in range(T):
                canvas[t, :ch, :cw] = grp[min(t, len(grp) - 1)]
            dst = out[g * per:(g + 1) * per].reshape(gh // m, gw // m, m, m, 3, T, ps, ps)
            dst[...] = canvas.reshape(T, gh // m, m, ps, gw // m, m, ps, 3).transpose(1, 4, 2, 5, 7, 0, 3, 6)
    return out, (groups, gh, gw)


# ---------------------------------------------------------------------------------------------- frame sampling
def _usize(x: float) -> int:
    """Rust `f64 as usize` (saturating; NaN → 0)."""
    if x != x or x <= 0:
        return 0
    return sys.maxsize if math.isinf(x) else int(x)


def numpy_linspace_indices(start: float, end: float, count: int) -> list:
    """`numpy.linspace(start, end, count, dtype=int)`: i · step + start in float64 (two roundings), the last `end`."""
    if count == 0:
        return []
    if count == 1:
        return [_usize(start)]
    step = (end - start) / (count - 1)
    return [_usize(end) if i + 1 == count else _usize(i * step + start) for i in range(count)]


def rate_walk_frame_indices(total: int, fps: float, rate: float, max_frames: int, tps: int) -> list:
    """media.rs `rate_walk_frame_indices` (the GLM-5 family's loader): trunc(duration · rate) frames, at most
    max_frames, by a walk taking a frame each time the clock reaches the next instant 1 / (tps · rate) s on, up to the
    clip's whole seconds; re-spread by linspace where it took too many or too few; distinct picks ascending."""
    if not (math.isfinite(fps) and fps > 0) or not (math.isfinite(rate) and rate > 0) or tps == 0:
        return []
    last = float(max(total - 1, 0))
    duration = total / fps
    if duration == 0.0:
        duration = float(round((float(total) - 1.0) / fps)) + 1.0     # round(): ties to even
    count = min(_usize(duration * rate), max_frames)
    dpf, max_second = 1.0 / fps, float(math.trunc(duration))
    if total < count:
        picks = [i * total // count for i in range(count)]
    else:
        interval, cur, picks, index = 1.0 / (tps * rate), 0.0, [], 0
        while index < total:   # the first frame whose clock reads `cur` or later, found from the division
            pick = max(_usize(cur / dpf), index)
            while pick > index and (pick - 1) * dpf >= cur:
                pick -= 1
            while pick < total and pick * dpf < cur:
                pick += 1
            if pick >= total:
                break
            cur += interval
            picks.append(pick)
            if cur >= max_second or len(picks) > count:
                break
            index = pick + 1
    if len(picks) < count:
        start, end = (float(picks[0]), float(picks[-1])) if picks else (0.0, last)
        picks = numpy_linspace_indices(start, end, count)
    elif len(picks) > count:
        picks = numpy_linspace_indices(0.0, last, count)
    return sorted(set(picks))


def loader_frame_total(claimed: int, visible: int) -> int:
    """The length the loader works with: a claim ≥ 2 frames longer than what can be read gives way to the visible."""
    return visible if 0 < visible < claimed - 1 else claimed


def read_before_the_end(picks: list, claimed: int, visible: int) -> list:
    return picks if visible >= claimed else [i for i in picks if i < visible]


def loader_frames(claimed: int, visible: int, fps: float, rate: float = LOADER_FPS):
    """(frames the loader works with, its picks) under the family's RateWalk {2048, 2}."""
    total = loader_frame_total(claimed, visible)
    picks = rate_walk_frame_indices(total, fps, rate, LOADER_MAX_FRAMES, FRAMES_PER_GROUP)
    return total, read_before_the_end(picks, claimed, visible)


def group_seconds(source_fps: float, frame_indices: list):
    """registry `group_seconds`: the whole second of each group's first frame (groups = pairs of the distinct picks,
    an odd last repeated); None without a usable rate."""
    if not (math.isfinite(source_fps) and source_fps > 0):
        return None
    distinct = list(dict.fromkeys(frame_indices))
    if not distinct:
        return None
    if len(distinct) % FRAMES_PER_GROUP:
        distinct.append(distinct[-1])
    return [float(math.floor(i / source_fps)) for i in distinct[::FRAMES_PER_GROUP]]


def _stamps(grid_t: int, seconds, sample_fps: float, temporal: int) -> list:
    """A stamp a group: the sampled seconds, else index × the seconds a grid (f32, `video_second_per_grid`)."""
    per = np.float32(temporal / sample_fps)
    seconds = seconds or []
    return [seconds[i] if i < len(seconds) else float(np.float32(i) * per) for i in range(grid_t)]


# ------------------------------------------------------------------------------------------------------ decoding
def _orient(a: np.ndarray, o: int) -> np.ndarray:
    """EXIF orientation as vision/orientation.rs `oriented_rgb8` (2 flip-h, 3 180°, 4 flip-v, 5 transpose, 6 90° cw,
    7 transverse, 8 270° cw); the selftest checks it against PIL's `ImageOps.exif_transpose`."""
    t = a.transpose(1, 0, 2) if o in (5, 6, 7, 8) else a
    rows, cols = {2: (0, 1), 3: (1, 1), 4: (1, 0), 6: (0, 1), 7: (1, 1), 8: (1, 0)}.get(o, (0, 0))
    return np.ascontiguousarray(t[::-1 if rows else 1, ::-1 if cols else 1])


def decode_image(data: bytes) -> np.ndarray:
    """Encoded image → H×W×3 uint8 RGB (smg `decode_frame_bytes` under CompositeOverWhite, the policy vLLM's frontend
    sets for this model): first frame, EXIF orientation applied, 16-bit grey clipped, alpha composited over white with
    `(v·a + 255·(255 − a) + 127) // 255`; a truecolour PNG's tRNS colour key keeps its stored colour."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height * max(len(im.getbands()), 3) > IMAGE_DECODED_BYTES:
            raise MediaError(f"image decoding: {im.width}x{im.height} is too large")
        im.load()
        orientation = im.getexif().get(0x0112, 1)
        if im.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I"):
            a = np.clip(np.asarray(im), 0, 255).astype(np.uint8)
            rgb = np.repeat(a[:, :, None], 3, axis=2)
        elif im.mode in ("RGBA", "LA", "PA") or ("transparency" in im.info and not (
                data[:8] == _PNG and data[12:16] == b"IHDR" and data[25:26] == b"\x02")):
            rgba = np.asarray(im.convert("RGBA")).astype(np.uint32)
            a = rgba[:, :, 3:]
            rgb = ((rgba[:, :, :3] * a + 255 * (255 - a) + 127) // 255).astype(np.uint8)
        else:
            rgb = np.asarray(im.convert("RGB"))
    except MediaError:
        raise
    except Exception as e:  # PIL raises many kinds (UnidentifiedImageError, OSError, DecompressionBombError, ...)
        raise MediaError(f"image decoding: {e}") from None
    return _orient(rgb, orientation if orientation in range(1, 9) else 1)


def _boxes(b: bytes, at: int = 0, end: int | None = None):
    """MP4 boxes of b[at:end] as {kind: [payload, ...]}; None on a malformed size (mp4_metadata.rs `boxes`)."""
    end, out = len(b) if end is None else end, {}
    while at + 8 <= end:
        size, kind, hl = struct.unpack(">I", b[at:at + 4])[0], bytes(b[at + 4:at + 8]), 8
        if size == 1:
            if at + 16 > end:
                return None
            size, hl = struct.unpack(">Q", b[at + 8:at + 16])[0], 16
        elif size == 0:
            size = end - at
        if size < hl or at + size > end:
            return None
        out.setdefault(kind, []).append(b[at + hl:at + size])
        at += size
    return out


def _header(p: bytes):
    """(timescale, duration) of an mvhd / mdhd payload, versions 0 and 1."""
    if p[:1] == b"\x00" and len(p) >= 20:
        return struct.unpack(">II", p[12:20])
    if p[:1] == b"\x01" and len(p) >= 32:
        return struct.unpack(">I", p[20:24])[0], struct.unpack(">Q", p[24:32])[0]
    return None


def mp4_info(data: bytes):
    """mp4_metadata.rs `read`/`parse_moov` for the first video track: (width, height, fps, frames, rotation) or None.
    fps = timescale · samples / media duration (the demuxer's average rate), frames = the sample count (smg's
    `container_frames` = `total_frames` for such a file); rotation = the tkhd matrix's, in degrees clockwise (what
    ffmpeg's autorotation turns the frames by). smg hands a shape its tables do not vouch for (several stts runs, an
    edit list that is not the whole track) to ffprobe; without one, those keep the same table numbers here."""
    top = _boxes(memoryview(data))   # views: the mdat payload is not copied
    if not top or data[4:8] != b"ftyp" or b"moov" not in top:
        return None
    moov = _boxes(top[b"moov"][0])
    if not moov or b"mvhd" not in moov:
        return None
    for trak in moov.get(b"trak", []):
        tb = _boxes(trak)
        mdia = tb and b"mdia" in tb and _boxes(tb[b"mdia"][0])
        if not mdia or b"hdlr" not in mdia or mdia[b"hdlr"][0][8:12] != b"vide":
            continue
        hd = _header(mdia.get(b"mdhd", [b""])[0])
        minf = b"minf" in mdia and _boxes(mdia[b"minf"][0])
        stbl = minf and b"stbl" in minf and _boxes(minf[b"stbl"][0])
        if not hd or not stbl or not hd[0] or not hd[1] or hd[0] > 0x7FFFFFFF:
            return None
        stsd, sz = stbl.get(b"stsd", [b""])[0], (stbl.get(b"stsz") or stbl.get(b"stz2") or [b""])[0]
        if len(stsd) < 8 + 36 or len(sz) < 12:
            return None
        w, h = struct.unpack(">HH", stsd[8 + 8 + 24:8 + 8 + 28])
        count = struct.unpack(">I", sz[8:12])[0]
        if not (w and h and count):
            return None            # fragmented MP4 (samples in moof) or no size
        rotation, tk = 0, tb.get(b"tkhd", [b""])[0]
        mat_at = 40 if tk[:1] == b"\x00" else 52
        if len(tk) >= mat_at + 36:
            a, b = struct.unpack(">2i", tk[mat_at:mat_at + 8])     # [a b u; c d v; x y w], ffmpeg's theta
            rotation = round(math.degrees(math.atan2(b, a))) % 360
        g = math.gcd(hd[0] * count, hd[1])
        return w, h, (hd[0] * count // g) / (hd[1] // g), count, rotation
    return None


def _decode_video(data: bytes, picks: list) -> np.ndarray:
    """The picked frames, [F, H, W, 3] uint8 RGB, by DALI's video decoder on NVDEC (the frames as the container
    stores them; the track rotation is applied by the caller)."""
    try:
        from nvidia.dali import backend, fn, pipeline_def, types
    except Exception as e:
        raise MediaError(f"video decoding: NVIDIA DALI is not available ({e})") from None
    decode = getattr(getattr(fn, "decoders", None), "video", None) or fn.experimental.decoders.video

    @pipeline_def(batch_size=1, num_threads=2, device_id=0, prefetch_queue_depth=1)
    def pipe():
        return decode(fn.external_source(name="enc", dtype=types.UINT8, ndim=1), device="mixed", frames=list(picks))

    p = None
    try:
        p = pipe()
        p.build()
        p.feed_input("enc", [np.frombuffer(data, np.uint8)])
        out, = p.run()
        frames = np.array(out.as_cpu().as_array()[0])
    except Exception as e:  # DALI's text: the operator's traceback, then the reason after "encountered:"
        lines = [ln.strip() for ln in str(e).splitlines() if ln.strip()]
        at = next((i + 1 for i, ln in enumerate(lines) if ln.startswith("encountered")), 0)
        raise MediaError(f"video decoding: {lines[at] if at < len(lines) else type(e).__name__}") from None
    finally:
        del p
        try:
            backend.ReleaseUnusedMemory()
        except Exception:
            pass
    if frames.ndim != 4 or frames.shape[0] != len(picks) or frames.shape[3] != 3:
        raise MediaError(f"video decoding: got frames of shape {frames.shape} for {len(picks)} picks")
    return frames


# --------------------------------------------------------------------------------------------------------- fetch
class _NoPrivateRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check_url(url: str):
    """smg's default: a fetch reaches only public addresses (no loopback, private, link-local, reserved)."""
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise MediaError(f"media URL must be http(s) or data:, got {url[:80]!r}")
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(u.hostname, u.port or 443, proto=socket.IPPROTO_TCP)}
    except OSError as e:
        raise MediaError(f"fetching {url[:80]!r}: {e}") from None
    if any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addrs):
        raise MediaError(f"fetching {url[:80]!r}: the host is not a public address")


def fetch(url: str, cap: int, timeout: float, allow_private: bool = False) -> bytes:
    """data: (base64 or percent-encoded) or http(s) with a deadline (connect to last byte) and a size cap."""
    if url[:5].lower() == "data:":
        head, sep, payload = url[5:].partition(",")
        if not sep:
            raise MediaError("malformed data: URL")
        if head.lower().endswith(";base64"):
            if len(payload) // 4 * 3 > cap + 3:
                raise MediaError(f"media is larger than {cap} bytes")
            try:
                data = base64.b64decode(payload)
            except ValueError as e:
                raise MediaError(f"data: URL: {e}") from None
        else:
            data = urllib.parse.unquote_to_bytes(payload)
        if len(data) > cap:
            raise MediaError(f"media is larger than {cap} bytes")
        return data
    if allow_private:
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise MediaError(f"media URL must be http(s) or data:, got {url[:80]!r}")
        opener = urllib.request.build_opener()
    else:
        _check_url(url)
        opener = urllib.request.build_opener(_NoPrivateRedirects)
    deadline, buf = time.monotonic() + timeout, bytearray()
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "glm53f-plus"}), timeout=timeout) as r:
            if int(r.headers.get("Content-Length") or 0) > cap:
                raise MediaError(f"media is larger than {cap} bytes")
            while chunk := r.read(1 << 20):
                buf += chunk
                if len(buf) > cap:
                    raise MediaError(f"media is larger than {cap} bytes")
                if time.monotonic() > deadline:
                    raise MediaError(f"fetching {url[:80]!r}: over {timeout:g} s")
    except MediaError:
        raise
    except urllib.error.HTTPError as e:
        raise MediaError(f"fetching {url[:80]!r}: HTTP {e.code}") from None
    except Exception as e:
        raise MediaError(f"fetching {url[:80]!r}: {e}") from None
    return bytes(buf)


# ----------------------------------------------------------------------------------------------------------- API
@dataclass
class Item:
    """One image or video part, preprocessed. The patch bytes are let go (patches = None, the common scheduler's
    _release) once the prefill has fed all the item's rows — a video's after its last temporal group; kind, grid,
    seconds and digest stay (prefix reuse), and tokens / group_tokens read the grid."""
    kind: str               # "image" | "video"
    patches: np.ndarray     # uint8 [P, 1176], P = t·h·w; None once fed
    grid: tuple             # (t, h, w) in patches; a video's t = its temporal groups
    seconds: list           # video: one stamp a group; image: []
    digest: str             # sha256 over kind, grid and the patch bytes

    @property
    def tokens(self) -> int:
        return self.grid[0] * self.grid[1] * self.grid[2] // 4

    @property
    def group_tokens(self) -> int:
        return self.grid[1] * self.grid[2] // 4


@dataclass
class Span:
    """A contiguous run of feature tokens in the expanded prompt."""
    item: int               # item index
    group: int              # temporal group (image: 0)
    row: int                # first prompt position of the run
    n: int                  # tokens (the group's h·w / 4)


def _digest(kind: str, grid, patches: np.ndarray) -> str:
    h = hashlib.sha256(kind.encode())
    h.update(struct.pack("<3q", *grid))
    h.update(memoryview(np.ascontiguousarray(patches)).cast("B"))
    return h.hexdigest()


def expand_prompt(ids, items, encode):
    """Rendered prompt ids (one IMAGE_ID per image part, one VIDEO_ID per video part, in order) → (expanded ids,
    spans). An image's placeholder becomes its tokens; a video's, per group: BEGIN_IMAGE, its tokens, END_IMAGE and
    encode(f"{second:.1f} seconds") (the template's begin/end_of_video around it stay)."""
    out, spans, k, stamp = [], [], 0, {}
    for tok in ids:
        if tok != IMAGE_ID and tok != VIDEO_ID:
            out.append(tok)
            continue
        if k >= len(items):
            raise MediaError("the prompt has more media placeholders than media parts")
        it = items[k]
        if (tok == IMAGE_ID) != (it.kind == "image"):
            raise MediaError(f"media placeholder {k} does not match its part ({it.kind})")
        if it.kind == "image":
            spans.append(Span(k, 0, len(out), it.tokens))
            out.extend([IMAGE_ID] * it.tokens)
        else:
            n = it.group_tokens
            for g in range(it.grid[0]):
                out.append(BEGIN_IMAGE)
                spans.append(Span(k, g, len(out), n))
                out.extend([IMAGE_ID] * n)
                out.append(END_IMAGE)
                text = f"{it.seconds[g]:.1f} seconds"
                if text not in stamp:
                    stamp[text] = list(encode(text))
                out.extend(stamp[text])
        k += 1
    if k != len(items):
        raise MediaError(f"{len(items) - k} media parts have no placeholder in the prompt")
    return out, spans


def _part(part):
    """(kind, url, fps) of an image / video content part; None for any other part."""
    if not isinstance(part, dict):
        return None
    t = part.get("type")
    kind = {"image_url": "image", "image": "image", "video_url": "video", "video": "video"}.get(t)
    if kind is None:
        return None
    src = part.get(t) or part.get(kind + "_url") or part.get("url")
    url = src.get("url") if isinstance(src, dict) else src
    if not isinstance(url, str) or not url:
        raise MediaError(f"a {t} part needs a url")
    fps = (src.get("fps") if isinstance(src, dict) else None) or part.get("fps")
    if fps is not None and not (isinstance(fps, (int, float)) and math.isfinite(fps) and fps > 0):
        raise MediaError(f"video fps must be a positive number, got {fps!r}")
    return kind, url, fps


class Media:
    def __init__(self, model_dir: str, allow_private_hosts: bool = False, workers: int = 8):
        with open(os.path.join(model_dir, "processor_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        image = cfg.get("image_processor") or cfg
        self.image = params(image, False)
        self.video = params(cfg.get("video_processor") or image, True)
        self._table = _norm_table(self.image)
        if not np.array_equal(self._table.view(np.uint32), _norm_table(self.video).view(np.uint32)):
            raise MediaError("image and video normalization differ: the engine takes one table")
        self.allow_private, self.workers = allow_private_hosts, workers

    def norm_table(self) -> np.ndarray:
        """float32 [3, 256]: channel c, byte v → the f32 the reference's processor feeds the tower."""
        return self._table.copy()

    def items(self, parts) -> list:
        """OpenAI content parts in authored order → one Item per image / video part (other parts skipped)."""
        jobs = [j for j in map(_part, parts) if j]
        ni = sum(1 for j in jobs if j[0] == "image")
        if ni > MAX_IMAGES or len(jobs) - ni > MAX_VIDEOS:
            raise MediaError(f"at most {MAX_IMAGES} images and {MAX_VIDEOS} videos a request, "
                             f"got {ni} and {len(jobs) - ni}")
        if len(jobs) <= 1:
            return [self._item(*j) for j in jobs]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(self.workers, len(jobs))) as ex:
            return list(ex.map(lambda j: self._item(*j), jobs))

    def _item(self, kind: str, url: str, fps) -> Item:
        if kind == "image":
            px = decode_image(fetch(url, IMAGE_BYTES, FETCH_TIMEOUT, self.allow_private))
            patches, grid = preprocess_frames([px], False, self.image)
            return Item(kind, patches, grid, [], _digest(kind, grid, patches))
        data = fetch(url, VIDEO_BYTES, VIDEO_FETCH_TIMEOUT, self.allow_private)
        with _VIDEO_SLOTS:  # the decoded frames are let go inside
            frames, seconds = self.video_frames(data, fps)
            patches, grid = preprocess_frames(frames, True, self.video)
            del frames
        seconds = _stamps(grid[0], seconds, float(fps or LOADER_FPS), self.video.temporal)
        return Item(kind, patches, grid, seconds, _digest(kind, grid, patches))

    def video_frames(self, data: bytes, fps=None):
        """Encoded clip → (the loader's frames as H×W×3 uint8, their group seconds). Sampled at `fps` (the request's)
        or the loader's 2 a second."""
        info = mp4_info(data)
        if info is None:
            raise MediaError("video decoding: needs an MP4 / MOV clip with its sample tables (frame rate and count)")
        w, h, src_fps, count, rotation = info
        rate = float(fps or LOADER_FPS)
        _, picks = loader_frames(count, count, src_fps, rate)
        if not picks:
            raise MediaError(f"video: {count} frames at {src_fps:g} fps: shorter than one sampling interval at "
                             f"{rate:g} frames a second ({1.0 / rate:.3f} s)")
        if len(picks) * w * h * 3 > VIDEO_DECODED_BYTES:
            raise MediaError(f"video: {len(picks)} sampled {w}x{h} frames exceed {VIDEO_DECODED_BYTES} decoded bytes")
        dec = _decode_video(data, picks)
        k = {90: -1, 180: 2, 270: 1}.get(rotation, 0)   # np.rot90 k: -1 = 90° clockwise
        frames = [np.ascontiguousarray(np.rot90(f, k)) if k else f for f in dec]
        return frames, group_seconds(src_fps, picks)

    def expand(self, ids, items, encode):
        return expand_prompt(ids, items, encode)


# ------------------------------------------------------------------------------------------------------ selftest
# ---- the engine side: a request's media through the prefill chunks (engine/src/model/vision.h, model.h hook) ----------
class Plan:
    """A request's preprocessed media and where its feature rows sit in the expanded prompt (expand()'s spans)."""

    def __init__(self, items, spans):
        self.items, self.spans = items, spans

    def key(self, ids):
        """The prompt's identity for prefix reuse: feature rows of different media share their token ids, so a prefix
        match must compare the media too — ids with each run's (digest, group) appended at its first row."""
        k = list(ids)
        for sp in self.spans:
            k[sp.row] = (k[sp.row], self.items[sp.item].digest, sp.group)
        return k


# (digest, group) whose embeddings the tower's out() holds (the engine's one buffer, all requests). A group whose rows
# run across a chunk boundary is encoded once: its item keeps its patches until its last row is fed (the scheduler's
# _media_fed after this chunk), so a group another request's encode displaced in between is encoded again from them.
_HELD = [None]


def feed(eng, plan, c0, c1):
    """Before the prefill step of prompt rows [c0, c1): the tower (rank 0's engine, called directly — the patch bytes
    stay off the command link) encodes the temporal groups the chunk needs, their rows go to the staging rows in
    prompt order, and the step gets its given rows (through the link: rank 1 writes zeros there). Engine binding
    (tests/bind/engine.cpp, model's): vision_encode(uint8 [P, 1176] cpu tensor, [[t, h, w]]), vision_stage(r0, n,
    d0), set_input_embeds(rows)."""
    import torch
    direct = getattr(eng, "eng", eng)  # server/link.py Mirror → the local engine
    rows = []
    for sp in plan.spans:
        lo, hi = max(c0, sp.row), min(c1, sp.row + sp.n)
        if lo >= hi:
            continue
        it = plan.items[sp.item]
        if _HELD[0] != (it.digest, sp.group):  # a group running across a chunk boundary is encoded once
            _, h, w = it.grid
            g = h * w
            direct.vision_encode(torch.from_numpy(it.patches[sp.group * g:(sp.group + 1) * g]), [[1, h, w]])
            _HELD[0] = (it.digest, sp.group)
        direct.vision_stage(lo - sp.row, hi - lo, len(rows))
        rows += range(lo - c0, hi - c0)
    if rows:
        eng.set_input_embeds(rows)


def _lcg_bytes(n: int, seed: int) -> bytes:
    """smg lib.rs `lcg_bytes`: state = state · 1103515245 + 12345 (31 bits), byte = bits 16..24."""
    out, s = bytearray(n), seed
    for i in range(n):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = (s >> 16) & 0xFF
    return bytes(out)


def _cfg(max_tokens, **kw):  # glm53_flash.rs tests' `config()`
    return dict({"do_resize": True, "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
                 "patch_expand_factor": 1, "min_image_tokens": 16, "max_image_tokens": max_tokens}, **kw)


def _pins():
    """smg @ f23bf087 glm53_flash.rs (processor, registry) and media/tests/video_sampling.rs, vLLM @ 1b9e16f
    test_glm5next.py and the Rust frontend's GLM video test: name → check."""
    VC, ppt = CHECKPOINT["video_processor"], 2 * 28 * 28

    def video_budget():
        p = params(VC, True)
        assert (p.max_pixels, p.min_pixels) == (240000 * ppt, 16 * ppt)
        assert geometry(32, 2060, 3416, True, VC)[0] == (2072, 3416)
        for tokens, side in ((14400, 3360), (40000, 5600)):
            c = dict(VC, max_image_tokens=tokens)
            assert params(c, True).max_pixels == tokens * ppt and geometry(2, 5600, 5600, True, c)[0] == (side, side)
        assert params(_cfg(8000), True).max_pixels == 240000 * ppt
        assert params(dict(VC, max_video_tokens=50000), True).max_pixels == 50000 * ppt

    def geometry_edges():
        assert geometry(512, 2160, 3840, True, _cfg(240000))[0] == (644, 1120)
        assert geometry(1, 1, 1, True, _cfg(240000))[0] == (168, 168)
        assert geometry(2, 1, 1, False, _cfg(8000, patch_expand_factor=2))[0] == (224, 224)

    def content_padding():
        img = np.zeros((200, 400, 3), np.uint8)
        img[..., 0] = 255
        pt, grid = preprocess_frames([img], False, _cfg(8000))
        assert grid == (1, 16, 30), grid
        pad = np.float32(-CLIP_MEAN[0] / CLIP_STD[0])
        assert (np.abs(_norm_table(params(_cfg(8000), False))[0][pt[:, :392]] - pad) < 1e-5).any()

    def gather():
        for w, h, rz in ((56, 84, False), (173, 149, True)):
            frames = [np.frombuffer(_lcg_bytes(w * h * 3, s), np.uint8).reshape(h, w, 3) for s in range(4)]
            lists = [f.tolist() for f in frames]
            for T, count in ((2, 3), (3, 4), (3, 2), (2, 1)):
                p = params(_cfg(240000, do_resize=rz, temporal_patch_size=T), True)
                (th, tw), content = _input_geometry(p, count, h, w)
                assert content == (h, w)
                got, _ = preprocess_frames(frames[:count], True, p)
                exp = bytearray()
                for g0 in range(0, count, T):
                    grp = lists[g0:min(g0 + T, count)]
                    for br in range(th // 28):
                        for bc in range(tw // 28):
                            for mh in (0, 1):
                                for mw in (0, 1):
                                    top, left = br * 28 + mh * 14, bc * 28 + mw * 14
                                    for ch in range(3):
                                        for t in range(T):
                                            fr = grp[min(t, len(grp) - 1)]
                                            for y in range(top, top + 14):
                                                for x in range(left, left + 14):
                                                    exp.append(fr[y][x][ch] if y < h and x < w else 0)
                assert got.tobytes() == bytes(exp), f"{w}x{h} T={T} n={count}"

    def normalized_bytes():
        img = np.empty((28, 28, 3), np.uint8)
        img[:] = (255, 128, 7)
        c = _cfg(8000, do_resize=False)
        pt, _ = preprocess_frames([img], False, c)
        assert (pt[0, 0], pt[0, 392], pt[0, 784]) == (255, 128, 7)
        tbl, into = _norm_table(params(c, False)), np.float32(1.0 / (1.0 / 255.0))
        for ch in range(3):
            ref = (np.arange(256, dtype=np.float32) - np.float32(CLIP_MEAN[ch]) * into) / (np.float32(CLIP_STD[ch]) * into)
            assert np.array_equal(tbl[ch].view(np.uint32), ref.view(np.uint32)), ch

    def aspect_ratio():
        try:
            geometry(1, 1, 250000, False, _cfg(8000))
            raise AssertionError("1x250000 accepted")
        except MediaError as e:
            assert "aspect ratio" in str(e)
        geometry(1, 10, 1990, False, _cfg(8000))

    def resize_kernel():
        cases = ((2, 2, 11, "58b97a38d107b21c7635038b616e5fd0593204b93b82bdca5ddf413f20c7866d",
                  ((597, 132, 133), (600, 132, 133), (626, 123, 122), (653, 152, 153), (660, 172, 171),
                   (902, 163, 164), (1040, 97, 98), (1292, 85, 84), (1490, 205, 204), (1689, 253, 252),
                   (1692, 253, 252), (1718, 98, 99), (1745, 225, 224), (1752, 3, 4))),
                 (7, 5, 13, "aaf8d4df4d527fe8ad579d91011a959e53427463ffcdf8331683256ac2838e7b",
                  ((662, 205, 206), (1157, 155, 154), (1260, 24, 25), (1315, 33, 34), (1702, 89, 90))))
        for w, h, seed, digest, diffs in cases:
            out = _resize(np.frombuffer(_lcg_bytes(w * h * 3, seed), np.uint8).reshape(1, h, w, 3), 28, 28)[0]
            out = out.tobytes()
            assert all(out[i] == ref for i, _, ref in diffs), f"{w}x{h}"
            assert hashlib.sha256(out).hexdigest() == digest, f"{w}x{h}"

    def timestamps():
        enc = lambda s: [1000 + b for b in s.encode()]  # noqa: E731 — the tests' byte tokenizer

        def group(s, n=2):
            return [BEGIN_IMAGE] + [IMAGE_ID] * n + [END_IMAGE] + enc(f"{s} seconds")
        sampled = _stamps(4, group_seconds(30.0, [0, 8, 17, 26, 35, 44, 53, 62]), 2.0, 2)
        ids, _ = expand_prompt([VIDEO_ID], [Item("video", np.zeros((32, PATCH), np.uint8), (4, 2, 4), sampled, "")],
                               enc)
        assert ids == sum((group(s) for s in ("0.0", "0.0", "1.0", "1.0")), [])
        ids, _ = expand_prompt([VIDEO_ID], [Item("video", np.zeros((32, PATCH), np.uint8), (4, 2, 4),
                                                 _stamps(4, None, 2.0, 2), "")], enc)
        assert ids == sum((group(s) for s in ("0.0", "1.0", "2.0", "3.0")), [])
        ids, spans = expand_prompt([VIDEO_ID], [Item("video", np.zeros((16, PATCH), np.uint8), (2, 2, 4),
                                                     _stamps(2, None, 2.0, 2), "")], enc)
        assert [(s.row, s.n) for s in spans] == [(1, 2), (16, 2)] and ids[0] == BEGIN_IMAGE
        assert ids[1] == IMAGE_ID and ids[3] == END_IMAGE and ids[4:15] == enc("0.0 seconds")
        assert _stamps(4, None, 1.0, 2) == [0.0, 2.0, 4.0, 6.0]  # vLLM frontend: 1 fps clip, no sampling info
        img = Item("image", np.zeros((24, PATCH), np.uint8), (1, 4, 6), [], "")
        ids, spans = expand_prompt([7, IMAGE_ID, 8, VIDEO_ID, 9], [img, Item(
            "video", np.zeros((16, PATCH), np.uint8), (2, 2, 4), [0.0, 1.0], "")], enc)
        assert [(s.item, s.group, s.row, s.n) for s in spans] == [(0, 0, 1, 6), (1, 0, 9, 2), (1, 1, 24, 2)]
        assert ids[:8] == [7] + [IMAGE_ID] * 6 + [8] and ids[-1] == 9 and len(ids) == 8 + 2 * 15 + 1

    def rate_walk():
        cases = ((32, 8.0, 2.0, 2048, [0, 4, 8, 13, 17, 22, 26, 31]),
                 (50, 10.0, 2.0, 2048, [0, 5, 10, 16, 21, 27, 32, 38, 43, 49]),
                 (36, 12.0, 2.0, 2048, [0, 7, 14, 21, 28, 35]),
                 (278, 30.0, 2.0, 2048, [0, 16, 32, 48, 65, 81, 97, 114, 130, 146, 162, 179, 195, 211, 228, 244, 260,
                                         277]),
                 (7, 1.0, 2.0, 2048, list(range(7))), (3, 1.0, 2.0, 2048, [0, 1, 2]),
                 (12, 2.0, 2.0, 2048, list(range(12))), (2, 2.0, 2.0, 2048, [0, 1]),
                 (28, 8.0, 2.0, 2048, [0, 4, 9, 13, 18, 22, 27]), (58, 29.97, 2.0, 2048, [0, 28, 57]),
                 (24, 23.976, 2.0, 2048, [0, 23]), (30, 30.0, 2.0, 2048, [0, 29]),
                 (300, 29.97, 0.7, 2048, [0, 49, 99, 149, 199, 249, 299]),
                 (32, 1.0, 2.0, 16, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 31]),
                 (60, 30.0, 2.0, 8, [0, 19, 39, 59]), (20, 3.0, 0.3, 2048, [0, 19]), (20, 30.0, 5.0, 2048, [0]),
                 (5, 24.0, 2.0, 2048, []), (1, 30.0, 2.0, 2048, []), (0, 8.0, 2.0, 2048, [0]), (0, 1.0, 2.0, 2048, []))
        for total, fps, rate, cap, exp in cases:
            got = rate_walk_frame_indices(total, fps, rate, cap, 2)
            assert got == exp, f"{total} at {fps}, rate {rate}, cap {cap}: {got}"
        assert not rate_walk_frame_indices(32, 0.0, 2.0, 2048, 2)
        assert not rate_walk_frame_indices(32, 8.0, 0.0, 2048, 2)
        assert not rate_walk_frame_indices(32, 8.0, 2.0, 2048, 0)
        t0 = time.monotonic()
        forged = rate_walk_frame_indices(0xFFFFFFFF, 1.0, 2.0, 2048, 2)
        assert forged == numpy_linspace_indices(0.0, float(0xFFFFFFFF - 1), 2048) and len(forged) == 2048
        assert rate_walk_frame_indices(4_000_000_000, 1e9, 2.0, 2048, 2) == numpy_linspace_indices(0.0, 3999999999.0,
                                                                                                    8)
        assert time.monotonic() - t0 < 5.0

    def loader_length():
        assert (loader_frame_total(58, 40), loader_frame_total(77, 60), loader_frame_total(61, 60)) == (40, 60, 61)
        assert loader_frame_total(60, 0) == 60 and read_before_the_end(list(range(61)), 61, 60) == list(range(60))
        assert loader_frames(300, 10, 30.0)[1] == [] and loader_frames(300, 60, 30.0)[1]   # 0.33 s < the 0.5 s step
        assert loader_frames(5, 5, 24.0)[1] == [] and loader_frames(0, 0, 1.0)[1] == []
        assert loader_frames(32, 32, 8.0)[1] and loader_frames(0, 0, 8.0)[1] == [0]

    def vllm_token_counts():
        for w, h, tokens in ((4032, 3024, 7931), (3840, 2160, 7973), (3508, 2480, 7950), (2600, 2400, 7998),
                             (3000, 3000, 7921)):
            (th, tw), _ = geometry(2, h, w, False)
            assert th // 14 * (tw // 14) // 4 == tokens, (w, h, th, tw)

    def exif_orientation():
        from PIL import Image, ImageOps
        src = np.frombuffer(_lcg_bytes(5 * 3 * 3, 7), np.uint8).reshape(3, 5, 3)
        for o in range(1, 9):
            ex = Image.Exif()
            ex[0x0112] = o
            buf = io.BytesIO()
            Image.fromarray(src).save(buf, "PNG", exif=ex.tobytes())
            ref = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(buf.getvalue()))).convert("RGB"))
            assert np.array_equal(decode_image(buf.getvalue()), ref), o

    def alpha_over_white():
        from PIL import Image
        v, a = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8))
        rgba = np.stack([v, 255 - v, np.full_like(v, 77), a], axis=2)
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        im = Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")
        ref = Image.new("RGB", im.size, (255, 255, 255))
        ref.paste(im, mask=im.split()[3])   # vLLM `rgba_to_rgb`, the loader smg's blend follows
        assert np.array_equal(decode_image(buf.getvalue()), np.asarray(ref))

    return {"video_budget_respects_the_checkpoint_token_budget": video_budget,
            "geometry_matches_reference_edge_cases": geometry_edges,
            "image_resize_preserves_content_padding": content_padding,
            "encode_writes_gradient_frames_as_the_per_byte_gather_does": gather,
            "patches_are_pixel_bytes_normalized_with_the_references_rounding": normalized_bytes,
            "extreme_aspect_ratio_is_rejected": aspect_ratio,
            "prepare_resizes_with_the_reference_kernel_at_extreme_ratios": resize_kernel,
            "registry_video_timestamps_and_spans": timestamps,
            "rate_walk_picks_what_the_familys_loader_picks": rate_walk,
            "loader_frame_total_and_read_before_the_end": loader_length,
            "vllm_image_token_counts": vllm_token_counts,
            "exif_orientation_is_pils_exif_transpose": exif_orientation,
            "alpha_composite_is_vllms_paste_over_white": alpha_over_white}


def _selftest(model_dir: str, clips: list) -> bool:
    ok = True
    for name, check in _pins().items():
        t0 = time.monotonic()
        try:
            check()
            print(f"[media] pass {name} ({time.monotonic() - t0:.2f} s)")
        except Exception as e:
            ok = False
            print(f"[media] FAIL {name}: {type(e).__name__}: {e}")
    media = Media(model_dir)
    assert np.array_equal(media.norm_table(), _norm_table(params(CHECKPOINT["image_processor"], False)))
    from PIL import Image
    for w, h in ((1024, 1024), (4032, 3024)):
        y, x = np.mgrid[0:h, 0:w]
        buf = io.BytesIO()
        Image.fromarray(np.stack([x % 256, y % 256, (x ^ y) % 256], axis=2).astype(np.uint8)).save(buf, "JPEG",
                                                                                                    quality=90)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        media.items([{"type": "image_url", "image_url": {"url": url}}])        # warm (torch import, threads)
        t0 = time.monotonic()
        it, = media.items([{"type": "image_url", "image_url": {"url": url}}])
        print(f"[media] image {w}x{h} jpeg: {(time.monotonic() - t0) * 1e3:.1f} ms decode + preprocess, grid {it.grid}"
              f", {it.tokens} tokens")
    for clip in clips:
        data = open(clip, "rb").read()
        info = mp4_info(data)
        t0 = time.monotonic()
        frames, seconds = media.video_frames(data)
        t1 = time.monotonic()
        it, = media.items([{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,"
                                                                      + base64.b64encode(data).decode()}}])
        t2 = time.monotonic()
        picks = loader_frames(info[3], info[3], info[2])[1]
        portrait = frames[0].shape[0] > frames[0].shape[1]    # the test clips' frame number: 8 squares of 40 px

        def bit(f, b):
            sq = f[40 * b + 5:40 * b + 35, -35:-5] if portrait else f[5:35, 40 * b + 5:40 * b + 35]
            return int(sq.mean() > 128) << b
        got = [sum(bit(f, b) for b in range(8)) for f in frames]
        good = got == picks
        ok &= good
        print(f"[media] {'pass' if good else 'FAIL'} clip {os.path.basename(clip)}: {info[0]}x{info[1]} {info[2]:g} fps "
              f"{info[3]} frames rot {info[4]} → frames {got} (loader {picks}), decoded {frames[0].shape[1]}x"
              f"{frames[0].shape[0]}, grid {it.grid}, stamps {it.seconds}, {it.tokens} tokens; decode "
              f"{(t1 - t0) * 1e3:.0f} ms, data: URL → item {(t2 - t1) * 1e3:.0f} ms")
    return ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default="/models/GLM-5.3-Flash-FP4-Local")
    ap.add_argument("--clip", action="append", default=[])
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if _selftest(a.model, a.clip) else 1)
    ap.print_help()
