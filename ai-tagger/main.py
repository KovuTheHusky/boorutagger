from contextlib import asynccontextmanager
import csv
from functools import lru_cache
import io
import json
from math import ceil
import os
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as rt
from PIL import Image, ImageOps, UnidentifiedImageError

# --- MODEL PRESETS ---
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "z3d": {
        "repo": "toynya/Z3D-E621-Convnext",
        "model_file": "model.onnx",
        "model_data_file": "",
        "tags_file": "tags-selected.csv",
        "pos_embed_file": "",
        "image_size": 448,
        "default_threshold": 0.50,
    },
    "jtp-pilot2": {
        "repo": "silveroxides/JTP_PILOT2-onnx",
        "model_file": "model.onnx",
        "model_data_file": "",
        "tags_file": "selected_tags.csv",
        "pos_embed_file": "",
        "image_size": 384,
        "default_threshold": 0.25,
    },
    "jtp-3": {
        "repo": "AstralFemboy/hydra-3.5-onnx",
        "model_file": "model.onnx",
        "model_data_file": "model.onnx.data",
        "tags_file": "tags.json",
        "pos_embed_file": "pos_embed.npy",
        "image_size": 1024,  # max NaFlex patch count (max_seqlen)
        "default_threshold": 0.50,
    },
}

# --- CONFIGURATION ---
MODEL_PRESET = os.getenv("MODEL_PRESET", "z3d").strip().lower()
if MODEL_PRESET not in MODEL_PRESETS:
    supported = ", ".join(MODEL_PRESETS)
    raise ValueError(
        f"Unsupported MODEL_PRESET '{MODEL_PRESET}'. Choose one of: {supported}"
    )

_preset = MODEL_PRESETS[MODEL_PRESET]

MODEL_REPO = os.getenv("MODEL_REPO", "").strip() or _preset["repo"]
MODEL_FILE = os.getenv("MODEL_FILE", "").strip() or _preset["model_file"]
MODEL_DATA_FILE = (
    os.getenv("MODEL_DATA_FILE", "").strip() or _preset["model_data_file"]
)
TAGS_FILE = os.getenv("TAGS_FILE", "").strip() or _preset["tags_file"]
POS_EMBED_FILE = (
    os.getenv("POS_EMBED_FILE", "").strip() or _preset["pos_embed_file"]
)
_raw_image_size = os.getenv("IMAGE_SIZE", "").strip()
IMAGE_SIZE = int(_raw_image_size) if _raw_image_size else _preset["image_size"]
_raw_threshold = os.getenv("DEFAULT_THRESHOLD", "auto").strip().lower()
DEFAULT_THRESHOLD: str | float = (
    "auto" if _raw_threshold in ("", "auto") else float(_raw_threshold)
)
# ---------------------

model_session: rt.InferenceSession | None = None
tag_names: list[str] = []
tag_index: dict[str, int] = {}
tag_thresholds: np.ndarray | None = None
tag_implies: dict[str, list[str]] = {}
pos_embed_table: np.ndarray | None = None
hydra_patch_size = 16
hydra_max_seqlen = 1024
hydra_background = 255


def load_tags(tags_path: str) -> tuple[list[str], dict[str, Any]]:
    """Load tag names and optional per-tag thresholds/implications from CSV or JSON."""
    metadata: dict[str, Any] = {}

    if tags_path.lower().endswith(".json"):
        with open(tags_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict) and isinstance(data.get("tags"), list):
            metadata = {
                "patch_size": int(data.get("patch_size", 16)),
                "max_seqlen": int(data.get("max_seqlen", 1024)),
                "background": int(data.get("background", 255)),
            }
            entries = data["tags"]
            names = [
                entry["name"] if isinstance(entry, dict) else str(entry)
                for entry in entries
            ]
            if entries and all(
                isinstance(e, dict) and e.get("threshold") is not None
                for e in entries
            ):
                metadata["thresholds"] = np.array(
                    [float(e["threshold"]) for e in entries], dtype=np.float32
                )
            implies = {
                e["name"]: list(e["implies"])
                for e in entries
                if isinstance(e, dict) and e.get("implies")
            }
            if implies:
                metadata["implies"] = implies
            return names, metadata

        if isinstance(data, dict):
            ordered = sorted(data.items(), key=lambda item: int(item[1]))
            return [name for name, _ in ordered], metadata

        if isinstance(data, list):
            return [str(name) for name in data], metadata

        raise ValueError(f"Unsupported JSON tags format in {tags_path}")

    with open(tags_path, "r", encoding="utf-8", newline="") as f:
        rows = [row for row in csv.reader(f) if row]

    if not rows:
        raise ValueError(f"Tags file is empty: {tags_path}")

    header = [col.strip().lower() for col in rows[0]]
    if "name" in header:
        name_idx = header.index("name")
        return [row[name_idx].strip() for row in rows[1:]], metadata

    # Headerless CSV (e.g. silveroxides/JTP_PILOT2-onnx: "0,anthro")
    if len(rows[0]) >= 2:
        try:
            ordered = sorted(
                ((int(row[0].strip()), row[1].strip()) for row in rows),
                key=lambda item: item[0],
            )
            return [name for _, name in ordered], metadata
        except ValueError:
            return [row[1].strip() for row in rows], metadata

    return [row[0].strip() for row in rows], metadata


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model_session, tag_names, tag_index, tag_thresholds, tag_implies
    global pos_embed_table, hydra_patch_size, hydra_max_seqlen, hydra_background

    print(
        f"Downloading/Loading model preset '{MODEL_PRESET}' ({MODEL_REPO})... "
        "this may take a few minutes on first run.",
        flush=True,
    )

    model_path = hf_hub_download(MODEL_REPO, MODEL_FILE)
    if MODEL_DATA_FILE:
        hf_hub_download(MODEL_REPO, MODEL_DATA_FILE)

    tags_path = hf_hub_download(MODEL_REPO, TAGS_FILE)
    tag_names, tags_meta = load_tags(tags_path)
    tag_index = {name: i for i, name in enumerate(tag_names)}
    tag_thresholds = tags_meta.get("thresholds")
    tag_implies = tags_meta.get("implies", {})

    if MODEL_PRESET == "jtp-3":
        hydra_patch_size = tags_meta.get("patch_size", 16)
        hydra_max_seqlen = tags_meta.get("max_seqlen", IMAGE_SIZE)
        hydra_background = tags_meta.get("background", 255)
        pos_embed_path = hf_hub_download(MODEL_REPO, POS_EMBED_FILE)
        pos_embed_table = np.load(pos_embed_path).astype(np.float32)

    model_session = rt.InferenceSession(
        model_path, providers=["CPUExecutionProvider"]
    )
    print(
        f"Model ready! (preset={MODEL_PRESET}, repo={MODEL_REPO}, "
        f"tags={len(tag_names)}, per_tag_thresholds={tag_thresholds is not None})",
        flush=True,
    )
    yield


app = FastAPI(title="boorutagger Local AI Tagger", lifespan=lifespan)


def _composite_alpha(image: Image.Image, bg: tuple[int, int, int]) -> Image.Image:
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, bg)
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return image.convert("RGB")


def _prepare_z3d(image: Image.Image) -> dict[str, np.ndarray]:
    """WD14 / Z3D-E621-Convnext preprocessing: square white pad, BGR [0, 255] NHWC."""
    image = _composite_alpha(image, (255, 255, 255))

    max_dim = max(image.size)
    padded = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
    padded.paste(
        image, ((max_dim - image.size[0]) // 2, (max_dim - image.size[1]) // 2)
    )

    resized = padded.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    img_array = np.array(resized, dtype=np.float32)
    img_array = img_array[:, :, ::-1]  # RGB -> BGR
    img_array = np.expand_dims(img_array, axis=0)

    input_name = model_session.get_inputs()[0].name
    return {input_name: img_array}


def _prepare_jtp_pilot2(image: Image.Image) -> dict[str, np.ndarray]:
    """RedRocket JTP-PILOT2 preprocessing: Fit 384, 50% gray alpha/pad, RGB [-1, 1] NCHW."""
    image = ImageOps.exif_transpose(image)
    w, h = image.size
    scale = min(IMAGE_SIZE / w, IMAGE_SIZE / h)
    new_w = min(max(round(w * scale), 1), IMAGE_SIZE)
    new_h = min(max(round(h * scale), 1), IMAGE_SIZE)

    rgba = image.convert("RGBA")
    if (new_w, new_h) != (w, h):
        rgba = rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)

    arr = np.asarray(rgba, dtype=np.float32) / 255.0
    alpha = arr[:, :, 3:4]
    rgb = arr[:, :, :3] * alpha + (1.0 - alpha) * 0.5
    rgb = (rgb - 0.5) / 0.5  # [0, 1] -> [-1, 1]

    # Center-pad with 0.0 (50% gray in [-1, 1] space)
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    top = (IMAGE_SIZE - new_h) // 2
    left = (IMAGE_SIZE - new_w) // 2
    canvas[top : top + new_h, left : left + new_w, :] = rgb

    tensor = np.transpose(canvas, (2, 0, 1))[np.newaxis, ...]  # (1, 3, H, W)
    input_name = model_session.get_inputs()[0].name
    return {input_name: tensor}


def _get_naflex_size(
    height: int,
    width: int,
    patch_size: int = 16,
    max_seq_len: int = 1024,
    eps: float = 1e-5,
) -> tuple[int, int]:
    """Compute Hydra/NaFlex target (height, width) divisible by patch_size."""
    max_py = max(height // patch_size, 1)
    max_px = max(width // patch_size, 1)
    if max_py * max_px <= max_seq_len:
        return max_py * patch_size, max_px * patch_size

    def patch_dims(ratio: float) -> tuple[int, int]:
        return (
            min(max(ceil((height * ratio) / patch_size), 1), max_py),
            min(max(ceil((width * ratio) / patch_size), 1), max_px),
        )

    low = eps
    high = 1.0
    py, px = patch_dims(low)
    while (high - low) >= eps:
        mid = (low + high) / 2.0
        mpy, mpx = patch_dims(mid)
        seq_len = mpy * mpx
        if seq_len > max_seq_len:
            high = mid
            continue
        low = mid
        py, px = mpy, mpx
        if seq_len == max_seq_len:
            break

    return py * patch_size, px * patch_size


def _resize_linear_srgb(
    image: Image.Image, target_w: int, target_h: int
) -> np.ndarray:
    """Resize an RGB image in linear light, returning float32 sRGB in [0, 1]."""
    if image.size == (target_w, target_h):
        return np.asarray(image, dtype=np.float32) / 255.0

    srgb = np.asarray(image, dtype=np.float32) / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    ).astype(np.float32)

    channels = [
        np.asarray(
            Image.fromarray(linear[:, :, c], mode="F").resize(
                (target_w, target_h), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )
        for c in range(3)
    ]
    resized_linear = np.clip(np.stack(channels, axis=-1), 0.0, 1.0)
    return np.where(
        resized_linear <= 0.0031308,
        resized_linear * 12.92,
        1.055 * np.power(resized_linear, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def _bilinear_weights_1d(in_size: int, out_size: int) -> np.ndarray:
    """Antialiased bilinear (triangle) 1D interpolation weights (align_corners=False)."""
    scale = in_size / out_size
    support = scale if scale > 1.0 else 1.0
    centers = (np.arange(out_size, dtype=np.float64) + 0.5) * scale - 0.5
    coords = np.arange(in_size, dtype=np.float64)[None, :]
    weights = np.maximum(0.0, 1.0 - np.abs(coords - centers[:, None]) / support)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights.astype(np.float32)


@lru_cache(maxsize=128)
def _resized_pos_embed(grid_h: int, grid_w: int) -> np.ndarray:
    """Resize the (16, 16, 1152) Hydra position embedding to (grid_h * grid_w, 1152)."""
    src_h, src_w, dim = pos_embed_table.shape
    wh = _bilinear_weights_1d(src_h, grid_h)
    ww = _bilinear_weights_1d(src_w, grid_w)
    resized = np.einsum("ih,hwc,jw->ijc", wh, pos_embed_table, ww)
    return resized.reshape(grid_h * grid_w, dim)


def _prepare_jtp3(image: Image.Image) -> dict[str, np.ndarray]:
    """RedRocket Hydra 3.5 / JTP-3 ONNX preprocessing (NaFlex 16x16 patches)."""
    image = ImageOps.exif_transpose(image)
    bg = (hydra_background, hydra_background, hydra_background)
    image = _composite_alpha(image, bg)

    w, h = image.size
    target_h, target_w = _get_naflex_size(
        h, w, patch_size=hydra_patch_size, max_seq_len=hydra_max_seqlen
    )
    py = target_h // hydra_patch_size
    px = target_w // hydra_patch_size
    num_patches = py * px

    srgb = _resize_linear_srgb(image, target_w, target_h)
    norm = (srgb * 2.0 - 1.0).astype(np.float32)

    p = hydra_patch_size
    patch_grid = norm.reshape(py, p, px, p, 3).transpose(0, 2, 1, 3, 4)
    flat_patches = patch_grid.reshape(num_patches, p * p * 3)

    patches = np.zeros((1, hydra_max_seqlen, p * p * 3), dtype=np.float32)
    patches[0, :num_patches, :] = flat_patches

    dim = pos_embed_table.shape[-1]
    pos_embed = np.zeros((1, hydra_max_seqlen, dim), dtype=np.float32)
    pos_embed[0, :num_patches, :] = _resized_pos_embed(py, px)

    valid = np.zeros((1, hydra_max_seqlen), dtype=bool)
    valid[0, :num_patches] = True

    return {
        "patches": patches,
        "pos_embed": pos_embed,
        "valid": valid,
    }


def _to_probabilities(preds: np.ndarray) -> np.ndarray:
    """Apply sigmoid if a custom ONNX export returns raw logits instead of probabilities."""
    if preds.size > 0 and (float(preds.min()) < 0.0 or float(preds.max()) > 1.0):
        clipped = np.clip(preds, -80.0, 80.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    return preds


def _parse_threshold(raw: str | None) -> str | float:
    if raw is None or not raw.strip():
        return DEFAULT_THRESHOLD
    cleaned = raw.strip().lower()
    if cleaned == "auto":
        return "auto"
    try:
        return float(cleaned)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid threshold '{raw}'. Use 'auto' or a float (e.g. 0.50).",
        ) from exc


def _select_tags(preds: np.ndarray, threshold: str | float) -> dict[str, float]:
    if threshold == "auto":
        if tag_thresholds is not None:
            results = {
                tag_names[i]: float(score)
                for i, score in enumerate(preds)
                if score >= tag_thresholds[i]
            }
            if tag_implies:
                queue = list(results.keys())
                while queue:
                    current = queue.pop()
                    for implied in tag_implies.get(current, ()):
                        if implied not in results:
                            idx = tag_index.get(implied)
                            if idx is not None:
                                results[implied] = float(preds[idx])
                                queue.append(implied)
            return dict(
                sorted(results.items(), key=lambda item: item[1], reverse=True)
            )

        cutoff = float(_preset["default_threshold"])
    else:
        cutoff = float(threshold)

    results = {
        tag_names[i]: float(score)
        for i, score in enumerate(preds)
        if score >= cutoff
    }
    return dict(sorted(results.items(), key=lambda item: item[1], reverse=True))


def run_inference(image_bytes: bytes, threshold: str | float) -> dict[str, float]:
    image = Image.open(io.BytesIO(image_bytes))

    if MODEL_PRESET == "jtp-pilot2":
        feeds = _prepare_jtp_pilot2(image)
    elif MODEL_PRESET == "jtp-3":
        feeds = _prepare_jtp3(image)
    else:
        feeds = _prepare_z3d(image)

    preds = model_session.run(None, feeds)[0][0]
    preds = _to_probabilities(preds)
    return _select_tags(preds, threshold)


@app.get("/health")
async def health():
    if model_session is None:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return {
        "status": "ok",
        "preset": MODEL_PRESET,
        "model": MODEL_REPO,
        "tags_loaded": len(tag_names),
        "default_threshold": DEFAULT_THRESHOLD,
        "per_tag_thresholds": tag_thresholds is not None,
    }


@app.post("/tag")
async def tag_image(
    file: UploadFile = File(...),
    threshold: str | None = Form(None),
):
    if model_session is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    parsed_threshold = _parse_threshold(threshold)
    image_bytes = await file.read()
    try:
        sorted_results = await run_in_threadpool(
            run_inference, image_bytes, parsed_threshold
        )
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=400, detail="Uploaded file is not a valid image."
        ) from exc

    return {"tags": sorted_results}
