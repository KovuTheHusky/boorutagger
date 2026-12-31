# boorutagger

Automated tagging stack for **Oxibooru** and **Szurubooru** boards, combining direct **e621** metadata syncing with a self-hosted **ConvNeXt V2 ONNX** AI tagger.

## Architecture

This repository includes two services orchestrated via Docker Compose:

1. **`worker`** (`worker/`) — Polls your Oxibooru/Szurubooru board for posts matching your search queries (by default, untagged posts and previously AI-tagged posts that now have an e621 source) using a 4-stage pipeline:
   - **Stage 1 — e621 Source URL**: If a post's source contains an `e621.net/posts/<id>` URL, fetches categorized tags (`artist`, `copyright`, `character`, `species`, `meta`, `lore`, `invalid`, `general`) and source URLs directly from e621 and updates tag categories on your booru.
   - **Stage 2 — e621 MD5 Lookup** *(enabled by default)*: Checks e621 by exact file MD5 hash (`md5:<hash>`). If found, syncs official e621 tags/categories and attaches `https://e621.net/posts/<id>` to the post's source.
   - **Stage 3 — e621 IQDB Similarity** *(optional, opt-in)*: Uploads the image to e621's IQDB reverse image search (`E621_IQDB_ENABLED=true`) and syncs official e621 tags + URL when the similarity score meets `E621_IQDB_MIN_SCORE`.
   - **Stage 4 — Local AI Fallback**: If no e621 match is found, sends the image to the `ai-tagger` service, preserves existing tag categories, and adds an `ai_tagged` meta tag so the post upgrades automatically if an e621 source is added later.
2. **`ai-tagger`** (`ai-tagger/`) — FastAPI + ONNX Runtime HTTP service on CPU with built-in presets for [`toynya/Z3D-E621-Convnext`](https://huggingface.co/toynya/Z3D-E621-Convnext) (default), RedRocket **JTP-PILOT2** ([`silveroxides/JTP_PILOT2-onnx`](https://huggingface.co/silveroxides/JTP_PILOT2-onnx)), and RedRocket **JTP-3 / Hydra 3.5** ([`AstralFemboy/hydra-3.5-onnx`](https://huggingface.co/AstralFemboy/hydra-3.5-onnx)), caching model weights in a Docker-managed `model-cache` volume.

## Prerequisites

- Docker & Docker Compose (recommended), **or** Python 3.11–3.14 (`onnxruntime` does not yet ship Python 3.15 wheels)
- An [Oxibooru](https://github.com/liamw1/oxibooru) or [Szurubooru](https://github.com/rr-/szurubooru) instance with an API login token
- An [e621](https://e621.net) username and API key (recommended for authenticated API access)

## Quick Start (Docker Compose)

1. Copy the sample environment file and add your credentials:

   ```bash
   cp .env.example .env
   ```

2. Build and start the stack:

   ```bash
   docker compose up -d --build
   ```

   On the first start, `ai-tagger` will download the ONNX model and tag list from Hugging Face into the `model-cache` Docker volume (this can take a minute). The `worker` container waits for `ai-tagger`'s `/health` check to pass before starting.

3. Follow the logs:

   ```bash
   docker compose logs -f
   ```

> **Running only one service?**
> - AI tagger API only: `docker compose up -d --build ai-tagger`
> - Worker only (using an external tagger or e621-only): set `LOCAL_AI_URL` in `.env` and run `docker compose up -d --build --no-deps worker`

## Configuration

All settings live in `.env` (see `.env.example`):

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `SZURU_URL` | Yes | — | Base URL of your Oxibooru/Szurubooru instance (e.g. `https://booru.example.com`) |
| `SZURU_USER` | Yes | — | Your booru username |
| `SZURU_TOKEN` | Yes | — | Your booru API login token |
| `SZURU_COOKIE` | No | `age_verified=true` | Optional `Cookie` header sent with booru requests |
| `E621_USER` | No | — | Your e621 username (used for Basic Auth and `User-Agent`) |
| `E621_API_KEY` | No | — | Your e621 API key |
| `E621_USER_AGENT` | No | `boorutagger/1.0 (by <E621_USER> on e621)` | Custom `User-Agent` header required by e621 |
| `E621_MD5_LOOKUP` | No | `true` | Look up posts without an e621 source by exact MD5 hash on e621 before AI tagging |
| `E621_IQDB_ENABLED` | No | `false` | Opt-in visual similarity search via e621 IQDB before AI tagging |
| `E621_IQDB_MIN_SCORE` | No | `99.0` | Minimum e621 IQDB similarity score (`0`–`100`) required to accept a match (kept high because alt versions can score ~98+) |
| `LOCAL_AI_URL` | No | `http://ai-tagger:5000/tag` | AI tagger endpoint. Leave empty to disable AI tagging |
| `AI_THRESHOLD` | No | `auto` | Confidence threshold: `auto` (`z3d`=`0.50`, `jtp-pilot2`=`0.25`, `jtp-3`=per-tag calibrated F1 thresholds + tag implications) or a fixed float (e.g. `0.50`) |
| `AI_TAG_NAME` | No | `ai_tagged` | Tracker tag added in the `meta` category to AI-tagged posts |
| `AI_TAGGER_PORT` | No | `5000` | Host port mapped to the `ai-tagger` container |
| `MODEL_PRESET` | No | `z3d` | Built-in model preset: `z3d` (~390 MB, fastest on CPU), `jtp-pilot2` (~1.8 GB), or `jtp-3` (~2.1 GB, Hydra 3.5) |
| `MODEL_REPO` | No | *(per preset)* | Override Hugging Face repo for the ONNX model and tags |
| `MODEL_FILE` | No | *(per preset)* | Override ONNX model filename inside `MODEL_REPO` |
| `MODEL_DATA_FILE` | No | *(per preset)* | Optional external ONNX weights file (e.g. `model.onnx.data` for `jtp-3`) |
| `TAGS_FILE` | No | *(per preset)* | Override tag CSV/JSON filename inside `MODEL_REPO` |
| `POS_EMBED_FILE` | No | *(per preset)* | Optional position-embedding `.npy` file (used by `jtp-3`) |
| `IMAGE_SIZE` | No | *(per preset)* | Override input square size (`448` for `z3d`, `384` for `jtp-pilot2`) or max NaFlex patches (`1024` for `jtp-3`) |
| `HF_TOKEN` | No | — | Optional Hugging Face token for faster downloads and higher rate limits |
| `SEARCH_QUERIES` | No | `tag-count:0;ai_tagged source:*e621.net*` | Semicolon-separated list of booru search queries to process |
| `POLL_INTERVAL` | No | `0` (`300` in `.env.example`) | Seconds between sync runs. Set to `0` to run once and exit |
| `REFRESH_AI_TAGS` | No | `false` | If `true`, re-tags all `AI_TAG_NAME` posts once on startup before resuming normal polling |
| `VERBOSE` | No | `0` | Log verbosity: `0`/`false` (one summary line per post), `1`/`true` (per-step logs, same as `-v`), or `2` (also lists matched AI tags, same as `-vv`) |
| `REQUEST_TIMEOUT` | No | `30` | HTTP timeout (seconds) for booru and e621 requests |
| `AI_TIMEOUT` | No | `120` | HTTP timeout (seconds) for AI inference requests |

## On-Demand Re-tagging (`refresh`)

You can trigger an immediate refresh directly inside the running `worker` container — by post ID/range or by scope flag:

```bash
# Refresh specific post ID(s) or inclusive ranges (ascending or descending)
docker exec boorutagger-worker refresh 266
docker exec boorutagger-worker refresh 266 267 268
docker exec boorutagger-worker refresh 1-10
docker exec boorutagger-worker refresh 10-1

# Refresh by scope (paginated)
docker exec boorutagger-worker refresh --all          # EVERY post on the booru
docker exec boorutagger-worker refresh --ai           # Only ai_tagged posts
docker exec boorutagger-worker refresh --sourced      # Only posts with a source (-source:"")
docker exec boorutagger-worker refresh --unsourced    # Only posts with no source (source:"")
docker exec boorutagger-worker refresh --e621         # Only posts with an e621 source
docker exec boorutagger-worker refresh --query "tag-count:0"

# Add --dry-run to preview, -v for per-step logs, or -vv to also print matched AI tags
docker exec boorutagger-worker refresh 266 --dry-run -v
docker exec boorutagger-worker refresh 266 --dry-run -vv
docker exec boorutagger-worker refresh --ai --dry-run
```

*(Equivalent top-level flags also work with `python main.py`: `--refresh <ids...>`, `--refresh-all`, `--refresh-ai`, `--refresh-sourced`, `--refresh-unsourced`, `--refresh-e621`, and `--refresh-query "<query>"`.)*

### Switching AI Models (e.g. `z3d` → `jtp-3`)

```bash
# 1. Update MODEL_PRESET (and AI_THRESHOLD if desired) in .env, then recreate ai-tagger
docker compose up -d --build ai-tagger

# 2. Strip old AI tags and regenerate them across all ai_tagged posts
docker exec boorutagger-worker refresh --ai
```

Each matching post's tags are replaced with the new model's predictions plus `ai_tagged` (or synced directly from e621 if a match is found via source URL, MD5, or IQDB).

## Running Locally (Without Docker)

Each service can also be run directly in Python:

**1. Start the AI Tagger:**
```bash
cd ai-tagger
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 5000
```

**2. Run the Worker:**
```bash
cp .env.example .env
# Edit .env and set LOCAL_AI_URL=http://localhost:5000/tag
# (Set POLL_INTERVAL=0 for a single run, e.g. from cron)
cd worker
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## AI Tagger API

### `GET /health`
Returns `200 OK` once the ONNX model is loaded (`503 Service Unavailable` while downloading/loading):
```json
{
  "status": "ok",
  "preset": "z3d",
  "model": "toynya/Z3D-E621-Convnext",
  "tags_loaded": 9525,
  "default_threshold": "auto",
  "per_tag_thresholds": false
}
```

### `POST /tag`
Accepts `multipart/form-data` with:
- `file`: image file bytes
- `threshold` *(optional, `"auto"` or float)*: confidence threshold (default `"auto"`, which uses per-tag calibrated thresholds + implications for `jtp-3`, `0.25` for `jtp-pilot2`, and `0.50` for `z3d`)

Returns `200 OK` with tags sorted by confidence descending:
```json
{
  "tags": {
    "canine": 0.96,
    "solo": 0.89
  }
}
```
