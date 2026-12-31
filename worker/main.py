import argparse
import base64
import hashlib
import os
import re
import signal
import sys
import threading
import time
import urllib.parse

import requests
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION ---
E621_USER = os.getenv("E621_USER", "").strip()
E621_API_KEY = os.getenv("E621_API_KEY", "").strip()
USER_AGENT = os.getenv("E621_USER_AGENT", "").strip() or (
    f"boorutagger/1.0 (by {E621_USER} on e621)"
    if E621_USER
    else "boorutagger/1.0"
)


def _env_bool(name, default=False):
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


E621_MD5_LOOKUP = _env_bool("E621_MD5_LOOKUP", default=True)
E621_IQDB_ENABLED = _env_bool("E621_IQDB_ENABLED", default=False)
E621_IQDB_MIN_SCORE = float(os.getenv("E621_IQDB_MIN_SCORE", "90.0"))
E621_IQDB_MAX_BYTES = 10 * 1024 * 1024  # Use thumbnail if original exceeds 10 MB

SZURU_URL = os.getenv("SZURU_URL", "").strip().rstrip("/")
SZURU_USER = os.getenv("SZURU_USER", "").strip()
SZURU_TOKEN = os.getenv("SZURU_TOKEN", "").strip()
SZURU_COOKIE = os.getenv("SZURU_COOKIE", "age_verified=true").strip()

LOCAL_AI_URL = os.getenv("LOCAL_AI_URL", "").strip()
_raw_ai_threshold = os.getenv("AI_THRESHOLD", "auto").strip().lower()
AI_THRESHOLD = (
    "auto" if _raw_ai_threshold in ("", "auto") else float(_raw_ai_threshold)
)
AI_TAG_NAME = os.getenv("AI_TAG_NAME", "ai_tagged").strip()

DEFAULT_SEARCH_QUERIES = "tag-count:0;ai_tagged source:*e621.net*"
SEARCH_QUERIES = [
    q.strip()
    for q in os.getenv("SEARCH_QUERIES", DEFAULT_SEARCH_QUERIES).split(";")
    if q.strip()
]

def _env_verbosity(name):
    raw = os.getenv(name, "").strip().lower()
    if not raw or raw in ("0", "false", "no", "off"):
        return 0
    if raw in ("true", "yes", "on"):
        return 1
    try:
        return max(int(raw), 0)
    except ValueError:
        return 0


POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "0"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))
AI_TIMEOUT = int(os.getenv("AI_TIMEOUT", "120"))
REFRESH_AI_TAGS = _env_bool("REFRESH_AI_TAGS", default=False)
VERBOSITY = _env_verbosity("VERBOSE")
PAGE_SIZE = 100
# ---------------------

stop_event = threading.Event()


def log_verbose(message, level=1):
    if VERBOSITY >= level:
        print(message, flush=True)


def validate_config():
    missing = [
        name
        for name, value in [
            ("SZURU_URL", SZURU_URL),
            ("SZURU_USER", SZURU_USER),
            ("SZURU_TOKEN", SZURU_TOKEN),
        ]
        if not value
    ]
    if missing:
        print(
            f"Error: Missing required environment variable(s): {', '.join(missing)}",
            file=sys.stderr,
            flush=True,
        )
        print(
            "Copy .env.example to .env and fill in your configuration.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)


def get_auth_headers(json_content=True):
    auth_string = f"{SZURU_USER}:{SZURU_TOKEN}"
    szuru_auth = base64.b64encode(auth_string.encode()).decode()
    headers = {
        "Authorization": f"Token {szuru_auth}",
    }
    if json_content:
        headers["Accept"] = "application/json"
        headers["Content-Type"] = "application/json"
    if SZURU_COOKIE:
        headers["Cookie"] = SZURU_COOKIE
    return headers


def find_posts_to_sync(queries=None):
    headers = get_auth_headers()
    all_posts = []
    seen_ids = set()

    for query in queries if queries is not None else SEARCH_QUERIES:
        safe_query = urllib.parse.quote(query)
        offset = 0

        while not stop_event.is_set():
            url = (
                f"{SZURU_URL}/api/posts?query={safe_query}&offset={offset}&limit={PAGE_SIZE}"
                if query
                else f"{SZURU_URL}/api/posts?offset={offset}&limit={PAGE_SIZE}"
            )
            try:
                res = requests.get(
                    url,
                    headers=headers,
                    timeout=REQUEST_TIMEOUT,
                )
            except requests.RequestException as exc:
                print(
                    f"Error fetching posts for query '{query}': {exc}",
                    flush=True,
                )
                break

            if res.status_code != 200:
                print(
                    f"Error fetching posts for query '{query}': {res.status_code}",
                    flush=True,
                )
                break

            body = res.json()
            results = body.get("results", [])
            if not results:
                break

            for post in results:
                if post["id"] not in seen_ids:
                    all_posts.append(post)
                    seen_ids.add(post["id"])

            offset += len(results)
            total = body.get("total")
            if (total is not None and offset >= total) or len(results) < PAGE_SIZE:
                break

    return all_posts


def fetch_post_by_id(post_id):
    headers = get_auth_headers()
    try:
        res = requests.get(
            f"{SZURU_URL}/api/post/{post_id}",
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(
            f"Error fetching post {post_id}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None

    if res.status_code != 200:
        print(
            f"Error fetching post {post_id}: HTTP {res.status_code}",
            file=sys.stderr,
            flush=True,
        )
        return None

    return res.json()


E621_CATEGORY_NAME_MAP = {
    "artist": "artist",
    "copyright": "copyright",
    "character": "character",
    "species": "species",
    "meta": "meta",
    "lore": "lore",
    "invalid": "invalid",
    "general": "default",
}

E621_CATEGORY_ID_MAP = {
    0: "default",  # general
    1: "artist",
    3: "copyright",
    4: "character",
    5: "species",
    6: "invalid",
    7: "meta",
    8: "lore",
}

_e621_tag_category_cache = {}


def _resolve_e621_tag_categories(tag_names, headers):
    """Look up e621 tag categories in batches via /tags.json (cached in memory)."""
    uncached = [t for t in tag_names if t not in _e621_tag_category_cache]
    chunk_size = 100

    for i in range(0, len(uncached), chunk_size):
        chunk = uncached[i : i + chunk_size]
        try:
            res = requests.get(
                "https://e621.net/tags.json",
                params={"search[name]": ",".join(chunk), "limit": 320},
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
            if res.status_code == 200:
                payload = res.json()
                entries = (
                    payload
                    if isinstance(payload, list)
                    else payload.get("tags", [])
                )
                for entry in entries:
                    name = entry.get("name")
                    cat_id = entry.get("category")
                    if name:
                        _e621_tag_category_cache[name] = (
                            E621_CATEGORY_ID_MAP.get(cat_id, "default")
                        )
            else:
                print(
                    f"Warning: e621 tag category lookup returned HTTP {res.status_code}",
                    flush=True,
                )
        except requests.RequestException as exc:
            print(
                f"Warning: Failed to look up e621 tag categories: {exc}",
                flush=True,
            )

        if i + chunk_size < len(uncached):
            time.sleep(0.6)

    return {
        tag: _e621_tag_category_cache.get(tag, "default") for tag in tag_names
    }


def _e621_headers():
    headers = {"User-Agent": USER_AGENT}
    if E621_USER and E621_API_KEY:
        auth = base64.b64encode(f"{E621_USER}:{E621_API_KEY}".encode()).decode()
        headers["Authorization"] = f"Basic {auth}"
    return headers


def _is_e621_post_deleted(data):
    if not isinstance(data, dict):
        return False
    flags = data.get("flags")
    if isinstance(flags, dict) and flags.get("deleted"):
        return True
    return bool(data.get("is_deleted"))


def _extract_e621_post_data(data, headers):
    """Extract (categorized_tags, sources) from an e621 post object (v1 dict or v2 list tags)."""
    if not isinstance(data, dict) or "tags" not in data:
        return {}, []

    e621_tags = data["tags"]
    e621_sources = list(data.get("sources") or [])

    if isinstance(e621_tags, dict):
        categorized_tags = {}
        for e621_cat, szuru_cat in E621_CATEGORY_NAME_MAP.items():
            for tag in e621_tags.get(e621_cat, []):
                categorized_tags[tag] = szuru_cat
    elif isinstance(e621_tags, list):
        tag_list = [
            t["name"] if isinstance(t, dict) else str(t) for t in e621_tags
        ]
        categorized_tags = _resolve_e621_tag_categories(tag_list, headers)
    else:
        categorized_tags = {}

    return categorized_tags, e621_sources


def get_e621_data(post_id):
    log_verbose(f"Fetching e621 post {post_id}...")
    headers = _e621_headers()

    try:
        res = requests.get(
            f"https://e621.net/posts/{post_id}.json",
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"Error fetching e621 data: {exc}", flush=True)
        return {}, []

    if res.status_code != 200:
        print(f"Error fetching e621 data: {res.status_code}", flush=True)
        return {}, []

    body = res.json()
    data = body["post"] if isinstance(body, dict) and "post" in body else body
    if not isinstance(data, dict) or "tags" not in data:
        print(
            f"Error: Unexpected e621 response for post {post_id}: {list(body.keys()) if isinstance(body, dict) else type(body).__name__}",
            flush=True,
        )
        return {}, []

    if _is_e621_post_deleted(data):
        log_verbose(f"Skipping deleted e621 post {post_id}.")
        return {}, []

    return _extract_e621_post_data(data, headers)


def find_e621_by_md5(md5_hash):
    """Look up an exact e621 post by MD5 hash. Returns (post_id, tags_dict, sources) or (None, {}, [])."""
    if not md5_hash:
        return None, {}, []

    log_verbose(f"Checking e621 by MD5 ({md5_hash})...")
    headers = _e621_headers()

    try:
        res = requests.get(
            "https://e621.net/posts.json",
            params={"tags": f"md5:{md5_hash}"},
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"Error checking e621 MD5: {exc}", flush=True)
        return None, {}, []

    if res.status_code != 200:
        print(f"Error checking e621 MD5: HTTP {res.status_code}", flush=True)
        return None, {}, []

    body = res.json()
    posts = body.get("posts", []) if isinstance(body, dict) else body
    if not isinstance(posts, list) or not posts:
        return None, {}, []

    active_posts = [p for p in posts if not _is_e621_post_deleted(p)]
    if not active_posts:
        log_verbose(
            f"Skipping deleted e621 post {posts[0].get('id')} (MD5 match)."
        )
        return None, {}, []

    matched = active_posts[0]
    e621_id = matched.get("id")
    log_verbose(f"Matched e621 post {e621_id} via MD5!")
    tags_dict, sources = _extract_e621_post_data(matched, headers)
    if e621_id:
        sources = [f"https://e621.net/posts/{e621_id}"] + sources
    return e621_id, tags_dict, sources


def find_e621_by_iqdb(image_bytes):
    """Look up a visually similar e621 post via IQDB. Returns (post_id, score, tags_dict, sources) or (None, 0.0, {}, [])."""
    if not image_bytes:
        return None, 0.0, {}, []

    log_verbose(
        f"Checking e621 IQDB visual similarity (min_score={E621_IQDB_MIN_SCORE:.1f})..."
    )
    headers = _e621_headers()

    try:
        res = requests.post(
            "https://e621.net/iqdb_queries.json",
            files={"search[file]": ("image.jpg", image_bytes)},
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"Error querying e621 IQDB: {exc}", flush=True)
        return None, 0.0, {}, []

    if res.status_code != 200:
        print(f"Error querying e621 IQDB: HTTP {res.status_code}", flush=True)
        return None, 0.0, {}, []

    body = res.json()
    matches = body.get("posts", []) if isinstance(body, dict) else body
    if not isinstance(matches, list) or not matches:
        return None, 0.0, {}, []

    scored = [
        m
        for m in matches
        if isinstance(m, dict)
        and m.get("post_id") is not None
        and not _is_e621_post_deleted(m.get("post"))
    ]
    if not scored:
        log_verbose("Skipping deleted e621 IQDB match(es).")
        return None, 0.0, {}, []

    best = max(scored, key=lambda m: float(m.get("score", 0.0)))
    best_score = float(best.get("score", 0.0))
    e621_id = best["post_id"]

    if best_score < E621_IQDB_MIN_SCORE:
        log_verbose(
            f"Best e621 IQDB match (post {e621_id}, score={best_score:.1f}) "
            f"is below threshold ({E621_IQDB_MIN_SCORE:.1f})."
        )
        return None, best_score, {}, []

    log_verbose(
        f"Matched e621 post {e621_id} via IQDB (score={best_score:.1f})!"
    )
    embedded_post = best.get("post")
    if isinstance(embedded_post, dict) and "tags" in embedded_post:
        tags_dict, sources = _extract_e621_post_data(embedded_post, headers)
    else:
        tags_dict, sources = get_e621_data(e621_id)

    if not tags_dict:
        return None, best_score, {}, []

    sources = [f"https://e621.net/posts/{e621_id}"] + sources
    return e621_id, best_score, tags_dict, sources


def _download_booru_file(relative_url):
    if not relative_url:
        return None

    clean_url = relative_url.lstrip("/")
    full_url = f"{SZURU_URL}/{clean_url}"
    log_verbose(f"Downloading image from booru: {full_url}")

    try:
        img_res = requests.get(
            full_url,
            headers=get_auth_headers(json_content=False),
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"Failed to download image from booru: {exc}", flush=True)
        return None

    if img_res.status_code != 200:
        print(
            f"Failed to download image from booru: {img_res.status_code}",
            flush=True,
        )
        return None

    return img_res.content


def get_ai_tags(post, image_bytes=None):
    """Downloads the image from Oxibooru/Szurubooru (if not already fetched) and sends it to the local AI."""
    if not LOCAL_AI_URL:
        print(
            f"Skipping post {post['id']}: no e621 match and LOCAL_AI_URL is not configured.",
            flush=True,
        )
        return {}

    if image_bytes is None:
        image_bytes = _download_booru_file(post.get("contentUrl"))
        if image_bytes is None:
            return {}

    threshold_label = (
        "auto" if AI_THRESHOLD == "auto" else f"{AI_THRESHOLD:.0%}"
    )
    log_verbose(
        f"Analyzing image with local AI (threshold={threshold_label})..."
    )
    files = {"file": ("image.jpg", image_bytes)}
    try:
        ai_res = requests.post(
            LOCAL_AI_URL,
            files=files,
            data={"threshold": str(AI_THRESHOLD)},
            timeout=AI_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"Local AI request failed: {exc}", flush=True)
        return {}

    if ai_res.status_code != 200:
        print(
            f"Local AI failed: {ai_res.status_code} - {ai_res.text}",
            flush=True,
        )
        return {}

    tags_dict = ai_res.json().get("tags", {})

    if VERBOSITY >= 2:
        print("\n--- AI Analysis Results ---", flush=True)
        for tag, confidence in tags_dict.items():
            print(f"  {tag}: {confidence:.1%}", flush=True)
        print("---------------------------\n", flush=True)

    # The AI just returns tag names. We assign them to "default" so they don't crash the script.
    # If the tag already exists in your DB, the update function will preserve its true category!
    final_tags = {tag: "default" for tag in tags_dict.keys()}

    # Inject our custom tracker tag explicitly into the "meta" category
    if AI_TAG_NAME:
        final_tags[AI_TAG_NAME] = "meta"

    return final_tags


def update_szuru_post(szuru_post, categorized_tags, additional_sources, update_category=True):
    headers = get_auth_headers()
    szuru_id = szuru_post["id"]

    log_verbose(f"Syncing {len(categorized_tags)} tags to post {szuru_id}...")

    for tag_name, category in categorized_tags.items():
        safe_tag = urllib.parse.quote(tag_name, safe="")
        try:
            check_res = requests.get(
                f"{SZURU_URL}/api/tag/{safe_tag}",
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )

            if check_res.status_code == 404:
                tag_payload = {"names": [tag_name], "category": category}
                requests.post(
                    f"{SZURU_URL}/api/tags",
                    json=tag_payload,
                    headers=headers,
                    timeout=REQUEST_TIMEOUT,
                )
            elif check_res.status_code == 200 and update_category:
                # Only force a category change if we are pulling data from e621
                existing_tag = check_res.json()
                if existing_tag.get("category") != category and category != "default":
                    update_payload = {
                        "version": existing_tag["version"],
                        "category": category,
                    }
                    requests.put(
                        f"{SZURU_URL}/api/tag/{safe_tag}",
                        json=update_payload,
                        headers=headers,
                        timeout=REQUEST_TIMEOUT,
                    )
        except requests.RequestException as exc:
            print(f"Error syncing tag '{tag_name}': {exc}", flush=True)

    tag_list = list(categorized_tags.keys())

    current_source = szuru_post.get("source") or ""
    existing_sources = current_source.split("\n")
    all_sources = existing_sources + additional_sources
    unique_sources = []
    for s in all_sources:
        s = s.strip()
        if s and s not in unique_sources:
            unique_sources.append(s)

    payload = {
        "version": szuru_post["version"],
        "tags": tag_list,
        "source": "\n".join(unique_sources),
    }

    try:
        update_res = requests.put(
            f"{SZURU_URL}/api/post/{szuru_id}",
            json=payload,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"Error updating post {szuru_id}: {exc}", flush=True)
        return False

    if update_res.status_code == 200:
        return True

    print(
        f"Error updating post {szuru_id}: {update_res.status_code} - {update_res.text}",
        flush=True,
    )
    return False


def _apply_e621_sync(
    post, tags_dict, additional_sources, dry_run, via, prefix
):
    if not tags_dict:
        print(f"{prefix}: skipped ({via} returned no tags)", flush=True)
        return
    if dry_run:
        print(
            f"{prefix}: [DRY RUN] would sync {len(tags_dict)} tags ({via})",
            flush=True,
        )
    elif update_szuru_post(
        post, tags_dict, additional_sources, update_category=True
    ):
        print(f"{prefix}: synced {len(tags_dict)} tags ({via})", flush=True)


def process_posts(posts, dry_run=False, label="Sync"):
    print(f"--- {label}: {len(posts)} post(s) ---", flush=True)

    total = len(posts)
    for idx, post in enumerate(posts, start=1):
        if stop_event.is_set():
            break

        prefix = f"[{idx}/{total}] Post {post['id']}"
        log_verbose(f"{prefix}: starting...")
        source = post.get("source") or ""
        match = re.search(r"e621\.net/posts/(\d+)", source)

        # Stage 1: Exact e621 URL in post source
        if match:
            e621_id = match.group(1)
            tags_dict, additional_sources = get_e621_data(e621_id)
            _apply_e621_sync(
                post,
                tags_dict,
                additional_sources,
                dry_run,
                via=f"e621 #{e621_id} via source",
                prefix=prefix,
            )
            if idx < total:
                time.sleep(1)
            continue

        cached_image_bytes = None
        hit_e621_api = False

        # Stage 2: Exact MD5 hash lookup on e621
        if E621_MD5_LOOKUP:
            md5_hash = (post.get("checksumMD5") or "").strip().lower()
            if not md5_hash:
                cached_image_bytes = _download_booru_file(
                    post.get("contentUrl")
                )
                if cached_image_bytes:
                    md5_hash = hashlib.md5(cached_image_bytes).hexdigest()

            if md5_hash:
                hit_e621_api = True
                e621_id, tags_dict, additional_sources = find_e621_by_md5(
                    md5_hash
                )
                if e621_id and tags_dict:
                    _apply_e621_sync(
                        post,
                        tags_dict,
                        additional_sources,
                        dry_run,
                        via=f"e621 #{e621_id} via MD5",
                        prefix=prefix,
                    )
                    if idx < total:
                        time.sleep(1)
                    continue

        # Stage 3: Opt-in e621 IQDB visual similarity lookup
        if E621_IQDB_ENABLED:
            iqdb_bytes = None
            file_size = post.get("fileSize") or 0
            post_type = (post.get("type") or "image").lower()
            if post_type != "image" or file_size > E621_IQDB_MAX_BYTES:
                iqdb_bytes = _download_booru_file(post.get("thumbnailUrl"))
            if iqdb_bytes is None:
                if cached_image_bytes is None:
                    cached_image_bytes = _download_booru_file(
                        post.get("contentUrl")
                    )
                iqdb_bytes = cached_image_bytes

            if iqdb_bytes:
                if hit_e621_api:
                    time.sleep(1)
                hit_e621_api = True
                e621_id, score, tags_dict, additional_sources = (
                    find_e621_by_iqdb(iqdb_bytes)
                )
                if e621_id and tags_dict:
                    _apply_e621_sync(
                        post,
                        tags_dict,
                        additional_sources,
                        dry_run,
                        via=f"e621 #{e621_id} via IQDB {score:.1f}%",
                        prefix=prefix,
                    )
                    if idx < total:
                        time.sleep(1)
                    continue

        # Stage 4: Local AI Tagger fallback
        tags_dict = get_ai_tags(post, image_bytes=cached_image_bytes)
        if tags_dict:
            if dry_run:
                print(
                    f"{prefix}: [DRY RUN] would sync {len(tags_dict)} tags (AI)",
                    flush=True,
                )
            elif update_szuru_post(
                post, tags_dict, [], update_category=False
            ):
                print(f"{prefix}: synced {len(tags_dict)} tags (AI)", flush=True)
        else:
            print(f"{prefix}: skipped (no tags)", flush=True)

        if hit_e621_api and idx < total:
            time.sleep(1)


def sync_once(queries=None, dry_run=False, label="Sync"):
    posts = find_posts_to_sync(queries=queries)
    if not posts:
        if queries is not None:
            print(
                f"--- {label}: No matching posts found ---",
                flush=True,
            )
        return

    process_posts(posts, dry_run=dry_run, label=label)


def refresh_ai_tagged_posts(dry_run=False):
    if not AI_TAG_NAME:
        print(
            "Error: Cannot refresh AI-tagged posts because AI_TAG_NAME is empty.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)

    sync_once(
        queries=[AI_TAG_NAME],
        dry_run=dry_run,
        label=f"AI tag refresh (query='{AI_TAG_NAME}')",
    )


def refresh_query_posts(query, dry_run=False, label=None):
    sync_once(
        queries=[query],
        dry_run=dry_run,
        label=label or f"Refresh (query='{query or '*'}')",
    )


def refresh_posts_by_id(post_ids, dry_run=False):
    posts = []
    missing_ids = []
    seen = set()

    for post_id in post_ids:
        if stop_event.is_set():
            break
        if post_id in seen:
            continue
        seen.add(post_id)
        post = fetch_post_by_id(post_id)
        if post is None:
            missing_ids.append(post_id)
        else:
            posts.append(post)

    if posts:
        process_posts(posts, dry_run=dry_run, label="Post refresh")

    if missing_ids:
        sys.exit(1)


def _handle_shutdown(signum, _frame):
    print(f"Received signal {signum}, shutting down...", flush=True)
    stop_event.set()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="boorutagger worker for Oxibooru/Szurubooru"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--refresh",
        nargs="+",
        metavar="ID_OR_RANGE",
        help="Re-tag specific post ID(s) or inclusive ranges (e.g. 266, 1-10, 10-1) and exit.",
    )
    mode_group.add_argument(
        "--refresh-all",
        action="store_true",
        help="Re-tag EVERY post on the booru and exit.",
    )
    mode_group.add_argument(
        "--refresh-ai",
        action="store_true",
        help="Re-tag all posts matching AI_TAG_NAME (replacing previous AI tags) and exit.",
    )
    mode_group.add_argument(
        "--refresh-sourced",
        action="store_true",
        help='Re-tag all posts that have a source (query \'-source:""\') and exit.',
    )
    mode_group.add_argument(
        "--refresh-unsourced",
        action="store_true",
        help='Re-tag all posts with no source (query \'source:""\') and exit.',
    )
    mode_group.add_argument(
        "--refresh-e621",
        action="store_true",
        help="Re-tag all posts with an e621 source (query 'source:*e621.net*') and exit.",
    )
    mode_group.add_argument(
        "--refresh-query",
        metavar="QUERY",
        help="Re-tag all posts matching a custom booru search query and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview tagging changes without updating posts on the booru.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity: -v for per-step logs, -vv to also list matched AI tags.",
    )

    subparsers = parser.add_subparsers(dest="command")
    refresh_parser = subparsers.add_parser(
        "refresh",
        help="Re-tag posts right now by ID/range or scope flag (--all, --ai, --sourced, --unsourced, --e621, --query).",
    )
    refresh_parser.add_argument(
        "targets",
        nargs="*",
        metavar="ID_OR_RANGE",
        help="Post IDs or inclusive ranges (e.g. 266, 1-10, 10-1).",
    )
    scope_group = refresh_parser.add_mutually_exclusive_group()
    scope_group.add_argument(
        "--all",
        dest="scope_all",
        action="store_true",
        help="Re-tag EVERY post on the booru.",
    )
    scope_group.add_argument(
        "--ai",
        dest="scope_ai",
        action="store_true",
        help="Re-tag only posts tagged with AI_TAG_NAME.",
    )
    scope_group.add_argument(
        "--sourced",
        dest="scope_sourced",
        action="store_true",
        help='Re-tag only posts that have a source (query \'-source:""\').',
    )
    scope_group.add_argument(
        "--unsourced",
        dest="scope_unsourced",
        action="store_true",
        help='Re-tag only posts with no source (query \'source:""\').',
    )
    scope_group.add_argument(
        "--e621",
        dest="scope_e621",
        action="store_true",
        help="Re-tag only posts with an e621 source (query 'source:*e621.net*').",
    )
    scope_group.add_argument(
        "--query",
        dest="scope_query",
        metavar="QUERY",
        help="Re-tag all posts matching a custom booru search query.",
    )
    refresh_parser.add_argument(
        "--dry-run",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Preview tagging changes without updating posts on the booru.",
    )
    refresh_parser.add_argument(
        "-v",
        "--verbose",
        dest="sub_verbose",
        action="count",
        default=0,
        help="Increase log verbosity: -v for per-step logs, -vv to also list matched AI tags.",
    )

    return parser.parse_args(argv)


def _parse_post_id_targets(targets):
    """Expand post IDs and inclusive ranges (e.g. '1-10', '10-1') into an ordered list of IDs."""
    post_ids = []
    seen = set()

    for raw in targets:
        token = raw.strip()
        range_match = re.fullmatch(r"(\d+)-(\d+)", token)
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
            if start <= 0 or end <= 0:
                raise ValueError(raw)
            step = 1 if start <= end else -1
            expanded = range(start, end + step, step)
        elif re.fullmatch(r"\d+", token):
            post_id = int(token)
            if post_id <= 0:
                raise ValueError(raw)
            expanded = (post_id,)
        else:
            raise ValueError(raw)

        for post_id in expanded:
            if post_id not in seen:
                seen.add(post_id)
                post_ids.append(post_id)

    return post_ids


def _run_refresh_ids(targets, dry_run=False):
    try:
        post_ids = _parse_post_id_targets(targets)
    except ValueError as exc:
        print(
            f"Error: Invalid post ID or range '{exc}'. Pass positive post IDs or ranges (e.g. 266, 1-10, 10-1), "
            "or use a scope flag (--all, --ai, --sourced, --unsourced, --e621, --query).",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    refresh_posts_by_id(post_ids, dry_run=dry_run)


def _run_refresh_subcommand(args):
    has_scope = any(
        [
            args.scope_all,
            args.scope_ai,
            args.scope_sourced,
            args.scope_unsourced,
            args.scope_e621,
            args.scope_query is not None,
        ]
    )

    if args.targets and has_scope:
        print(
            "Error: Pass either post IDs/ranges OR a scope flag (--all, --ai, --sourced, --unsourced, --e621, --query), not both.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    if not args.targets and not has_scope:
        print(
            "Error: Specify post IDs/ranges (e.g. 'refresh 266' or 'refresh 1-10') "
            "or a scope flag (--all, --ai, --sourced, --unsourced, --e621, --query).",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    if args.scope_all:
        refresh_query_posts("", dry_run=args.dry_run, label="Full booru refresh")
    elif args.scope_ai:
        refresh_ai_tagged_posts(dry_run=args.dry_run)
    elif args.scope_sourced:
        refresh_query_posts(
            '-source:""', dry_run=args.dry_run, label="Sourced posts refresh"
        )
    elif args.scope_unsourced:
        refresh_query_posts(
            'source:""', dry_run=args.dry_run, label="Unsourced posts refresh"
        )
    elif args.scope_e621:
        refresh_query_posts(
            "source:*e621.net*",
            dry_run=args.dry_run,
            label="e621-sourced posts refresh",
        )
    elif args.scope_query is not None:
        refresh_query_posts(args.scope_query, dry_run=args.dry_run)
    else:
        _run_refresh_ids(args.targets, dry_run=args.dry_run)


def main():
    global VERBOSITY
    args = parse_args()
    cli_verbosity = args.verbose + getattr(args, "sub_verbose", 0)
    if cli_verbosity > 0:
        VERBOSITY = max(VERBOSITY, cli_verbosity)
    validate_config()
    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    if args.command == "refresh":
        _run_refresh_subcommand(args)
        return

    if args.refresh:
        _run_refresh_ids(args.refresh, dry_run=args.dry_run)
        return

    if args.refresh_all:
        refresh_query_posts("", dry_run=args.dry_run, label="Full booru refresh")
        return

    if args.refresh_ai:
        refresh_ai_tagged_posts(dry_run=args.dry_run)
        return

    if args.refresh_sourced:
        refresh_query_posts(
            '-source:""', dry_run=args.dry_run, label="Sourced posts refresh"
        )
        return

    if args.refresh_unsourced:
        refresh_query_posts(
            'source:""', dry_run=args.dry_run, label="Unsourced posts refresh"
        )
        return

    if args.refresh_e621:
        refresh_query_posts(
            "source:*e621.net*",
            dry_run=args.dry_run,
            label="e621-sourced posts refresh",
        )
        return

    if args.refresh_query is not None:
        refresh_query_posts(args.refresh_query, dry_run=args.dry_run)
        return

    if REFRESH_AI_TAGS:
        refresh_ai_tagged_posts(dry_run=args.dry_run)
        if stop_event.is_set() or POLL_INTERVAL <= 0:
            return

    if POLL_INTERVAL <= 0:
        sync_once(dry_run=args.dry_run)
        return

    print(
        f"Starting boorutagger daemon (polling every {POLL_INTERVAL}s)...",
        flush=True,
    )
    while not stop_event.is_set():
        sync_once(dry_run=args.dry_run)
        stop_event.wait(POLL_INTERVAL)


if __name__ == "__main__":
    main()
