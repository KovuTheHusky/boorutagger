import argparse
import base64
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

POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "0"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))
AI_TIMEOUT = int(os.getenv("AI_TIMEOUT", "120"))
REFRESH_AI_TAGS = os.getenv("REFRESH_AI_TAGS", "").strip().lower() in (
    "1",
    "true",
    "yes",
)
PAGE_SIZE = 100
# ---------------------

stop_event = threading.Event()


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
            try:
                res = requests.get(
                    f"{SZURU_URL}/api/posts?query={safe_query}&offset={offset}&limit={PAGE_SIZE}",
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


def get_e621_data(post_id):
    print(f"Fetching e621 post {post_id}...", flush=True)
    headers = {"User-Agent": USER_AGENT}
    if E621_USER and E621_API_KEY:
        auth = base64.b64encode(f"{E621_USER}:{E621_API_KEY}".encode()).decode()
        headers["Authorization"] = f"Basic {auth}"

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

    e621_tags = data["tags"]
    e621_sources = data.get("sources", [])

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


def get_ai_tags(post):
    """Downloads the image from Oxibooru/Szurubooru and sends it to the local AI."""
    if not LOCAL_AI_URL:
        print(
            f"Skipping post {post['id']}: no e621 source and LOCAL_AI_URL is not configured.",
            flush=True,
        )
        return {}

    content_url = post["contentUrl"].lstrip("/")
    img_url = f"{SZURU_URL}/{content_url}"
    print(f"Downloading image for AI analysis: {img_url}", flush=True)

    try:
        img_res = requests.get(
            img_url,
            headers=get_auth_headers(json_content=False),
            timeout=REQUEST_TIMEOUT,
        )
    except requests.RequestException as exc:
        print(f"Failed to download image from booru: {exc}", flush=True)
        return {}

    if img_res.status_code != 200:
        print(
            f"Failed to download image from booru: {img_res.status_code}",
            flush=True,
        )
        return {}

    threshold_label = (
        "auto" if AI_THRESHOLD == "auto" else f"{AI_THRESHOLD:.0%}"
    )
    print(
        f"Analyzing image with local AI (threshold={threshold_label})...",
        flush=True,
    )
    files = {"file": ("image.jpg", img_res.content)}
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

    print(f"Syncing {len(categorized_tags)} tags to post {szuru_id}...", flush=True)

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
        return

    if update_res.status_code == 200:
        print(f"DONE: Post {szuru_id} updated successfully.", flush=True)
    else:
        print(
            f"Error updating post: {update_res.status_code} - {update_res.text}",
            flush=True,
        )


def process_posts(posts, dry_run=False, label="Sync"):
    print(
        f"--- {label} triggered: Found {len(posts)} post(s) to process ---",
        flush=True,
    )

    total = len(posts)
    for idx, post in enumerate(posts, start=1):
        if stop_event.is_set():
            break

        print(f"[{idx}/{total}] Processing post {post['id']}...", flush=True)
        source = post.get("source") or ""
        match = re.search(r"e621\.net/posts/(\d+)", source)

        if match:
            # Route 1: Exact e621 match
            e621_id = match.group(1)
            tags_dict, additional_sources = get_e621_data(e621_id)
            if tags_dict:
                if dry_run:
                    print(
                        f"[DRY RUN] Would sync {len(tags_dict)} e621 tag(s) to post {post['id']}.",
                        flush=True,
                    )
                else:
                    update_szuru_post(
                        post, tags_dict, additional_sources, update_category=True
                    )
            # Respect e621 API rate limit (max 2 req/sec; 1s is safe)
            if idx < total:
                time.sleep(1)
        else:
            # Route 2: Local AI Tagger
            tags_dict = get_ai_tags(post)
            if tags_dict:
                if dry_run:
                    print(
                        f"[DRY RUN] Would replace tags on post {post['id']} with {len(tags_dict)} AI tag(s).",
                        flush=True,
                    )
                else:
                    # Pass update_category=False so the AI doesn't overwrite
                    # curated e621 categories with "default"
                    update_szuru_post(
                        post, tags_dict, [], update_category=False
                    )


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

    if not LOCAL_AI_URL:
        print(
            "Error: Cannot refresh AI-tagged posts because LOCAL_AI_URL is not configured.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)

    sync_once(
        queries=[AI_TAG_NAME],
        dry_run=dry_run,
        label=f"AI tag refresh (query='{AI_TAG_NAME}')",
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
    parser.add_argument(
        "--refresh-ai",
        action="store_true",
        help="Re-tag all posts matching AI_TAG_NAME (replacing previous AI tags) and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview tagging changes without updating posts on the booru.",
    )

    subparsers = parser.add_subparsers(dest="command")
    refresh_parser = subparsers.add_parser(
        "refresh",
        help="Re-tag specific post ID(s) or all AI-tagged posts right now.",
    )
    refresh_parser.add_argument(
        "targets",
        nargs="+",
        metavar="TARGET",
        help="'all' (all AI_TAG_NAME posts), post IDs, or inclusive ranges (e.g. 266, 1-10, 10-1).",
    )
    refresh_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview tagging changes without updating posts on the booru.",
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


def _run_refresh_command(targets, dry_run=False):
    lowered = [t.strip().lower() for t in targets]
    if len(lowered) == 1 and lowered[0] == "all":
        refresh_ai_tagged_posts(dry_run=dry_run)
        return

    if "all" in lowered:
        print(
            "Error: Use either 'refresh all' or specific post IDs/ranges, not both.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    try:
        post_ids = _parse_post_id_targets(targets)
    except ValueError as exc:
        print(
            f"Error: Invalid target '{exc}'. Pass 'all', positive post IDs, or ranges (e.g. 266, 1-10, 10-1).",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(2)

    refresh_posts_by_id(post_ids, dry_run=dry_run)


def main():
    args = parse_args()
    validate_config()
    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    if args.command == "refresh":
        _run_refresh_command(args.targets, dry_run=args.dry_run)
        return

    if args.refresh_ai:
        refresh_ai_tagged_posts(dry_run=args.dry_run)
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
