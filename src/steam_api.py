"""Minimal client for Steam's public endpoints. No API key required."""
import time
import urllib.parse

import requests

# Steam renamed this endpoint: /appreviews/<id> now 302s to the store homepage.
# /ajaxappreviews/<id> is what the store page itself calls (confirmed by reading
# the app page's own network requests). Same JSON shape and cursor protocol.
APPREVIEWS = "https://store.steampowered.com/ajaxappreviews/{appid}"
APPDETAILS = "https://store.steampowered.com/api/appdetails"
UA = "cs441-steam-review-study/1.0 (academic coursework; contact via course staff)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})


def app_name(appid: int, timeout: int = 20):
    """Resolve an appid to its store name (used to verify config/games.yaml)."""
    r = SESSION.get(APPDETAILS, params={"appids": appid, "l": "english"}, timeout=timeout)
    r.raise_for_status()
    block = r.json().get(str(appid)) or {}
    if not block.get("success"):
        return None
    return (block.get("data") or {}).get("name")


def fetch_reviews(appid, language="english", review_type="all", filter_="recent",
                  max_reviews=1500, page_size=100, sleep=1.2, timeout=30, verbose=True):
    """Page through /appreviews with the cursor protocol.

    Yields raw review dicts. 'recent' ordering is stable and not weighted by
    helpfulness votes, which keeps the sample reproducible and documentable.
    """
    cursor = "*"
    seen = set()
    got = 0
    while got < max_reviews:
        params = {
            "json": 1,
            "filter": filter_,
            "language": language,
            "review_type": review_type,
            "purchase_type": "all",
            "num_per_page": min(page_size, max_reviews - got),
            "cursor": cursor,
            "day_range": "all",
            # keep Steam's own off-topic (review-bombing) filter on, so the corpus
            # is the reviews the store itself considers on-topic
            "filter_offtopic_activity": 1,
        }
        url = APPREVIEWS.format(appid=appid) + "?" + urllib.parse.urlencode(params)
        for attempt in range(4):
            try:
                r = SESSION.get(url, timeout=timeout)
                if r.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                if "json" not in r.headers.get("content-type", ""):
                    raise RuntimeError(
                        f"non-JSON response for appid {appid} (redirected to "
                        f"{r.url[:60]}); the endpoint or an age gate may have changed")
                payload = r.json()
                break
            except Exception as exc:  # transient network / decode issues
                if attempt == 3:
                    raise
                if verbose:
                    print(f"    retry {attempt + 1} after {type(exc).__name__}")
                time.sleep(3 * (attempt + 1))
        else:
            break

        if payload.get("success") != 1:
            break
        batch = payload.get("reviews") or []
        if not batch:
            break
        for rev in batch:
            rid = rev.get("recommendationid")
            if rid in seen:
                continue
            seen.add(rid)
            got += 1
            yield rev

        nxt = payload.get("cursor")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(sleep)
