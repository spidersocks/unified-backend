"""Live YouTube playlist fetch + daily file cache for Sean TV."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx

YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "").strip()
CACHE_PATH = Path(
    os.environ.get(
        "PLAZA_PLAYLIST_CACHE_PATH",
        str(Path(__file__).resolve().parent.parent / "data" / "plaza_playlists.json"),
    )
)
CACHE_TTL_S = int(os.environ.get("PLAZA_PLAYLIST_CACHE_TTL_S", str(24 * 60 * 60)))

PLAYLISTS: dict[str, str] = {
    "sleep": "PLH4WPmho3o6k",
    "run": "PLK6hEyHBxUto",
}

# Last-known lists if YouTube is unreachable and cache is empty.
FALLBACK: dict[str, list[dict[str, str]]] = {
    "sleep": [
        {"id": "_q0960zrpqQ", "title": "Can't Sleep Before a Big Day? Do This Tonight"},
        {"id": "MZhDKKwWiSY", "title": "Can Chronic Insomnia be Cured? Sleep Scientist Explains"},
        {"id": "RqtyATRuWro", "title": "How Common Is Insomnia, Really?"},
        {"id": "0d4cnA4wQmQ", "title": "Trying Too Hard to Sleep? Do This Instead"},
        {"id": "AXVz2SVUbEY", "title": "I Wear Blue-Light Glasses...and My Phone Still Steals My Sleep"},
        {"id": "3-xfs4ao7h8", "title": "White Noise vs Music vs Silence: What Actually Helps You Sleep?"},
        {"id": "geE4DkH-siI", "title": "How to Fix Your Night Owl Sleep Schedule (Without Becoming a Morning Person)"},
        {"id": "lXyXUAMwSaQ", "title": "Why Stress Keeps You Awake: The Open Tabs Problem"},
        {"id": "wkCOfS1NLu4", "title": "How Dark is Dark Enough for Sleep?"},
        {"id": "G_8HhPDnDNc", "title": "The Surprising Thing Alcohol Does to Your Sleep"},
        {"id": "iY6eDhH_wcc", "title": "Big Meal = Instant Sleepiness? Here's What's Actually Happening"},
        {"id": "rs0z2a9ReFY", "title": "Good Sleep Isn't What You Think (Sleep Scientist Explains)"},
    ],
    "run": [
        {"id": "7y9u1qS2wpc", "title": "Hong Kong Games 800m Heat 3"},
        {"id": "FCjq2CdJQzs", "title": "1:51.89 | Sean Fontaine 800m Buffco Time Trial"},
        {"id": "YerArwI6mJk", "title": "Hong Kong Athletics Championships 2023 Men's 800m Final"},
        {"id": "ROXGZkeGtI4", "title": "Hong Kong Athletics Series 2023 Series 3 Men's 800m Final"},
        {"id": "vZwgsGfPfw8", "title": "Sean 1500m Finals Thailand"},
        {"id": "PBUv_Yo9DaE", "title": "Hong Kong Games 800m Final"},
        {"id": "oq93FCOlgms", "title": "Hong Kong Athletics Championships 2024 Men's 800m Final"},
        {"id": "1OW7eosgh1c", "title": "Hong Kong Athletics Championships 2024 Men's 1500m Final"},
        {"id": "oPtG2EidqCs", "title": "Hong Kong Athletics Series 2024 Series 2 Men's 800m Final (1:52.98)"},
        {"id": "llFFx57mhtI", "title": "HKAAA Series 1 2023 800m Final"},
        {"id": "xM9Wvdiz4pE", "title": "UCLA All-Comers 800m Final"},
        {"id": "MXBhbxmTSNo", "title": "Tokai Distance Challenge 800m Final"},
    ],
}

_lock = threading.Lock()
_memory: dict[str, Any] | None = None


def _now() -> float:
    return time.time()


def _read_cache() -> dict[str, Any]:
    global _memory
    if _memory is not None:
        return _memory
    try:
        if CACHE_PATH.is_file():
            _memory = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(_memory, dict):
                return _memory
    except Exception as e:
        print(f"[PLAZA] Failed to read playlist cache: {e}", flush=True)
    _memory = {}
    return _memory


def _write_cache(data: dict[str, Any]) -> None:
    global _memory
    _memory = data
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(CACHE_PATH)
    except Exception as e:
        print(f"[PLAZA] Failed to write playlist cache: {e}", flush=True)


def _entry_fresh(entry: dict[str, Any] | None) -> bool:
    if not entry or not isinstance(entry.get("videos"), list) or not entry["videos"]:
        return False
    fetched = entry.get("fetchedAt")
    try:
        return fetched is not None and (_now() - float(fetched)) < CACHE_TTL_S
    except (TypeError, ValueError):
        return False


def _fetch_playlist(playlist_id: str) -> list[dict[str, str]]:
    if not YOUTUBE_API_KEY:
        raise RuntimeError("YOUTUBE_API_KEY is not set")

    videos: list[dict[str, str]] = []
    page_token: str | None = None
    url = "https://www.googleapis.com/youtube/v3/playlistItems"

    with httpx.Client(timeout=20.0) as client:
        while True:
            params: dict[str, Any] = {
                "part": "snippet,contentDetails",
                "playlistId": playlist_id,
                "maxResults": 50,
                "key": YOUTUBE_API_KEY,
            }
            if page_token:
                params["pageToken"] = page_token
            res = client.get(url, params=params)
            if res.is_error:
                # Never log the API key (it is in the request URL).
                detail = ""
                try:
                    detail = res.json().get("error", {}).get("message", "")
                except Exception:
                    detail = (res.text or "")[:200]
                raise RuntimeError(f"YouTube HTTP {res.status_code}: {detail}")
            payload = res.json()
            for item in payload.get("items") or []:
                vid = (
                    (item.get("contentDetails") or {}).get("videoId")
                    or (item.get("snippet") or {}).get("resourceId", {}).get("videoId")
                )
                title = (item.get("snippet") or {}).get("title") or ""
                # Skip deleted/private placeholders
                if not vid or title in ("Deleted video", "Private video"):
                    continue
                videos.append({"id": str(vid), "title": str(title)})
            page_token = payload.get("nextPageToken")
            if not page_token:
                break

    if not videos:
        raise RuntimeError(f"YouTube returned no videos for playlist {playlist_id}")
    return videos


def get_channel_videos(channel: str) -> dict[str, Any]:
    """Return { channel, playlistId, videos, source } for sleep|run."""
    if channel not in PLAYLISTS:
        raise KeyError(channel)

    playlist_id = PLAYLISTS[channel]

    with _lock:
        cache = _read_cache()
        entry = cache.get(channel)
        if _entry_fresh(entry):
            return {
                "channel": channel,
                "playlistId": playlist_id,
                "videos": entry["videos"],
                "source": "cache",
            }

        try:
            videos = _fetch_playlist(playlist_id)
            cache[channel] = {"fetchedAt": _now(), "videos": videos}
            _write_cache(cache)
            return {
                "channel": channel,
                "playlistId": playlist_id,
                "videos": videos,
                "source": "youtube",
            }
        except Exception as e:
            print(f"[PLAZA] YouTube playlist fetch failed ({channel}): {e}", flush=True)
            if entry and isinstance(entry.get("videos"), list) and entry["videos"]:
                return {
                    "channel": channel,
                    "playlistId": playlist_id,
                    "videos": entry["videos"],
                    "source": "stale-cache",
                }
            return {
                "channel": channel,
                "playlistId": playlist_id,
                "videos": list(FALLBACK[channel]),
                "source": "fallback",
            }
