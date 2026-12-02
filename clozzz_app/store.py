"""File-backed Clozzz routine catalog (plaza-style atomic JSON writes)."""

from __future__ import annotations

import copy
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()

SEED_PATH = Path(__file__).resolve().parent / "seed_routines.json"
STORE_PATH = Path(
    os.environ.get(
        "CLOZZZ_ROUTINES_PATH",
        str(Path(__file__).resolve().parent.parent / "data" / "clozzz_routines.json"),
    )
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _normalize_deleted_ids(raw: Any, active_ids: set[str]) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: set[str] = set()
    for item in raw:
        key = str(item or "").strip().lower()
        if key and key not in active_ids:
            out.add(key)
    return sorted(out)


def _load_seed(exclude_ids: set[str] | None = None) -> dict[str, Any]:
    raw = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    excluded = {str(x).strip().lower() for x in (exclude_ids or set()) if str(x).strip()}
    if excluded and isinstance(raw.get("routines"), list):
        raw = {
            **raw,
            "routines": [
                r
                for r in raw["routines"]
                if str(r.get("id") or "").strip().lower() not in excluded
            ],
            "deletedIds": sorted(excluded),
        }
    return _normalize_catalog(raw, stamp=True)


def _strip_cue(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_strip_cue(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _strip_cue(v) for k, v in obj.items() if k != "cue"}
    return obj


SPACE_OPTIONS = ("Floor mat", "Bed", "Others")
MAX_SEGMENT_TITLE_LENGTH = 30


def _normalize_exercise_layout(
    raw_layout: Any,
    segments: list[dict[str, Any]],
    rid: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Normalize optional 1-level segment groups and sync flat segments order."""
    if raw_layout is None:
        return segments, None
    if not isinstance(raw_layout, list):
        raise ValueError(f"routine {rid} exerciseLayout must be a list")
    if not raw_layout:
        return segments, None

    by_id_lower = {seg["id"].lower(): seg for seg in segments}
    seen_group_ids: set[str] = set()
    seen_ex_ids: set[str] = set()
    layout: list[dict[str, Any]] = []

    for idx, node in enumerate(raw_layout):
        if not isinstance(node, dict):
            raise ValueError(f"routine {rid} exerciseLayout[{idx}] must be an object")
        node_type = str(node.get("type") or "").strip().lower()
        if node_type == "segment":
            gid = str(node.get("id") or "").strip()
            gtitle = str(node.get("title") or "").strip()
            if not gid:
                raise ValueError(f"routine {rid} exerciseLayout[{idx}] segment needs id")
            if not gtitle:
                raise ValueError(f"routine {rid} exerciseLayout[{idx}] segment needs title")
            if len(gtitle) > MAX_SEGMENT_TITLE_LENGTH:
                raise ValueError(
                    f"routine {rid} segment title exceeds {MAX_SEGMENT_TITLE_LENGTH} chars"
                )
            gid_key = gid.lower()
            if gid_key in seen_group_ids:
                raise ValueError(f"routine {rid} duplicate segment group id: {gid}")
            seen_group_ids.add(gid_key)

            raw_ex_ids = node.get("exerciseIds")
            ex_ids: list[str] = []
            if isinstance(raw_ex_ids, list):
                for raw_id in raw_ex_ids:
                    ex_key = str(raw_id or "").strip().lower()
                    if ex_key in by_id_lower and ex_key not in seen_ex_ids:
                        seen_ex_ids.add(ex_key)
                        ex_ids.append(by_id_lower[ex_key]["id"])
            layout.append(
                {
                    "type": "segment",
                    "id": gid,
                    "title": gtitle,
                    "exerciseIds": ex_ids,
                }
            )
        elif node_type == "exercise":
            ex_key = str(node.get("id") or "").strip().lower()
            if ex_key in by_id_lower and ex_key not in seen_ex_ids:
                seen_ex_ids.add(ex_key)
                layout.append({"type": "exercise", "id": by_id_lower[ex_key]["id"]})
        else:
            raise ValueError(
                f"routine {rid} exerciseLayout[{idx}] invalid type: {node_type!r}"
            )

    for seg in segments:
        ex_key = seg["id"].lower()
        if ex_key not in seen_ex_ids:
            seen_ex_ids.add(ex_key)
            layout.append({"type": "exercise", "id": seg["id"]})

    ordered_segments: list[dict[str, Any]] = []
    for node in layout:
        if node["type"] == "segment":
            for ex_id in node["exerciseIds"]:
                ordered_segments.append(by_id_lower[ex_id.lower()])
        else:
            ordered_segments.append(by_id_lower[node["id"].lower()])

    if not any(node["type"] == "segment" for node in layout):
        return ordered_segments, None
    return ordered_segments, layout


def _normalize_space(raw: Any) -> list[str]:
    """Bounded multi-select; migrate legacy free-text strings."""
    allowed = set(SPACE_OPTIONS)
    if isinstance(raw, list):
        out: list[str] = []
        for item in raw:
            s = str(item or "").strip()
            if s in allowed and s not in out:
                out.append(s)
        return out
    text = str(raw or "").strip()
    if not text:
        return []
    if text in allowed:
        return [text]
    lower = text.lower()
    if "floor" in lower or "mat" in lower:
        return ["Floor mat"]
    if "bed" in lower:
        return ["Bed"]
    return ["Others"]


def _normalize_catalog(data: dict[str, Any], *, stamp: bool = False) -> dict[str, Any]:
    cleaned = _strip_cue(data)
    routines = cleaned.get("routines")
    if not isinstance(routines, list):
        raise ValueError("catalog.routines must be a list")

    ids: set[str] = set()
    names: set[str] = set()
    normalized: list[dict[str, Any]] = []

    for i, routine in enumerate(routines):
        if not isinstance(routine, dict):
            raise ValueError(f"routines[{i}] must be an object")
        rid = str(routine.get("id") or "").strip()
        name = str(routine.get("name") or "").strip()
        title = str(routine.get("title") or "").strip()
        if not rid or not name or not title:
            raise ValueError(f"routines[{i}] requires id, name, and title")
        key_id = rid.lower()
        key_name = name.lower()
        if key_id in ids:
            raise ValueError(f"duplicate routine id: {rid}")
        if key_name in names:
            raise ValueError(f"duplicate routine name: {name}")
        ids.add(key_id)
        names.add(key_name)

        segments_in = routine.get("segments")
        if not isinstance(segments_in, list) or not segments_in:
            raise ValueError(f"routine {rid} needs at least one segment")

        segments: list[dict[str, Any]] = []
        seg_ids: set[str] = set()
        for j, seg in enumerate(segments_in):
            if not isinstance(seg, dict):
                raise ValueError(f"routine {rid} segments[{j}] must be an object")
            sid = str(seg.get("id") or "").strip()
            label = str(seg.get("label") or "").strip()
            try:
                duration = int(seg.get("durationSec"))
            except (TypeError, ValueError):
                duration = 0
            if not sid or not label or duration <= 0:
                raise ValueError(
                    f"routine {rid} segments[{j}] needs id, label, durationSec > 0"
                )
            if sid.lower() in seg_ids:
                raise ValueError(f"routine {rid} duplicate segment id: {sid}")
            seg_ids.add(sid.lower())
            segments.append({"id": sid, "label": label, "durationSec": duration})

        existing_updated = routine.get("updatedAt")
        # Prefer `description`; accept legacy `intent` on read.
        description = str(
            routine.get("description") or routine.get("intent") or ""
        ).strip()

        # Existing routines keep stored flags; missing → off (new drafts set ON in the editor).
        intro_enabled = bool(routine.get("introCountdownEnabled", False))
        try:
            intro_sec = int(routine.get("introCountdownSec", 1800))
        except (TypeError, ValueError):
            intro_sec = 1800
        # Pre-stream countdown floor ≥1 minute
        intro_sec = max(60, min(60 * 60, intro_sec))
        intro_message = str(routine.get("introCountdownMessage") or "").strip()

        breaks_enabled = bool(routine.get("breaksEnabled", False))
        try:
            break_sec = int(routine.get("breakSec", 10))
        except (TypeError, ValueError):
            break_sec = 10
        break_sec = max(1, min(5 * 60, break_sec))

        # Missing → timer cues on; music off (editor new drafts set music on).
        if "timerSoundsEnabled" in routine:
            timer_sounds_enabled = bool(routine.get("timerSoundsEnabled"))
        else:
            timer_sounds_enabled = True
        music_enabled = bool(routine.get("musicEnabled", False))
        scope_raw = str(routine.get("musicScope") or "routine").strip().lower()
        music_scope = "session" if scope_raw == "session" else "routine"

        segments, exercise_layout = _normalize_exercise_layout(
            routine.get("exerciseLayout"), segments, rid
        )

        space = _normalize_space(routine.get("space"))

        item = {
            "id": rid,
            "name": name,
            "title": title,
            "routineId": str(routine.get("routineId") or rid).strip() or rid,
            "space": space,
            "description": description,
            "introCountdownEnabled": intro_enabled,
            "introCountdownSec": intro_sec,
            "introCountdownMessage": intro_message,
            "breaksEnabled": breaks_enabled,
            "breakSec": break_sec,
            "timerSoundsEnabled": timer_sounds_enabled,
            "musicEnabled": music_enabled,
            "musicScope": music_scope,
            "segments": segments,
            "updatedAt": str(existing_updated) if existing_updated else _utc_now(),
        }
        if exercise_layout is not None:
            item["exerciseLayout"] = exercise_layout
        normalized.append(item)

    deleted_ids = _normalize_deleted_ids(cleaned.get("deletedIds"), ids)

    out = {
        "schemaVersion": int(cleaned.get("schemaVersion") or 1),
        "updatedAt": cleaned.get("updatedAt") or _utc_now(),
        "routines": normalized,
        "deletedIds": deleted_ids,
    }
    if stamp:
        out["updatedAt"] = _utc_now()
    return out


class StoreReadError(RuntimeError):
    """Raised when an existing catalog file cannot be read, parsed, or validated."""


def backup_path() -> Path:
    return STORE_PATH.with_name(f"{STORE_PATH.name}.bak")


def _write_rolling_backup() -> None:
    """Atomically save the prior valid catalog to `<store>.bak` before replacement."""
    if not STORE_PATH.is_file():
        return
    try:
        prior_bytes = STORE_PATH.read_bytes()
        prior_raw = json.loads(prior_bytes.decode("utf-8"))
        _normalize_catalog(prior_raw)
    except Exception as e:
        print(
            f"[CLOZZZ] Skipping rolling .bak update because existing store is invalid: {e}",
            flush=True,
        )
        return
    bak = backup_path()
    bak_tmp = STORE_PATH.with_name(f"{STORE_PATH.name}.bak.tmp")
    with bak_tmp.open("wb") as fh:
        fh.write(prior_bytes)
        fh.flush()
        os.fsync(fh.fileno())
    bak_tmp.replace(bak)


def _write_catalog(catalog: dict[str, Any]) -> None:
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _write_rolling_backup()
    tmp = STORE_PATH.with_suffix(".tmp")
    payload = json.dumps(catalog, ensure_ascii=False, indent=2) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(STORE_PATH)


def _read_existing_deleted_ids() -> set[str]:
    if not STORE_PATH.is_file():
        return set()
    try:
        raw = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("deletedIds"), list):
            return {
                str(x).strip().lower()
                for x in raw["deletedIds"]
                if str(x).strip()
            }
    except Exception:
        return set()
    return set()


def _read_or_seed() -> dict[str, Any]:
    if not STORE_PATH.exists() and not STORE_PATH.is_symlink():
        catalog = _load_seed()
        _write_catalog(catalog)
        return catalog
    try:
        raw = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        return _normalize_catalog(raw)
    except Exception as e:
        print(
            f"[CLOZZZ] Refusing to overwrite existing store at {STORE_PATH}: {e}",
            flush=True,
        )
        raise StoreReadError(f"Failed to load routine catalog: {e}") from e


def get_catalog() -> dict[str, Any]:
    with _LOCK:
        return copy.deepcopy(_read_or_seed())


def save_catalog(data: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        prev_deleted = _read_existing_deleted_ids()
        prev_ids: set[str] = set()
        if STORE_PATH.is_file():
            try:
                prev_raw = json.loads(STORE_PATH.read_text(encoding="utf-8"))
                prev_ids = {
                    str(r.get("id") or "").strip().lower()
                    for r in (prev_raw.get("routines") or [])
                    if isinstance(r, dict) and str(r.get("id") or "").strip()
                }
            except Exception:
                prev_ids = set()

        incoming = dict(data) if isinstance(data, dict) else {}
        if "deletedIds" not in incoming:
            next_ids = {
                str(r.get("id") or "").strip().lower()
                for r in (incoming.get("routines") or [])
                if isinstance(r, dict) and str(r.get("id") or "").strip()
            }
            removed = prev_ids - next_ids
            incoming["deletedIds"] = sorted(prev_deleted | removed)

        catalog = _normalize_catalog(incoming, stamp=True)
        _write_catalog(catalog)
        return copy.deepcopy(catalog)


def reset_to_seed(*, include_deleted: bool = False) -> dict[str, Any]:
    with _LOCK:
        exclude = set() if include_deleted else _read_existing_deleted_ids()
        catalog = _load_seed(exclude_ids=exclude)
        _write_catalog(catalog)
        return copy.deepcopy(catalog)


def find_routine(catalog: dict[str, Any], key: str) -> dict[str, Any] | None:
    needle = key.strip().lower()
    if not needle:
        return None
    for routine in catalog["routines"]:
        if (
            routine["id"].lower() == needle
            or routine["name"].lower() == needle
            or routine["routineId"].lower() == needle
            or routine["title"].lower() == needle
        ):
            return routine
    return None


def upsert_routine(
    routine: dict[str, Any], *, after_id: str | None = None
) -> dict[str, Any]:
    with _LOCK:
        catalog = _read_or_seed()
        incoming = _normalize_catalog({"schemaVersion": 1, "routines": [routine]})["routines"][0]
        incoming["updatedAt"] = _utc_now()
        routines = catalog["routines"]
        idx = next((i for i, r in enumerate(routines) if r["id"].lower() == incoming["id"].lower()), None)

        # Uniqueness vs other routines
        for i, existing in enumerate(routines):
            if idx is not None and i == idx:
                continue
            if existing["id"].lower() == incoming["id"].lower():
                raise ValueError(f"duplicate routine id: {incoming['id']}")
            if existing["name"].lower() == incoming["name"].lower():
                raise ValueError(f"duplicate routine name: {incoming['name']}")

        if idx is None:
            after_key = str(after_id or "").strip().lower()
            anchor_idx = (
                next(
                    (
                        i
                        for i, r in enumerate(routines)
                        if r["id"].lower() == after_key
                        or r["name"].lower() == after_key
                        or r["routineId"].lower() == after_key
                    ),
                    None,
                )
                if after_key
                else None
            )
            if anchor_idx is not None:
                routines.insert(anchor_idx + 1, incoming)
            else:
                routines.append(incoming)
        else:
            routines[idx] = incoming

        incoming_key = incoming["id"].lower()
        catalog["routines"] = routines
        catalog["deletedIds"] = sorted(
            d for d in (catalog.get("deletedIds") or []) if d != incoming_key
        )
        catalog["updatedAt"] = _utc_now()
        _write_catalog(catalog)
        return copy.deepcopy(catalog)


def delete_routine(key: str) -> dict[str, Any]:
    with _LOCK:
        catalog = _read_or_seed()
        needle = key.strip().lower()
        kept: list[dict[str, Any]] = []
        removed_ids: list[str] = []
        for r in catalog["routines"]:
            if r["id"].lower() == needle or r["name"].lower() == needle:
                removed_ids.append(r["id"].lower())
            else:
                kept.append(r)
        if not removed_ids:
            raise KeyError(key)
        catalog["routines"] = kept
        catalog["deletedIds"] = sorted(
            set(catalog.get("deletedIds") or []) | set(removed_ids)
        )
        catalog["updatedAt"] = _utc_now()
        _write_catalog(catalog)
        return copy.deepcopy(catalog)


def reorder_routines(ordered_ids: list[str]) -> dict[str, Any]:
    with _LOCK:
        catalog = _read_or_seed()
        by_id = {r["id"].lower(): r for r in catalog["routines"]}
        if len(ordered_ids) != len(by_id):
            raise ValueError("order must include every routine id exactly once")
        seen: set[str] = set()
        next_list: list[dict[str, Any]] = []
        for rid in ordered_ids:
            key = rid.strip().lower()
            if key in seen or key not in by_id:
                raise ValueError(f"invalid order id: {rid}")
            seen.add(key)
            next_list.append(by_id[key])
        catalog["routines"] = next_list
        catalog["updatedAt"] = _utc_now()
        _write_catalog(catalog)
        return copy.deepcopy(catalog)
