"""Persistence & deletion tombstone checks (run: python -m clozzz_app.test_store)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from clozzz_app import router, store


def main() -> None:
    orig_path = store.STORE_PATH
    with tempfile.TemporaryDirectory() as tmp:
        store.STORE_PATH = Path(tmp) / "clozzz_routines.json"
        try:
            # 1) Fresh seed must never include Demo Smoke
            cat = store.get_catalog()
            ids = [r["id"].lower() for r in cat["routines"]]
            assert "demo" not in ids, f"demo should not be in seed: {ids}"
            assert "demo-smoke" not in [r["name"].lower() for r in cat["routines"]]
            assert len(ids) >= 1

            # 2) Deleting a routine persists on disk, records tombstone, never resurrects
            target_id = cat["routines"][0]["id"]
            after_del = store.delete_routine(target_id)
            assert target_id.lower() not in [r["id"].lower() for r in after_del["routines"]]
            assert target_id.lower() in after_del["deletedIds"]

            reloaded = store.get_catalog()
            assert target_id.lower() not in [r["id"].lower() for r in reloaded["routines"]]
            assert target_id.lower() in reloaded["deletedIds"]

            # 3) reset_to_seed respects deletedIds unless include_deleted=True
            reseeded = store.reset_to_seed()
            assert target_id.lower() not in [r["id"].lower() for r in reseeded["routines"]]
            assert target_id.lower() in reseeded["deletedIds"]

            forced = store.reset_to_seed(include_deleted=True)
            assert target_id.lower() in [r["id"].lower() for r in forced["routines"]]
            assert forced["deletedIds"] == []

            # 4) Deleting ALL routines keeps an empty catalog (never auto-reseeds)
            for r in list(store.get_catalog()["routines"]):
                store.delete_routine(r["id"])
            empty = store.get_catalog()
            assert empty["routines"] == [], empty
            assert len(empty["deletedIds"]) == len(ids)

            # 5) Explicitly upserting a previously deleted id clears its tombstone
            custom = {
                "id": target_id,
                "name": f"{target_id}-custom",
                "title": "Custom Return",
                "routineId": target_id.upper(),
                "space": ["Floor mat"],
                "description": "Re-added by user.",
                "segments": [{"id": "s1", "label": "Breathe", "durationSec": 60}],
            }
            restored = store.upsert_routine(custom)
            assert [r["id"] for r in restored["routines"]] == [target_id]
            assert target_id.lower() not in restored["deletedIds"]

            # 6) Corrupt store backs up before re-seeding
            store.STORE_PATH.write_text("{corrupt json", encoding="utf-8")
            recovered = store.get_catalog()
            assert len(recovered["routines"]) >= 1
            backups = list(Path(tmp).glob("clozzz_routines.corrupt.*.json"))
            assert len(backups) == 1, backups
            assert backups[0].read_text(encoding="utf-8") == "{corrupt json"

            # Verify valid JSON written to disk
            disk = json.loads(store.STORE_PATH.read_text(encoding="utf-8"))
            assert "deletedIds" in disk
            assert "demo" not in [r["id"].lower() for r in disk["routines"]]

            # 7) Upserting with after_id inserts immediately after the source routine
            seeded = store.reset_to_seed(include_deleted=True)
            base_ids = [r["id"] for r in seeded["routines"]]
            assert len(base_ids) >= 3, base_ids
            copy_first = {
                "id": "r99",
                "name": "r99-copy-first",
                "title": "Copy of First",
                "routineId": "R99",
                "space": ["Floor mat"],
                "description": "Duplicate of first routine.",
                "segments": [{"id": "s1", "label": "Breathe", "durationSec": 60}],
            }
            after_first = store.upsert_routine(copy_first, after_id=base_ids[0])
            expected_ids = [base_ids[0], "r99", *base_ids[1:]]
            assert [r["id"] for r in after_first["routines"]] == expected_ids
            # Persists on disk in exact sibling order
            reloaded_order = [r["id"] for r in store.get_catalog()["routines"]]
            assert reloaded_order == expected_ids

            # Updating existing routine keeps it in place even if after_id is passed
            copy_first_updated = {**copy_first, "title": "Copy of First (edited)"}
            after_update = store.upsert_routine(copy_first_updated, after_id=base_ids[-1])
            assert [r["id"] for r in after_update["routines"]] == expected_ids

            # Unknown after_id falls back gracefully to appending at bottom
            copy_missing_anchor = {
                "id": "r100",
                "name": "r100-missing-anchor",
                "title": "Orphan Copy",
                "routineId": "R100",
                "space": ["Bed"],
                "description": "",
                "segments": [{"id": "s1", "label": "Rest", "durationSec": 60}],
            }
            after_missing = store.upsert_routine(
                copy_missing_anchor, after_id="does-not-exist"
            )
            assert [r["id"] for r in after_missing["routines"]] == [
                *expected_ids,
                "r100",
            ]

            # 8) Router PUT /routines/{key}?after=... threads after_id through
            copy_middle = {
                "id": "r101",
                "name": "r101-copy-middle",
                "title": "Copy of Second",
                "routineId": "R101",
                "space": ["Bed"],
                "description": "",
                "segments": [{"id": "s1", "label": "Stretch", "durationSec": 60}],
            }
            after_middle = router.put_routine(
                "r101", copy_middle, after=base_ids[1]
            )
            mid_idx = [r["id"] for r in after_middle["routines"]].index(base_ids[1])
            assert after_middle["routines"][mid_idx + 1]["id"] == "r101"
        finally:
            store.STORE_PATH = orig_path

    print("ok: store persistence, tombstones & sibling-after-source insertion")


if __name__ == "__main__":
    main()
