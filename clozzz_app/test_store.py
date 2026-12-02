"""Persistence & deletion tombstone checks (run: python -m clozzz_app.test_store)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from clozzz_app import store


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
        finally:
            store.STORE_PATH = orig_path

    print("ok: store persistence & tombstones")


if __name__ == "__main__":
    main()
