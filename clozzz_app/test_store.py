"""Persistence & deletion tombstone checks (run: python -m clozzz_app.test_store)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from clozzz_app import live, router, store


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

            # 9) Flat routines omit exerciseLayout completely
            flat_saved = store.find_routine(store.get_catalog(), "r101")
            assert flat_saved is not None
            assert "exerciseLayout" not in flat_saved

            # 10) Segmented routine persists exerciseLayout, allows empty segments,
            #     prunes duplicates/orphans, appends unreferenced exercises, and
            #     syncs flat segments[] to depth-first traversal order
            seg_routine = {
                "id": "r200",
                "name": "r200-segmented",
                "title": "Segmented Flow",
                "routineId": "R200",
                "space": ["Floor mat"],
                "description": "Mixed segments + ungrouped.",
                "segments": [
                    {"id": "e1", "label": "March", "durationSec": 45},
                    {"id": "e2", "label": "Squats", "durationSec": 60},
                    {"id": "e3", "label": "Bridge", "durationSec": 50},
                    {"id": "e4", "label": "Breath", "durationSec": 40},
                    {"id": "e5", "label": "Unreferenced tail", "durationSec": 30},
                ],
                "exerciseLayout": [
                    {
                        "type": "segment",
                        "id": "grp-standing",
                        "title": "  Standing  ",
                        "exerciseIds": ["e2", "e1", "orphan-999"],
                    },
                    {
                        "type": "segment",
                        "id": "grp-empty",
                        "title": "Face-down",
                        "exerciseIds": [],
                    },
                    {"type": "exercise", "id": "e4"},
                    {
                        "type": "segment",
                        "id": "grp-floor",
                        "title": "Floor (face-up)",
                        "exerciseIds": ["e1", "e3", "e3"],
                    },
                ],
            }
            saved_seg_cat = store.upsert_routine(seg_routine)
            saved_seg = store.find_routine(saved_seg_cat, "r200")
            assert saved_seg is not None
            assert [s["id"] for s in saved_seg["segments"]] == [
                "e2",
                "e1",
                "e4",
                "e3",
                "e5",
            ], saved_seg["segments"]
            assert saved_seg["exerciseLayout"] == [
                {
                    "type": "segment",
                    "id": "grp-standing",
                    "title": "Standing",
                    "exerciseIds": ["e2", "e1"],
                },
                {
                    "type": "segment",
                    "id": "grp-empty",
                    "title": "Face-down",
                    "exerciseIds": [],
                },
                {"type": "exercise", "id": "e4"},
                {
                    "type": "segment",
                    "id": "grp-floor",
                    "title": "Floor (face-up)",
                    "exerciseIds": ["e3"],
                },
                {"type": "exercise", "id": "e5"},
            ], saved_seg["exerciseLayout"]

            # Persists on disk and live.py plays back in exact depth-first order
            reloaded_seg = store.find_routine(store.get_catalog(), "r200")
            assert reloaded_seg == saved_seg
            live._RUNS.clear()
            armed = live.get_or_arm("r200")
            assert [s["id"] for s in armed["segments"]] == [
                "e2",
                "e1",
                "e4",
                "e3",
                "e5",
            ]
            assert armed["currentLabel"] == "Squats"
            live._RUNS.clear()

            # 11) Removing/ungrouping all segment groups drops exerciseLayout cleanly
            ungrouped = {
                **saved_seg,
                "exerciseLayout": [
                    {"type": "exercise", "id": "e5"},
                    {"type": "exercise", "id": "e2"},
                    {"type": "exercise", "id": "e1"},
                    {"type": "exercise", "id": "e4"},
                    {"type": "exercise", "id": "e3"},
                ],
            }
            saved_flat_cat = store.upsert_routine(ungrouped)
            saved_flat = store.find_routine(saved_flat_cat, "r200")
            assert saved_flat is not None
            assert "exerciseLayout" not in saved_flat
            assert [s["id"] for s in saved_flat["segments"]] == [
                "e5",
                "e2",
                "e1",
                "e4",
                "e3",
            ]

            # 12) Segment title validation (required + 30-char cap) & duplicate group id
            for bad_layout in (
                [{"type": "segment", "id": "grp-1", "title": "   ", "exerciseIds": ["e1"]}],
                [
                    {
                        "type": "segment",
                        "id": "grp-1",
                        "title": "A" * 31,
                        "exerciseIds": ["e1"],
                    }
                ],
                [
                    {"type": "segment", "id": "grp-dup", "title": "One", "exerciseIds": []},
                    {"type": "segment", "id": "GRP-DUP", "title": "Two", "exerciseIds": []},
                ],
            ):
                threw = False
                try:
                    store.upsert_routine({**saved_flat, "exerciseLayout": bad_layout})
                except ValueError:
                    threw = True
                assert threw, f"expected ValueError for {bad_layout}"
        finally:
            live._RUNS.clear()
            store.STORE_PATH = orig_path

    print("ok: store persistence, tombstones, sibling insertion & exerciseLayout")


if __name__ == "__main__":
    main()
