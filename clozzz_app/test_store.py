"""Persistence & deletion tombstone checks (run: python -m clozzz_app.test_store)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from clozzz_app import live, router, store, studio


def main() -> None:
    orig_path = store.STORE_PATH
    orig_studio_path = studio.STUDIO_PATH
    orig_studio_state = dict(studio._STATE)
    orig_live_token = os.environ.get("CLOZZZ_LIVE_TOKEN")
    orig_overlay_pw = os.environ.get("CLOZZZ_OVERLAY_PASSWORD")
    studio_existed_before = orig_studio_path.exists()
    with tempfile.TemporaryDirectory() as tmp:
        store.STORE_PATH = Path(tmp) / "clozzz_routines.json"
        studio.STUDIO_PATH = Path(tmp) / "clozzz_studio.json"
        studio._STATE.update(
            {"activeRoutineId": None, "poweredOff": False, "updatedAt": None}
        )
        os.environ.pop("CLOZZZ_LIVE_TOKEN", None)
        os.environ.pop("CLOZZZ_OVERLAY_PASSWORD", None)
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

            # 6) Rolling .bak preserves prior valid catalog; corrupt/invalid store
            #    fails loudly without ever overwriting live data with seeds
            bak_file = store.backup_path()
            assert bak_file.is_file(), "expected rolling .bak after prior writes"
            bak_before_corrupt = bak_file.read_text(encoding="utf-8")
            bak_parsed = json.loads(bak_before_corrupt)
            assert bak_parsed["routines"] == [], bak_parsed

            live_snapshot_text = store.STORE_PATH.read_text(encoding="utf-8")

            # 6a) Corrupt JSON on disk fails loudly and leaves both store and .bak intact
            store.STORE_PATH.write_text("{corrupt json", encoding="utf-8")
            failed = False
            try:
                store.get_catalog()
            except store.StoreReadError:
                failed = True
            assert failed, "corrupt JSON must raise StoreReadError"
            assert store.STORE_PATH.read_text(encoding="utf-8") == "{corrupt json"
            assert bak_file.read_text(encoding="utf-8") == bak_before_corrupt

            # 6b) Valid JSON that fails schema validation also fails loudly (no silent re-seed)
            bad_schema_text = json.dumps(
                {
                    "schemaVersion": 1,
                    "routines": [
                        {
                            "id": "r1",
                            "name": "r1-bad",
                            "title": "Missing Segments",
                            "segments": [],
                        }
                    ],
                    "deletedIds": ["demo"],
                }
            )
            store.STORE_PATH.write_text(bad_schema_text, encoding="utf-8")
            schema_failed = False
            try:
                store.get_catalog()
            except store.StoreReadError:
                schema_failed = True
            assert schema_failed, "schema-invalid store must raise StoreReadError"
            assert store.STORE_PATH.read_text(encoding="utf-8") == bad_schema_text
            assert bak_file.read_text(encoding="utf-8") == bak_before_corrupt

            # 6c) Explicit save_catalog over an invalid file does NOT clobber valid .bak
            restored_payload = json.loads(live_snapshot_text)
            store.save_catalog(restored_payload)
            assert bak_file.read_text(encoding="utf-8") == bak_before_corrupt

            # 6d) Subsequent valid mutation rolls .bak forward to the prior valid catalog
            prior_valid_text = store.STORE_PATH.read_text(encoding="utf-8")
            store.upsert_routine({**custom, "title": "Custom Return v2"})
            assert bak_file.read_text(encoding="utf-8") == prior_valid_text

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

            # 13) HTTP auth on catalog write/delete routes + open GET + 500 on corrupt store
            test_app = FastAPI()
            test_app.include_router(router.router)
            client = TestClient(test_app, raise_server_exceptions=False)

            os.environ["CLOZZZ_LIVE_TOKEN"] = "test-secret-token"
            auth_headers = {"X-Clozzz-Live-Token": "test-secret-token"}
            wrong_headers = {"X-Clozzz-Live-Token": "wrong-token"}

            # GET remains open for OBS overlay/display
            get_res = client.get("/clozzz/routines")
            assert get_res.status_code == 200, get_res.text
            cur_cat = get_res.json()
            cur_ids = [r["id"] for r in cur_cat["routines"]]
            assert len(cur_ids) >= 2

            # All 4 mutating catalog routes reject missing or wrong token with 401
            sample_new = {
                "id": "r300",
                "name": "r300-authed",
                "title": "Authed Routine",
                "routineId": "R300",
                "space": ["Bed"],
                "description": "",
                "segments": [{"id": "s1", "label": "Breathe", "durationSec": 45}],
            }
            for headers in ({}, wrong_headers):
                assert client.put("/clozzz/routines", json=cur_cat, headers=headers).status_code == 401
                assert client.put("/clozzz/routines/r300", json=sample_new, headers=headers).status_code == 401
                assert client.put("/clozzz/routines/order", json={"ids": cur_ids}, headers=headers).status_code == 401
                assert client.delete(f"/clozzz/routines/{cur_ids[0]}", headers=headers).status_code == 401

            # With valid token, all 4 succeed and studio writes stay in temp dir
            studio.set_channel(cur_ids[0])
            assert client.put("/clozzz/routines/r300", json=sample_new, headers=auth_headers).status_code == 200
            reordered = ["r300", *cur_ids]
            assert client.put("/clozzz/routines/order", json={"ids": reordered}, headers=auth_headers).status_code == 200
            del_res = client.delete("/clozzz/routines/r300", headers=auth_headers)
            assert del_res.status_code == 200, del_res.text
            assert client.put("/clozzz/routines", json=del_res.json(), headers=auth_headers).status_code == 200
            # Bearer Authorization header also accepted
            bearer_res = client.put(
                "/clozzz/routines/r300",
                json=sample_new,
                headers={"Authorization": "Bearer test-secret-token"},
            )
            assert bearer_res.status_code == 200, bearer_res.text
            # Deleting active studio channel clears it inside temp studio file
            studio.set_channel("r300")
            assert client.delete("/clozzz/routines/r300", headers=auth_headers).status_code == 200
            assert studio.get_channel()["activeRoutineId"] is None

            # Corrupt store surfaces HTTP 500 (never 400 and never silently re-seeds)
            store.STORE_PATH.write_text("{corrupt", encoding="utf-8")
            assert client.get("/clozzz/routines").status_code == 500
            assert (
                client.put("/clozzz/routines/r300", json=sample_new, headers=auth_headers).status_code
                == 500
            )
            assert store.STORE_PATH.read_text(encoding="utf-8") == "{corrupt"

            if not studio_existed_before:
                assert not orig_studio_path.exists(), (
                    f"router tests must never touch local studio file: {orig_studio_path}"
                )
        finally:
            live._RUNS.clear()
            studio._STATE.update(orig_studio_state)
            store.STORE_PATH = orig_path
            studio.STUDIO_PATH = orig_studio_path
            if orig_live_token is None:
                os.environ.pop("CLOZZZ_LIVE_TOKEN", None)
            else:
                os.environ["CLOZZZ_LIVE_TOKEN"] = orig_live_token
            if orig_overlay_pw is None:
                os.environ.pop("CLOZZZ_OVERLAY_PASSWORD", None)
            else:
                os.environ["CLOZZZ_OVERLAY_PASSWORD"] = orig_overlay_pw

    print("ok: store persistence, tombstones, rolling .bak, fail-loudly, auth & studio isolation")


if __name__ == "__main__":
    main()
