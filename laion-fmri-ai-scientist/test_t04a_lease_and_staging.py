"""Unit tests for T04-A: Task Leases, Read/Write Set Gateway, Staging, and MVP 5 Tools."""
from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beads_host import (
    MODEL_ROLES,
    BeadsPermissionError,
    BeadsReadOnlyView,
    open_host_beads,
)
from repo_contract import (
    ROOT,
    atomic_json,
    canonical_sha256,
    lock_repo_contract,
    read_json,
    sha256_file,
    sha256_text,
)
from task_staging import (
    DEFAULT_MAX_FAILURE_SUMMARY_CHARS,
    DEFAULT_MAX_WRITE_BYTES,
    MVP_TOOL_NAMES,
    ExecutorToolGateway,
    LeaseViolationError,
    StaleBaseHashError,
    TaskLease,
    create_task_lease,
    file_map,
    mvp_tool_schemas,
    prepare_scheduled_task_session,
)


def _seed_t04a_fixture(tmp: Path) -> tuple[Path, Path, Path, dict]:
    """Create a locked run_root, candidate baseline, and mounted /inputs/ assets."""
    laion_bundle = tmp / "laion_bundle"
    (laion_bundle / "stimuli").mkdir(parents=True, exist_ok=True)
    (laion_bundle / "analysis_units").mkdir(parents=True, exist_ok=True)

    atomic_json(laion_bundle / "bundle_manifest.json", {
        "layout": "hardlink_bundle_v1",
        "rois": ["V1v", "FFA1", "EBA", "PPA"],
        "subjects": ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"],
    })
    atomic_json(laion_bundle / "analysis_units" / "unlisted_sidecar.json", {
        "secret_marker": "OUTSIDE_TASK_READ_SET_DO_NOT_LEAK",
    })
    (laion_bundle / "stimuli" / "features_clip.npy").write_bytes(b"\x93NUMPY\x01\x00binary_payload")

    img_names: list[str] = []
    with (laion_bundle / "stimuli" / "task-images_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "dataset", "participant", "unique_or_shared", "n_reps"])
        for i in range(40):
            img_name = f"img_{i:04d}.jpg"
            img_names.append(img_name)
            kind = "shared" if i < 8 else "unique"
            writer.writerow([
                img_name,
                "LAION",
                "shared" if kind == "shared" else "sub-01",
                kind,
                "12rep" if i < 8 else "4rep",
            ])

    feat_dir = laion_bundle / "laion" / "image_features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    np.save(feat_dir / "resnet50_227.npy", np.ones((40, 8), dtype=np.float32))
    np.save(feat_dir / "resnet50_227_names.npy", np.asarray(img_names, dtype=str))

    resp_dir = laion_bundle / "laion_voxelz_v1" / "main" / "all_nc20" / "main" / "roi_responses"
    resp_dir.mkdir(parents=True, exist_ok=True)
    rois = ["V1v", "FFA1", "EBA", "PPA"]
    np.savez(
        resp_dir / "sub-01.npz",
        responses=np.linspace(0.1, 1.2, 40 * len(rois), dtype=np.float32).reshape(40, len(rois)),
        image_label=np.asarray(img_names, dtype=str),
        session=np.asarray(["ses-01"] * 40, dtype=str),
        run=np.asarray(["run-01"] * 40, dtype=str),
        beta_index=np.arange(40, dtype=np.int32),
        roi_names=np.asarray(rois, dtype=str),
        analysis_status=np.asarray(["eligible"] * len(rois), dtype=str),
        target_keys=np.asarray([f"main:{r}" for r in rois], dtype=str),
        n_support=np.asarray([20] * len(rois), dtype=np.int32),
        normalization=np.asarray("voxel_z"),
        normalization_pool=np.asarray("training trials"),
    )

    single_sidecar = tmp / "protocol_note.json"
    atomic_json(single_sidecar, {"note": "readonly single-file json sidecar"})

    brain_bundle = tmp / "brain_bundle"
    brain_bundle.mkdir(parents=True, exist_ok=True)
    atomic_json(brain_bundle / "weights_manifest.json", {"subjects": 5})

    run_root = tmp / "run_root"
    candidate = run_root / "candidate"
    candidate.mkdir(parents=True, exist_ok=True)

    # Seed upstream files in stable candidate/ (`base_tree`)
    (candidate / "upstream_loader.py").write_text(
        "\n".join([
            "def load_subject_ids():",
            "    subjects = ['sub-01', 'sub-02']",
            "    return subjects",
            "",
            "def compute_scale(x):",
            "    factor = 1.0",
            "    offset = 0.0",
            "    return x * factor + offset",
            "",
            "def summarize(vals):",
            "    total = sum(vals)",
            "    return total",
        ]) + "\n",
        encoding="utf-8",
    )
    (candidate / "secret_other_task.py").write_text(
        "TOP_SECRET_TOKEN = 'UNREADABLE_CANDIDATE_FILE_9912'\n",
        encoding="utf-8",
    )

    plan = {
        "protocol": "main",
        "response_source": "measured",
        "rois": ["V1v", "FFA1", "EBA", "PPA"],
        "claims": [
            {
                "id": "C1_clip_vs_imagenet_encoding",
                "source": "Results p.1416",
                "prediction": "CLIP > ResNet50 in high-level ROIs",
                "primary_metric": "mean_high_level_r2_clip_minus_resnet50",
                "control_metrics": ["v1v_r2_diff"],
            },
            {
                "id": "C2_clip_unique_variance",
                "source": "Methods p.1424",
                "prediction": "Positive unique variance for CLIP",
                "primary_metric": "u_clip",
                "control_metrics": ["u_resnet50"],
            },
        ],
        "checks": [
            "asset_inventory_and_feature_provenance",
            "metadata_and_feature_alignment",
            "outer_split_disjoint_paired",
        ],
        "data_access": {
            "laion": [""],
            "note_json": [""],
            "brain": [],
        },
    }
    plan_path = run_root / "plan.locked.json"
    atomic_json(plan_path, plan)
    atomic_json(run_root / "audit.json", {
        "verdict": "PASS",
        "blocking_issues": [],
        "plan_sha256": sha256_file(plan_path),
    })
    atomic_json(run_root / "inputs.json", {
        "primitives.py": sha256_file(ROOT / "primitives.py"),
        "laion_spec": sha256_file(ROOT / "prompts/laion_spec.md"),
    })
    lock_repo_contract(
        run_root,
        assets={"laion": laion_bundle, "note_json": single_sidecar, "brain": brain_bundle},
        plan=plan,
    )
    return run_root, laion_bundle, single_sidecar, plan


class TaskLeaseAndAccessControlTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.laion_bundle, self.single_sidecar, self.plan = _seed_t04a_fixture(self.tmp)
        self.assets = {
            "laion": self.laion_bundle,
            "note_json": self.single_sidecar,
            "brain": self.tmp / "brain_bundle",
        }

    def test_lease_cannot_self_expand_or_be_forged_and_exposes_only_mvp_five_tools(self):
        # 1) Non-host roles and direct TaskLease construction are rejected.
        with self.assertRaises(LeaseViolationError):
            TaskLease(object(), {})
        for role in MODEL_ROLES:
            with self.assertRaises(LeaseViolationError):
                create_task_lease(
                    self.run_root,
                    task_id="task-01",
                    write_set=["new_fit.py"],
                    read_set=["upstream_loader.py"],
                    actor=role,
                )

        # allow_overwrite outside write_set is rejected at creation.
        with self.assertRaisesRegex(ValueError, "allow_overwrite"):
            create_task_lease(
                self.run_root,
                task_id="task-01",
                write_set=["new_fit.py"],
                read_set=["upstream_loader.py"],
                allow_overwrite=["upstream_loader.py"],
            )

        lease = create_task_lease(
            self.run_root,
            task_id="task-01",
            write_set=["new_fit.py"],
            read_set=["upstream_loader.py"],
        )
        self.assertEqual(
            lease.base_tree_hash,
            canonical_sha256(file_map(self.run_root / "candidate")),
        )

        # 2) Direct attribute mutation / deletion / mapping mutation are blocked.
        with self.assertRaises(LeaseViolationError):
            lease.write_set = frozenset({"new_fit.py", "secret_other_task.py"})  # type: ignore[misc]
        with self.assertRaises(LeaseViolationError):
            del lease.write_set  # type: ignore[misc]
        with self.assertRaises(TypeError):
            lease.base_file_map["injected.py"] = "00" * 32  # type: ignore[index]
        with self.assertRaises(TypeError):
            lease.contract_hashes["plan.locked.json"] = "ff" * 32  # type: ignore[index]

        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)
        schemas = mvp_tool_schemas()
        names = tuple(item["function"]["name"] for item in schemas)
        self.assertEqual(names, MVP_TOOL_NAMES)
        for forbidden_tool in (
            "write_file", "edit_file", "list_files", "run_check", "run_experiment",
            "write_chunk", "submit_turn_plan", "read_validation_report",
            "delete_file", "rename_file", "bash",
        ):
            self.assertNotIn(forbidden_tool, names)
            with self.assertRaises(LeaseViolationError):
                gateway.dispatch(forbidden_tool, {})

        # 3) Even low-level `object.__setattr__` tampering is caught via persisted lease_sha256!
        object.__setattr__(lease, "_write_set", frozenset({"new_fit.py", "secret_other_task.py"}))
        with self.assertRaisesRegex(LeaseViolationError, "tampering|self-expansion"):
            gateway.dispatch("read_file", {"path": "upstream_loader.py"})

    def test_read_set_enforces_candidate_and_inputs_boundaries_with_sidecar_compatibility(self):
        lease = create_task_lease(
            self.run_root,
            task_id="task-read",
            write_set=["task_out.py"],
            read_set=[
                "upstream_loader.py",
                "inputs/laion/bundle_manifest.json",
                "/inputs/laion/stimuli/task-images_metadata.csv",
                "inputs/note_json",
            ],
        )
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)

        # 1) Authorized candidate read returns content and exact SHA256.
        res_cand = gateway.dispatch("read_file", {"path": "upstream_loader.py"})
        self.assertEqual(
            res_cand["file_hash"],
            sha256_file(self.run_root / "candidate" / "upstream_loader.py"),
        )
        self.assertIn("def load_subject_ids():", res_cand["text"])

        # 2) Unauthorized candidate file (present in candidate/ & staging_dir!) is strictly blocked.
        with self.assertRaisesRegex(LeaseViolationError, "outside task Read Set"):
            gateway.dispatch("read_file", {"path": "secret_other_task.py"})

        # 3) search_code finds matches in authorized files and NEVER leaks secret_other_task.py.
        hit = gateway.dispatch("search_code", {"query": "compute_scale"})
        self.assertEqual([m["path"] for m in hit["matches"]], ["upstream_loader.py"])
        leak_probe = gateway.dispatch("search_code", {"query": "UNREADABLE_CANDIDATE_FILE_9912"})
        self.assertEqual(leak_probe["matches"], [])
        with self.assertRaisesRegex(LeaseViolationError, "outside task Read Set"):
            gateway.dispatch("search_code", {"query": "TOP_SECRET", "path": "secret_other_task.py"})

        # 4) Authorized /inputs/ JSON sidecar, CSV text, and single-file asset work with both
        #    `inputs/...` and `/inputs/...` prefixes and return exact file_hash.
        res_manifest = gateway.dispatch("read_file", {"path": "/inputs/laion/bundle_manifest.json"})
        self.assertEqual(res_manifest["source"], "inputs")
        self.assertEqual(
            res_manifest["file_hash"],
            sha256_file(self.laion_bundle / "bundle_manifest.json"),
        )
        self.assertIn("hardlink_bundle_v1", res_manifest["text"])

        res_csv = gateway.dispatch(
            "read_file",
            {"path": "inputs/laion/stimuli/task-images_metadata.csv", "start_line": 1, "end_line": 5},
        )
        self.assertEqual(res_csv["start_line"], 1)
        self.assertEqual(res_csv["end_line"], 5)
        self.assertEqual(
            res_csv["file_hash"],
            sha256_file(self.laion_bundle / "stimuli" / "task-images_metadata.csv"),
        )

        res_single = gateway.dispatch("read_file", {"path": "/inputs/note_json"})
        self.assertEqual(res_single["file_hash"], sha256_file(self.single_sidecar))

        # 5) Inputs outside task Read Set (even though plan.data_access allows whole `laion`) -> blocked!
        with self.assertRaisesRegex(LeaseViolationError, "outside task Read Set"):
            gateway.dispatch("read_file", {"path": "inputs/laion/analysis_units/unlisted_sidecar.json"})

        # 6) Undeclared/inactive brain asset in plan.data_access -> blocked even if added to read_set!
        brain_lease = create_task_lease(
            self.run_root,
            task_id="task-brain-probe",
            write_set=["task_out.py"],
            read_set=["inputs/brain/weights_manifest.json"],
        )
        brain_gw = ExecutorToolGateway(brain_lease, assets=self.assets, plan=self.plan)
        with self.assertRaises(LeaseViolationError):
            brain_gw.dispatch("read_file", {"path": "inputs/brain/weights_manifest.json"})

    def test_stage_write_file_enforces_write_set_host_new_detection_and_overwrite_policy(self):
        cand_dir = self.run_root / "candidate"
        before_cand_map = file_map(cand_dir)

        # Lease WITHOUT allow_overwrite, even though upstream_loader.py IS in write_set!
        lease = create_task_lease(
            self.run_root,
            task_id="task-write",
            write_set=["new_module.py", "sub/helper.py", "upstream_loader.py"],
            read_set=["upstream_loader.py"],
        )
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)

        # 1) Outside Write Set -> rejected.
        with self.assertRaisesRegex(LeaseViolationError, "outside task Write Set"):
            gateway.dispatch("stage_write_file", {"path": "unowned.py", "content": "x = 1\n"})
        with self.assertRaises(LeaseViolationError):
            gateway.dispatch("stage_write_file", {"path": "inputs/laion/hack.txt", "content": "x\n"})
        with self.assertRaises(LeaseViolationError):
            gateway.dispatch("stage_write_file", {"path": "../escape.py", "content": "x\n"})

        # 2) Model cannot self-declare `is_new` or `allow_overwrite`.
        for self_decl_key in ("is_new", "create", "overwrite", "allow_overwrite"):
            with self.subTest(self_decl_key=self_decl_key):
                with self.assertRaisesRegex(LeaseViolationError, "self-declare"):
                    gateway.dispatch(
                        "stage_write_file",
                        {"path": "upstream_loader.py", "content": "x = 1\n", self_decl_key: True},
                    )

        # 3) Upstream file in base_tree CANNOT be overwritten via stage_write_file without allow_overwrite.
        with self.assertRaisesRegex(LeaseViolationError, "already exists in base_tree"):
            gateway.dispatch("stage_write_file", {"path": "upstream_loader.py", "content": "x = 1\n"})

        # 4) Newly created file absent from base_tree CAN be written AND repeatedly overwritten in this lease!
        w1 = gateway.dispatch("stage_write_file", {"path": "new_module.py", "content": "v = 1\n"})
        self.assertTrue(w1["created_in_lease"])
        self.assertEqual(w1["staged_file_hash"], sha256_text("v = 1\n"))

        w2 = gateway.dispatch("stage_write_file", {"path": "new_module.py", "content": "v = 2\n"})
        self.assertTrue(w2["created_in_lease"])
        self.assertEqual(w2["staged_file_hash"], sha256_text("v = 2\n"))
        self.assertNotEqual(w1["staged_file_hash"], w2["staged_file_hash"])

        read_back = gateway.dispatch("read_file", {"path": "new_module.py"})
        self.assertEqual(read_back["file_hash"], w2["staged_file_hash"])
        self.assertEqual(read_back["text"], "v = 2")

        # Stable candidate/ directory remained 100% untouched!
        self.assertEqual(file_map(cand_dir), before_cand_map)
        self.assertFalse((cand_dir / "new_module.py").exists())

        # 5) When host lease explicitly grants `allow_overwrite=["upstream_loader.py"]`, whole-file staging overwrite works.
        ow_lease = create_task_lease(
            self.run_root,
            task_id="task-ow",
            write_set=["upstream_loader.py"],
            read_set=["upstream_loader.py"],
            allow_overwrite=["upstream_loader.py"],
        )
        ow_gw = ExecutorToolGateway(ow_lease, assets=self.assets, plan=self.plan)
        w_ow = ow_gw.dispatch(
            "stage_write_file",
            {"path": "upstream_loader.py", "content": "def load_subject_ids():\n    return ['sub-01']\n"},
        )
        self.assertFalse(w_ow["created_in_lease"])
        # Stable candidate/ is STILL untouched prior to T04-C promotion!
        self.assertEqual(file_map(cand_dir), before_cand_map)


class StageEditBlocksAndPatchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.laion_bundle, self.single_sidecar, self.plan = _seed_t04a_fixture(self.tmp)
        self.assets = {
            "laion": self.laion_bundle,
            "note_json": self.single_sidecar,
            "brain": self.tmp / "brain_bundle",
        }

    def test_stage_edit_blocks_base_hash_window_uniqueness_no_fuzzy_and_bottom_up_batch(self):
        lease = create_task_lease(
            self.run_root,
            task_id="task-edit",
            write_set=["upstream_loader.py", "dup_lines.py"],
            read_set=["upstream_loader.py"],
        )
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)
        orig_cand_hash = sha256_file(self.run_root / "candidate" / "upstream_loader.py")

        init_read = gateway.dispatch("read_file", {"path": "upstream_loader.py"})
        base_hash = init_read["file_hash"]
        self.assertEqual(base_hash, orig_cand_hash)

        # 1) expected_range_hash is explicitly rejected (top-level or per-edit).
        with self.assertRaisesRegex(ValueError, "expected_range_hash"):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "upstream_loader.py",
                    "base_file_hash": base_hash,
                    "edits": [{
                        "start_line": 2,
                        "end_line": 2,
                        "old_text": "    subjects = ['sub-01', 'sub-02']",
                        "new_text": "    subjects = ['sub-01']",
                        "expected_range_hash": "deadbeef",
                    }],
                },
            )

        # 2) base_file_hash mismatch is rejected.
        with self.assertRaises(StaleBaseHashError):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "upstream_loader.py",
                    "base_file_hash": "0" * 64,
                    "edits": [{
                        "start_line": 2,
                        "end_line": 2,
                        "old_text": "    subjects = ['sub-01', 'sub-02']",
                        "new_text": "    subjects = ['sub-01']",
                    }],
                },
            )

        # 3) Zero matches inside ±2 line window (line 6 `    factor = 1.0` queried at line 11 -> distance 5 > 2).
        with self.assertRaisesRegex(ValueError, "0 exact whole-line matches"):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "upstream_loader.py",
                    "base_file_hash": base_hash,
                    "edits": [{
                        "start_line": 11,
                        "end_line": 11,
                        "old_text": "    factor = 1.0",
                        "new_text": "    factor = 2.0",
                    }],
                },
            )
        # Window-widening cheat (`start_line=1, end_line=12` for 1-line `old_text` at line 6) is ALSO rejected!
        with self.assertRaisesRegex(ValueError, "0 exact whole-line matches"):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "upstream_loader.py",
                    "base_file_hash": base_hash,
                    "edits": [{
                        "start_line": 1,
                        "end_line": 12,
                        "old_text": "    factor = 1.0",
                        "new_text": "    factor = 2.0",
                    }],
                },
            )

        # 4) Fuzzy matching & whitespace auto-fixing are strictly forbidden!
        whitespace_variants = [
            "  factor = 1.0",        # 2 leading spaces instead of 4
            "factor = 1.0",          # 0 leading spaces
            "\tfactor = 1.0",        # tab instead of 4 spaces
            "    factor = 1.0  ",    # trailing spaces
            "    factor=1.0",        # missing internal spaces
        ]
        for bad_old in whitespace_variants:
            with self.subTest(bad_old=bad_old):
                with self.assertRaisesRegex(ValueError, "0 exact whole-line matches"):
                    gateway.dispatch(
                        "stage_edit_blocks",
                        {
                            "path": "upstream_loader.py",
                            "base_file_hash": base_hash,
                            "edits": [{
                                "start_line": 6,
                                "end_line": 6,
                                "old_text": bad_old,
                                "new_text": "    factor = 2.0",
                            }],
                        },
                    )

        # 5) Multiple matches (>1) within ±2 line window -> rejected!
        created_dup = gateway.dispatch(
            "stage_write_file",
            {
                "path": "dup_lines.py",
                "content": "a = 0\nval = 1\nb = 0\nval = 1\nc = 0\n",
            },
        )
        with self.assertRaisesRegex(ValueError, "ambiguous: found 2 exact matches"):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "dup_lines.py",
                    "base_file_hash": created_dup["staged_file_hash"],
                    "edits": [{
                        "start_line": 3,
                        "end_line": 3,
                        "old_text": "val = 1",  # matches both line 2 (|2-3|=1) and line 4 (|4-3|=1)
                        "new_text": "val = 99",
                    }],
                },
            )

        # 6) Overlapping edits on the same base snapshot -> rejected atomically without mutating file!
        with self.assertRaisesRegex(ValueError, "Overlapping edit blocks"):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "upstream_loader.py",
                    "base_file_hash": base_hash,
                    "edits": [
                        {
                            "start_line": 6,
                            "end_line": 7,
                            "old_text": "    factor = 1.0\n    offset = 0.0",
                            "new_text": "    factor = 2.0\n    offset = 1.0",
                        },
                        {
                            "start_line": 7,
                            "end_line": 8,
                            "old_text": "    offset = 0.0\n    return x * factor + offset",
                            "new_text": "    offset = 3.0\n    return x * factor + offset",
                        },
                    ],
                },
            )
        self.assertEqual(sha256_file(lease.staging_dir / "upstream_loader.py"), base_hash)

        # 7) Valid non-overlapping multi-block edit (including ±2 line shift tolerance and line expansion)
        #    applies bottom-up in one pass and returns updated `staged_file_hash`.
        edit_res = gateway.dispatch(
            "stage_edit_blocks",
            {
                "path": "upstream_loader.py",
                "base_file_hash": base_hash,
                "edits": [
                    {
                        # Actual line is 2; pass start_line=4, end_line=4 (+2 shift within ±2 window)
                        "start_line": 4,
                        "end_line": 4,
                        "old_text": "    subjects = ['sub-01', 'sub-02']",
                        "new_text": (
                            "    subjects = [\n"
                            "        'sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05',\n"
                            "    ]"
                        ),
                    },
                    {
                        # Actual lines 6..7; pass start_line=5, end_line=6 (-1 shift within ±2 window)
                        "start_line": 5,
                        "end_line": 6,
                        "old_text": "    factor = 1.0\n    offset = 0.0",
                        "new_text": "    factor = 2.5\n    offset = -0.5",
                    },
                    {
                        # Actual line 11
                        "start_line": 11,
                        "end_line": 11,
                        "old_text": "    total = sum(vals)",
                        "new_text": "    total = float(sum(vals))",
                    },
                ],
            },
        )
        self.assertEqual(edit_res["edits_applied"], 3)
        new_staged_hash = edit_res["staged_file_hash"]
        self.assertNotEqual(new_staged_hash, base_hash)
        self.assertEqual(sha256_file(lease.staging_dir / "upstream_loader.py"), new_staged_hash)

        updated = gateway.dispatch("read_file", {"path": "upstream_loader.py"})
        self.assertEqual(updated["file_hash"], new_staged_hash)
        self.assertIn("'sub-05'", updated["text"])
        self.assertIn("factor = 2.5", updated["text"])
        self.assertIn("total = float(sum(vals))", updated["text"])

        # Re-using old `base_hash` now fails with StaleBaseHashError!
        with self.assertRaises(StaleBaseHashError):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "upstream_loader.py",
                    "base_file_hash": base_hash,
                    "edits": [{
                        "start_line": 1,
                        "end_line": 1,
                        "old_text": "def load_subject_ids():",
                        "new_text": "def load_all_subject_ids():",
                    }],
                },
            )

        # Stable candidate/ file is STILL at original hash!
        self.assertEqual(sha256_file(self.run_root / "candidate" / "upstream_loader.py"), orig_cand_hash)

    def test_size_64kb_binary_symlink_deletion_rename_rejections_and_difflib_patch_submission(self):
        # A binary path in write_set must fail at lease creation.
        with self.assertRaisesRegex(ValueError, "Binary target path"):
            create_task_lease(
                self.run_root,
                task_id="task-bad-ws",
                write_set=["weights.npy"],
                read_set=["upstream_loader.py"],
            )

        lease = create_task_lease(
            self.run_root,
            task_id="task-limits",
            write_set=["mod_a.py", "upstream_loader.py", "reproduce.sh"],
            read_set=["upstream_loader.py", "inputs/laion/"],
        )
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)

        # 1) 64KB cap: 65,536 bytes passes; 65,537 ASCII bytes and >64KB multi-byte UTF-8 fail!
        exact_64kb = "x" * (DEFAULT_MAX_WRITE_BYTES - 1) + "\n"
        self.assertEqual(len(exact_64kb.encode("utf-8")), DEFAULT_MAX_WRITE_BYTES)
        ok_64 = gateway.dispatch("stage_write_file", {"path": "mod_a.py", "content": exact_64kb})
        self.assertEqual(ok_64["bytes_written"], DEFAULT_MAX_WRITE_BYTES)

        with self.assertRaisesRegex(ValueError, "exceeds single-write cap"):
            gateway.dispatch(
                "stage_write_file",
                {"path": "mod_a.py", "content": "x" * (DEFAULT_MAX_WRITE_BYTES + 1)},
            )
        with self.assertRaisesRegex(ValueError, "exceeds single-write cap"):
            gateway.dispatch(
                "stage_write_file",
                {"path": "mod_a.py", "content": "中" * 21846},  # 65,538 UTF-8 bytes
            )
        # Expanding an already-64KB staged file via stage_edit_blocks past 64KB is also rejected
        # (here the batch new_text payload check fires first: 65540 > 65536 bytes).
        with self.assertRaisesRegex(ValueError, r"Batch new_text payload \(\d+ bytes\) exceeds cap"):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "mod_a.py",
                    "base_file_hash": ok_64["staged_file_hash"],
                    "edits": [{
                        "start_line": 1,
                        "end_line": 1,
                        "old_text": exact_64kb.rstrip("\n"),
                        "new_text": exact_64kb.rstrip("\n") + "extra",
                    }],
                },
            )
        # Small batch payload that still grows the whole staged file past 64KB hits the module cap.
        two_line_64kb = "a\n" + "x" * (DEFAULT_MAX_WRITE_BYTES - 3) + "\n"
        self.assertEqual(len(two_line_64kb.encode("utf-8")), DEFAULT_MAX_WRITE_BYTES)
        ok_two = gateway.dispatch("stage_write_file", {"path": "mod_a.py", "content": two_line_64kb})
        with self.assertRaisesRegex(ValueError, "exceeds module cap"):
            gateway.dispatch(
                "stage_edit_blocks",
                {
                    "path": "mod_a.py",
                    "base_file_hash": ok_two["staged_file_hash"],
                    "edits": [{"start_line": 1, "end_line": 1, "old_text": "a", "new_text": "abc"}],
                },
            )
        self.assertEqual(sha256_file(lease.staging_dir / "mod_a.py"), ok_two["staged_file_hash"])

        # 2) Binary content (NUL byte, C0 control char, binary /inputs/ file) is rejected.
        with self.assertRaisesRegex(ValueError, "NUL bytes|binary"):
            gateway.dispatch("stage_write_file", {"path": "mod_a.py", "content": "a = 1\x00\n"})
        with self.assertRaisesRegex(ValueError, "binary control byte"):
            gateway.dispatch("stage_write_file", {"path": "mod_a.py", "content": "a = 1\x07\n"})
        with self.assertRaisesRegex(ValueError, "Binary file"):
            gateway.dispatch("read_file", {"path": "inputs/laion/stimuli/features_clip.npy"})

        # 3) Symlinks in `/inputs/` or `staging_dir` are rejected!
        ext_secret = self.tmp / "outside_secret.txt"
        ext_secret.write_text("host secret\n", encoding="utf-8")
        in_link = self.laion_bundle / "symlink_leak.json"
        os.symlink(ext_secret, in_link)
        try:
            with self.assertRaisesRegex(LeaseViolationError, "Symlink"):
                gateway.dispatch("read_file", {"path": "inputs/laion/symlink_leak.json"})
        finally:
            in_link.unlink()

        stage_link = lease.staging_dir / "mod_a.py"
        stage_link.unlink()
        os.symlink(ext_secret, stage_link)
        with self.assertRaisesRegex(LeaseViolationError, "Symlink"):
            gateway.dispatch("stage_write_file", {"path": "mod_a.py", "content": "clean = True\n"})
        sym_submit = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(sym_submit["ok"])
        self.assertEqual(sym_submit["error_code"], "STAGING_INTEGRITY_ERROR")
        self.assertLessEqual(len(sym_submit["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)
        stage_link.unlink()

        # 4) Unauthorized deletion and unauthorized rename in staging are rejected by submit_stage_patch
        #    with an inline failure_summary <= 800 chars!
        gateway.dispatch("stage_write_file", {"path": "mod_a.py", "content": "clean = True\n"})
        saved_loader_bytes = (lease.staging_dir / "upstream_loader.py").read_bytes()

        # Simulate unauthorized rename: `upstream_loader.py` -> `renamed_loader.py`
        (lease.staging_dir / "renamed_loader.py").write_bytes(saved_loader_bytes)
        (lease.staging_dir / "upstream_loader.py").unlink()
        ren_res = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(ren_res["ok"])
        self.assertEqual(ren_res["error_code"], "UNAUTHORIZED_RENAME")
        self.assertLessEqual(len(ren_res["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)
        (lease.staging_dir / "renamed_loader.py").unlink()

        # Simulate unauthorized deletion of `upstream_loader.py`
        del_res = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(del_res["ok"])
        self.assertEqual(del_res["error_code"], "UNAUTHORIZED_DELETION")
        self.assertLessEqual(len(del_res["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)

        # Restore `upstream_loader.py`, then test >800-char error truncation via post_stage_validator hook
        (lease.staging_dir / "upstream_loader.py").write_bytes(saved_loader_bytes)
        noisy_gw = ExecutorToolGateway(
            lease,
            assets=self.assets,
            plan=self.plan,
            post_stage_validator=lambda _l, _m, _d: {"ok": False, "error_code": "HOOK_ERR", "detail": "E" * 2400},
        )
        noisy_res = noisy_gw.dispatch("submit_stage_patch", {})
        self.assertFalse(noisy_res["ok"])
        self.assertEqual(len(noisy_res["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)
        self.assertTrue(noisy_res["failure_summary"].endswith("...[truncated]"))

        # 5) Clean `submit_stage_patch` generates Unified Diff via difflib and executes T04-B
        #    guards + check run without promoting or freezing!
        gateway.dispatch(
            "stage_write_file",
            {
                "path": "mod_a.py",
                "content": (
                    "import os, pathlib\n"
                    "from primitives import load_features, load_metadata, load_responses, record_analysis_check\n"
                    "meta = load_metadata()\n"
                    "feat = load_features('resnet50')\n"
                    "resp = load_responses('sub-01', 'FFA1', protocol='main')\n"
                    "record_analysis_check('asset_inventory_and_feature_provenance', bool(meta['n'] == 40 and feat.shape == (40, 8)))\n"
                    "record_analysis_check('metadata_and_feature_alignment', bool(list(resp['image_id']) == list(meta['image_name'])))\n"
                    "train_ids, test_ids = set(meta['image_name'][:20]), set(meta['image_name'][20:])\n"
                    "record_analysis_check('outer_split_disjoint_paired', bool(train_ids and test_ids and train_ids.isdisjoint(test_ids)))\n"
                    "out_dir = pathlib.Path(os.environ.get('LAION_OUT_DIR', '/out'))\n"
                    "(out_dir / 'smoke.csv').write_text('claim_id,metric,value\\nC1_clip_vs_imagenet_encoding,mean_high_level_r2_clip_minus_resnet50,0.12\\n', encoding='utf-8')\n"
                ),
            },
        )
        gateway.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 mod_a.py \"$1\"\n"},
        )
        base_loader_hash = sha256_file(lease.staging_dir / "upstream_loader.py")
        gateway.dispatch(
            "stage_edit_blocks",
            {
                "path": "upstream_loader.py",
                "base_file_hash": base_loader_hash,
                "edits": [{
                    "start_line": 6,
                    "end_line": 6,
                    "old_text": "    factor = 1.0",
                    "new_text": "    factor = 4.0",
                }],
            },
        )
        patch_res = gateway.dispatch("submit_stage_patch", {"note": "Ready for T04-B/C"})
        self.assertTrue(patch_res["ok"])
        self.assertEqual(patch_res["stage_status"], "VALIDATED_AWAITING_REVIEW")
        self.assertFalse(patch_res["promoted"])
        self.assertFalse(patch_res["frozen"])
        self.assertEqual(patch_res["pending_gates"], ["T04-C:review_and_promotion"])
        self.assertEqual(patch_res["added_files"], ["mod_a.py", "reproduce.sh"])
        self.assertEqual(patch_res["modified_files"], ["upstream_loader.py"])

        diff_path = lease.lease_record_path.parent / f"{lease.lease_id}.diff"
        diff_text = diff_path.read_text(encoding="utf-8")
        self.assertEqual(sha256_text(diff_text), patch_res["diff_sha256"])
        self.assertIn("--- /dev/null\n+++ b/mod_a.py", diff_text)
        self.assertIn("--- a/upstream_loader.py\n+++ b/upstream_loader.py", diff_text)
        self.assertIn("-    factor = 1.0\n+    factor = 4.0", diff_text)

        # Stable candidate/ was NEVER modified!
        self.assertEqual(
            canonical_sha256(file_map(self.run_root / "candidate")),
            lease.base_tree_hash,
        )

    def test_model_beads_isolation_and_host_scheduled_session_wiring(self):
        # Default backend MUST be SQLite.
        beads_store = open_host_beads(self.run_root, actor="host", backend="sqlite")
        code_plan = {
            "tasks": [
                {
                    "id": "task-01-loader",
                    "title": "Extend loader and create ROI helper",
                    "claims": ["C1_clip_vs_imagenet_encoding", "C2_clip_unique_variance"],
                    "primary_claims": ["C1_clip_vs_imagenet_encoding"],
                    "checks": [
                        "asset_inventory_and_feature_provenance",
                        "metadata_and_feature_alignment",
                    ],
                    "depends_on": [],
                    "owned_files": ["upstream_loader.py", "roi_helper.py", "reproduce.sh"],
                    # Narrow selectors ONLY (symbol:, section:, manifest:, column:, claim:)
                    "contract_slices": [
                        ("repo_contract", "symbol:load_metadata"),
                        ("repo_contract", "manifest:bundle_manifest.json"),
                        ("repo_contract", "column:task-images_metadata.csv:n_reps"),
                        ("laion_spec", "section:3"),
                        ("plan", "claim:C1_clip_vs_imagenet_encoding"),
                    ],
                },
                {
                    "id": "task-02-c2",
                    "title": "Compute unique variance for C2",
                    "claims": ["C2_clip_unique_variance"],
                    "primary_claims": ["C2_clip_unique_variance"],
                    "checks": ["outer_split_disjoint_paired"],
                    "depends_on": ["task-01-loader"],
                    "owned_files": ["fit_c2.py"],
                    "contract_slices": [("plan", "claim:C2_clip_unique_variance")],
                },
            ]
        }
        beads_store.import_initial_code_plan(self.plan, code_plan, actor="host")

        # 1) Passing writable HostBeadsStore to ExecutorToolGateway is physically blocked!
        dummy_lease = create_task_lease(
            self.run_root,
            task_id="task-01-loader",
            write_set=["roi_helper.py"],
            read_set=["upstream_loader.py"],
        )
        with self.assertRaises(BeadsPermissionError):
            ExecutorToolGateway(
                dummy_lease,
                assets=self.assets,
                plan=self.plan,
                beads_view=beads_store,  # type: ignore[arg-type]
            )

        # 2) `.beads` cannot be placed in Read Set or Write Set, nor accessed via tools.
        with self.assertRaises(BeadsPermissionError):
            create_task_lease(
                self.run_root,
                task_id="task-01-loader",
                write_set=[".beads/beads.db"],
                read_set=[],
            )
        with self.assertRaises(BeadsPermissionError):
            create_task_lease(
                self.run_root,
                task_id="task-01-loader",
                write_set=["roi_helper.py"],
                read_set=[".beads/beads.db"],
            )

        # 3) Host orchestration wiring (`prepare_scheduled_task_session`) connects Beads (SQLite),
        #    narrow-slice Prompt Assembler, TaskLease, and the 5 MVP tools without running containers.
        #    Unready downstream task-02-c2 is blocked first.
        with self.assertRaisesRegex(ValueError, "not ready"):
            prepare_scheduled_task_session(
                self.run_root,
                beads_store=beads_store,
                task_id="task-02-c2",
                objective="Compute unique variance.",
                dynamic_instruction="Implement fit_c2.py.",
                assets=self.assets,
            )

        session = prepare_scheduled_task_session(
            self.run_root,
            beads_store=beads_store,
            task_id="task-01-loader",
            objective="Implement ROI helper aligned with locked metadata contract.",
            dynamic_instruction="Create roi_helper.py using the sliced interfaces and submit stage patch.",
            read_set=["upstream_loader.py", "inputs/laion/bundle_manifest.json"],
            assets=self.assets,
        )
        self.assertIsInstance(session["beads_view"], BeadsReadOnlyView)
        self.assertFalse(hasattr(session["beads_view"], "transition_task"))
        self.assertEqual(session["beads_view"].get_task("task-01-loader")["status"], "in_progress")
        self.assertEqual(tuple(t["function"]["name"] for t in session["tools"]), MVP_TOOL_NAMES)
        self.assertIn("[TASK HEADER | orientation-only, non-normative]", session["prompt"]["text"])
        self.assertIn("[CONTRACT SLICES | authoritative verbatim]", session["prompt"]["text"])
        self.assertIn("[DYNAMIC INSTRUCTION]", session["prompt"]["text"])

        gw: ExecutorToolGateway = session["gateway"]
        for bad_call in (
            ("bd", {"cmd": "update task-01-loader --status closed"}),
            ("sqlite3", {"db": ".beads/beads.db"}),
            ("read_file", {"path": ".beads/beads.db"}),
            ("search_code", {"query": "issues", "path": ".beads/"}),
        ):
            with self.assertRaises(BeadsPermissionError):
                gw.dispatch(bad_call[0], bad_call[1], role="executor")

        gw.dispatch(
            "stage_write_file",
            {
                "path": "roi_helper.py",
                "content": (
                    "import os, pathlib\n"
                    "from primitives import load_features, load_metadata, load_responses, record_analysis_check\n"
                    "ROIS = ('V1v', 'FFA1')\n"
                    "meta = load_metadata()\n"
                    "feat = load_features('resnet50')\n"
                    "resp = load_responses('sub-01', 'FFA1', protocol='main')\n"
                    "record_analysis_check('asset_inventory_and_feature_provenance', bool(meta['n'] == 40 and feat.ndim == 2))\n"
                    "record_analysis_check('metadata_and_feature_alignment', bool(list(resp['image_id']) == list(meta['image_name'])))\n"
                    "out_dir = pathlib.Path(os.environ.get('LAION_OUT_DIR', '/out'))\n"
                    "(out_dir / 'smoke.csv').write_text('claim_id,metric,value\\nC1_clip_vs_imagenet_encoding,mean_high_level_r2_clip_minus_resnet50,0.15\\n', encoding='utf-8')\n"
                ),
            },
        )
        gw.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 roi_helper.py \"$1\"\n"},
        )
        submitted = gw.dispatch("submit_stage_patch", {})
        self.assertTrue(submitted["ok"])
        self.assertFalse(submitted["promoted"])
        self.assertFalse(submitted["frozen"])
        # Task remains `in_progress` (NOT `frozen`, since T04-C review binding is not run in T04-B).
        self.assertEqual(session["beads_view"].get_task("task-01-loader")["status"], "in_progress")
        self.assertEqual(
            read_json(session["lease"].lease_record_path.parent / f"{session['lease'].lease_id}.submission.json")["stage_status"],
            "VALIDATED_AWAITING_REVIEW",
        )


if __name__ == "__main__":
    unittest.main()
