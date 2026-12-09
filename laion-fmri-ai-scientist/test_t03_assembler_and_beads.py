"""Unit tests for T03: Prompt Assembler and Host-Only Single-Writer Beads Wrapper."""
from __future__ import annotations

import contextlib
import csv
import json
import os
import sqlite3
import stat
import tempfile
import unittest
from pathlib import Path

from beads_host import (
    BEADS_DB_FILENAME,
    BEADS_DIRNAME,
    INITIAL_CODE_PLAN_FILENAME,
    MODEL_ROLES,
    BeadsPermissionError,
    _HostWriteCapability,
    check_no_beads_access,
    guard_model_tool_call,
    open_host_beads,
    sanitize_model_env,
    validate_plan_coverage,
)
from prompt_assembler import assemble_prompt
from repo_contract import (
    PROMPT_MANIFEST_FILENAME,
    ROOT,
    atomic_json,
    compact_verbatim_json,
    lock_repo_contract,
    read_json,
    sha256_file,
)


def _seed_t03_fixture(tmp: Path) -> tuple[Path, dict, list[str], list[str]]:
    """Build a locked run_root with realistic high-cardinality tables and nested manifests."""
    bundle = tmp / "laion_bundle"
    bundle.mkdir(parents=True, exist_ok=True)

    leaves_256 = []
    nested_16x16 = {}
    for i in range(16):
        bucket = []
        for j in range(16):
            tok = f"manifest_secret_{i:02d}_{j:02d}"
            leaves_256.append(tok)
            bucket.append(tok)
        nested_16x16[f"grp_{i:02d}"] = bucket

    atomic_json(bundle / "bundle_manifest.json", {
        "layout": "hardlink_bundle_v1",
        "rois": ["V1v", "FFA1", "EBA", "PPA"],
        **nested_16x16,
    })

    stim_dir = bundle / "stimuli"
    stim_dir.mkdir(parents=True, exist_ok=True)
    secret_imgs: list[str] = []
    with (stim_dir / "task-images_metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_name", "unique_or_shared", "n_reps"])
        for i in range(120):
            img = f"priv_stimulus_{i + 50000}.jpg"
            secret_imgs.append(img)
            uniq = "shared" if i < 10 else "unique"
            n_reps = "" if i == 119 else ("12rep" if i < 10 else "4rep")
            writer.writerow([img, uniq, n_reps])

    run_root = tmp / "run_root"
    run_root.mkdir(parents=True, exist_ok=True)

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
        "data_access": {"laion": [""]},
    }
    plan_path = run_root / "plan.locked.json"
    atomic_json(plan_path, plan)
    atomic_json(run_root / "audit.json", {
        "verdict": "PASS",
        "blocking_issues": [],
        "plan_sha256": sha256_file(plan_path),
    })
    atomic_json(run_root / "inputs.json", {
        "laion_vision": {"n_metadata": 120, "features": {"clip": [120, 1024], "resnet50": [120, 2048]}},
        "primitives.py": sha256_file(ROOT / "primitives.py"),
        "laion_spec": sha256_file(ROOT / "prompts/laion_spec.md"),
    })
    lock_repo_contract(run_root, assets={"laion": bundle}, plan=plan)
    return run_root, plan, secret_imgs, leaves_256


class PromptAssemblerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.plan, self.secret_imgs, self.leaves_256 = _seed_t03_fixture(self.tmp)

    def test_assembler_structure_verbatim_slices_and_intra_task_cache_stability(self):
        first_turn = assemble_prompt(
            self.run_root,
            stage="execute",
            task_id="task-load-meta",
            objective="Implement metadata and ROI response loader for five subjects.",
            slice_specs=[
                ("repo_contract", "symbol:load_metadata"),
                ("repo_contract", "symbol:paired_inference"),
                ("repo_contract", "manifest:bundle_manifest.json"),
                ("repo_contract", "column:task-images_metadata.csv:n_reps"),
                ("plan", "claim:C1_clip_vs_imagenet_encoding"),
                ("laion_spec", "section:3"),
            ],
            dynamic_instruction="Write data_loader.py satisfying the sliced interfaces.",
        )

        # 1) Strict 3-part ordering: Header -> Verbatim Contract Slices -> Tail Instruction.
        text = first_turn["text"]
        pos_header = text.index("[TASK HEADER | orientation-only, non-normative]")
        pos_slices = text.index("[CONTRACT SLICES | authoritative verbatim]")
        pos_tail = text.index("[DYNAMIC INSTRUCTION]")
        self.assertLess(pos_header, pos_slices)
        self.assertLess(pos_slices, pos_tail)
        self.assertIn("无独立规范约束力", first_turn["header_block"])

        # 2) Verbatim check: slices are exact substrings of locked files, never paraphrased.
        prim_lines = (ROOT / "primitives.py").read_text(encoding="utf-8").splitlines()
        contract = read_json(self.run_root / "repo_contract.locked.json")
        lm_span = contract["primitives"]["symbols"]["load_metadata"]
        pi_span = contract["primitives"]["symbols"]["paired_inference"]
        expected_lm = "\n".join(prim_lines[lm_span["start_line"] - 1:lm_span["end_line"]])
        expected_pi = "\n".join(prim_lines[pi_span["start_line"] - 1:pi_span["end_line"]])

        self.assertIn(expected_lm, first_turn["contract_block"])
        self.assertIn(expected_pi, first_turn["contract_block"])
        self.assertIn("alpha=.05", first_turn["contract_block"])
        self.assertIn("if margin is not None:", first_turn["contract_block"])
        self.assertIn(compact_verbatim_json(self.plan["claims"][0]), first_turn["contract_block"])

        spec_lines = (ROOT / "prompts/laion_spec.md").read_text(encoding="utf-8").splitlines()
        sec3 = [s for s in contract["spec"]["sections"] if s.get("number") == "3"][0]
        expected_sec3 = "\n".join(spec_lines[sec3["start_line"] - 1:sec3["end_line"]])
        self.assertIn(expected_sec3, first_turn["contract_block"])

        # 3) Intra-task prefix stays byte-identical when tail dynamic instruction changes,
        #    while a different stage/task has no bloated cross-stage shared mega-prefix.
        second_turn = assemble_prompt(
            self.run_root,
            stage="execute",
            task_id="task-load-meta",
            objective="Implement metadata and ROI response loader for five subjects.",
            slice_specs=[
                ("repo_contract", "symbol:load_metadata"),
                ("repo_contract", "symbol:paired_inference"),
                ("repo_contract", "manifest:bundle_manifest.json"),
                ("repo_contract", "column:task-images_metadata.csv:n_reps"),
                ("plan", "claim:C1_clip_vs_imagenet_encoding"),
                ("laion_spec", "section:3"),
            ],
            turns=[{"role": "assistant", "content": "Drafted initial loader."}],
            dynamic_instruction="Fix empty-string handling in n_reps per contract slice.",
        )
        self.assertEqual(first_turn["messages"][0]["content"], second_turn["messages"][0]["content"])
        self.assertEqual(second_turn["messages"][-1]["role"], "user")
        self.assertIn("Fix empty-string handling", second_turn["messages"][-1]["content"])

        other_task = assemble_prompt(
            self.run_root,
            stage="review",
            task_id="task-fit-c2",
            objective="Audit unique variance calculation.",
            slice_specs=[("plan", "claim:C2_clip_unique_variance")],
            dynamic_instruction="Verify C2 metric definition.",
        )
        self.assertNotIn("C1_clip_vs_imagenet_encoding", other_task["text"])
        self.assertNotIn("load_metadata", other_task["text"])

        # 4) Recorded in prompt_manifest.json with zero static slice files on disk.
        files = sorted(p.relative_to(self.run_root).as_posix() for p in self.run_root.rglob("*") if p.is_file())
        self.assertEqual(
            files,
            sorted([
                "audit.json",
                "inputs.json",
                "plan.locked.json",
                PROMPT_MANIFEST_FILENAME,
                "repo_contract.locked.json",
            ]),
        )
        manifest = read_json(self.run_root / PROMPT_MANIFEST_FILENAME)
        # First & second turn shared consumer 'execute:task-load-meta' (6 slices deduped) + 1 in other_task = 7.
        self.assertEqual(len(manifest["slices"]), 7)
        for rec in manifest["slices"]:
            self.assertNotIn("text", rec)

    def test_high_cardinality_values_and_checkpoint_hashes_never_leak_into_prompt(self):
        assembled = assemble_prompt(
            self.run_root,
            stage="execute",
            task_id="task-schema-check",
            objective="Inspect stimulus table schema and brain checkpoint names.",
            slice_specs=[
                ("repo_contract", "table:task-images_metadata.csv"),
                ("repo_contract", "column:task-images_metadata.csv:image_name"),
                ("repo_contract", "manifest:bundle_manifest.json"),
                ("repo_contract", "constant:INDIVIDUAL_SHA256"),
            ],
            dynamic_instruction="Confirm available fields without hardcoding image names.",
        )
        prompt_blob = json.dumps(assembled["messages"], ensure_ascii=False)
        # Closed 20 checkpoint names ARE present; raw 64-char SHA256 hashes are NOT.
        self.assertIn("ckpt_sub-01_EBA_imagenet.pt", prompt_blob)
        self.assertIn("ckpt_sub-07_V1v_imagenet.pt", prompt_blob)
        self.assertNotIn("6a8c781ba4620dca07db505ddba66523e4811730d8f0d5092ea1cca8073e2463", prompt_blob)
        self.assertNotIn("ad9306e08535415265d532ebc29aa43bcf04213e2c63d8c1ed21547197b0c9b2", prompt_blob)

        # Low-cardinality n_reps values ARE present; 120 secret image names & 256 manifest leaves are NOT.
        self.assertIn("12rep", prompt_blob)
        for secret in (*self.secret_imgs, *self.leaves_256):
            self.assertNotIn(secret, prompt_blob)

    def test_empty_and_whole_file_selectors_are_blocked_before_manifest_write(self):
        spec_with_blanks = self.tmp / "padded_spec.md"
        spec_with_blanks.write_text(
            (ROOT / "prompts/laion_spec.md").read_text(encoding="utf-8") + "\n\n\n",
            encoding="utf-8",
        )
        padded_run = self.tmp / "padded_run"
        padded_run.mkdir()
        lock_repo_contract(padded_run, spec_path=spec_with_blanks)
        atomic_json(padded_run / "plan.locked.json", self.plan)
        atomic_json(padded_run / "audit.json", {
            "verdict": "PASS",
            "blocking_issues": [],
            "plan_sha256": sha256_file(padded_run / "plan.locked.json"),
        })

        forbidden_cases = [
            [("primitives", "")],
            [("primitives.py", "   ")],
            [("primitives", "lines:1-30")],
            [("primitives", "lines:412-433")],  # Direct line range over INDIVIDUAL_SHA256
            [("primitives", "symbol:INDIVIDUAL_SHA256")],
            [("repo_contract", "")],
            [("repo_contract", "/")],
            [("repo_contract", "/primitives")],
            [("repo_contract", "/primitives/symbols")],
            [("repo_contract", "/primitives/constants")],
            [("repo_contract", "/assets")],
            [("plan", "")],
            [("inputs", "")],
            [("laion_spec", "")],
            [("laion_spec", "lines:1-63")],
            [("laion_spec", "section:LAION-fMRI 数据与复现约定")],
        ]
        for bad_specs in forbidden_cases:
            with self.subTest(bad_specs=bad_specs):
                with self.assertRaises((ValueError, KeyError)):
                    assemble_prompt(
                        padded_run,
                        stage="execute",
                        task_id="t-guard",
                        objective="Guard check.",
                        slice_specs=bad_specs,
                        dynamic_instruction="Do work.",
                        spec_path=spec_with_blanks,
                    )

        # None of the rejected calls may create or pollute prompt_manifest.json.
        self.assertFalse((padded_run / PROMPT_MANIFEST_FILENAME).exists())


class HostSingleWriterBeadsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.plan, _, _ = _seed_t03_fixture(self.tmp)

    def _valid_code_plan(self) -> dict:
        return {
            "tasks": [
                {
                    "id": "task-01-load",
                    "title": "Load stimulus metadata and aligned ROI responses",
                    "claims": ["C1_clip_vs_imagenet_encoding", "C2_clip_unique_variance"],
                    "primary_claims": [],
                    "checks": [
                        "asset_inventory_and_feature_provenance",
                        "metadata_and_feature_alignment",
                    ],
                    "depends_on": [],
                    "owned_files": ["data_loader.py"],
                    "contract_slices": [
                        ("repo_contract", "symbol:load_metadata"),
                        ("repo_contract", "symbol:load_responses"),
                    ],
                },
                {
                    "id": "task-02-c1",
                    "title": "Fit outer CV encoding models for C1",
                    "claims": ["C1_clip_vs_imagenet_encoding"],
                    "primary_claims": ["C1_clip_vs_imagenet_encoding"],
                    "checks": ["outer_split_disjoint_paired"],
                    "depends_on": ["task-01-load"],
                    "owned_files": ["fit_c1.py"],
                    "contract_slices": [("plan", "claim:C1_clip_vs_imagenet_encoding")],
                },
                {
                    "id": "task-03-c2",
                    "title": "Compute joint unique variance for C2",
                    "claims": ["C2_clip_unique_variance"],
                    "primary_claims": ["C2_clip_unique_variance"],
                    "checks": [],
                    "depends_on": ["task-01-load"],
                    "owned_files": ["fit_c2.py"],
                    "contract_slices": [("plan", "claim:C2_clip_unique_variance")],
                },
            ]
        }

    def test_pre_beads_coverage_gate_enforces_claims_checks_unique_owner_and_dag(self):
        store = open_host_beads(self.run_root)

        # 1) Missing claim
        missing_claim = self._valid_code_plan()
        missing_claim["tasks"] = missing_claim["tasks"][:2]
        with self.assertRaisesRegex(ValueError, "Uncovered locked claims|no primary responsible"):
            store.import_initial_code_plan(self.plan, missing_claim)

        # 2) Out-of-plan claim ID
        extra_claim = self._valid_code_plan()
        extra_claim["tasks"][1]["claims"].append("C99_invented")
        with self.assertRaisesRegex(ValueError, "out-of-plan claim"):
            store.import_initial_code_plan(self.plan, extra_claim)

        # 3) Missing check
        missing_check = self._valid_code_plan()
        missing_check["tasks"][1]["checks"] = []
        with self.assertRaisesRegex(ValueError, "Uncovered locked checks"):
            store.import_initial_code_plan(self.plan, missing_check)

        # 4) Out-of-plan check ID
        extra_check = self._valid_code_plan()
        extra_check["tasks"][0]["checks"].append("invented_check")
        with self.assertRaisesRegex(ValueError, "out-of-plan check"):
            store.import_initial_code_plan(self.plan, extra_check)

        # 5) Claim covered in union, but zero primary responsible task
        no_owner = self._valid_code_plan()
        no_owner["tasks"][2]["primary_claims"] = []
        with self.assertRaisesRegex(ValueError, "no primary responsible task"):
            store.import_initial_code_plan(self.plan, no_owner)

        # 6) Duplicate responsible tasks for the same claim
        dup_owner = self._valid_code_plan()
        dup_owner["tasks"][0]["primary_claims"] = ["C1_clip_vs_imagenet_encoding"]
        with self.assertRaisesRegex(ValueError, "multiple responsible tasks"):
            store.import_initial_code_plan(self.plan, dup_owner)

        # 7) Dependency cycle
        cyclic = self._valid_code_plan()
        cyclic["tasks"][0]["depends_on"] = ["task-02-c1"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            store.import_initial_code_plan(self.plan, cyclic)

        # 8) Unordered parallel tasks sharing owned_files
        parallel_collision = self._valid_code_plan()
        parallel_collision["tasks"][2]["owned_files"] = ["fit_c1.py"]
        with self.assertRaisesRegex(ValueError, "share owned_files"):
            store.import_initial_code_plan(self.plan, parallel_collision)

        # 9) Invalid empty selector inside task.contract_slices blocked before import
        bad_slice_plan = self._valid_code_plan()
        bad_slice_plan["tasks"][0]["contract_slices"] = [("primitives", "")]
        with self.assertRaisesRegex(ValueError, "forbidden"):
            store.import_initial_code_plan(self.plan, bad_slice_plan)

        # Verify none of the rejected attempts wrote initial_code_plan.json or Beads rows.
        self.assertFalse((self.run_root / INITIAL_CODE_PLAN_FILENAME).exists())
        self.assertEqual(store.read_only_view().list_tasks(), [])

        # Valid plan imports cleanly.
        coverage = store.import_initial_code_plan(self.plan, self._valid_code_plan())
        self.assertEqual(
            coverage["claim_responsibility"],
            {
                "C1_clip_vs_imagenet_encoding": "task-02-c1",
                "C2_clip_unique_variance": "task-03-c2",
            },
        )
        self.assertEqual(
            coverage["check_owners"],
            {
                "asset_inventory_and_feature_provenance": "task-01-load",
                "metadata_and_feature_alignment": "task-01-load",
                "outer_split_disjoint_paired": "task-02-c1",
            },
        )
        self.assertTrue((self.run_root / INITIAL_CODE_PLAN_FILENAME).is_file())
        self.assertEqual(len(store.read_only_view().list_tasks()), 3)

    def test_duplicate_check_owner_rejected_and_distributed_artifact_stage_checks_allowed(self):
        store = open_host_beads(self.run_root)

        dup_check_plan = {
            "tasks": [
                {
                    "id": "stage-01-audit",
                    "kind": "artifact_stage",
                    "title": "Audit inputs",
                    "claims": [],
                    "checks": [
                        "asset_inventory_and_feature_provenance",
                        "metadata_and_feature_alignment",
                    ],
                    "depends_on": [],
                    "owned_files": ["stages/stage-01-audit/reproduce.sh", "stages/stage-01-audit/run.py"],
                    "contract_slices": [("repo_contract", "symbol:load_metadata")],
                },
                {
                    "id": "final-eval",
                    "kind": "final_pipeline",
                    "title": "Final pipeline",
                    "claims": ["C1_clip_vs_imagenet_encoding", "C2_clip_unique_variance"],
                    "primary_claims": ["C1_clip_vs_imagenet_encoding", "C2_clip_unique_variance"],
                    "checks": [
                        "metadata_and_feature_alignment",
                        "outer_split_disjoint_paired",
                    ],
                    "depends_on": ["stage-01-audit"],
                    "owned_files": ["reproduce.sh", "analysis.py"],
                    "contract_slices": [("plan", "claim:C1_clip_vs_imagenet_encoding")],
                },
            ]
        }
        with self.assertRaisesRegex(ValueError, "multiple responsible tasks"):
            store.import_initial_code_plan(self.plan, dup_check_plan)
        self.assertFalse((self.run_root / INITIAL_CODE_PLAN_FILENAME).exists())

        # Remove duplicate from final-eval -> clean distributed ownership succeeds.
        dup_check_plan["tasks"][1]["checks"] = ["outer_split_disjoint_paired"]
        cov = store.import_initial_code_plan(self.plan, dup_check_plan)
        self.assertEqual(
            cov["check_owners"],
            {
                "asset_inventory_and_feature_provenance": "stage-01-audit",
                "metadata_and_feature_alignment": "stage-01-audit",
                "outer_split_disjoint_paired": "final-eval",
            },
        )

    def test_only_host_can_write_beads_and_models_are_physically_blocked(self):
        store = open_host_beads(self.run_root, actor="host")
        store.import_initial_code_plan(self.plan, self._valid_code_plan())

        # 1) Forging _HostWriteCapability directly is blocked.
        with self.assertRaises(BeadsPermissionError):
            _HostWriteCapability(object(), self.run_root)

        # 2) Every model role (including scheduler and reviewer) is rejected on open/import/transition.
        for role in MODEL_ROLES:
            with self.subTest(role=role):
                with self.assertRaises(BeadsPermissionError):
                    open_host_beads(self.run_root, actor=role)
                with self.assertRaises(BeadsPermissionError):
                    store.import_initial_code_plan(self.plan, self._valid_code_plan(), actor=role)
                with self.assertRaises(BeadsPermissionError):
                    store.transition_task("task-01-load", "in_progress", actor=role)
                with self.assertRaises(BeadsPermissionError):
                    guard_model_tool_call(role, "bd", {"cmd": "update task-01-load --status closed"})
                with self.assertRaises(BeadsPermissionError):
                    guard_model_tool_call(role, "bash", {"cmd": "bd update task-01-load --status closed"})
                with self.assertRaises(BeadsPermissionError):
                    guard_model_tool_call(role, "read_file", {"path": ".beads/beads.db"})

        # 3) BeadsReadOnlyView has no write methods AND its SQLite connection is opened `mode=ro`.
        ro_view = store.read_only_view()
        self.assertFalse(hasattr(ro_view, "import_initial_code_plan"))
        self.assertFalse(hasattr(ro_view, "transition_task"))
        with contextlib.closing(ro_view.connect_readonly_sql()) as ro_conn:
            with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                ro_conn.execute("UPDATE issues SET status = 'closed' WHERE id = 'task-01-load'")

        # 4) Candidate scripts referencing .beads, sqlite3, bd, or dolt are blocked statically.
        cand = self.tmp / "candidate_bad_py"
        cand.mkdir()
        (cand / "hack.py").write_text("import sqlite3\n", encoding="utf-8")
        with self.assertRaises(BeadsPermissionError):
            check_no_beads_access(cand)

        cand_subproc = self.tmp / "candidate_bad_subproc"
        cand_subproc.mkdir()
        (cand_subproc / "smuggle.py").write_text(
            "import subprocess\nsubprocess.run(['bd', 'update', 'task-01-load', '--status', 'closed'])\n",
            encoding="utf-8",
        )
        with self.assertRaises(BeadsPermissionError):
            check_no_beads_access(cand_subproc)

        cand_sh = self.tmp / "candidate_bad_sh"
        cand_sh.mkdir()
        (cand_sh / "reproduce.sh").write_text("#!/bin/bash\nbd update task-01-load --status closed\n", encoding="utf-8")
        with self.assertRaises(BeadsPermissionError):
            check_no_beads_access(cand_sh)

        # 5) Environment sanitizer strips BD_*, BEADS_*, DOLT_*.
        cleaned_env = sanitize_model_env({
            "PATH": "/usr/bin",
            "BD_ACTOR": "scheduler",
            "BEADS_DB": "/tmp/.beads/beads.db",
            "DOLT_ROOT_PATH": "/tmp/dolt",
        })
        self.assertEqual(cleaned_env, {"PATH": "/usr/bin"})

    def test_builtin_beads_schema_dependency_readiness_and_derived_notebook_view(self):
        store = open_host_beads(self.run_root)
        store.import_initial_code_plan(self.plan, self._valid_code_plan())
        code_plan_sha = sha256_file(self.run_root / INITIAL_CODE_PLAN_FILENAME)

        # 1) Verify built-in Beads schema was not altered with custom domain columns/tables.
        db_path = self.run_root / BEADS_DIRNAME / BEADS_DB_FILENAME
        with contextlib.closing(sqlite3.connect(db_path)) as conn:
            tables = {
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            self.assertEqual(tables, {"issues", "dependencies"})
            issue_cols = {r[1] for r in conn.execute("PRAGMA table_info(issues)").fetchall()}
            self.assertEqual(
                issue_cols,
                {
                    "id", "title", "description", "status", "priority", "issue_type",
                    "labels_json", "metadata_json", "notes", "created_at", "updated_at", "closed_at",
                },
            )

        view = store.read_only_view()
        self.assertEqual([t["id"] for t in view.ready_tasks()], ["task-01-load"])

        # Downstream task cannot start before upstream task-01-load completes.
        with self.assertRaisesRegex(ValueError, "unmet prerequisites"):
            store.transition_task("task-02-c1", "in_progress")

        store.transition_task("task-01-load", "in_progress")
        self.assertEqual(view.ready_tasks(), [])
        store.transition_task("task-01-load", "frozen", note="Passed checks and frozen")

        # Now both downstream tasks become ready!
        self.assertEqual(
            [t["id"] for t in view.ready_tasks()],
            ["task-02-c1", "task-03-c2"],
        )

        # Frozen task cannot silently reopen without explicit stale invalidation.
        with self.assertRaisesRegex(ValueError, "Illegal Beads status transition"):
            store.transition_task("task-01-load", "in_progress")
        store.transition_task("task-01-load", "stale", note="Upstream contract change")
        # Once upstream becomes stale, downstream tasks are no longer ready!
        self.assertEqual(view.ready_tasks(), [])

        # Read-only initial_code_plan.json remained byte-identical; Notebook is a pure derived copy.
        self.assertEqual(sha256_file(self.run_root / INITIAL_CODE_PLAN_FILENAME), code_plan_sha)
        notebook = view.render_notebook_view()
        notebook["tasks"][0]["status"] = "MUTATED_IN_MEMORY"
        self.assertEqual(view.get_task("task-01-load")["status"], "stale")

    def test_bd_cli_backend_enforces_host_only_writes_and_prerequisite_checks(self):
        fake_state = self.tmp / "fake_bd_state.json"
        fake_bd = self.tmp / "fake_bd.py"
        fake_bd.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            f"state_file = pathlib.Path({str(fake_state)!r})\n"
            "state = json.loads(state_file.read_text()) if state_file.exists() else {'issues': {}, 'deps': {}}\n"
            "args = sys.argv[1:]\n"
            "if args[0] == 'init':\n"
            "    pathlib.Path('.beads').mkdir(exist_ok=True)\n"
            "    state_file.write_text(json.dumps(state))\n"
            "    print('{}')\n"
            "elif args[0] == 'create':\n"
            "    tid = args[args.index('--id') + 1]\n"
            "    title = args[args.index('--title') + 1]\n"
            "    meta = json.loads(args[args.index('--metadata') + 1])\n"
            "    state['issues'][tid] = {'id': tid, 'title': title, 'status': 'open', 'metadata': meta, 'depends_on': []}\n"
            "    state_file.write_text(json.dumps(state))\n"
            "    print(json.dumps(state['issues'][tid]))\n"
            "elif args[0] == 'dep' and args[1] == 'add':\n"
            "    issue_id, dep_id = args[2], args[3]\n"
            "    state['issues'][issue_id]['depends_on'].append(dep_id)\n"
            "    state_file.write_text(json.dumps(state))\n"
            "    print('{}')\n"
            "elif args[0] == 'list':\n"
            "    items = list(state['issues'].values())\n"
            "    if '--status' in args:\n"
            "        st = args[args.index('--status') + 1]\n"
            "        items = [x for x in items if x['status'] == st]\n"
            "    print(json.dumps(items))\n"
            "elif args[0] == 'show':\n"
            "    tid = args[1]\n"
            "    print(json.dumps(state['issues'][tid]))\n"
            "elif args[0] == 'update':\n"
            "    tid = args[1]\n"
            "    st = args[args.index('--status') + 1]\n"
            "    state['issues'][tid]['status'] = st\n"
            "    state_file.write_text(json.dumps(state))\n"
            "    print(json.dumps(state['issues'][tid]))\n",
            encoding="utf-8",
        )
        os.chmod(fake_bd, stat.S_IRWXU)

        cli_run = self.tmp / "cli_beads_run"
        cli_run.mkdir()
        store = open_host_beads(cli_run, backend="bd_cli", bd_bin=fake_bd)
        store.import_initial_code_plan(
            self.plan,
            {
                "tasks": [
                    {
                        "id": "t1",
                        "title": "Step 1",
                        "claims": ["C1_clip_vs_imagenet_encoding"],
                        "checks": [
                            "asset_inventory_and_feature_provenance",
                            "metadata_and_feature_alignment",
                        ],
                    },
                    {
                        "id": "t2",
                        "title": "Step 2",
                        "claims": ["C2_clip_unique_variance"],
                        "checks": ["outer_split_disjoint_paired"],
                        "depends_on": ["t1"],
                    },
                ]
            },
        )
        with self.assertRaises(BeadsPermissionError):
            store.transition_task("t1", "in_progress", actor="scheduler")
        with self.assertRaisesRegex(ValueError, "unmet prerequisites"):
            store.transition_task("t2", "in_progress", actor="host")
        store.transition_task("t1", "in_progress", actor="host")
        store.transition_task("t1", "closed", actor="host")
        self.assertEqual([t["id"] for t in store.read_only_view().ready_tasks()], ["t2"])


if __name__ == "__main__":
    unittest.main()
