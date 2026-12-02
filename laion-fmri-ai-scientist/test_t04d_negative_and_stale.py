"""T04-D: complete negative test pack and transitive downstream stale propagation."""
from __future__ import annotations

import csv
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from beads_host import (
    BeadsPermissionError,
    BeadsReadOnlyView,
    guard_model_tool_call,
    open_host_beads,
)
from repo_contract import (
    atomic_json,
    canonical_sha256,
    read_json,
    sha256_file,
)
from stage_review import (
    FreezeViolation,
    ModelEndpoint,
    PromotionError,
    PromotionInterrupted,
    finalize_promotion,
    invalidate_task_and_propagate_stale,
    promote_candidate_directory,
    publish_verified_delta7,
    recover_incomplete_promotions,
    render_host_unified_diff,
    review_promote_and_freeze,
)
from stage_validation import (
    GuardValidationError,
    _local_file_map,
    compute_task_contract_slices_hash,
    evaluate_ready_for_full,
)
from task_staging import (
    ExecutorToolGateway,
    LeaseViolationError,
    StaleBaseHashError,
    create_task_lease,
    prepare_scheduled_task_session,
)
from test_t04b_validation_and_guards import _seed_t04b_bundle_and_run

EXECUTOR = ModelEndpoint(role="executor", hostname="api.moonshot.cn", model="kimi-k3.1-pro")
REVIEWER = ModelEndpoint(role="reviewer", hostname="api.deepseek.com", model="deepseek-reasoner")

_READY_ANALYSIS = """from primitives import holm_adjust, paired_inference, record_analysis_check, structured_permutation

marker = "image-count"
record_analysis_check("asset_inventory_and_feature_provenance", len(marker) == 11)
record_analysis_check("metadata_and_feature_alignment", len(marker) > 0)
record_analysis_check("outer_split_disjoint_paired", len(marker) != 1)
paired_inference([0.2, 0.3], [0.1, 0.05])
structured_permutation([[0.1, 0.2]], [[0.05, 0.1]])
holm_adjust([0.2, 0.4])
"""


def _single_task_plan() -> dict:
    return {
        "tasks": [{
            "id": "task-all",
            "title": "Implement full encoding and ROI consistency pipeline",
            "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
            "primary_claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
            "checks": [
                "asset_inventory_and_feature_provenance",
                "metadata_and_feature_alignment",
                "outer_split_disjoint_paired",
            ],
            "depends_on": [],
            "owned_files": ["config.py", "analysis.py", "reproduce.sh"],
        }]
    }


def _arm_submission(
    run_root: Path,
    plan: dict,
    *,
    task_id: str,
    write_set: list[str],
    files: dict[str, str],
    allow_overwrite: list[str] | None = None,
    read_set: list[str] | None = None,
    not_testable_claim: str | None = None,
    code_subdir: str | None = None,
) -> tuple[object, Path]:
    lease = create_task_lease(
        run_root,
        task_id=task_id,
        write_set=write_set,
        allow_overwrite=allow_overwrite or [],
        read_set=read_set or ["config.py"],
    )
    added: list[str] = []
    modified: list[str] = []
    for rel_path, content in files.items():
        dst = lease.staging_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        existed = rel_path in lease.base_file_map
        dst.write_text(content, encoding="utf-8")
        if existed:
            modified.append(rel_path)
        else:
            added.append(rel_path)
    touched = sorted(set(added) | set(modified))
    leases = lease.lease_record_path.parent
    diff_path = leases / f"{lease.lease_id}.diff"
    diff_path.write_text(render_host_unified_diff(lease.candidate_dir, lease.staging_dir, touched), encoding="utf-8")

    out_dir = run_root / "execution" / "outputs" / lease.lease_id
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "guards.json", {
        "protocols_used": ["main"],
        "events": {"analysis_check": [{"check": c} for c in plan["checks"]]},
    })
    with (out_dir / "smoke.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["claim_id", "metric", "value"])
        writer.writerow(["C1_high_level_encoding", "ffa1_mean_r", "0.100000"])
        writer.writerow(["C1_high_level_encoding", "v1v_mean_r", "0.050000"])
        if not_testable_claim == "C2_cross_roi_consistency":
            writer.writerow(["C2_cross_roi_consistency", "not_testable", "Objective asset boundary"])
        else:
            writer.writerow(["C2_cross_roi_consistency", "profile_perm_r", "0.200000"])
            writer.writerow(["C2_cross_roi_consistency", "eba_mean_r", "0.150000"])
    if not_testable_claim:
        atomic_json(out_dir / "not_testable_evidence.json", {
            "claims": {
                not_testable_claim: {
                    "kind": "missing_asset_path",
                    "asset": "laion",
                    "target": "missing_7t_submillimeter/rois.npz",
                }
            }
        })
    out_map = _local_file_map(out_dir)
    report_path = leases / f"{lease.lease_id}.test_report.json"
    atomic_json(report_path, {
        "execution": {
            "mode": "check",
            "out_dir": out_dir.relative_to(run_root).as_posix(),
            "out_artifacts": out_map,
            "out_tree_hash": canonical_sha256(out_map),
        }
    })
    _rows, slices_hash = compute_task_contract_slices_hash(run_root, task_id, lease.contract_hashes)
    staged_map = _local_file_map(lease.staging_dir)
    atomic_json(leases / f"{lease.lease_id}.submission.json", {
        "lease_id": lease.lease_id,
        "task_id": task_id,
        "stage_status": "VALIDATED_AWAITING_REVIEW",
        "promoted": False,
        "frozen": False,
        "pending_gates": ["T04-C:review_and_promotion"],
        "base_tree_hash": lease.base_tree_hash,
        "staged_tree_hash": canonical_sha256(staged_map),
        "contract_hash": lease.contract_hash,
        "contract_slices_sha256": slices_hash,
        "diff_sha256": sha256_file(diff_path),
        "diff_artifact": diff_path.name,
        "test_report_sha256": sha256_file(report_path),
        "test_report_artifact": report_path.name,
        "ready_for_full": {"ready": True, "blocking_reasons": []},
        "added_files": sorted(added),
        "modified_files": sorted(modified),
        "touched_file_hashes": {name: staged_map[name] for name in touched},
    })
    del code_subdir
    return lease, out_dir


def _accept_reply(endpoint: ModelEndpoint, messages: list[dict]) -> dict:
    packet = json.loads(messages[-1]["content"])
    nt_evidence = packet.get("not_testable_evidence") or []
    confirmations = []
    for item in nt_evidence:
        entry = dict(item)
        entry["decision"] = "objective_data_boundary"
        confirmations.append(entry)
    return {
        "verdict": "PASS",
        "grade": "partially" if confirmations else "fully",
        "summary": (
            "Objective asset boundary confirmed."
            if confirmations
            else "All planned encoding and ROI consistency claims were reproduced."
        ),
        "reviewer_host": endpoint.hostname,
        "reviewer_model": endpoint.model,
        "bound_hashes": packet["bound_hashes"],
        "not_testable_confirmations": confirmations,
        "issues": [],
    }


class UnauthorizedAccessNegativeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp / "run")
        self.assets = {"laion": self.bundle}
        self.beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        self.beads.import_initial_code_plan(self.plan, _single_task_plan(), actor="host")
        self.session = prepare_scheduled_task_session(
            self.run_root,
            beads_store=self.beads,
            task_id="task-all",
            objective="Test unauthorized access rejections.",
            dynamic_instruction="Only read/write inside lease boundaries.",
            read_set=["config.py"],
            slice_specs=[("plan", "claim:C1_high_level_encoding")],
            assets=self.assets,
        )
        self.gateway: ExecutorToolGateway = self.session["gateway"]
        self.lease = self.session["lease"]

    def test_out_of_scope_reads_escapes_and_forbidden_storage_are_rejected(self):
        (self.run_root / "candidate" / "secret_other.py").write_text("SECRET = 1\n", encoding="utf-8")
        (self.run_root / "paper_source").mkdir(exist_ok=True)
        (self.run_root / "paper_source" / "leak.txt").write_text("full text\n", encoding="utf-8")

        for bad_path in (
            ".beads/beads.db",
            "../.beads/beads.db",
            "paper_source/leak.txt",
            "secret_other.py",
            "../../etc/passwd",
            "/etc/passwd",
            "inputs/brain/manifest.json",
            "inputs/laion/bundle_manifest.json",
        ):
            with self.subTest(read_path=bad_path):
                with self.assertRaises((LeaseViolationError, BeadsPermissionError, ValueError, GuardValidationError)):
                    self.gateway.dispatch("read_file", {"path": bad_path})

        symlink_path = self.lease.staging_dir / "escape.py"
        symlink_path.symlink_to(self.run_root / ".beads" / "beads.db")
        with self.assertRaises((LeaseViolationError, BeadsPermissionError, ValueError)):
            self.gateway.dispatch("read_file", {"path": "escape.py"})
        symlink_path.unlink()

        search_leak = self.gateway.dispatch("search_code", {"query": "SECRET"})
        self.assertEqual(search_leak["matches"], [])

    def test_write_set_self_escalation_and_forged_diff_keys_are_rejected(self):
        with self.assertRaises(LeaseViolationError):
            self.gateway.dispatch("stage_write_file", {"path": "unauthorized_other.py", "content": "echo hi\n"})

        for extra_key in ("allow_overwrite", "is_new", "create", "overwrite", "write_set"):
            with self.subTest(extra_key=extra_key):
                with self.assertRaises(LeaseViolationError):
                    self.gateway.dispatch(
                        "stage_write_file",
                        {"path": "analysis.py", "content": "x = 1\n", extra_key: True},
                    )

        with self.assertRaises(LeaseViolationError):
            self.gateway.dispatch("submit_stage_patch", {"diff": "--- a/analysis.py\n+++ b/analysis.py\n"})

        # Staging directory writes outside Write Set are caught at patch submission without mutating candidate/.
        (self.lease.staging_dir / "rogue.py").write_text("x = 1\n", encoding="utf-8")
        res = self.gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_code"], "WRITE_SET_VIOLATION")
        self.assertFalse((self.run_root / "candidate" / "rogue.py").exists())

    def test_models_and_readonly_view_cannot_mutate_beads_or_self_approve_review(self):
        ro_view = self.session["beads_view"]
        self.assertIsInstance(ro_view, BeadsReadOnlyView)
        conn = ro_view.connect_readonly_sql()
        with self.assertRaises(sqlite3.OperationalError):
            conn.execute("UPDATE issues SET status = 'frozen' WHERE id = 'task-all'")
        conn.close()

        for actor in ("kimi", "deepseek", "executor", "reviewer", "scheduler"):
            with self.subTest(actor=actor):
                with self.assertRaises(BeadsPermissionError):
                    open_host_beads(self.run_root, actor=actor, backend="sqlite")
                with self.assertRaises(BeadsPermissionError):
                    self.beads.transition_task("task-all", "frozen", actor=actor)
                with self.assertRaises(BeadsPermissionError):
                    guard_model_tool_call(actor, "bd_update", {"id": "task-all", "status": "frozen"})
                with self.assertRaises(BeadsPermissionError):
                    review_promote_and_freeze(
                        self.run_root, self.lease.lease_id,
                        executor=EXECUTOR, reviewer=REVIEWER,
                        complete_fn=_accept_reply, beads_store=self.beads, actor=actor,
                    )
                with self.assertRaises(BeadsPermissionError):
                    invalidate_task_and_propagate_stale(
                        self.run_root, "task-all", beads_store=self.beads, reason="model attempt", actor=actor,
                    )

        # Model-held read_only_view cannot replace host store.
        with self.assertRaises(BeadsPermissionError):
            review_promote_and_freeze(
                self.run_root, self.lease.lease_id,
                executor=EXECUTOR, reviewer=REVIEWER,
                complete_fn=_accept_reply, beads_store=ro_view, actor="host",
            )
        with self.assertRaises(BeadsPermissionError):
            invalidate_task_and_propagate_stale(
                self.run_root, "task-all", beads_store=ro_view, reason="ro view", actor="host",
            )

        # Missing reviewer / self-review / executor-as-reviewer always fail closed.
        missing = review_promote_and_freeze(
            self.run_root, self.lease.lease_id,
            executor=EXECUTOR, reviewer=None, complete_fn=_accept_reply, beads_store=self.beads, actor="host",
        )
        self.assertEqual(missing["error_code"], "REVIEWER_UNAVAILABLE")
        same_host = review_promote_and_freeze(
            self.run_root, self.lease.lease_id,
            executor=EXECUTOR,
            reviewer=ModelEndpoint(role="reviewer", hostname="api.moonshot.cn", model="deepseek-reasoner"),
            complete_fn=_accept_reply, beads_store=self.beads, actor="host",
        )
        self.assertEqual(same_host["error_code"], "SELF_REVIEW_FORBIDDEN")


class ExpiredVersionAndDriftNegativeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp / "run")
        self.assets = {"laion": self.bundle}
        self.beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        self.beads.import_initial_code_plan(self.plan, _single_task_plan(), actor="host")
        self.beads.transition_task("task-all", "in_progress", actor="host")

    def test_stale_base_file_hash_and_base_or_contract_drift_reject(self):
        lease = create_task_lease(
            self.run_root,
            task_id="task-all",
            write_set=["config.py"],
            allow_overwrite=["config.py"],
            read_set=["config.py"],
        )
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)
        first = gateway.dispatch("read_file", {"path": "config.py"})
        gateway.dispatch("stage_edit_blocks", {
            "path": "config.py",
            "base_file_hash": first["file_hash"],
            "edits": [{
                "start_line": 1,
                "end_line": 1,
                "old_text": first["text"].splitlines()[0],
                "new_text": "# updated v1",
            }],
        })
        # Reusing the expired base_file_hash must raise StaleBaseHashError.
        with self.assertRaises(StaleBaseHashError):
            gateway.dispatch("stage_edit_blocks", {
                "path": "config.py",
                "base_file_hash": first["file_hash"],
                "edits": [{"start_line": 1, "end_line": 1, "old_text": "# updated v1", "new_text": "# v2"}],
            })

        # Candidate tree drift invalidates submission before validation runs.
        orig_cfg = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8")
        (self.run_root / "candidate" / "config.py").write_text(orig_cfg + "# drifted base\n", encoding="utf-8")
        res_base = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(res_base["ok"])
        self.assertEqual(res_base["error_code"], "BASE_TREE_DRIFT")
        (self.run_root / "candidate" / "config.py").write_text(orig_cfg, encoding="utf-8")

        # Locked contract drift (e.g. repo_contract.locked.json mutated) triggers CONTRACT_DRIFT;
        # mutating plan.locked.json out of sync with audit.json triggers STAGING_INTEGRITY_ERROR.
        contract_path = self.run_root / "repo_contract.locked.json"
        orig_contract = contract_path.read_text(encoding="utf-8")
        mutated_contract = json.loads(orig_contract)
        mutated_contract["drifted"] = True
        atomic_json(contract_path, mutated_contract)
        res_contract = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(res_contract["ok"])
        self.assertEqual(res_contract["error_code"], "CONTRACT_DRIFT")
        contract_path.write_text(orig_contract, encoding="utf-8")

        plan_path = self.run_root / "plan.locked.json"
        orig_plan = plan_path.read_text(encoding="utf-8")
        mutated_plan = json.loads(orig_plan)
        mutated_plan["checks"].append("forged_check")
        atomic_json(plan_path, mutated_plan)
        res_plan_drift = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(res_plan_drift["ok"])
        self.assertEqual(res_plan_drift["error_code"], "STAGING_INTEGRITY_ERROR")
        plan_path.write_text(orig_plan, encoding="utf-8")

    def test_four_hash_mismatch_and_delta7_tamper_or_symlink_fail_closed(self):
        cfg_text = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8") + "DEFAULT_ALPHA = 0.05\n"
        lease, out_dir = _arm_submission(
            self.run_root,
            self.plan,
            task_id="task-all",
            write_set=["config.py", "analysis.py"],
            allow_overwrite=["config.py"],
            files={"config.py": cfg_text, "analysis.py": _READY_ANALYSIS},
            not_testable_claim="C2_cross_roi_consistency",
        )

        # Reviewer returns mismatched bound_hashes -> rejected before promotion.
        def wrong_hash(endpoint, messages):
            reply = _accept_reply(endpoint, messages)
            reply["bound_hashes"]["test_report_sha256"] = "0" * 64
            return reply

        bad_review = review_promote_and_freeze(
            self.run_root, lease.lease_id,
            executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=wrong_hash, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertEqual(bad_review["error_code"], "HASH_BINDING_REJECTED")
        self.assertFalse(bad_review["promoted"])

        # Post-validation tamper of test_report rejects without calling reviewer.
        report_path = lease.lease_record_path.parent / f"{lease.lease_id}.test_report.json"
        orig_report = report_path.read_text(encoding="utf-8")
        report_path.write_text(orig_report + "\n", encoding="utf-8")
        called = {"n": 0}

        def should_not_call(ep, msgs):
            called["n"] += 1
            return _accept_reply(ep, msgs)

        tampered = review_promote_and_freeze(
            self.run_root, lease.lease_id,
            executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=should_not_call, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertEqual(tampered["error_code"], "HASH_BINDING_REJECTED")
        self.assertEqual(called["n"], 0)
        report_path.write_text(orig_report, encoding="utf-8")

        # Promote cleanly, then tamper / symlink delta7_confirmations.json -> evaluate_ready_for_full fails closed.
        ok_res = review_promote_and_freeze(
            self.run_root, lease.lease_id,
            executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertTrue(ok_res["ok"], msg=ok_res.get("failure_summary"))
        cand = self.run_root / "candidate"
        self.assertTrue(
            evaluate_ready_for_full(code_dir=cand, out_dir=out_dir, plan=self.plan, assets=self.assets, run_root=self.run_root)["ready"]
        )

        d7_path = self.run_root / "execution" / "delta7_confirmations.json"
        orig_d7 = d7_path.read_text(encoding="utf-8")
        tampered_d7 = json.loads(orig_d7)
        tampered_d7["claims"]["C2_cross_roi_consistency"]["evidence_sha256"] = "a" * 64
        atomic_json(d7_path, tampered_d7)
        self.assertFalse(
            evaluate_ready_for_full(code_dir=cand, out_dir=out_dir, plan=self.plan, assets=self.assets, run_root=self.run_root)["ready"]
        )

        symlink_target = self.tmp / "fake_d7.json"
        symlink_target.write_text(orig_d7, encoding="utf-8")
        d7_path.unlink()
        d7_path.symlink_to(symlink_target)
        self.assertFalse(
            evaluate_ready_for_full(code_dir=cand, out_dir=out_dir, plan=self.plan, assets=self.assets, run_root=self.run_root)["ready"]
        )


class FailedPatchNegativeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp / "run")
        self.assets = {"laion": self.bundle}
        self.beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        self.beads.import_initial_code_plan(self.plan, _single_task_plan(), actor="host")
        self.beads.transition_task("task-all", "in_progress", actor="host")

    def test_edit_block_binary_size_deletion_rename_and_empty_patch_rejections(self):
        with self.assertRaisesRegex(ValueError, "Binary target path"):
            create_task_lease(
                self.run_root,
                task_id="task-all",
                write_set=["weights.bin"],
                read_set=["config.py"],
            )

        lease = create_task_lease(
            self.run_root,
            task_id="task-all",
            write_set=["config.py", "dup.py", "reproduce.sh", "analysis.py"],
            allow_overwrite=["config.py", "dup.py", "analysis.py"],
            read_set=["config.py", "dup.py"],
        )
        before_cand = _local_file_map(self.run_root / "candidate")
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)

        # Ambiguous / non-exact / overlapping edits leave staged file intact.
        gateway.dispatch("stage_write_file", {"path": "dup.py", "content": "VAL = 1\nVAL = 1\n"})
        dup_info = gateway.dispatch("read_file", {"path": "dup.py"})
        for bad_edit in (
            [{"start_line": 1, "end_line": 2, "old_text": "VAL = 1", "new_text": "VAL = 2"}],
            [{"start_line": 1, "end_line": 1, "old_text": "VAL  =  1", "new_text": "VAL = 2"}],
            [{"start_line": 1, "end_line": 1, "old_text": "MISSING", "new_text": "VAL = 2"}],
        ):
            with self.assertRaises(ValueError):
                gateway.dispatch("stage_edit_blocks", {
                    "path": "dup.py", "base_file_hash": dup_info["file_hash"], "edits": bad_edit,
                })

        with self.assertRaises(LeaseViolationError):
            gateway.dispatch("stage_write_file", {"path": "weights.bin", "content": "abc"})
        with self.assertRaises(ValueError):
            gateway.dispatch("stage_write_file", {"path": "analysis.py", "content": "a" * (65 * 1024)})

        # Empty patch rejected.
        empty = gateway.dispatch("submit_stage_patch", {"note": "noop"})
        # dup.py was staged, remove it to test empty patch first
        (lease.staging_dir / "dup.py").unlink()
        empty = gateway.dispatch("submit_stage_patch", {})
        self.assertEqual(empty["error_code"], "EMPTY_PATCH")

        # Unauthorized deletion and rename rejected without mutating candidate/.
        config_text = (lease.staging_dir / "config.py").read_text(encoding="utf-8")
        (lease.staging_dir / "config.py").unlink()
        deleted = gateway.dispatch("submit_stage_patch", {})
        self.assertEqual(deleted["error_code"], "UNAUTHORIZED_DELETION")

        (lease.staging_dir / "analysis.py").write_text(config_text, encoding="utf-8")
        renamed = gateway.dispatch("submit_stage_patch", {})
        self.assertEqual(renamed["error_code"], "UNAUTHORIZED_RENAME")
        self.assertEqual(_local_file_map(self.run_root / "candidate"), before_cand)

    def test_failed_sandbox_execution_and_reviewer_revise_never_promote(self):
        # 1) Failing `bash reproduce.sh check` inside the real Linux unshare sandbox is rejected cleanly.
        lease = create_task_lease(
            self.run_root,
            task_id="task-all",
            write_set=["analysis.py", "reproduce.sh"],
            read_set=["config.py"],
        )
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)
        before_cand = _local_file_map(self.run_root / "candidate")
        gateway.dispatch("stage_write_file", {
            "path": "analysis.py",
            "content": _READY_ANALYSIS + "\nraise RuntimeError('deliberate staged failure')\n",
        })
        gateway.dispatch("stage_write_file", {
            "path": "reproduce.sh",
            "content": "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n",
        })
        failed_exec = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(failed_exec["ok"])
        self.assertIn(failed_exec["error_code"], {"TEST_EXECUTION_FAILED", "PRIM_GUARD_FAILED"})
        self.assertEqual(_local_file_map(self.run_root / "candidate"), before_cand)
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")

        # 2) Reviewer REVISE leaves candidate/ intact and does not freeze Beads.
        cfg_text = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8") + "DEFAULT_ALPHA = 0.05\n"
        armed, _out = _arm_submission(
            self.run_root,
            self.plan,
            task_id="task-all",
            write_set=["config.py", "analysis.py"],
            allow_overwrite=["config.py"],
            files={"config.py": cfg_text, "analysis.py": _READY_ANALYSIS},
        )
        revised = review_promote_and_freeze(
            self.run_root, armed.lease_id,
            executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=lambda ep, msgs: {
                "verdict": "REVISE",
                "reviewer_host": ep.hostname,
                "reviewer_model": ep.model,
                "issues": ["Fix missing assertion"],
            },
            beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertFalse(revised["ok"])
        self.assertEqual(revised["error_code"], "REVIEW_REVISE")
        self.assertFalse(revised["promoted"])
        self.assertFalse(revised["frozen"])
        self.assertEqual(_local_file_map(self.run_root / "candidate"), before_cand)
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")


class PostFreezeMutationNegativeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp / "run")
        self.assets = {"laion": self.bundle}
        self.beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        self.beads.import_initial_code_plan(self.plan, _single_task_plan(), actor="host")
        self.beads.transition_task("task-all", "in_progress", actor="host")
        cfg_text = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8") + "DEFAULT_ALPHA = 0.05\n"
        lease, _out = _arm_submission(
            self.run_root,
            self.plan,
            task_id="task-all",
            write_set=["config.py", "analysis.py"],
            allow_overwrite=["config.py"],
            files={"config.py": cfg_text, "analysis.py": _READY_ANALYSIS},
        )
        res = review_promote_and_freeze(
            self.run_root, lease.lease_id,
            executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertTrue(res["ok"], msg=res.get("failure_summary"))

    def test_post_freeze_mutations_beads_reopen_and_forged_freeze_manifest_fail_closed(self):
        frozen_cand = _local_file_map(self.run_root / "candidate")

        # Direct transition out of frozen without explicit stale is forbidden by Beads.
        for illegal in ("open", "in_progress", "blocked", "closed"):
            with self.assertRaises(ValueError):
                self.beads.transition_task("task-all", illegal, actor="host")

        # Subsequent staging gateway blocks frozen files across all mutating entrypoints.
        follow = create_task_lease(
            self.run_root,
            task_id="task-follow",
            write_set=["config.py", "analysis.py", "notes.txt"],
            allow_overwrite=["config.py", "analysis.py"],
            read_set=["config.py", "analysis.py"],
        )
        gateway = ExecutorToolGateway(follow, assets=self.assets, plan=self.plan)
        with self.assertRaisesRegex(FreezeViolation, "Frozen path 'config.py'"):
            gateway.dispatch("stage_write_file", {"path": "config.py", "content": "MUTATED = True\n"})

        info = gateway.dispatch("read_file", {"path": "analysis.py"})
        with self.assertRaisesRegex(FreezeViolation, "Frozen path 'analysis.py'"):
            gateway.dispatch("stage_edit_blocks", {
                "path": "analysis.py",
                "base_file_hash": info["file_hash"],
                "edits": [{"start_line": 1, "end_line": 1, "old_text": _READY_ANALYSIS.splitlines()[0], "new_text": "# edited"}],
            })

        # Even bypassing gateway tools directly on staging_dir is caught at submit_stage_patch.
        (follow.staging_dir / "analysis.py").write_text("# bypassed\n", encoding="utf-8")
        patch_res = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(patch_res["ok"])
        self.assertEqual(patch_res["error_code"], "FROZEN_PATH")
        self.assertEqual(_local_file_map(self.run_root / "candidate"), frozen_cand)

        # Symlinked freeze_manifest fails closed instead of unlocking frozen paths.
        fm_path = self.run_root / "execution" / "freeze_manifest.json"
        empty_fm = self.tmp / "empty_fm.json"
        atomic_json(empty_fm, {"version": 1, "files": {}})
        fm_path.unlink()
        fm_path.symlink_to(empty_fm)
        with self.assertRaises(FreezeViolation):
            gateway.dispatch("stage_write_file", {"path": "notes.txt", "content": "hi\n"})


class StalePropagationNegativeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp / "run")
        self.assets = {"laion": self.bundle}
        self.beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        self.dag_plan = {
            "tasks": [
                {
                    "id": "task-1-loader",
                    "title": "Stage 1 loader",
                    "claims": ["C1_high_level_encoding"],
                    "primary_claims": ["C1_high_level_encoding"],
                    "checks": ["asset_inventory_and_feature_provenance"],
                    "depends_on": [],
                    "owned_files": ["config.py", "loader_helper.py"],
                },
                {
                    "id": "task-2-stats",
                    "title": "Stage 2 stats and delta7",
                    "claims": ["C2_cross_roi_consistency"],
                    "primary_claims": ["C2_cross_roi_consistency"],
                    "checks": ["metadata_and_feature_alignment"],
                    "depends_on": ["task-1-loader"],
                    "owned_files": ["stats_helper.py"],
                },
                {
                    "id": "task-3-report",
                    "title": "Stage 3 pipeline",
                    "claims": [],
                    "primary_claims": [],
                    "checks": ["outer_split_disjoint_paired"],
                    "depends_on": ["task-2-stats"],
                    "owned_files": ["analysis.py", "reproduce.sh"],
                },
                {
                    "id": "task-3b-child",
                    "title": "In-progress leaf child of task-2",
                    "claims": [],
                    "primary_claims": [],
                    "checks": [],
                    "depends_on": ["task-2-stats"],
                    "owned_files": ["child_notes.py"],
                },
                {
                    "id": "task-4-independent",
                    "title": "Independent sibling module",
                    "claims": [],
                    "primary_claims": [],
                    "checks": [],
                    "depends_on": [],
                    "owned_files": ["sibling.py"],
                },
            ]
        }
        self.beads.import_initial_code_plan(self.plan, self.dag_plan, actor="host")

    def test_bad_manifest_rejects_before_beads_transition(self):
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        self.beads.transition_task("task-1-loader", "frozen", actor="host")
        manifest = self.run_root / "execution" / "freeze_manifest.json"
        outside = self.tmp / "manifest.json"
        atomic_json(outside, {"version": 1, "files": {}})
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.symlink_to(outside)

        with self.assertRaises(FreezeViolation):
            invalidate_task_and_propagate_stale(
                self.run_root, "task-1-loader", beads_store=self.beads,
                reason="Schema changed", actor="host",
            )

        self.assertEqual(self.beads.read_only_view().get_task("task-1-loader")["status"], "frozen")
        self.assertFalse((self.run_root / "execution" / "stale_events.json").exists())

    def test_bad_audit_history_rejects_before_beads_transition(self):
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        self.beads.transition_task("task-1-loader", "frozen", actor="host")
        atomic_json(self.run_root / "execution" / "stale_events.json", {
            "version": 1, "events": ["invalid event"],
        })

        with self.assertRaises(FreezeViolation):
            invalidate_task_and_propagate_stale(
                self.run_root, "task-1-loader", beads_store=self.beads,
                reason="Schema changed", actor="host",
            )

        self.assertEqual(self.beads.read_only_view().get_task("task-1-loader")["status"], "frozen")
        self.assertFalse((self.run_root / "execution" / "stale_invalidation.txn.json").exists())

    def test_cross_run_host_store_is_rejected_before_any_recovery(self):
        other_root, _other_bundle, other_plan = _seed_t04b_bundle_and_run(self.tmp / "other")
        other_beads = open_host_beads(other_root, actor="host", backend="sqlite")
        other_beads.import_initial_code_plan(other_plan, self.dag_plan, actor="host")
        other_beads.transition_task("task-1-loader", "in_progress", actor="host")
        other_beads.transition_task("task-1-loader", "frozen", actor="host")

        with self.assertRaises(BeadsPermissionError):
            invalidate_task_and_propagate_stale(
                self.run_root, "task-1-loader", beads_store=other_beads,
                reason="Schema changed", actor="host",
            )
        with self.assertRaises(BeadsPermissionError):
            review_promote_and_freeze(
                self.run_root, "missing-lease", executor=EXECUTOR, reviewer=REVIEWER,
                complete_fn=_accept_reply, beads_store=other_beads,
                assets=self.assets, actor="host",
            )
        self.assertEqual(self.beads.read_only_view().get_task("task-1-loader")["status"], "open")
        self.assertEqual(other_beads.read_only_view().get_task("task-1-loader")["status"], "frozen")
        self.assertFalse((self.run_root / "execution" / "stale_invalidation.txn.json").exists())

    def test_failed_stale_event_write_resumes_once_with_complete_event(self):
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        lease = create_task_lease(
            self.run_root, task_id="task-1-loader",
            write_set=["loader_helper.py"], read_set=["config.py"],
        )
        self.beads.transition_task("task-1-loader", "frozen", actor="host")
        atomic_json(self.run_root / "execution" / "freeze_manifest.json", {
            "version": 1, "files": {"loader_helper.py": {
                "task_id": "task-1-loader", "lease_id": lease.lease_id, "sha256": "accepted",
            }},
        })
        atomic_json(self.run_root / "execution" / "delta7_confirmations.json", {
            "version": 1, "claims": {"C1_high_level_encoding": {"lease_id": lease.lease_id}},
        })
        original_atomic_json = atomic_json
        failures = 0

        def fail_once(path, document):
            nonlocal failures
            if Path(path).name == "stale_events.json" and failures == 0:
                failures += 1
                raise OSError("injected audit write failure")
            return original_atomic_json(path, document)

        with patch("stage_review.atomic_json", side_effect=fail_once):
            with self.assertRaisesRegex(OSError, "injected audit write failure"):
                invalidate_task_and_propagate_stale(
                    self.run_root, "task-1-loader", beads_store=self.beads,
                    reason="Schema changed", actor="host",
                )

        result = invalidate_task_and_propagate_stale(
            self.run_root, "task-1-loader", beads_store=self.beads,
            reason="Schema changed", actor="host",
        )
        self.assertEqual(result["transitioned_to_stale"], ["task-1-loader"])
        self.assertEqual(result["unfrozen_paths"], ["loader_helper.py"])
        self.assertEqual(result["invalidated_leases"], [lease.lease_id])
        self.assertEqual(result["invalidated_delta7_claims"], ["C1_high_level_encoding"])
        events = read_json(self.run_root / "execution" / "stale_events.json")["events"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["transitioned_to_stale"], ["task-1-loader"])
        self.assertEqual(read_json(self.run_root / "execution" / "freeze_manifest.json")["files"], {})
        self.assertEqual(read_json(self.run_root / "execution" / "delta7_confirmations.json")["claims"], {})
        self.assertTrue(read_json(lease.lease_record_path)["stale"])

    def test_stale_invalidation_aborts_open_downstream_promotion(self):
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        self.beads.transition_task("task-1-loader", "frozen", actor="host")
        self.beads.transition_task("task-2-stats", "in_progress", actor="host")
        lease = create_task_lease(
            self.run_root, task_id="task-2-stats",
            write_set=["stats_helper.py"], read_set=["config.py"],
        )
        (lease.staging_dir / "stats_helper.py").write_text("ALPHA = 0.05\n", encoding="utf-8")
        old_candidate = _local_file_map(lease.candidate_dir)
        with self.assertRaises(PromotionInterrupted):
            promote_candidate_directory(
                run_root=self.run_root, candidate_dir=lease.candidate_dir,
                staging_dir=lease.staging_dir, lease_id=lease.lease_id,
                task_id="task-2-stats",
                expected_tree_hash=canonical_sha256(_local_file_map(lease.staging_dir)),
                finalize=False, fault_at="after_backed_up",
            )

        invalidate_task_and_propagate_stale(
            self.run_root, "task-1-loader", beads_store=self.beads,
            reason="Schema changed", actor="host",
        )
        self.assertEqual(_local_file_map(lease.candidate_dir), old_candidate)
        self.assertEqual(
            read_json(self.run_root / "execution" / "promotion" / f"{lease.lease_id}.txn.json")["state"],
            "aborted",
        )
        recover_incomplete_promotions(self.run_root)
        self.assertEqual(_local_file_map(lease.candidate_dir), old_candidate)
        with self.assertRaises(PromotionError) as rejected:
            promote_candidate_directory(
                run_root=self.run_root, candidate_dir=lease.candidate_dir,
                staging_dir=lease.staging_dir, lease_id=lease.lease_id,
                task_id="task-2-stats",
                expected_tree_hash=canonical_sha256(_local_file_map(lease.staging_dir)),
            )
        self.assertEqual(rejected.exception.error_code, "STALE_INVALIDATED")
        self.assertEqual(_local_file_map(lease.candidate_dir), old_candidate)

    def test_pending_stale_intent_blocks_public_finalize(self):
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        self.beads.transition_task("task-1-loader", "frozen", actor="host")
        self.beads.transition_task("task-2-stats", "in_progress", actor="host")
        lease = create_task_lease(
            self.run_root, task_id="task-2-stats",
            write_set=["stats_helper.py"], read_set=["config.py"],
        )
        (lease.staging_dir / "stats_helper.py").write_text("ALPHA = 0.05\n", encoding="utf-8")
        with self.assertRaises(PromotionInterrupted):
            promote_candidate_directory(
                run_root=self.run_root, candidate_dir=lease.candidate_dir,
                staging_dir=lease.staging_dir, lease_id=lease.lease_id,
                task_id="task-2-stats",
                expected_tree_hash=canonical_sha256(_local_file_map(lease.staging_dir)),
                finalize=False, fault_at="after_installed",
            )

        with patch("stage_review._rollback_journal", side_effect=OSError("injected rollback failure")):
            with self.assertRaisesRegex(OSError, "injected rollback failure"):
                invalidate_task_and_propagate_stale(
                    self.run_root, "task-1-loader", beads_store=self.beads,
                    reason="Schema changed", actor="host",
                )
        with self.assertRaises(PromotionError) as rejected:
            finalize_promotion(self.run_root, lease.lease_id)
        self.assertEqual(rejected.exception.error_code, "STALE_INVALIDATION_PENDING")

        invalidate_task_and_propagate_stale(
            self.run_root, "task-1-loader", beads_store=self.beads,
            reason="Schema changed", actor="host",
        )
        self.assertEqual(
            read_json(self.run_root / "execution" / "promotion" / f"{lease.lease_id}.txn.json")["state"],
            "aborted",
        )

    def test_pending_invalidation_blocks_old_lease_before_artifact_update(self):
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        self.beads.transition_task("task-1-loader", "frozen", actor="host")
        self.beads.transition_task("task-2-stats", "in_progress", actor="host")
        lease = create_task_lease(
            self.run_root, task_id="task-2-stats",
            write_set=["stats_helper.py"], read_set=["config.py"],
        )
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)

        with patch("stage_review._unfreeze_tasks_in_manifest", side_effect=OSError("injected manifest failure")):
            with self.assertRaisesRegex(OSError, "injected manifest failure"):
                invalidate_task_and_propagate_stale(
                    self.run_root, "task-1-loader", beads_store=self.beads,
                    reason="Schema changed", actor="host",
                )

        self.assertFalse(read_json(lease.lease_record_path).get("stale", False))
        with self.assertRaisesRegex(LeaseViolationError, "pending"):
            gateway.dispatch("stage_write_file", {"path": "stats_helper.py", "content": "ALPHA = 0.05\n"})
        self.assertEqual(gateway.dispatch("submit_stage_patch", {})["error_code"], "STALE_LEASE")
        with self.assertRaises(PromotionError):
            recover_incomplete_promotions(self.run_root)

        invalidate_task_and_propagate_stale(
            self.run_root, "task-1-loader", beads_store=self.beads,
            reason="Schema changed", actor="host",
        )
        self.assertTrue(read_json(lease.lease_record_path)["stale"])

    def test_invalidation_during_validation_cannot_publish_submission(self):
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        self.beads.transition_task("task-1-loader", "frozen", actor="host")
        self.beads.transition_task("task-2-stats", "in_progress", actor="host")
        lease = create_task_lease(
            self.run_root, task_id="task-2-stats",
            write_set=["stats_helper.py"], read_set=["config.py"],
        )
        gateway = ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)
        gateway.dispatch("stage_write_file", {"path": "stats_helper.py", "content": "ALPHA = 0.05\n"})

        def invalidate_during_validation(**kwargs):
            invalidate_task_and_propagate_stale(
                self.run_root, "task-1-loader", beads_store=self.beads,
                reason="Schema changed", actor="host",
            )
            return {
                "contract_slices_sha256": "test-slices", "test_report_sha256": "test-report",
                "report_path": self.run_root / "execution" / "leases" / f"{lease.lease_id}.test_report.json",
                "ready_for_full": {"ready": True},
            }

        with patch("task_staging.validate_and_test_staged_tree", side_effect=invalidate_during_validation):
            result = gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error_code"], "STALE_LEASE")
        self.assertFalse((self.run_root / "execution" / "leases" / f"{lease.lease_id}.submission.json").exists())

    def test_delta7_republication_keeps_stale_claim_history(self):
        path = self.run_root / "execution" / "delta7_confirmations.json"
        stale_history = [{"claim_id": "old", "stale_reason": "Schema changed"}]
        atomic_json(path, {"version": 1, "claims": {}, "stale_claims": stale_history})
        out_dir = self.run_root / "execution" / "outputs" / "new-review"
        out_dir.mkdir(parents=True)
        atomic_json(out_dir / "not_testable_evidence.json", {
            "claims": {"C2_cross_roi_consistency": {
                "kind": "missing_asset_path", "asset": "laion", "target": "missing.npz",
            }},
        })
        publish_verified_delta7(
            self.run_root, out_dir=out_dir, claim_ids=["C2_cross_roi_consistency"],
            candidate_tree_sha256="new-tree", lease_id="new-lease",
        )
        self.assertEqual(read_json(path)["stale_claims"], stale_history)

    def test_pending_stale_invalidation_blocks_scheduling_and_lease_creation_until_resumed(self):
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        self.beads.transition_task("task-1-loader", "frozen", actor="host")
        self.assertEqual(self.beads.read_only_view().get_task("task-2-stats")["status"], "open")

        with patch.object(self.beads, "transition_task", side_effect=OSError("beads interrupted")):
            with self.assertRaises(OSError):
                invalidate_task_and_propagate_stale(
                    self.run_root,
                    "task-1-loader",
                    beads_store=self.beads,
                    reason="Upstream loader schema fixed",
                    actor="host",
                )

        # While stale_invalidation.txn.json is still pending, scheduling and lease creation must fail closed.
        with self.assertRaisesRegex(LeaseViolationError, "pending"):
            prepare_scheduled_task_session(
                self.run_root,
                beads_store=self.beads,
                task_id="task-2-stats",
                objective="Attempt interleaved scheduling during pending stale invalidation.",
                dynamic_instruction="Should be blocked before transitioning task-2.",
                read_set=["config.py"],
                slice_specs=[("plan", "claim:C2_cross_roi_consistency")],
                assets=self.assets,
            )
        self.assertEqual(self.beads.read_only_view().get_task("task-2-stats")["status"], "open")

        with self.assertRaisesRegex(LeaseViolationError, "pending"):
            create_task_lease(
                self.run_root,
                task_id="task-2-stats",
                write_set=["stats_helper.py"],
                read_set=["config.py"],
            )

        resumed = invalidate_task_and_propagate_stale(
            self.run_root,
            "task-1-loader",
            beads_store=self.beads,
            reason="Upstream loader schema fixed",
            actor="host",
        )
        self.assertTrue(resumed["ok"])
        view = self.beads.read_only_view()
        self.assertEqual(view.get_task("task-1-loader")["status"], "stale")
        self.assertNotIn("task-2-stats", [t["id"] for t in view.ready_tasks()])
        with self.assertRaisesRegex(ValueError, "not ready"):
            prepare_scheduled_task_session(
                self.run_root,
                beads_store=self.beads,
                task_id="task-2-stats",
                objective="Downstream cannot schedule once upstream is stale.",
                dynamic_instruction="Should reject on unmet prerequisites.",
                read_set=["config.py"],
                slice_specs=[("plan", "claim:C2_cross_roi_consistency")],
                assets=self.assets,
            )

    def test_prepare_scheduled_task_session_rejects_cross_run_beads_store(self):
        other_root = self.tmp / "other_run"
        other_beads = open_host_beads(other_root, actor="host", backend="sqlite")
        other_beads.import_initial_code_plan(self.plan, self.dag_plan, actor="host")

        with self.assertRaisesRegex(BeadsPermissionError, "different run_root"):
            prepare_scheduled_task_session(
                self.run_root,
                beads_store=other_beads,
                task_id="task-1-loader",
                objective="Cross-run Beads store must be rejected.",
                dynamic_instruction="Should fail before Beads transition or lease creation.",
                read_set=["config.py"],
                slice_specs=[("plan", "claim:C1_high_level_encoding")],
                assets=self.assets,
            )
        self.assertEqual(other_beads.read_only_view().get_task("task-1-loader")["status"], "open")
        self.assertEqual(self.beads.read_only_view().get_task("task-1-loader")["status"], "open")

    def test_transitive_downstream_stale_propagation_and_explicit_recovery(self):
        # 1) Seed valid staged analysis.py + reproduce.sh first, then promote task-1, task-2 (with delta7), task-3, task-4.
        # Promote task-1 (with analysis primitives satisfied in candidate/analysis.py so evaluate_ready_for_full passes)
        (self.run_root / "candidate" / "analysis.py").write_text(_READY_ANALYSIS, encoding="utf-8")
        (self.run_root / "candidate" / "reproduce.sh").write_text(
            "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n", encoding="utf-8",
        )

        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        cfg_v1 = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8") + "LOADER_VER = 1\n"
        lease1, _out1 = _arm_submission(
            self.run_root, self.plan, task_id="task-1-loader",
            write_set=["config.py", "loader_helper.py"], allow_overwrite=["config.py"],
            files={"config.py": cfg_v1, "loader_helper.py": "VERSION = 1\n"},
        )
        r1 = review_promote_and_freeze(
            self.run_root, lease1.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertTrue(r1["ok"], msg=r1.get("failure_summary"))

        self.beads.transition_task("task-2-stats", "in_progress", actor="host")
        lease2, out2 = _arm_submission(
            self.run_root, self.plan, task_id="task-2-stats",
            write_set=["stats_helper.py"],
            files={"stats_helper.py": "ALPHA = 0.05\n"},
            not_testable_claim="C2_cross_roi_consistency",
        )
        r2 = review_promote_and_freeze(
            self.run_root, lease2.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertTrue(r2["ok"], msg=r2.get("failure_summary"))
        self.assertTrue(
            evaluate_ready_for_full(
                code_dir=self.run_root / "candidate", out_dir=out2, plan=self.plan, assets=self.assets, run_root=self.run_root,
            )["ready"]
        )

        self.beads.transition_task("task-3-report", "in_progress", actor="host")
        lease3, _out3 = _arm_submission(
            self.run_root, self.plan, task_id="task-3-report",
            write_set=["analysis.py", "reproduce.sh"],
            allow_overwrite=["analysis.py", "reproduce.sh"],
            files={"analysis.py": _READY_ANALYSIS + "# v1\n", "reproduce.sh": "#!/bin/bash\npython3 analysis.py \"$1\"\n"},
        )
        r3 = review_promote_and_freeze(
            self.run_root, lease3.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertTrue(r3["ok"], msg=r3.get("failure_summary"))

        # Open an in-progress child lease under task-3b-child (downstream of task-2-stats -> downstream of task-1).
        self.beads.transition_task("task-3b-child", "in_progress", actor="host")
        active_child_lease = create_task_lease(
            self.run_root, task_id="task-3b-child", write_set=["child_notes.py"], read_set=["config.py"],
        )
        child_gateway = ExecutorToolGateway(active_child_lease, assets=self.assets, plan=self.plan)

        # Promote independent sibling task-4-independent.
        self.beads.transition_task("task-4-independent", "in_progress", actor="host")
        lease4, _out4 = _arm_submission(
            self.run_root, self.plan, task_id="task-4-independent",
            write_set=["sibling.py"], files={"sibling.py": "SIBLING = 'stable'\n"},
        )
        r4 = review_promote_and_freeze(
            self.run_root, lease4.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertTrue(r4["ok"], msg=r4.get("failure_summary"))

        # 2) Host propagates stale invalidation from task-1-loader.
        stale_res = invalidate_task_and_propagate_stale(
            self.run_root,
            "task-1-loader",
            beads_store=self.beads,
            reason="Upstream loader schema fixed",
            actor="host",
        )
        self.assertTrue(stale_res["ok"])
        self.assertEqual(
            stale_res["downstream_task_ids"],
            ["task-2-stats", "task-3-report", "task-3b-child"],
        )
        self.assertEqual(
            set(stale_res["transitioned_to_stale"]),
            {"task-1-loader", "task-2-stats", "task-3-report"},
        )
        self.assertEqual(stale_res["blocked_in_progress"], ["task-3b-child"])
        self.assertEqual(stale_res["invalidated_delta7_claims"], ["C2_cross_roi_consistency"])
        lease_dir = self.run_root / "execution" / "leases"
        for suffix in (".json", ".submission.json", ".review.json"):
            artifact = read_json(lease_dir / f"{lease2.lease_id}{suffix}")
            self.assertTrue(artifact["stale"])
            self.assertEqual(artifact["stage_status"], "STALE_INVALIDATED")
            self.assertFalse(artifact["accepted"])

        # Verify Beads states and dependency blocking.
        view = self.beads.read_only_view()
        self.assertEqual(view.get_task("task-1-loader")["status"], "stale")
        self.assertEqual(view.get_task("task-2-stats")["status"], "stale")
        self.assertEqual(view.get_task("task-3-report")["status"], "stale")
        self.assertEqual(view.get_task("task-3b-child")["status"], "blocked")
        self.assertEqual(view.get_task("task-4-independent")["status"], "frozen")
        self.assertEqual([t["id"] for t in view.ready_tasks()], [])
        with self.assertRaises(ValueError):
            self.beads.transition_task("task-2-stats", "in_progress", actor="host")

        # Active pre-stale lease fails staging writes and submit_stage_patch with STALE_LEASE.
        with self.assertRaisesRegex(LeaseViolationError, "stale"):
            child_gateway.dispatch("stage_write_file", {"path": "child_notes.py", "content": "X = 1\n"})
        child_submit = child_gateway.dispatch("submit_stage_patch", {})
        self.assertFalse(child_submit["ok"])
        self.assertEqual(child_submit["error_code"], "STALE_LEASE")

        # Stale submission/review cannot be re-promoted even if downstream task is forcibly opened later.
        replay_stale = review_promote_and_freeze(
            self.run_root, lease2.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertEqual(replay_stale["error_code"], "STALE_INVALIDATED")
        self.assertFalse(replay_stale["promoted"])

        # Task-2's confirmed delta7 was invalidated -> evaluate_ready_for_full reverts to awaiting T04-C.
        ready_post_stale = evaluate_ready_for_full(
            code_dir=self.run_root / "candidate", out_dir=out2, plan=self.plan, assets=self.assets, run_root=self.run_root,
        )
        self.assertFalse(ready_post_stale["ready"])
        self.assertIn("awaiting T04-C", " ".join(ready_post_stale["blocking_reasons"]))

        # Independent sibling remains frozen and immutable!
        sib_lease = create_task_lease(
            self.run_root,
            task_id="task-4-follow",
            write_set=["sibling.py"],
            allow_overwrite=["sibling.py"],
            read_set=["sibling.py"],
        )
        with self.assertRaisesRegex(FreezeViolation, "Frozen path 'sibling.py'"):
            ExecutorToolGateway(sib_lease, assets=self.assets, plan=self.plan).dispatch(
                "stage_write_file", {"path": "sibling.py", "content": "SIBLING = 'broken'\n"},
            )

        # 3) Explicit host reopen/re-freeze of task-1-loader works, while old stale lease2 stays rejected.
        self.beads.transition_task("task-1-loader", "open", actor="host")
        self.beads.transition_task("task-1-loader", "in_progress", actor="host")
        repaired_lease1, _ = _arm_submission(
            self.run_root, self.plan, task_id="task-1-loader",
            write_set=["loader_helper.py"], allow_overwrite=["loader_helper.py"],
            files={"loader_helper.py": "VERSION = 2\n"},
        )
        repaired_res = review_promote_and_freeze(
            self.run_root, repaired_lease1.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertTrue(repaired_res["ok"], msg=repaired_res.get("failure_summary"))
        self.assertEqual((self.run_root / "candidate" / "loader_helper.py").read_text(encoding="utf-8"), "VERSION = 2\n")
        self.assertEqual(view.get_task("task-1-loader")["status"], "frozen")

        # Even after upstream task-1 is frozen again, stale lease2 cannot be reused to skip re-running task-2.
        self.beads.transition_task("task-2-stats", "open", actor="host")
        self.beads.transition_task("task-2-stats", "in_progress", actor="host")
        reused_stale2 = review_promote_and_freeze(
            self.run_root, lease2.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=_accept_reply, beads_store=self.beads, assets=self.assets, actor="host",
        )
        self.assertEqual(reused_stale2["error_code"], "STALE_INVALIDATED")
        self.assertFalse(reused_stale2["promoted"])


if __name__ == "__main__":
    unittest.main()
