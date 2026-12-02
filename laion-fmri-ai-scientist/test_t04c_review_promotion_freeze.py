"""T04-C: review packet, heterogeneous review, directory promotion, and freeze."""
from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from beads_host import BeadsPermissionError, BeadsReadOnlyView, open_host_beads
from repo_contract import atomic_json, canonical_sha256, read_json, sha256_file
from stage_review import (
    FreezeViolation,
    ModelEndpoint,
    PromotionError,
    PromotionInterrupted,
    _rename_onto_absent,
    adjudicate_not_testable,
    deepseek_complete,
    finalize_promotion,
    promote_candidate_directory,
    recover_incomplete_promotions,
    render_host_unified_diff,
    review_promote_and_freeze,
)
from stage_validation import _local_file_map, compute_task_contract_slices_hash
from task_staging import (
    MVP_TOOL_NAMES,
    ExecutorToolGateway,
    create_task_lease,
    prepare_scheduled_task_session,
)
from test_t04b_validation_and_guards import _compliant_full_analysis_py, _seed_t04b_bundle_and_run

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

_SMOKE_ONLY_ANALYSIS = """from primitives import record_analysis_check

marker = "image-count"
record_analysis_check("asset_inventory_and_feature_provenance", len(marker) == 11)
record_analysis_check("metadata_and_feature_alignment", len(marker) > 0)
record_analysis_check("outer_split_disjoint_paired", len(marker) != 1)
"""


def _task_plan() -> dict:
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


class DirectoryPromotionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "run"
        self.candidate = self.root / "candidate"
        self.staging = self.root / "staging"
        self.candidate.mkdir(parents=True)
        self.staging.mkdir()
        (self.candidate / "old_only.txt").write_text("old-only\n", encoding="utf-8")
        (self.candidate / "shared.txt").write_text("old\n", encoding="utf-8")
        (self.staging / "shared.txt").write_text("new\n", encoding="utf-8")
        (self.staging / "new_only.txt").write_text("new-only\n", encoding="utf-8")
        self.expected = canonical_sha256(_local_file_map(self.staging))

    def _promote(self, **kwargs):
        return promote_candidate_directory(
            run_root=self.root,
            candidate_dir=self.candidate,
            staging_dir=self.staging,
            lease_id=kwargs.pop("lease_id", "lease-dir"),
            task_id="task-dir",
            expected_tree_hash=self.expected,
            **kwargs,
        )

    def test_directory_swap_replaces_nonempty_candidate_without_merging_files(self):
        result = self._promote()
        self.assertEqual(result["state"], "committed")
        self.assertFalse((self.candidate / "old_only.txt").exists())
        self.assertEqual((self.candidate / "shared.txt").read_text(encoding="utf-8"), "new\n")
        self.assertEqual((self.candidate / "new_only.txt").read_text(encoding="utf-8"), "new-only\n")
        self.assertEqual(_local_file_map(self.candidate), _local_file_map(self.staging))
        self.assertEqual(list(self.root.glob(".candidate-backup-*")), [])
        self.assertEqual(read_json(self.root / "execution" / "promotion" / "lease-dir.txn.json")["state"], "committed")

    def test_rename_refuses_existing_directory(self):
        src = self.root / "src"
        dst = self.root / "dst"
        src.mkdir()
        dst.mkdir()
        (dst / "kept.txt").write_text("kept\n", encoding="utf-8")
        with self.assertRaises(PromotionError) as ctx:
            _rename_onto_absent(src, dst)
        self.assertEqual(ctx.exception.error_code, "DIRECTORY_REPLACE_REFUSED")
        self.assertEqual((dst / "kept.txt").read_text(encoding="utf-8"), "kept\n")

    def test_copy_failure_rolls_back_before_the_candidate_moves(self):
        with patch("stage_review.shutil.copytree", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self._promote()
        self.assertEqual((self.candidate / "shared.txt").read_text(encoding="utf-8"), "old\n")
        self.assertTrue((self.candidate / "old_only.txt").is_file())
        journal = read_json(self.root / "execution" / "promotion" / "lease-dir.txn.json")
        self.assertEqual(journal["state"], "aborted")
        self.assertEqual(list(self.root.glob(".candidate-incoming-*")), [])
        self.assertEqual(list(self.root.glob(".candidate-backup-*")), [])

    def test_crash_after_prepare_recovers_the_old_candidate(self):
        with self.assertRaises(PromotionInterrupted):
            self._promote(fault_at="after_prepared")
        self.assertEqual((self.candidate / "shared.txt").read_text(encoding="utf-8"), "old\n")
        self.assertNotEqual(list(self.root.glob(".candidate-incoming-*")), [])
        recovered = recover_incomplete_promotions(self.root)
        self.assertEqual(recovered[0]["state"], "aborted")
        self.assertEqual(list(self.root.glob(".candidate-incoming-*")), [])
        self.assertEqual((self.candidate / "old_only.txt").read_text(encoding="utf-8"), "old-only\n")

    def test_crash_after_backup_is_redone_on_restart_and_backup_stays_until_commit(self):
        with self.assertRaises(PromotionInterrupted):
            self._promote(fault_at="after_backed_up")
        self.assertFalse(self.candidate.exists())
        backup = next(self.root.glob(".candidate-backup-*"))
        self.assertEqual((backup / "old_only.txt").read_text(encoding="utf-8"), "old-only\n")
        recover_incomplete_promotions(self.root)
        self.assertEqual((self.candidate / "new_only.txt").read_text(encoding="utf-8"), "new-only\n")
        self.assertTrue(backup.exists())
        self.assertEqual(
            read_json(self.root / "execution" / "promotion" / "lease-dir.txn.json")["state"],
            "installed",
        )
        finalize_promotion(self.root, "lease-dir")
        self.assertFalse(backup.exists())
        self.assertEqual(
            read_json(self.root / "execution" / "promotion" / "lease-dir.txn.json")["state"],
            "committed",
        )

    def test_recover_keeps_a_tree_installed_before_the_journal_catches_up(self):
        with self.assertRaises(PromotionInterrupted):
            self._promote(fault_at="after_backed_up")
        incoming = next(self.root.glob(".candidate-incoming-*"))
        os.replace(incoming, self.candidate)
        self.assertFalse(incoming.exists())
        self.assertEqual((self.candidate / "new_only.txt").read_text(encoding="utf-8"), "new-only\n")
        recovered = recover_incomplete_promotions(self.root)
        self.assertEqual(recovered[0]["state"], "installed")
        self.assertEqual((self.candidate / "new_only.txt").read_text(encoding="utf-8"), "new-only\n")
        self.assertFalse((self.candidate / "old_only.txt").exists())
        backup = next(self.root.glob(".candidate-backup-*"))
        self.assertEqual((backup / "old_only.txt").read_text(encoding="utf-8"), "old-only\n")

        fresh = self.root / "first-run"
        first_stage = fresh / "staging"
        first_candidate = fresh / "candidate"
        first_stage.mkdir(parents=True)
        (first_stage / "only.txt").write_text("first\n", encoding="utf-8")
        expected = canonical_sha256(_local_file_map(first_stage))
        with self.assertRaises(PromotionInterrupted):
            promote_candidate_directory(
                run_root=fresh,
                candidate_dir=first_candidate,
                staging_dir=first_stage,
                lease_id="lease-first",
                task_id="task-first",
                expected_tree_hash=expected,
                fault_at="after_backed_up",
            )
        first_incoming = next(fresh.glob(".candidate-incoming-*"))
        os.replace(first_incoming, first_candidate)
        recovered_first = recover_incomplete_promotions(fresh)
        self.assertEqual(recovered_first[0]["state"], "installed")
        self.assertEqual((first_candidate / "only.txt").read_text(encoding="utf-8"), "first\n")
        self.assertEqual(list(fresh.glob(".candidate-backup-*")), [])

    def test_open_journal_blocks_a_second_promotion(self):
        with self.assertRaises(PromotionInterrupted):
            self._promote(lease_id="lease-a", fault_at="after_installed")
        other = self.root / "staging-b"
        other.mkdir()
        (other / "marker.txt").write_text("b\n", encoding="utf-8")
        with self.assertRaises(PromotionError) as ctx:
            promote_candidate_directory(
                run_root=self.root,
                candidate_dir=self.candidate,
                staging_dir=other,
                lease_id="lease-b",
                task_id="task-b",
                expected_tree_hash=canonical_sha256(_local_file_map(other)),
            )
        self.assertEqual(ctx.exception.error_code, "PROMOTION_BUSY")
        self.assertFalse((self.candidate / "marker.txt").exists())
        finalize_promotion(self.root, "lease-a")
        promote_candidate_directory(
            run_root=self.root,
            candidate_dir=self.candidate,
            staging_dir=other,
            lease_id="lease-b",
            task_id="task-b",
            expected_tree_hash=canonical_sha256(_local_file_map(other)),
        )
        self.assertEqual((self.candidate / "marker.txt").read_text(encoding="utf-8"), "b\n")


class ReviewIdentityTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.beads = open_host_beads(self.root, actor="host", backend="sqlite")

    def _review(self, **kwargs):
        calls = kwargs.pop("calls")
        return review_promote_and_freeze(
            self.root,
            "lease-missing",
            executor=kwargs.pop("executor", EXECUTOR),
            reviewer=kwargs.pop("reviewer", REVIEWER),
            complete_fn=kwargs.pop("complete_fn", None),
            beads_store=kwargs.pop("beads_store", self.beads),
            actor=kwargs.pop("actor", "host"),
        )

    def test_models_cannot_write_beads_or_self_approve(self):
        calls: list[str] = []

        def complete(endpoint, _messages):
            calls.append(endpoint.role)
            raise AssertionError("review was not allowed to start")

        for actor in ("kimi", "deepseek", "executor", "reviewer"):
            with self.subTest(actor=actor):
                with self.assertRaises(BeadsPermissionError):
                    review_promote_and_freeze(
                        self.root, "lease-missing", executor=EXECUTOR, reviewer=REVIEWER,
                        complete_fn=complete, beads_store=self.beads, actor=actor,
                    )
        with self.assertRaises(BeadsPermissionError):
            review_promote_and_freeze(
                self.root, "lease-missing", executor=EXECUTOR, reviewer=REVIEWER,
                complete_fn=complete, beads_store=self.beads.read_only_view(), actor="host",
            )

        missing = review_promote_and_freeze(
            self.root, "lease-missing", executor=EXECUTOR, reviewer=None,
            complete_fn=complete, beads_store=self.beads, actor="host",
        )
        self.assertEqual(missing["error_code"], "REVIEWER_UNAVAILABLE")
        self.assertFalse(missing["promoted"])
        self.assertEqual(calls, [])

        same_host = ModelEndpoint(role="reviewer", hostname="api.moonshot.cn", model="deepseek-reasoner")
        rejected = review_promote_and_freeze(
            self.root, "lease-missing", executor=EXECUTOR, reviewer=same_host,
            complete_fn=complete, beads_store=self.beads, actor="host",
        )
        self.assertEqual(rejected["error_code"], "SELF_REVIEW_FORBIDDEN")
        self.assertEqual(calls, [])

        executor_role = ModelEndpoint(role="executor", hostname="api.deepseek.com", model="deepseek-reasoner")
        posed = review_promote_and_freeze(
            self.root, "lease-missing", executor=EXECUTOR, reviewer=executor_role,
            complete_fn=complete, beads_store=self.beads, actor="host",
        )
        self.assertEqual(posed["error_code"], "SELF_REVIEW_FORBIDDEN")
        self.assertEqual(calls, [])

    def test_deepseek_adapter_refuses_the_executor_role(self):
        class Client:
            def complete(self, _messages, **_kwargs):
                raise AssertionError("executor client was invoked")

        with self.assertRaisesRegex(Exception, "executor"):
            deepseek_complete(Client())(EXECUTOR, [])

        class Reply:
            def complete(self, _messages, **_kwargs):
                return {"content": json.dumps({"verdict": "REVISE", "issues": ["bound the hashes"]})}

        parsed = deepseek_complete(Reply())(REVIEWER, [])
        self.assertEqual(parsed["verdict"], "REVISE")


class ReviewPromotionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp)
        self.assets = {"laion": self.bundle}
        self.beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        self.beads.import_initial_code_plan(self.plan, _task_plan(), actor="host")
        self.beads.transition_task("task-all", "in_progress", actor="host")

    def _arm(self, *, not_testable: bool = False, lie: bool = False, smoke_only: bool = False):
        lease = create_task_lease(
            self.run_root,
            task_id="task-all",
            write_set=["config.py", "analysis.py"],
            allow_overwrite=["config.py"],
            read_set=["config.py"],
        )
        config = lease.staging_dir / "config.py"
        config.write_text(config.read_text(encoding="utf-8") + "DEFAULT_ALPHA = 0.05\n", encoding="utf-8")
        source = _SMOKE_ONLY_ANALYSIS if smoke_only else _READY_ANALYSIS
        (lease.staging_dir / "analysis.py").write_text(source, encoding="utf-8")
        added = ["analysis.py"]
        modified = ["config.py"]
        touched = sorted(set(added) | set(modified))
        diff = render_host_unified_diff(lease.candidate_dir, lease.staging_dir, touched)
        leases = lease.lease_record_path.parent
        diff_path = leases / f"{lease.lease_id}.diff"
        diff_path.write_text(diff, encoding="utf-8")

        out_dir = self.run_root / "execution" / "outputs" / lease.lease_id
        out_dir.mkdir(parents=True)
        atomic_json(out_dir / "guards.json", {
            "protocols_used": ["main"],
            "events": {"analysis_check": [{"check": check} for check in self.plan["checks"]]},
        })
        with (out_dir / "smoke.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["claim_id", "metric", "value"])
            writer.writerow(["C1_high_level_encoding", "ffa1_mean_r", "0.100000"])
            writer.writerow(["C1_high_level_encoding", "v1v_mean_r", "0.050000"])
            if not_testable:
                writer.writerow(["C2_cross_roi_consistency", "not_testable", "Objective asset boundary"])
            else:
                writer.writerow(["C2_cross_roi_consistency", "profile_perm_r", "0.200000"])
                writer.writerow(["C2_cross_roi_consistency", "eba_mean_r", "0.150000"])
        if not_testable:
            target = (
                "stimuli/task-images_metadata.csv"
                if lie else "missing_7t_submillimeter/rois.npz"
            )
            atomic_json(out_dir / "not_testable_evidence.json", {
                "claims": {
                    "C2_cross_roi_consistency": {
                        "kind": "missing_asset_path",
                        "asset": "laion",
                        "target": target,
                    }
                }
            })
        out_map = _local_file_map(out_dir)
        report_path = leases / f"{lease.lease_id}.test_report.json"
        atomic_json(report_path, {
            "execution": {
                "mode": "check",
                "out_dir": out_dir.relative_to(self.run_root).as_posix(),
                "out_artifacts": out_map,
                "out_tree_hash": canonical_sha256(out_map),
            }
        })
        _rows, slices_hash = compute_task_contract_slices_hash(
            self.run_root, "task-all", lease.contract_hashes,
        )
        staged_map = _local_file_map(lease.staging_dir)
        submission = {
            "lease_id": lease.lease_id,
            "task_id": "task-all",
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
            "added_files": added,
            "modified_files": modified,
            "touched_file_hashes": {name: staged_map[name] for name in touched},
        }
        sub_path = leases / f"{lease.lease_id}.submission.json"
        atomic_json(sub_path, submission)
        from stage_validation import verify_submission_evidence_hashes

        verified = verify_submission_evidence_hashes(sub_path)
        self.assertTrue(verified["verified"])
        return lease

    def _review(self, lease, complete, *, reviewer=REVIEWER, fault_at=None):
        return review_promote_and_freeze(
            self.run_root,
            lease.lease_id,
            executor=EXECUTOR,
            reviewer=reviewer,
            complete_fn=complete,
            beads_store=self.beads,
            assets=self.assets,
            actor="host",
            fault_at=fault_at,
        )

    def _accept(self, endpoint, messages, **overrides):
        packet = json.loads(messages[-1]["content"])
        bound = dict(packet["bound_hashes"])
        bound.update(overrides.get("hashes") or {})
        for key in overrides.get("drop") or []:
            bound.pop(key, None)
        reply = {
            "verdict": overrides.get("verdict", "PASS"),
            "grade": overrides.get("grade", "fully"),
            "summary": overrides.get("summary", "Planned encoding and control metrics were reproduced."),
            "reviewer_host": overrides.get("reviewer_host", endpoint.hostname),
            "reviewer_model": overrides.get("reviewer_model", endpoint.model),
            "bound_hashes": bound,
            "issues": overrides.get("issues", []),
        }
        if "confirmations" in overrides:
            reply["not_testable_confirmations"] = overrides["confirmations"]
        return reply

    def test_pass_requires_four_host_hashes_and_promotes_only_then(self):
        lease = self._arm()
        before = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8")
        calls: list[str] = []

        def unbound(endpoint, messages):
            calls.append(endpoint.role)
            self.assertIn("终审评级", messages[0]["content"])
            self.assertIn("bound_hashes", messages[0]["content"])
            packet = json.loads(messages[-1]["content"])
            for key in ("plan", "design_resolution", "rows", "guards", "frozen_source", "diff_text", "bound_hashes"):
                self.assertIn(key, packet)
            self.assertNotIn(".beads", messages[1]["content"])
            self.assertEqual(packet["candidate_tree_role"], "staged_tree_pending_promotion")
            reply = self._accept(endpoint, messages)
            reply.pop("bound_hashes")
            return reply

        missing = self._review(lease, unbound)
        self.assertEqual(missing["error_code"], "HASH_BINDING_REJECTED")
        self.assertFalse(missing["promoted"])
        self.assertFalse(missing["frozen"])
        self.assertEqual(calls, ["reviewer"])
        self.assertEqual((self.run_root / "candidate" / "config.py").read_text(encoding="utf-8"), before)
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")

        def wrong(endpoint, messages):
            calls.append(endpoint.role)
            return self._accept(endpoint, messages, hashes={"diff_sha256": "0" * 64})

        mismatched = self._review(lease, wrong)
        self.assertEqual(mismatched["error_code"], "HASH_BINDING_REJECTED")
        self.assertEqual((self.run_root / "candidate" / "config.py").read_text(encoding="utf-8"), before)

        def dropped(endpoint, messages):
            calls.append(endpoint.role)
            return self._accept(endpoint, messages, drop=["contract_slices_sha256"])

        partial = self._review(lease, dropped)
        self.assertEqual(partial["error_code"], "HASH_BINDING_REJECTED")

        diff_path = lease.lease_record_path.parent / f"{lease.lease_id}.diff"
        original = diff_path.read_text(encoding="utf-8")
        diff_path.write_text(original + "\n# forged\n", encoding="utf-8")

        def forged(endpoint, messages):
            calls.append("should-not-run")
            return self._accept(endpoint, messages)

        forged_result = self._review(lease, forged)
        self.assertEqual(forged_result["error_code"], "HASH_BINDING_REJECTED")
        self.assertEqual(calls, ["reviewer", "reviewer", "reviewer"])
        diff_path.write_text(original, encoding="utf-8")

        def down(endpoint, messages):
            calls.append(endpoint.role)
            from stage_review import ReviewerUnavailable
            raise ReviewerUnavailable("deepseek down")

        unavailable = self._review(lease, down)
        self.assertEqual(unavailable["error_code"], "REVIEWER_UNAVAILABLE")
        self.assertNotIn("executor", calls)
        self.assertFalse(unavailable["promoted"])

        def spoof(endpoint, messages):
            calls.append(endpoint.role)
            return self._accept(endpoint, messages, reviewer_model=EXECUTOR.model, reviewer_host=EXECUTOR.hostname)

        spoofed = self._review(lease, spoof)
        self.assertEqual(spoofed["error_code"], "REVIEW_IDENTITY_UNBOUND")
        self.assertFalse(spoofed["promoted"])

        def accept(endpoint, messages):
            calls.append(endpoint.role)
            return self._accept(endpoint, messages)

        promoted = self._review(lease, accept)
        self.assertTrue(promoted["ok"], msg=promoted.get("failure_summary"))
        self.assertTrue(promoted["promoted"])
        self.assertTrue(promoted["frozen"])
        self.assertEqual(set(promoted["bound_hashes"]), {
            "candidate_tree_sha256", "diff_sha256", "test_report_sha256", "contract_slices_sha256",
        })
        self.assertEqual(_local_file_map(self.run_root / "candidate"), _local_file_map(lease.staging_dir))
        self.assertNotEqual((self.run_root / "candidate" / "config.py").read_text(encoding="utf-8"), before)
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "frozen")
        record = read_json(lease.lease_record_path.parent / f"{lease.lease_id}.review.json")
        self.assertEqual(record["reviewer"]["model"], "deepseek-reasoner")
        self.assertEqual(record["executor"]["model"], "kimi-k3.1-pro")
        submission = read_json(lease.lease_record_path.parent / f"{lease.lease_id}.submission.json")
        self.assertEqual(submission["stage_status"], "PROMOTED_FROZEN")
        self.assertEqual(submission["pending_gates"], [])

        follow = create_task_lease(
            self.run_root,
            task_id="task-all",
            write_set=["config.py", "analysis.py", "extra.py"],
            allow_overwrite=["config.py", "analysis.py"],
            read_set=["config.py", "analysis.py"],
        )
        gateway = ExecutorToolGateway(follow, assets=self.assets, plan=self.plan)
        with self.assertRaisesRegex(FreezeViolation, "Frozen path 'config.py'"):
            gateway.dispatch("stage_write_file", {"path": "config.py", "content": "SUBJECTS = ()\n"})
        current = gateway.dispatch("read_file", {"path": "analysis.py"})
        with self.assertRaisesRegex(FreezeViolation, "Frozen path 'analysis.py'"):
            gateway.dispatch("stage_edit_blocks", {
                "path": "analysis.py",
                "base_file_hash": current["file_hash"],
                "edits": [{
                    "start_line": 1,
                    "end_line": 1,
                    "old_text": '"""Reviewed analysis."""',
                    "new_text": '"""Changed after freeze."""',
                }],
            })
        created = gateway.dispatch("stage_write_file", {"path": "extra.py", "content": "EXTRA = 1\n"})
        self.assertEqual(created["path"], "extra.py")
        with self.assertRaisesRegex(FreezeViolation, "Frozen path 'analysis.py'"):
            gateway.dispatch("stage_write_file", {"path": "analysis.py", "content": "x = 1\n"})

        bypass = create_task_lease(
            self.run_root,
            task_id="task-follow",
            write_set=["analysis.py"],
            allow_overwrite=["analysis.py"],
            read_set=["analysis.py"],
        )
        (bypass.staging_dir / "analysis.py").write_text("x = 1\n", encoding="utf-8")
        rejected = ExecutorToolGateway(bypass, assets=self.assets, plan=self.plan).dispatch("submit_stage_patch", {})
        self.assertFalse(rejected["ok"])
        self.assertEqual(rejected["error_code"], "FROZEN_PATH")
        self.assertFalse(rejected["promoted"])

    def test_smoke_only_pass_does_not_promote_or_freeze(self):
        from stage_validation import evaluate_ready_for_full

        lease = self._arm(smoke_only=True)
        before = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8")

        def accept(endpoint, messages):
            return self._accept(endpoint, messages)

        refused = self._review(lease, accept)
        self.assertFalse(refused["ok"])
        self.assertEqual(refused["error_code"], "NOT_READY_FOR_FULL")
        self.assertFalse(refused["promoted"])
        self.assertFalse(refused["frozen"])
        for name in ("paired_inference", "holm_adjust", "structured_permutation"):
            self.assertIn(name, refused["failure_summary"])
        self.assertEqual((self.run_root / "candidate" / "config.py").read_text(encoding="utf-8"), before)
        self.assertFalse((self.run_root / "candidate" / "analysis.py").exists())
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")

        confirmed = self._arm(smoke_only=True, not_testable=True)

        def confirm(endpoint, messages):
            packet = json.loads(messages[-1]["content"])
            item = dict(packet["not_testable_evidence"][0])
            item["decision"] = "objective_data_boundary"
            return self._accept(
                endpoint, messages, grade="partially",
                summary="Objective boundary confirmed, but the statistics are still missing.",
                confirmations=[item],
            )

        still = self._review(confirmed, confirm)
        self.assertEqual(still["error_code"], "NOT_READY_FOR_FULL")
        self.assertFalse(still["promoted"])
        self.assertFalse(still["frozen"])
        self.assertIn("paired_inference", still["failure_summary"])
        self.assertNotIn("awaiting T04-C", still["failure_summary"])
        self.assertFalse((self.run_root / "execution" / "delta7_confirmations.json").exists())
        self.assertFalse((confirmed.lease_record_path.parent / f"{confirmed.lease_id}.review.json").exists())
        report = read_json(confirmed.lease_record_path.parent / f"{confirmed.lease_id}.test_report.json")
        live = evaluate_ready_for_full(
            code_dir=confirmed.staging_dir,
            out_dir=self.run_root / report["execution"]["out_dir"],
            plan=self.plan,
            assets=self.assets,
            run_root=self.run_root,
        )
        self.assertFalse(live["ready"])
        self.assertIn("awaiting T04-C", " ".join(live["blocking_reasons"]))
        self.assertIn("paired_inference", " ".join(live["blocking_reasons"]))
        live_in_memory = evaluate_ready_for_full(
            code_dir=confirmed.staging_dir,
            out_dir=self.run_root / report["execution"]["out_dir"],
            plan=self.plan,
            assets=self.assets,
            run_root=self.run_root,
            verified_delta7_claims=["C2_cross_roi_consistency"],
        )
        self.assertFalse(live_in_memory["ready"])
        self.assertNotIn("awaiting T04-C", " ".join(live_in_memory["blocking_reasons"]))
        self.assertIn("paired_inference", " ".join(live_in_memory["blocking_reasons"]))

    def test_rejected_not_ready_review_does_not_clobber_promoted_delta7_confirmation(self):
        from stage_validation import evaluate_ready_for_full

        run_root = self.tmp / "two_task_run"
        run_root, bundle, plan = _seed_t04b_bundle_and_run(run_root)
        two_tasks = {
            "tasks": [
                {
                    "id": "task-1",
                    "title": "Main pipeline",
                    "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "primary_claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "checks": list(plan["checks"]),
                    "depends_on": [],
                    "owned_files": ["config.py", "analysis.py"],
                },
                {
                    "id": "task-2",
                    "title": "Followup",
                    "claims": ["C2_cross_roi_consistency"],
                    "primary_claims": [],
                    "checks": list(plan["checks"]),
                    "depends_on": ["task-1"],
                    "owned_files": ["config.py", "analysis.py"],
                },
            ]
        }
        beads = open_host_beads(run_root, actor="host", backend="sqlite")
        beads.import_initial_code_plan(plan, two_tasks, actor="host")
        beads.transition_task("task-1", "in_progress", actor="host")

        def arm_for(task_id: str, *, smoke_only: bool, config_extra: str):
            lease = create_task_lease(
                run_root,
                task_id=task_id,
                write_set=["config.py", "analysis.py"],
                allow_overwrite=["config.py", "analysis.py"],
                read_set=["config.py"],
            )
            cfg = lease.staging_dir / "config.py"
            cfg.write_text(cfg.read_text(encoding="utf-8") + config_extra, encoding="utf-8")
            (lease.staging_dir / "analysis.py").write_text(
                _SMOKE_ONLY_ANALYSIS if smoke_only else _READY_ANALYSIS,
                encoding="utf-8",
            )
            added = ["analysis.py"] if not (lease.candidate_dir / "analysis.py").exists() else []
            modified = ["config.py"] + (["analysis.py"] if (lease.candidate_dir / "analysis.py").exists() else [])
            touched = sorted(set(added) | set(modified))
            leases = lease.lease_record_path.parent
            diff_path = leases / f"{lease.lease_id}.diff"
            diff_path.write_text(render_host_unified_diff(lease.candidate_dir, lease.staging_dir, touched), encoding="utf-8")
            out_dir = run_root / "execution" / "outputs" / lease.lease_id
            out_dir.mkdir(parents=True)
            atomic_json(out_dir / "guards.json", {
                "protocols_used": ["main"],
                "events": {"analysis_check": [{"check": check} for check in plan["checks"]]},
            })
            with (out_dir / "smoke.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["claim_id", "metric", "value"])
                writer.writerow(["C1_high_level_encoding", "ffa1_mean_r", "0.100000"])
                writer.writerow(["C1_high_level_encoding", "v1v_mean_r", "0.050000"])
                writer.writerow(["C2_cross_roi_consistency", "not_testable", "Objective asset boundary"])
            atomic_json(out_dir / "not_testable_evidence.json", {
                "claims": {
                    "C2_cross_roi_consistency": {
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
                "added_files": added,
                "modified_files": modified,
                "touched_file_hashes": {name: staged_map[name] for name in touched},
            })
            return lease, out_dir

        def confirm(endpoint, messages):
            packet = json.loads(messages[-1]["content"])
            item = dict(packet["not_testable_evidence"][0])
            item["decision"] = "objective_data_boundary"
            return self._accept(
                endpoint, messages, grade="partially",
                summary="Objective boundary confirmed.",
                confirmations=[item],
            )

        lease1, out1 = arm_for("task-1", smoke_only=False, config_extra="DEFAULT_ALPHA = 0.05\n")
        res1 = review_promote_and_freeze(
            run_root, lease1.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=confirm, beads_store=beads, assets={"laion": bundle}, actor="host",
        )
        self.assertTrue(res1["ok"], msg=res1.get("failure_summary"))
        self.assertTrue(res1["promoted"])
        self.assertTrue(res1["frozen"])
        promoted_tree_hash = canonical_sha256(_local_file_map(run_root / "candidate"))

        beads.transition_task("task-2", "in_progress", actor="host")
        lease2, _out2 = arm_for("task-2", smoke_only=True, config_extra="SECOND = 1\n")
        res2 = review_promote_and_freeze(
            run_root, lease2.lease_id, executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=confirm, beads_store=beads, assets={"laion": bundle}, actor="host",
        )
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["error_code"], "NOT_READY_FOR_FULL")
        self.assertFalse(res2["promoted"])
        self.assertFalse(res2["frozen"])

        ready_after = evaluate_ready_for_full(
            code_dir=run_root / "candidate", out_dir=out1, plan=plan, assets={"laion": bundle}, run_root=run_root,
        )
        self.assertTrue(ready_after["ready"], msg=ready_after["blocking_reasons"])
        d7 = read_json(run_root / "execution" / "delta7_confirmations.json")
        self.assertEqual(d7["claims"]["C2_cross_roi_consistency"]["lease_id"], lease1.lease_id)
        self.assertEqual(d7["claims"]["C2_cross_roi_consistency"]["candidate_tree_sha256"], promoted_tree_hash)

    def test_delta7_confirmation_must_bind_the_asset_evidence(self):
        lease = self._arm(not_testable=True)
        calls = {"n": 0}

        def blanket(endpoint, messages):
            calls["n"] += 1
            packet = json.loads(messages[-1]["content"])
            self.assertEqual(
                packet["not_testable_evidence"][0]["claim_id"],
                "C2_cross_roi_consistency",
            )
            return self._accept(endpoint, messages, grade="partially", summary="One claim remains an objective boundary.")

        blanket_result = self._review(lease, blanket)
        self.assertEqual(blanket_result["error_code"], "DELTA7_UNBOUND_CLAIM")
        self.assertFalse(blanket_result["promoted"])

        def wrong_hash(endpoint, messages):
            calls["n"] += 1
            packet = json.loads(messages[-1]["content"])
            confirmation = dict(packet["not_testable_evidence"][0])
            confirmation["decision"] = "objective_data_boundary"
            confirmation["evidence_sha256"] = "f" * 64
            return self._accept(
                endpoint, messages, grade="partially",
                summary="Boundary noted without a matching asset hash.",
                confirmations=[confirmation],
            )

        unbound = self._review(lease, wrong_hash)
        self.assertEqual(unbound["error_code"], "DELTA7_UNBOUND_CLAIM")
        self.assertFalse(unbound["promoted"])

        def graded_fully(endpoint, messages):
            calls["n"] += 1
            packet = json.loads(messages[-1]["content"])
            confirmation = dict(packet["not_testable_evidence"][0])
            confirmation["decision"] = "objective_data_boundary"
            return self._accept(
                endpoint, messages, grade="fully",
                summary="All claims were fully reproduced.",
                confirmations=[confirmation],
            )

        fully = self._review(lease, graded_fully)
        self.assertEqual(fully["error_code"], "REVIEW_CONTRACT_REJECTED")
        self.assertFalse(fully["promoted"])

        def technical(endpoint, messages):
            calls["n"] += 1
            packet = json.loads(messages[-1]["content"])
            confirmation = dict(packet["not_testable_evidence"][0])
            confirmation["decision"] = "implementation_error"
            return self._accept(
                endpoint, messages, grade="unclear",
                summary="The staged code mishandles the response interface.",
                confirmations=[confirmation],
            )

        failed = self._review(lease, technical)
        self.assertEqual(failed["status"], "technical_failure")
        self.assertFalse(failed["promoted"])
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")

        def would_pass(endpoint, messages):
            calls["n"] += 1
            packet = json.loads(messages[-1]["content"])
            confirmation = dict(packet["not_testable_evidence"][0])
            confirmation["decision"] = "objective_data_boundary"
            return self._accept(
                endpoint, messages, grade="partially",
                summary="Objective boundary confirmed.",
                confirmations=[confirmation],
            )

        stuck = self._review(lease, would_pass)
        self.assertEqual(stuck["status"], "technical_failure")
        self.assertEqual(calls["n"], 4)
        self.assertFalse((self.run_root / "candidate" / "analysis.py").exists())

        lying = self._arm(not_testable=True, lie=True)

        def agree(endpoint, messages):
            packet = json.loads(messages[-1]["content"])
            confirmation = dict(packet["not_testable_evidence"][0])
            confirmation["decision"] = "objective_data_boundary"
            return self._accept(
                endpoint, messages, grade="partially",
                summary="Reviewer agrees the asset is absent.",
                confirmations=[confirmation],
            )

        lied = self._review(lying, agree)
        self.assertEqual(lied["error_code"], "DELTA7_OBJECTIVE_EVIDENCE_FAILED")
        self.assertFalse(lied["promoted"])

        honest = self._arm(not_testable=True)

        def confirm(endpoint, messages):
            packet = json.loads(messages[-1]["content"])
            confirmation = dict(packet["not_testable_evidence"][0])
            confirmation["decision"] = "objective_data_boundary"
            return self._accept(
                endpoint, messages, grade="partially",
                summary="The missing submillimeter asset is an objective boundary.",
                confirmations=[confirmation],
            )

        accepted = self._review(honest, confirm)
        self.assertTrue(accepted["ok"], msg=accepted.get("failure_summary"))
        self.assertEqual(accepted["delta7"]["confirmed_claims"], ["C2_cross_roi_consistency"])
        self.assertTrue(accepted["promoted"])
        self.assertTrue(accepted["frozen"])

    def test_technical_decision_classes_do_not_become_not_testable(self):
        out = self.tmp / "out"
        out.mkdir()
        atomic_json(out / "not_testable_evidence.json", {
            "claims": {
                "C2_cross_roi_consistency": {
                    "kind": "missing_asset_path",
                    "asset": "laion",
                    "target": "missing_7t_submillimeter/rois.npz",
                }
            }
        })
        rows = [
            {"claim_id": "C1_high_level_encoding", "metric": "ffa1_mean_r", "value": "0.1"},
            {"claim_id": "C2_cross_roi_consistency", "metric": "not_testable", "value": "boundary"},
        ]
        spec = read_json(out / "not_testable_evidence.json")["claims"]["C2_cross_roi_consistency"]
        base = {
            "claim_id": "C2_cross_roi_consistency",
            "kind": spec["kind"],
            "asset": spec["asset"],
            "target": spec["target"],
            "evidence_sha256": canonical_sha256(spec),
        }
        for decision in ("interface_error", "parse_failure", "contract_misread", "timeout", "guess"):
            with self.subTest(decision=decision):
                item = dict(base)
                item["decision"] = decision
                with self.assertRaises(Exception) as ctx:
                    adjudicate_not_testable(
                        rows=rows, out_dir=out, plan=self.plan, assets=self.assets,
                        run_root=self.run_root, confirmations=[item],
                    )
                self.assertEqual(ctx.exception.error_code, "TECHNICAL_FAILURE")
                self.assertEqual(ctx.exception.status, "technical_failure")

    def test_crash_during_promotion_resumes_without_a_second_review(self):
        lease = self._arm()
        calls = {"n": 0}

        def accept(endpoint, messages):
            calls["n"] += 1
            self.assertEqual(endpoint.role, "reviewer")
            return self._accept(endpoint, messages)

        with self.assertRaises(PromotionInterrupted):
            self._review(lease, accept, fault_at="after_backed_up")
        self.assertEqual(calls["n"], 1)
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")
        self.assertFalse((self.run_root / "candidate").exists())

        resumed = self._review(lease, accept)
        self.assertTrue(resumed["ok"], msg=resumed.get("failure_summary"))
        self.assertEqual(calls["n"], 1)
        self.assertTrue(resumed["resumed"] or resumed["promoted"])
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "frozen")
        self.assertTrue((self.run_root / "candidate" / "analysis.py").is_file())
        self.assertIn("DEFAULT_ALPHA", (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8"))
        self.assertEqual(list(self.run_root.glob(".candidate-backup-*")), [])

    def test_promotion_io_error_after_install_or_during_rename_rolls_back_cleanly(self):
        import stage_review as sr

        def accept(endpoint, messages):
            return self._accept(endpoint, messages)

        # Subtest A: transient OSError when writing journal state="installed" after os.replace
        with self.subTest("error_after_os_replace_before_installed_journal"):
            lease_a = self._arm()
            before_cfg = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8")
            orig_save = sr._save_journal
            hit = {"done": False}

            def flaky_save(root, journal):
                if journal.get("state") == "installed" and not hit["done"]:
                    hit["done"] = True
                    raise OSError("disk journal error after os.replace")
                return orig_save(root, journal)

            with patch.object(sr, "_save_journal", side_effect=flaky_save):
                res_a = self._review(lease_a, accept)
            self.assertFalse(res_a["ok"])
            self.assertEqual(res_a["error_code"], "PROMOTION_IO_ERROR")
            self.assertFalse(res_a["promoted"])
            self.assertFalse(res_a["frozen"])
            self.assertFalse((self.run_root / "candidate" / "analysis.py").exists())
            self.assertEqual((self.run_root / "candidate" / "config.py").read_text(encoding="utf-8"), before_cfg)
            self.assertEqual(
                read_json(self.run_root / "execution" / "promotion" / f"{lease_a.lease_id}.txn.json")["state"],
                "aborted",
            )
            self.assertEqual(list(self.run_root.glob(".candidate-backup-*")), [])
            self.assertEqual(list(self.run_root.glob(".candidate-incoming-*")), [])
            self.assertFalse((self.run_root / "execution" / "freeze_manifest.json").exists())
            self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")

            other = self.tmp / "staging_after_a"
            other.mkdir()
            (other / "ok.txt").write_text("ok\n", encoding="utf-8")
            promoted_other = promote_candidate_directory(
                run_root=self.run_root,
                candidate_dir=self.tmp / "other_candidate",
                staging_dir=other,
                lease_id="lease-other-a",
                task_id="task-other",
                expected_tree_hash=canonical_sha256(_local_file_map(other)),
            )
            self.assertEqual(promoted_other["state"], "committed")

        # Subtest B: transient OSError during _rename_onto_absent(incoming, candidate_dir)
        with self.subTest("error_during_candidate_rename_in_backed_up"):
            lease_b = self._arm()
            before_cfg = (self.run_root / "candidate" / "config.py").read_text(encoding="utf-8")
            orig_rename = sr._rename_onto_absent
            hit = {"done": False}

            def flaky_rename(src, dst):
                if Path(dst).resolve() == (self.run_root / "candidate").resolve() and not hit["done"]:
                    hit["done"] = True
                    raise OSError("transient rename failure")
                return orig_rename(src, dst)

            with patch.object(sr, "_rename_onto_absent", side_effect=flaky_rename):
                res_b = self._review(lease_b, accept)
            self.assertFalse(res_b["ok"])
            self.assertEqual(res_b["error_code"], "PROMOTION_IO_ERROR")
            self.assertFalse(res_b["promoted"])
            self.assertFalse(res_b["frozen"])
            self.assertFalse((self.run_root / "candidate" / "analysis.py").exists())
            self.assertEqual((self.run_root / "candidate" / "config.py").read_text(encoding="utf-8"), before_cfg)
            self.assertEqual(
                read_json(self.run_root / "execution" / "promotion" / f"{lease_b.lease_id}.txn.json")["state"],
                "aborted",
            )
            self.assertEqual(list(self.run_root.glob(".candidate-backup-*")), [])
            self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")

        # Subtest C: Beads failure after write_freeze & publish_verified_delta7 restores delta7_confirmations.json
        with self.subTest("beads_failure_rolls_back_delta7_confirmations"):
            lease_c = self._arm(not_testable=True)

            def confirm(endpoint, messages):
                packet = json.loads(messages[-1]["content"])
                item = dict(packet["not_testable_evidence"][0])
                item["decision"] = "objective_data_boundary"
                return self._accept(
                    endpoint, messages, grade="partially",
                    summary="Objective boundary confirmed.",
                    confirmations=[item],
                )

            with patch.object(self.beads, "transition_task", side_effect=OSError("sqlite locked")):
                res_c = self._review(lease_c, confirm)
            self.assertFalse(res_c["ok"])
            self.assertEqual(res_c["error_code"], "PROMOTION_IO_ERROR")
            self.assertFalse(res_c["promoted"])
            self.assertFalse(res_c["frozen"])
            self.assertFalse((self.run_root / "candidate" / "analysis.py").exists())
            self.assertFalse((self.run_root / "execution" / "delta7_confirmations.json").exists())
            self.assertEqual(
                read_json(self.run_root / "execution" / "promotion" / f"{lease_c.lease_id}.txn.json")["state"],
                "aborted",
            )

    def test_post_freeze_journal_error_reports_committed_state_and_retries(self):
        import stage_review as sr

        lease = self._arm()
        calls = {"count": 0}

        def accept(endpoint, messages):
            calls["count"] += 1
            return self._accept(endpoint, messages)

        with patch.object(sr, "_finalize_unlocked", side_effect=OSError("journal commit failed")):
            result = self._review(lease, accept)
        self.assertFalse(result["ok"])
        self.assertTrue(result["promoted"])
        self.assertTrue(result["frozen"])
        self.assertEqual(result["status"], "commit_pending")
        self.assertEqual(result["error_code"], "PROMOTION_IO_ERROR")
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "frozen")
        self.assertTrue((self.run_root / "candidate" / "analysis.py").is_file())
        journal_path = self.run_root / "execution" / "promotion" / f"{lease.lease_id}.txn.json"
        self.assertEqual(read_json(journal_path)["state"], "installed")

        next_review = review_promote_and_freeze(
            self.run_root, "other-lease", executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=accept, beads_store=self.beads, assets=self.assets,
        )
        self.assertEqual(next_review["error_code"], "SUBMISSION_MISSING")
        self.assertEqual(read_json(journal_path)["state"], "committed")

        resumed = self._review(lease, accept)
        self.assertTrue(resumed["ok"], msg=resumed.get("failure_summary"))
        self.assertEqual(calls["count"], 1)
        self.assertEqual(read_json(journal_path)["state"], "committed")
        self.assertEqual(
            read_json(self.run_root / "execution" / "leases" / f"{lease.lease_id}.review.json")["status"],
            "promoted_frozen",
        )
        self.assertEqual(
            read_json(self.run_root / "execution" / "leases" / f"{lease.lease_id}.submission.json")["stage_status"],
            "PROMOTED_FROZEN",
        )

    def test_post_freeze_review_record_error_is_completed_on_retry(self):
        import stage_review as sr

        lease = self._arm()
        original_write = sr._write_review_record
        calls = {"count": 0, "writes": 0}

        def accept(endpoint, messages):
            calls["count"] += 1
            return self._accept(endpoint, messages)

        def flaky_write(root, lease_id, record):
            calls["writes"] += 1
            if record.get("status") == "promoted_frozen":
                raise OSError("review record write failed")
            return original_write(root, lease_id, record)

        with patch.object(sr, "_write_review_record", side_effect=flaky_write):
            result = self._review(lease, accept)
        self.assertFalse(result["ok"])
        self.assertTrue(result["promoted"])
        self.assertTrue(result["frozen"])
        self.assertEqual(result["status"], "commit_pending")
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "frozen")
        journal_path = self.run_root / "execution" / "promotion" / f"{lease.lease_id}.txn.json"
        self.assertEqual(read_json(journal_path)["state"], "installed")

        next_review = review_promote_and_freeze(
            self.run_root, "other-lease", executor=EXECUTOR, reviewer=REVIEWER,
            complete_fn=accept, beads_store=self.beads, assets=self.assets,
        )
        self.assertEqual(next_review["error_code"], "SUBMISSION_MISSING")
        self.assertEqual(read_json(journal_path)["state"], "committed")

        resumed = self._review(lease, accept)
        self.assertTrue(resumed["ok"], msg=resumed.get("failure_summary"))
        self.assertEqual(calls["count"], 1)
        self.assertEqual(
            read_json(self.run_root / "execution" / "leases" / f"{lease.lease_id}.review.json")["status"],
            "promoted_frozen",
        )

    def _confirm_objective_boundary(self, endpoint, messages):
        packet = json.loads(messages[-1]["content"])
        item = dict(packet["not_testable_evidence"][0])
        item["decision"] = "objective_data_boundary"
        return self._accept(
            endpoint, messages, grade="partially",
            summary="Objective boundary confirmed.", confirmations=[item],
        )

    def test_drift_after_accepted_review_restores_candidate_before_freeze(self):
        import stage_review as sr

        lease = self._arm(not_testable=True)
        baseline = _local_file_map(lease.candidate_dir)
        with self.assertRaises(PromotionInterrupted):
            self._review(lease, self._confirm_objective_boundary, fault_at="after_installed")

        packet_path = sr._packet_path(self.run_root, lease.lease_id)
        packet = read_json(packet_path)
        packet["not_testable_evidence"][0]["target"] = "other_asset.npz"
        atomic_json(packet_path, packet)

        with patch.object(self, "_confirm_objective_boundary") as reviewer:
            result = self._review(lease, reviewer)
        reviewer.assert_not_called()
        self.assertEqual(result["error_code"], "DELTA7_UNBOUND_CLAIM")
        self.assertFalse(result["promoted"])
        self.assertFalse(result["frozen"])
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")
        self.assertEqual(_local_file_map(lease.candidate_dir), baseline)
        self.assertEqual(sr._load_journal(self.run_root, lease.lease_id)["state"], "aborted")
        self.assertFalse((self.run_root / "execution" / "delta7_confirmations.json").exists())

    def test_delta7_publication_uses_evidence_validated_before_beads_freeze(self):
        lease = self._arm(not_testable=True)
        claim_id = "C2_cross_roi_consistency"
        evidence_path = self.run_root / "execution" / "outputs" / lease.lease_id / "not_testable_evidence.json"
        original = read_json(evidence_path)
        transition = self.beads.transition_task

        def freeze_and_change_evidence(*args, **kwargs):
            result = transition(*args, **kwargs)
            atomic_json(evidence_path, {"claims": {}})
            return result

        with patch.object(self.beads, "transition_task", side_effect=freeze_and_change_evidence):
            result = self._review(lease, self._confirm_objective_boundary)
        self.assertTrue(result["ok"], msg=result.get("failure_summary"))
        delta7 = read_json(self.run_root / "execution" / "delta7_confirmations.json")
        self.assertEqual(delta7["claims"][claim_id]["evidence_sha256"], canonical_sha256(original["claims"][claim_id]))

    def test_crash_before_beads_freeze_preserves_prior_delta7_claim(self):
        lease = self._arm(not_testable=True)
        delta7_path = self.run_root / "execution" / "delta7_confirmations.json"
        atomic_json(delta7_path, {
            "version": 1,
            "claims": {"C2_cross_roi_consistency": {"lease_id": "prior-lease", "evidence_sha256": "prior"}},
        })
        before = delta7_path.read_bytes()

        with patch.object(self.beads, "transition_task", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self._review(lease, self._confirm_objective_boundary)
        self.assertEqual(delta7_path.read_bytes(), before)
        self.assertEqual(self.beads.read_only_view().get_task("task-all")["status"], "in_progress")

        resumed = self._review(lease, self._confirm_objective_boundary)
        self.assertTrue(resumed["ok"], msg=resumed.get("failure_summary"))
        self.assertEqual(read_json(delta7_path)["claims"]["C2_cross_roi_consistency"]["lease_id"], lease.lease_id)


class CleanVerifyIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp)
        self.assets = {"laion": self.bundle}

    def test_promoted_tree_passes_existing_clean_verify_contract(self):
        from stage_validation import (
            LocalSubprocessRunner,
            _load_reproduce_agent_module,
            run_staged_full_experiment,
        )

        beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        beads.import_initial_code_plan(self.plan, _task_plan(), actor="host")
        session = prepare_scheduled_task_session(
            self.run_root,
            beads_store=beads,
            task_id="task-all",
            objective="Implement the encoding pipeline.",
            dynamic_instruction="Stage analysis.py and reproduce.sh.",
            read_set=["config.py", "inputs/laion/bundle_manifest.json"],
            slice_specs=[
                ("repo_contract", "symbol:load_metadata"),
                ("plan", "claim:C1_high_level_encoding"),
            ],
            assets=self.assets,
        )
        gateway: ExecutorToolGateway = session["gateway"]
        names = tuple(item["function"]["name"] for item in session["tools"])
        self.assertEqual(names, MVP_TOOL_NAMES)
        self.assertNotIn("read_validation_report", names)
        self.assertIsInstance(session["beads_view"], BeadsReadOnlyView)
        gateway.dispatch("stage_write_file", {"path": "analysis.py", "content": _compliant_full_analysis_py()})
        gateway.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n"},
        )
        submitted = gateway.dispatch("submit_stage_patch", {})
        self.assertTrue(submitted["ok"], msg=submitted.get("failure_summary"))
        self.assertEqual(submitted["stage_status"], "VALIDATED_AWAITING_REVIEW")
        self.assertFalse(submitted["promoted"])
        self.assertFalse(submitted["frozen"])
        self.assertTrue(submitted["ready_for_full"]["ready"])
        self.assertEqual(beads.read_only_view().get_task("task-all")["status"], "in_progress")

        seen = {}

        def complete(endpoint, messages):
            seen["endpoint"] = endpoint
            seen["system"] = messages[0]["content"]
            packet = json.loads(messages[-1]["content"])
            seen["packet"] = packet
            return {
                "verdict": "PASS",
                "grade": "fully",
                "summary": "Planned encoding and control metrics were reproduced.",
                "reviewer_host": endpoint.hostname,
                "reviewer_model": endpoint.model,
                "bound_hashes": packet["bound_hashes"],
                "not_testable_confirmations": [],
            }

        reviewed = review_promote_and_freeze(
            self.run_root,
            session["lease"].lease_id,
            executor=EXECUTOR,
            reviewer=REVIEWER,
            complete_fn=complete,
            beads_store=beads,
            assets=self.assets,
            actor="host",
        )
        self.assertTrue(reviewed["ok"], msg=reviewed.get("failure_summary"))
        self.assertEqual(seen["endpoint"].role, "reviewer")
        self.assertIn("终审评级", seen["system"])
        self.assertIn("analysis.py", seen["packet"]["diff_text"])
        self.assertEqual(
            (self.run_root / "candidate" / "analysis.py").read_text(encoding="utf-8"),
            (session["lease"].staging_dir / "analysis.py").read_text(encoding="utf-8"),
        )
        report = read_json(session["lease"].lease_record_path.parent / f"{session['lease'].lease_id}.test_report.json")
        full = run_staged_full_experiment(
            run_root=self.run_root,
            code_dir=self.run_root / "candidate",
            check_out_dir=self.run_root / report["execution"]["out_dir"],
            plan=self.plan,
            assets=self.assets,
        )
        self.assertTrue(full["ok"])
        self.assertGreaterEqual(len(full["rows"]), 4)

        ra = _load_reproduce_agent_module()
        run_obj = ra.Reproduction.__new__(ra.Reproduction)
        run_obj.root = self.run_root
        run_obj.code = self.run_root / "candidate"
        run_obj.work = self.run_root / "execution"
        run_obj.kimi = object()
        run_obj.reviewer = object()
        run_obj.final_checklist = ""
        run_obj.retry_count = 0
        run_obj.run_container = LocalSubprocessRunner(run_root=self.run_root, assets=self.assets)
        run_obj.model = lambda _client, _msgs, **_kw: {
            "content": json.dumps({
                "verdict": "PASS",
                "grade": "fully",
                "summary": "All planned claims and controls reproduced cleanly.",
            })
        }
        run_obj.clean_verify(self.plan, {"tests": []})
        self.assertTrue((self.run_root / "completion.done.json").is_file())
        self.assertEqual(read_json(self.run_root / "final_audit.json")["audit_scope"], ra.FINAL_AUDIT_SCOPE)
        self.assertEqual(beads.read_only_view().get_task("task-all")["status"], "frozen")

    def test_confirmed_not_testable_clears_the_existing_full_gate(self):
        from stage_validation import evaluate_ready_for_full, run_staged_full_experiment

        beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        beads.import_initial_code_plan(self.plan, _task_plan(), actor="host")
        session = prepare_scheduled_task_session(
            self.run_root,
            beads_store=beads,
            task_id="task-all",
            objective="Report the missing asset honestly.",
            dynamic_instruction="Stage the not_testable boundary.",
            read_set=["config.py", "inputs/laion/bundle_manifest.json"],
            slice_specs=[("plan", "claim:C2_cross_roi_consistency")],
            assets=self.assets,
        )
        gateway: ExecutorToolGateway = session["gateway"]
        honest = _compliant_full_analysis_py(include_c2=False, include_stats=True).replace(
            "    w.writerows(rows)",
            "    rows.append(('C2_cross_roi_consistency', 'not_testable', 'Objective asset boundary'))\n"
            "    w.writerows(rows)",
        )
        honest += (
            "import json\n"
            "(out_dir / 'not_testable_evidence.json').write_text(json.dumps({"
            "'claims': {'C2_cross_roi_consistency': {'kind': 'missing_asset_path', "
            "'asset': 'laion', 'target': 'missing_7t_submillimeter/rois.npz'}}}), encoding='utf-8')\n"
        )
        gateway.dispatch("stage_write_file", {"path": "analysis.py", "content": honest})
        gateway.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n"},
        )
        submitted = gateway.dispatch("submit_stage_patch", {})
        self.assertTrue(submitted["ok"], msg=submitted.get("failure_summary"))
        self.assertFalse(submitted["ready_for_full"]["ready"])
        self.assertIn("awaiting T04-C", " ".join(submitted["ready_for_full"]["blocking_reasons"]))

        def complete(endpoint, messages):
            packet = json.loads(messages[-1]["content"])
            item = dict(packet["not_testable_evidence"][0])
            item["decision"] = "objective_data_boundary"
            return {
                "verdict": "PASS",
                "grade": "partially",
                "summary": "One claim is an objective data boundary.",
                "reviewer_host": endpoint.hostname,
                "reviewer_model": endpoint.model,
                "bound_hashes": packet["bound_hashes"],
                "not_testable_confirmations": [item],
            }

        reviewed = review_promote_and_freeze(
            self.run_root,
            session["lease"].lease_id,
            executor=EXECUTOR,
            reviewer=REVIEWER,
            complete_fn=complete,
            beads_store=beads,
            assets=self.assets,
            actor="host",
        )
        self.assertTrue(reviewed["ok"], msg=reviewed.get("failure_summary"))
        self.assertTrue(reviewed["promoted"])
        self.assertTrue(reviewed["frozen"])
        self.assertTrue(reviewed["ready_for_full"]["ready"])
        self.assertNotIn("awaiting T04-C", " ".join(reviewed["ready_for_full"]["blocking_reasons"]))
        report = read_json(session["lease"].lease_record_path.parent / f"{session['lease'].lease_id}.test_report.json")
        check_out = self.run_root / report["execution"]["out_dir"]
        live = evaluate_ready_for_full(
            code_dir=self.run_root / "candidate",
            out_dir=check_out,
            plan=self.plan,
            assets=self.assets,
            run_root=self.run_root,
        )
        self.assertTrue(live["ready"], msg=live["blocking_reasons"])
        full = run_staged_full_experiment(
            run_root=self.run_root,
            code_dir=self.run_root / "candidate",
            check_out_dir=check_out,
            plan=self.plan,
            assets=self.assets,
        )
        self.assertTrue(full["ok"], msg=full)
        self.assertEqual(beads.read_only_view().get_task("task-all")["status"], "frozen")
