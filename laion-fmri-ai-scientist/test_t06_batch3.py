"""T06 Batch 3 tests: generalized check sampling & deferred stats (T06-E), structured high-dim results
& replay numerical equivalence (T06-E), composable prompts & locked experiment context & report slots (T06-F),
and real-bwrap full CLI acceptance across RSA, Functional Connectivity, and Computational Cognitive Modeling."""
from __future__ import annotations

import copy
import csv
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path

import numpy as np

from capability_catalog import verify
from experiment_plan import validate_experiment_plan_v2
import primitives
from prompt_composer import (
    VALID_ROLES,
    build_experiment_context,
    compose_prompt,
    select_prompt_components,
    write_experiment_context,
)
from report_writer import (
    build_report_slot_catalog,
    render_deterministic_report,
    render_single_pass,
    validate_report_draft,
)
import reproduce_agent as ra
from structured_results import (
    StructuredResultError,
    load_and_verify_result_manifest,
    verify_replay_numerical_equivalence,
)

ROOT = Path(__file__).resolve().parent


def _base_rsa_plan() -> dict:
    return {
        "plan_version": 2,
        "experimental_units": {"inference": "subject", "observation": "stimulus_pair"},
        "design": {"type": "within_subject", "conditions": ["category_a", "category_b"]},
        "conditions": ["category_a", "category_b"],
        "resources": [
            {"id": "patterns", "asset": "rsa_study", "path": "patterns.npz"},
            {"id": "stimuli", "asset": "rsa_study", "path": "stimuli.tsv"},
            {"id": "model_rdm", "asset": "rsa_study", "path": "model_rdm.npz"},
        ],
        "observations": [
            {"id": "neural_patterns", "resource": "patterns", "measure": "activation"},
            {"id": "theoretical_rdm", "resource": "model_rdm", "measure": "dissimilarity"},
        ],
        "preprocessing": [
            {
                "id": "compute_rdm",
                "description": "Compute pairwise correlation dissimilarity RDM per subject on aligned stimuli.",
                "inputs": ["patterns", "stimuli"],
                "outputs": ["rdm_matrix"],
                "derives": ["rdm_matrix"],
            }
        ],
        "analyses": [
            {
                "id": "rsa_mantel",
                "method": "rsa_mantel_correlation",
                "inputs": ["rdm_matrix", "model_rdm"],
                "outputs": ["rsa_matrix", "rsa_mantel_r"],
                "derives": ["rdm_matrix"],
            }
        ],
        "claims": [
            {
                "id": "C1_rsa",
                "source": "RSA Paper Section 2",
                "prediction": "Neural RDM correlates positively with the theoretical semantic model RDM.",
                "primary_metric": "rsa_mantel_r",
                "control_metrics": ["rsa_within_cat_dissim"],
                "requires": ["trial_level_signal", "stimulus_metadata", "rdm_matrix"],
                "evidence": ["rsa_matrix", "rsa_mantel_r"],
            }
        ],
        "statistics": [
            {"test": "mantel", "n": 6, "alternative": "greater", "family_size": 1},
        ],
        "checks": ["rdm_symmetry_and_alignment_verified"],
        "result_specs": [
            {
                "id": "rsa_matrix",
                "claim_id": "C1_rsa",
                "artifact": "results/rsa_matrix.npz",
                "kind": "matrix",
                "format": "npz",
                "axes": ["stimulus", "stimulus"],
                "unit": "dissimilarity",
                "equivalence_rule": {"method": "allclose", "atol": 1e-6, "rtol": 1e-5},
            }
        ],
        "execution_policy": {
            "check_sampling": {
                "strategy": "subsample_stimuli",
                "preserve": ["matrix_alignment", "symmetry"],
                "defer_confirmatory_stats": True,
                "smoke_n": 4,
            }
        },
        "paper_code_conflicts": [],
        "undisclosed_assumptions": [],
        "data_access": {"rsa_study": ["patterns.npz", "stimuli.tsv", "model_rdm.npz"]},
        "require_figures": False,
    }


class CheckSamplingAndDeferredStatsTests(unittest.TestCase):
    def test_check_sampling_schema_and_deferred_stats_strictly_check_only(self):
        plan = _base_rsa_plan()
        validate_experiment_plan_v2(plan)

        bad_strat = copy.deepcopy(plan)
        bad_strat["execution_policy"]["check_sampling"]["strategy"] = "random_magic"
        with self.assertRaisesRegex(ValueError, "strategy"):
            validate_experiment_plan_v2(bad_strat)

        bad_defer = copy.deepcopy(plan)
        bad_defer["execution_policy"]["check_sampling"]["defer_confirmatory_stats"] = "yes"
        with self.assertRaisesRegex(ValueError, "defer_confirmatory_stats"):
            validate_experiment_plan_v2(bad_defer)

        with tempfile.TemporaryDirectory() as tmp:
            gpath = Path(tmp) / "guards.json"
            old_env = os.environ.get("LAION_GUARDS_PATH")
            os.environ["LAION_GUARDS_PATH"] = str(gpath)
            try:
                primitives.record_deferred_statistic(
                    "mantel",
                    planned_n=6,
                    smoke_n=4,
                    strategy="subsample_stimuli",
                    reason="check_mode_subsampled_stimuli",
                )
            finally:
                if old_env is None:
                    os.environ.pop("LAION_GUARDS_PATH", None)
                else:
                    os.environ["LAION_GUARDS_PATH"] = old_env

            # Allowed in check mode when plan.execution_policy.check_sampling.defer_confirmatory_stats is True!
            ra.verify_statistical_events(gpath, plan, mode="check")

            # Rejected in check mode when defer_confirmatory_stats is False or omitted!
            strict_plan = copy.deepcopy(plan)
            strict_plan["execution_policy"]["check_sampling"]["defer_confirmatory_stats"] = False
            with self.assertRaises(ValueError):
                ra.verify_statistical_events(gpath, strict_plan, mode="check")

            # STRICTLY FORBIDDEN in full and clean_verify modes even when plan enables check deferral!
            for forbidden_mode in ("full", "clean_verify"):
                with self.assertRaisesRegex(ValueError, "Deferred confirmatory statistics are forbidden"):
                    ra.verify_statistical_events(gpath, plan, mode=forbidden_mode)


class StructuredHighDimResultsAndEquivalenceTests(unittest.TestCase):
    def test_manifest_validation_tamper_nonfinite_and_contract_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            plan = _base_rsa_plan()
            rdm = np.array([
                [0.0, 0.2, 0.8, 0.9],
                [0.2, 0.0, 0.7, 0.8],
                [0.8, 0.7, 0.0, 0.1],
                [0.9, 0.8, 0.1, 0.0],
            ], dtype=np.float64)

            old_g = os.environ.get("LAION_GUARDS_PATH")
            os.environ["LAION_GUARDS_PATH"] = str(out / "guards.json")
            try:
                entry = primitives.save_structured_result(
                    "rsa_matrix",
                    {"rdm": rdm},
                    claim_id="C1_rsa",
                    kind="matrix",
                    axes=["stimulus", "stimulus"],
                    unit="dissimilarity",
                    uncertainty={"kind": "permutation_p", "value": 0.002},
                    equivalence_rule={"method": "allclose", "atol": 1e-6, "rtol": 1e-5},
                    out_dir=out,
                )
            finally:
                if old_g is None:
                    os.environ.pop("LAION_GUARDS_PATH", None)
                else:
                    os.environ["LAION_GUARDS_PATH"] = old_g

            self.assertEqual(entry["artifact"], "results/rsa_matrix.npz")
            verified = load_and_verify_result_manifest(out, plan, mode="full")
            self.assertIsNotNone(verified)
            assert verified is not None
            self.assertEqual(verified["result_count"], 1)

            # capability_catalog.verify() integrates structured manifest verification cleanly
            contract = {"contract_sha256": "abc", "declarative_checks": [], "result_specs": plan["result_specs"]}
            v_ok = verify(contract, out, mode="full", plan=plan)
            self.assertTrue(v_ok["verified"], v_ok["issues"])
            self.assertIsNotNone(v_ok["structured_results"])

            # Non-finite values rejected at save time
            bad_rdm = rdm.copy()
            bad_rdm[0, 1] = np.nan
            with self.assertRaisesRegex(ValueError, "non-finite"):
                primitives.save_structured_result(
                    "rsa_bad",
                    {"rdm": bad_rdm},
                    claim_id="C1_rsa",
                    kind="matrix",
                    axes=["stimulus", "stimulus"],
                    unit="dissimilarity",
                    out_dir=out,
                )

            # Tamper artifact bytes after manifest write -> ARTIFACT_HASH_MISMATCH
            np.savez(out / "results" / "rsa_matrix.npz", rdm=rdm + 0.01)
            with self.assertRaises(StructuredResultError) as caught:
                load_and_verify_result_manifest(out, plan, mode="full")
            self.assertEqual(caught.exception.error_code, "ARTIFACT_HASH_MISMATCH")

            # Missing manifest when required by plan.result_specs -> SPEC_COVERAGE_GAP
            empty_out = root / "empty_out"
            empty_out.mkdir()
            with self.assertRaises(StructuredResultError) as gap:
                load_and_verify_result_manifest(empty_out, plan, mode="full")
            self.assertEqual(gap.exception.error_code, "SPEC_COVERAGE_GAP")

            # Audit regression 1: multi-array NPZ where primary key is NOT alphabetically first!
            multi_out = root / "multi_out"
            multi_out.mkdir()
            old_g2 = os.environ.get("LAION_GUARDS_PATH")
            os.environ["LAION_GUARDS_PATH"] = str(multi_out / "guards.json")
            try:
                primitives.save_structured_result(
                    "rsa_matrix",
                    {"zeta_rdm": rdm, "alpha_labels": np.array(["s0", "s1", "s2", "s3"])},
                    claim_id="C1_rsa",
                    kind="matrix",
                    axes=["stimulus", "stimulus"],
                    unit="dissimilarity",
                    out_dir=multi_out,
                )
                # Protected manifest overwrite is forbidden!
                with self.assertRaisesRegex(ValueError, "Protected"):
                    primitives.save_structured_result(
                        "bad_over",
                        {"x": 1},
                        claim_id="C1_rsa",
                        kind="table",
                        axes=["a"],
                        unit="u",
                        artifact_rel="results/result_manifest.json",
                        out_dir=multi_out,
                    )
            finally:
                if old_g2 is None:
                    os.environ.pop("LAION_GUARDS_PATH", None)
                else:
                    os.environ["LAION_GUARDS_PATH"] = old_g2
            ver_multi = load_and_verify_result_manifest(multi_out, plan, mode="full")
            self.assertIsNotNone(ver_multi)

            # Audit regression 2: symlinked results/ dir escaping out_dir is rejected!
            ext_dir = root / "external_dir"
            ext_dir.mkdir()
            shutil.copytree(multi_out / "results", ext_dir / "stolen")
            sym_out = root / "sym_out"
            sym_out.mkdir()
            os.symlink(ext_dir / "stolen", sym_out / "results")
            with self.assertRaises(StructuredResultError) as sym_err:
                load_and_verify_result_manifest(sym_out, plan, mode="full")
            self.assertEqual(sym_err.exception.error_code, "UNSAFE_ARTIFACT_REF")

            # Audit regression 3: capability_catalog.verify in check mode respects required_in_modes (no false miss)
            v_check_ok = verify(contract, empty_out, mode="check", plan=plan)
            self.assertTrue(v_check_ok["verified"], v_check_ok["issues"])

            # Audit regression 4: invalid required_in_modes rejected & multi-hop UNSUPPORTED propagates
            bad_modes_plan = copy.deepcopy(plan)
            bad_modes_plan["result_specs"][0]["required_in_modes"] = ["never"]
            with self.assertRaisesRegex(ValueError, "required_in_modes"):
                validate_experiment_plan_v2(bad_modes_plan)

            from capability_catalog import bind, discover

            fif_dir = root / "fif_study"
            fif_dir.mkdir()
            (fif_dir / "raw.fif").write_bytes(b"FIF")
            cat_fif = discover({"fif_study": fif_dir})
            multihop_plan = {
                "plan_version": 2,
                "experimental_units": {"inference": "subject", "observation": "trial"},
                "design": {"type": "within_subject"},
                "conditions": ["a"],
                "resources": [{"id": "raw", "asset": "fif_study", "path": "raw.fif"}],
                "observations": [{"id": "obs1"}],
                "preprocessing": [{"id": "step1", "inputs": ["raw"], "outputs": ["mid_feat"], "derives": ["mid_feat"]}],
                "analyses": [{"id": "step2", "method": "m", "inputs": ["mid_feat"], "outputs": ["final_metric"], "derives": ["final_metric"]}],
                "claims": [{
                    "id": "C1", "source": "s", "prediction": "p", "primary_metric": "m1",
                    "requires": ["final_metric"], "evidence": ["final_metric"],
                    "expected_testability": "not_testable",
                }],
                "data_access": {"fif_study": ["raw.fif"]},
            }
            c_mh = bind(multihop_plan, cat_fif)
            self.assertFalse(c_mh["feasible"])
            self.assertEqual(c_mh["capability_matrix"]["final_metric"]["state"], "UNSUPPORTED")
            self.assertTrue(any(it["code"] == "UNSUPPORTED_NOT_TESTABLE_FORBIDDEN" for it in c_mh["blocking_issues"]))

    def test_replay_numerical_equivalence_all_methods_and_drift_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full_dir = root / "full"
            clean_dir = root / "clean"
            full_dir.mkdir()
            clean_dir.mkdir()

            plan = {
                "claims": [{"id": "C1"}],
                "result_specs": [
                    {
                        "id": "fc_mat",
                        "claim_id": "C1",
                        "artifact": "results/fc_mat.npz",
                        "kind": "matrix",
                        "format": "npz",
                        "axes": ["node", "node"],
                        "unit": "correlation",
                        "equivalence_rule": {"method": "max_abs_diff", "atol": 1e-5},
                    },
                    {
                        "id": "model_params",
                        "claim_id": "C1",
                        "artifact": "results/model_params.csv",
                        "kind": "parameters",
                        "format": "csv",
                        "axes": ["run_id", "alpha", "beta"],
                        "unit": "parameter_value",
                        "equivalence_rule": {"method": "allclose", "atol": 1e-4, "rtol": 1e-4},
                    },
                ],
            }
            mat = np.array([[1.0, 0.65], [0.65, 1.0]], dtype=np.float64)
            rows_ref = [{"run_id": "r1", "alpha": "0.250000", "beta": "2.100000"}]
            rows_close = [{"run_id": "r1", "alpha": "0.250010", "beta": "2.100020"}]

            old_g = os.environ.get("LAION_GUARDS_PATH")
            try:
                os.environ["LAION_GUARDS_PATH"] = str(full_dir / "guards.json")
                primitives.save_structured_result(
                    "fc_mat", {"fc": mat}, claim_id="C1", kind="matrix",
                    axes=["node", "node"], unit="correlation",
                    equivalence_rule={"method": "max_abs_diff", "atol": 1e-5}, out_dir=full_dir,
                )
                primitives.save_structured_result(
                    "model_params", rows_ref, claim_id="C1", kind="parameters",
                    axes=["run_id", "alpha", "beta"], unit="parameter_value",
                    equivalence_rule={"method": "allclose", "atol": 1e-4, "rtol": 1e-4}, out_dir=full_dir,
                )

                os.environ["LAION_GUARDS_PATH"] = str(clean_dir / "guards.json")
                primitives.save_structured_result(
                    "fc_mat", {"fc": mat + 1e-7}, claim_id="C1", kind="matrix",
                    axes=["node", "node"], unit="correlation",
                    equivalence_rule={"method": "max_abs_diff", "atol": 1e-5}, out_dir=clean_dir,
                )
                primitives.save_structured_result(
                    "model_params", rows_close, claim_id="C1", kind="parameters",
                    axes=["run_id", "alpha", "beta"], unit="parameter_value",
                    equivalence_rule={"method": "allclose", "atol": 1e-4, "rtol": 1e-4}, out_dir=clean_dir,
                )

                eq_ok = verify_replay_numerical_equivalence(full_dir, clean_dir, plan)
                self.assertIsNotNone(eq_ok)
                assert eq_ok is not None
                self.assertTrue(eq_ok["passed"])
                self.assertEqual(eq_ok["checked_count"], 2)

                # Drift beyond tolerance -> EQUIVALENCE_MISMATCH
                primitives.save_structured_result(
                    "model_params", [{"run_id": "r1", "alpha": "0.350000", "beta": "2.100000"}],
                    claim_id="C1", kind="parameters",
                    axes=["run_id", "alpha", "beta"], unit="parameter_value",
                    equivalence_rule={"method": "allclose", "atol": 1e-4, "rtol": 1e-4}, out_dir=clean_dir,
                )
                with self.assertRaises(StructuredResultError) as drift:
                    verify_replay_numerical_equivalence(full_dir, clean_dir, plan)
                self.assertEqual(drift.exception.error_code, "EQUIVALENCE_MISMATCH")
            finally:
                if old_g is None:
                    os.environ.pop("LAION_GUARDS_PATH", None)
                else:
                    os.environ["LAION_GUARDS_PATH"] = old_g


class ComposablePromptsContextAndReportSlotsTests(unittest.TestCase):
    def test_prompt_tree_composition_isolation_and_locked_experiment_context(self):
        # Verify core/modalities/methods prompt files are completely LAION-free
        prompts_dir = ROOT / "prompts"
        for subdir in ("core", "modalities", "methods"):
            for md in sorted((prompts_dir / subdir).glob("*.md")):
                txt = md.read_text(encoding="utf-8")
                for forbidden in ("LAION", "25,052", "unique_or_shared", "normalization_pool"):
                    self.assertNotIn(forbidden, txt, f"{md.name} leaks {forbidden}")

        # EEG + Behavioral + RSA -> pulls ONLY core + eeg_meg + behavioral + rsa (NO laion_fmri, NO fmri!)
        cat_eeg_beh = {"modalities": ["eeg_meg", "behavioral"], "assets": ["study"], "resources": [], "capabilities": {}}
        plan_rsa = _base_rsa_plan()
        comps = select_prompt_components(role="planner", catalog=cat_eeg_beh, plan=plan_rsa, domain="generic")
        self.assertEqual(comps, ["core/planner.md", "modalities/eeg_meg.md", "modalities/behavioral.md", "methods/rsa.md"])
        assembled = compose_prompt(role="planner", catalog=cat_eeg_beh, plan=plan_rsa, domain="generic")
        self.assertIn("Representational Similarity Analysis", assembled["text"])
        self.assertNotIn("LAION", assembled["text"])

        # LAION bundle activates datasets/laion_fmri.md
        cat_laion = {"modalities": ["fmri_laion"], "assets": ["laion"], "resources": [], "capabilities": {}}
        laion_comps = select_prompt_components(role="worker", catalog=cat_laion, plan={"data_access": {"laion": [""]}})
        self.assertIn("datasets/laion_fmri.md", laion_comps)
        self.assertIn("modalities/fmri.md", laion_comps)

        # Unified locked experiment context persists and binds all hashes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs.json").write_text(json.dumps({"k": "v"}), encoding="utf-8")
            (root / "plan.locked.json").write_text(json.dumps(plan_rsa), encoding="utf-8")
            ctx = write_experiment_context(root, plan=plan_rsa, catalog=cat_eeg_beh, binding={"feasible": True}, domain="generic")
            self.assertTrue((root / "execution" / "experiment_context.json").is_file())
            self.assertTrue(ctx["bindings"]["inputs_sha256"])
            self.assertTrue(ctx["bindings"]["plan_sha256"])
            self.assertEqual(set(ctx["prompt_components"].keys()), set(VALID_ROLES))
            self.assertEqual(ctx["context_sha256"], build_experiment_context(root, plan=plan_rsa, catalog=cat_eeg_beh, binding={"feasible": True}, domain="generic")["context_sha256"])

    def test_report_writer_highdim_and_method_slots_keep_zero_numeric_guard(self):
        plan = _base_rsa_plan()
        rows = [
            {"claim_id": "C1_rsa", "metric": "rsa_mantel_r", "value": "0.8421"},
            {"claim_id": "C1_rsa", "metric": "rsa_within_cat_dissim", "value": "0.1800"},
        ]
        struct_manifest = {
            "version": 1,
            "result_count": 1,
            "results": [{
                "id": "rsa_matrix",
                "claim_id": "C1_rsa",
                "artifact": "results/rsa_matrix.npz",
                "kind": "matrix",
                "shape": [6, 6],
                "axes": ["stimulus", "stimulus"],
                "unit": "dissimilarity",
                "file_sha256": "deadbeef",
                "equivalence_rule": {"method": "allclose", "atol": 1e-6, "rtol": 1e-5},
            }],
        }
        replay_eq = {
            "passed": True,
            "checked_count": 1,
            "report_sha256": "cafebabe",
            "comparisons": [{"id": "rsa_matrix", "method": "allclose", "max_abs_diff": 0.0, "passed": True}],
        }
        cat = build_report_slot_catalog(
            plan=plan,
            preflight={"tests": []},
            rows=rows,
            figures=[],
            out_name="clean_verify-abc",
            grade="fully",
            summary="Neural RDM correlated with the semantic model RDM.",
            audit_scope="scope",
            structured_results=struct_manifest,
            replay_equivalence=replay_eq,
        )
        for tok in ("{{report:title}}", "{{plan:methods}}", "{{method:m1}}", "{{table:structured_results}}", "{{structured:s1}}", "{{equivalence:summary}}"):
            self.assertIn(tok, cat["slots"])

        good_draft = (
            "{{report:title}}\n\n"
            "**结论评级**：`{{audit:grade}}`\n\n"
            "{{audit:summary}}\n\n"
            "分析方法：{{plan:methods}}。\n\n"
            "## 标量结果\n\n{{table:results}}\n\n"
            "指标：`C1_rsa` / `rsa_mantel_r` = {{metric:r1}}，`rsa_within_cat_dissim` = {{metric:r2}}。\n\n"
            "## 结构化高维结果\n\n{{table:structured_results}}\n\n"
            "{{equivalence:summary}}。产物详情：{{structured:s1}}。\n\n"
            "数据文件：`{{results:file}}`。\n"
        )
        errs = validate_report_draft(good_draft, cat, plan=plan, verdicts=ra.VERDICTS)
        self.assertEqual(errs, [], errs)
        rendered = render_single_pass(good_draft, cat["slots"])
        self.assertIn("rsa_matrix", rendered)
        self.assertIn("results/rsa_matrix.npz", rendered)
        self.assertIn("rsa_mantel_correlation", rendered)

        # Handwritten number in prose is still strictly rejected!
        bad_draft = good_draft + "\n额外手写数值 0.99。\n"
        bad_errs = validate_report_draft(bad_draft, cat, plan=plan, verdicts=ra.VERDICTS)
        self.assertTrue(bad_errs)

        # Deterministic fallback also includes structured results table
        det = render_deterministic_report(
            plan=plan, preflight={"tests": []}, rows=rows, figures=[], out_name="clean_verify-abc",
            grade="fully", summary="Verified.", audit_scope="scope",
            structured_results=struct_manifest, replay_equivalence=replay_eq,
        )
        self.assertIn("结构化高维结果与独立复跑数值等价性", det)
        self.assertIn("results/rsa_matrix.npz", det)


# ==================== Real bwrap Three-Paradigm Acceptance Helpers ====================

class _Batch3ReplayServer:
    def __init__(self, plan_v2: dict, worker_files: dict[str, str], *, task_id: str, summary_text: str):
        self.plan_v2 = plan_v2
        self.worker_files = worker_files
        self.task_id = task_id
        self.summary_text = summary_text
        self.coord_step = 0
        self.worker_step = 0
        self.plan_review_seen = False
        self.final_review_seen = False
        self.final_review_payload: dict | None = None
        self._lock = threading.Lock()
        server_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                del fmt, args

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msg = server_ref._handle(body)
                resp = {
                    "id": "chatcmpl-t06b3",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
                }
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def _handle(self, body: dict) -> dict:
        with self._lock:
            messages = body.get("messages") or []
            sys_msg = str(messages[0].get("content", "")) if messages else ""
            user_content = messages[-1].get("content", "") if messages else ""
            user_text = user_content if isinstance(user_content, str) else json.dumps(user_content, ensure_ascii=False)
            tools = body.get("tools") or []
            tool_names = {t.get("function", {}).get("name") for t in tools if isinstance(t, dict)}

            if "Reviewer identity:" in sys_msg:
                packet = json.loads(user_text)
                return {
                    "role": "assistant",
                    "content": json.dumps({
                        "verdict": "PASS",
                        "grade": "fully",
                        "summary": "Verified stage patch.",
                        "reviewer_host": "127.0.0.1",
                        "reviewer_model": "kimi-k2.5",
                        "bound_hashes": packet["bound_hashes"],
                    }),
                }

            if "实验计划审核任务" in sys_msg:
                self.plan_review_seen = True
                return {"role": "assistant", "content": json.dumps({"verdict": "PASS", "blocking_issues": []})}

            if "终审评级与定性总结任务" in sys_msg:
                self.final_review_seen = True
                self.final_review_payload = json.loads(user_text)
                return {
                    "role": "assistant",
                    "content": json.dumps({
                        "verdict": "PASS",
                        "grade": "fully",
                        "summary": self.summary_text,
                    }),
                }

            if "placeholder" in sys_msg.lower() or "{{table:results}}" in user_text:
                payload = json.loads(user_text)
                slots = payload.get("slot_catalog") or {}
                metric_tokens = [k for k in sorted(slots.keys()) if k.startswith("{{metric:r")]
                struct_block = (
                    "\n## 结构化高维结果\n\n{{table:structured_results}}\n\n{{equivalence:summary}}。\n"
                    if "{{table:structured_results}}" in slots
                    else ""
                )
                md = (
                    "{{report:title}}\n\n"
                    "**结论评级**：`{{audit:grade}}`\n\n"
                    "{{audit:summary}}\n\n"
                    "分析方法：{{plan:methods}}。\n\n"
                    "## 干净沙箱独立复跑结果\n\n{{table:results}}\n\n"
                    "指标：" + "，".join(metric_tokens) + "。\n"
                    + struct_block +
                    "\n正式数据文件：`{{results:file}}`。\n"
                )
                return {"role": "assistant", "content": json.dumps({"markdown": md}, ensure_ascii=False)}

            if "propose_task_graph" in tool_names:
                step = self.coord_step
                self.coord_step += 1
                if step == 0:
                    return {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "coord_0",
                            "type": "function",
                            "function": {
                                "name": "propose_task_graph",
                                "arguments": json.dumps({
                                    "rationale": "Terminal pipeline stage for Batch 3 paradigm verification.",
                                    "tasks": [{
                                        "id": self.task_id,
                                        "kind": "final_pipeline",
                                        "title": f"Execute {self.task_id}",
                                        "depends_on": [],
                                        "owned_files": sorted(self.worker_files.keys()),
                                        "claims": [c["id"] for c in self.plan_v2["claims"]],
                                        "checks": list(self.plan_v2.get("checks") or []),
                                    }],
                                }),
                            },
                        }],
                    }
                if step == 1:
                    return {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "coord_1",
                            "type": "function",
                            "function": {
                                "name": "dispatch_coder",
                                "arguments": json.dumps({"task_id": self.task_id, "brief": "Implement verified pipeline."}),
                            },
                        }],
                    }
                if step == 2:
                    return {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "coord_2",
                            "type": "function",
                            "function": {"name": "run_full_pipeline", "arguments": "{}"},
                        }],
                    }
                return {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "coord_3",
                        "type": "function",
                        "function": {"name": "finish_execution", "arguments": json.dumps({"summary": "Done"})},
                    }],
                }

            if "stage_write_file" in tool_names:
                wstep = self.worker_step
                self.worker_step += 1
                if wstep == 0:
                    calls = [
                        {
                            "id": f"w_{idx}",
                            "type": "function",
                            "function": {
                                "name": "stage_write_file",
                                "arguments": json.dumps({"path": fn, "content": content}),
                            },
                        }
                        for idx, (fn, content) in enumerate(sorted(self.worker_files.items()))
                    ]
                    calls.append({
                        "id": "w_check",
                        "type": "function",
                        "function": {"name": "stage_run_check", "arguments": "{}"},
                    })
                    return {"role": "assistant", "tool_calls": calls}
                return {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "w_submit",
                        "type": "function",
                        "function": {"name": "submit_stage_patch", "arguments": "{}"},
                    }],
                }

            return {"role": "assistant", "content": json.dumps(self.plan_v2, ensure_ascii=False)}


class RealSandboxBatch3ThreeParadigmsE2ETests(unittest.TestCase):
    def _resolve_bwrap_runtime(self) -> Path:
        if shutil.which("bwrap") is None:
            self.fail("bwrap is not available; the real sandbox did not run and this case is not passed")
        env_rt = os.environ.get("TEST_BWRAP_RUNTIME", "").strip()
        if env_rt:
            return Path(env_rt).expanduser().resolve()
        py = Path(sys.executable).resolve()
        return py.parent.parent if py.parent.name == "bin" else py

    def _run_cli_paradigm(
        self,
        *,
        base: Path,
        allow_root: Path,
        paper_text: str,
        asset_args: list[str],
        plan_v2: dict,
        worker_files: dict[str, str],
        task_id: str,
        summary_text: str,
    ) -> tuple[Path, _Batch3ReplayServer]:
        runtime_root = self._resolve_bwrap_runtime()
        paper = allow_root / f"{task_id}_paper.md"
        paper.write_text(paper_text, encoding="utf-8")
        out_dir = base / f"run_{task_id}"
        replay = _Batch3ReplayServer(plan_v2, worker_files, task_id=task_id, summary_text=summary_text)
        try:
            env = os.environ.copy()
            env.update({
                "KIMI_BASE_URL": f"http://127.0.0.1:{replay.port}/v1",
                "KIMI_API_KEY": "test-k",
                "KIMI_MODEL": "kimi-k2.5",
                "DEEPSEEK_BASE_URL": f"http://localhost:{replay.port}/v1",
                "DEEPSEEK_API_KEY": "test-d",
                "DEEPSEEK_MODEL": "deepseek-reasoner",
            })
            cmd = [
                sys.executable,
                str(ROOT / "reproduce_agent.py"),
                str(paper),
                "--output", str(out_dir),
                "--runtime", str(runtime_root),
                "--backend", "bwrap",
                "--allow-root", str(allow_root),
                "--domain", "generic",
                "--execution-mode", "staged",
                "--seconds", "180",
                "--tokens", "200000",
                "--turns", "12",
            ]
            for a in asset_args:
                cmd.extend(["--asset", a])
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(proc.returncode, 0, f"[{task_id}] STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertTrue(replay.plan_review_seen)
            self.assertTrue(replay.final_review_seen)
            return out_dir, replay
        finally:
            replay.close()

    def test_rsa_full_cli_with_check_sampling_highdim_rdm_and_replay_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            allow_root = base / "inputs"
            rsa_dir = allow_root / "rsa_study"
            rsa_dir.mkdir(parents=True)

            # Construct 6 stimuli (3 category A, 3 category B) x 12 voxels across 6 subjects.
            rng = np.random.default_rng(123)
            proto_a = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5])
            proto_b = -proto_a
            patterns = np.zeros((6, 6, 12), dtype=np.float64)
            for s in range(6):
                for st in range(6):
                    proto = proto_a if st < 3 else proto_b
                    patterns[s, st] = proto + 0.15 * rng.standard_normal(12)
            model_rdm = np.zeros((6, 6), dtype=np.float64)
            for i in range(6):
                for j in range(6):
                    model_rdm[i, j] = 0.0 if i == j else (0.1 if (i < 3) == (j < 3) else 0.9)
            np.savez(rsa_dir / "patterns.npz", patterns=patterns, stimulus_id=np.array([f"stim_{i}" for i in range(6)]))
            np.savez(rsa_dir / "model_rdm.npz", rdm=model_rdm)
            with (rsa_dir / "stimuli.tsv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["stimulus_id", "category"], delimiter="\t")
                w.writeheader()
                for i in range(6):
                    w.writerow({"stimulus_id": f"stim_{i}", "category": "category_a" if i < 3 else "category_b"})

            plan = _base_rsa_plan()
            worker_files = {
                "reproduce.sh": "#!/bin/bash\nset -euo pipefail\npython rsa_run.py \"${1:-check}\"\n",
                "rsa_run.py": textwrap.dedent(
                    """\
                    from __future__ import annotations
                    import csv, sys
                    from pathlib import Path
                    import numpy as np
                    import primitives

                    def main() -> int:
                        mode = sys.argv[1] if len(sys.argv) > 1 else "check"
                        out = Path("/out")
                        out.mkdir(parents=True, exist_ok=True)
                        pat_npz = primitives.load_input_npz("rsa_study", "patterns.npz")
                        mod_npz = primitives.load_input_npz("rsa_study", "model_rdm.npz")
                        stims = primitives.load_input_table("rsa_study", "stimuli.tsv")
                        patterns = np.asarray(pat_npz["patterns"], dtype=np.float64)
                        model_rdm = np.asarray(mod_npz["rdm"], dtype=np.float64)

                        n_stim = patterns.shape[1]
                        if mode == "check":
                            idx = [0, 1, 3, 4]
                            patterns = patterns[:, idx, :]
                            model_rdm = model_rdm[np.ix_(idx, idx)]
                        else:
                            idx = list(range(n_stim))

                        rdms = []
                        for s in range(patterns.shape[0]):
                            corr = np.corrcoef(patterns[s])
                            rdm = 1.0 - corr
                            np.fill_diagonal(rdm, 0.0)
                            rdms.append(rdm)
                        mean_rdm = np.mean(np.stack(rdms, axis=0), axis=0)
                        sym_ok = bool(np.allclose(mean_rdm, mean_rdm.T, atol=1e-10) and len(stims["rows"]) == 6)
                        primitives.record_analysis_check("rdm_symmetry_and_alignment_verified", sym_ok)

                        if mode == "check":
                            primitives.record_deferred_statistic(
                                "mantel",
                                planned_n=6,
                                smoke_n=len(idx),
                                strategy="subsample_stimuli",
                                reason="check_mode_subsampled_stimuli",
                            )
                            iu = np.triu_indices(len(idx), k=1)
                            obs_r = float(np.corrcoef(mean_rdm[iu], model_rdm[iu])[0, 1])
                            p_val = 0.05
                        else:
                            res = primitives.mantel_permutation(mean_rdm, model_rdm, alternative="greater")
                            obs_r = float(res["effect"])
                            p_val = float(res["p_exact"])

                        within_dissim = float(mean_rdm[0, 1])
                        primitives.save_structured_result(
                            "rsa_matrix",
                            {"mean_rdm": mean_rdm, "model_rdm": model_rdm},
                            claim_id="C1_rsa",
                            kind="matrix",
                            axes=["stimulus", "stimulus"],
                            unit="dissimilarity",
                            uncertainty={"kind": "permutation_p", "value": p_val},
                            equivalence_rule={"method": "allclose", "atol": 1e-6, "rtol": 1e-5},
                        )

                        fname = "smoke.csv" if mode == "check" else "results.csv"
                        with (out / fname).open("w", encoding="utf-8", newline="") as fh:
                            w = csv.DictWriter(fh, fieldnames=["claim_id", "metric", "value"])
                            w.writeheader()
                            w.writerow({"claim_id": "C1_rsa", "metric": "rsa_mantel_r", "value": f"{obs_r:.6f}"})
                            w.writerow({"claim_id": "C1_rsa", "metric": "rsa_within_cat_dissim", "value": f"{within_dissim:.6f}"})
                        return 0

                    if __name__ == "__main__":
                        raise SystemExit(main())
                    """
                ),
            }

            out_dir, replay = self._run_cli_paradigm(
                base=base,
                allow_root=allow_root,
                paper_text="# Visual Category RSA Study\nNeural RDMs match semantic category dissimilarity.\n",
                asset_args=[f"rsa_study={rsa_dir}"],
                plan_v2=plan,
                worker_files=worker_files,
                task_id="final_rsa",
                summary_text="Neural RDM correlated positively with the semantic model RDM as predicted.",
            )
            # Verify experiment_context selected methods/rsa.md (and NOT laion_fmri.md!)
            ctx = json.loads((out_dir / "execution" / "experiment_context.json").read_text(encoding="utf-8"))
            planner_paths = [c["path"] for c in ctx["prompt_components"]["planner"]["components"]]
            self.assertIn("prompts/methods/rsa.md", planner_paths)
            self.assertNotIn("prompts/datasets/laion_fmri.md", planner_paths)

            # Verify replay numerical equivalence + high-dim manifest + report!
            eq = json.loads((out_dir / "execution" / "replay_equivalence.json").read_text(encoding="utf-8"))
            self.assertTrue(eq["passed"])
            self.assertEqual(eq["comparisons"][0]["id"], "rsa_matrix")
            self.assertAlmostEqual(eq["comparisons"][0]["max_abs_diff"], 0.0, places=10)
            self.assertIsNotNone(replay.final_review_payload)
            assert replay.final_review_payload is not None
            self.assertIn("structured_results", replay.final_review_payload)
            self.assertIn("replay_equivalence", replay.final_review_payload)

            ver = json.loads((out_dir / "verification.done.json").read_text(encoding="utf-8"))
            with (out_dir / ver["directory"] / "results.csv").open(encoding="utf-8") as fh:
                rows = {r["metric"]: float(r["value"]) for r in csv.DictReader(fh)}
            self.assertGreater(rows["rsa_mantel_r"], 0.9)
            report = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("rsa_matrix", report)
            self.assertIn("results/rsa_matrix.npz", report)

    def test_functional_connectivity_full_cli_with_fc_tensor_and_replay_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            allow_root = base / "inputs"
            fc_dir = allow_root / "fc_study"
            fc_dir.mkdir(parents=True)

            # 6 subjects x 6 nodes (3 DMN, 3 Visual) x 40 time points with strong within-network synchrony
            rng = np.random.default_rng(7)
            ts = np.zeros((6, 6, 40), dtype=np.float64)
            for s in range(6):
                sig_dmn = rng.standard_normal(40)
                sig_vis = rng.standard_normal(40)
                for n_idx in range(3):
                    ts[s, n_idx] = sig_dmn + 0.2 * rng.standard_normal(40)
                for n_idx in range(3, 6):
                    ts[s, n_idx] = sig_vis + 0.2 * rng.standard_normal(40)
            np.savez(
                fc_dir / "timeseries.npz",
                timeseries=ts,
                subject_id=np.array([f"sub-{i+1:02d}" for i in range(6)]),
            )
            (fc_dir / "connectivity_manifest.json").write_text(
                json.dumps({
                    "resources": {
                        "timeseries.npz": {
                            "modality": "connectivity",
                            "axes": ["subject", "node", "time"],
                            "unit": "z_score",
                        }
                    }
                }),
                encoding="utf-8",
            )
            with (fc_dir / "nodes.tsv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["node_id", "region", "network"], delimiter="\t")
                w.writeheader()
                for i in range(6):
                    w.writerow({"node_id": f"n{i}", "region": f"R{i}", "network": "DMN" if i < 3 else "VIS"})

            plan = {
                "plan_version": 2,
                "experimental_units": {"inference": "subject", "observation": "node_pair"},
                "design": {"type": "within_subject", "conditions": ["within_network", "between_network"]},
                "conditions": ["within_network", "between_network"],
                "resources": [
                    {"id": "timeseries", "asset": "fc_study", "path": "timeseries.npz", "modality": "connectivity"},
                    {"id": "nodes", "asset": "fc_study", "path": "nodes.tsv", "modality": "connectivity"},
                ],
                "observations": [{"id": "node_ts", "resource": "timeseries", "measure": "bold_z"}],
                "preprocessing": ["Compute symmetric Pearson functional connectivity matrix per subject."],
                "analyses": [{
                    "id": "fc_network_contrast",
                    "method": "functional_connectivity_network_contrast",
                    "inputs": ["timeseries", "nodes"],
                    "outputs": ["connectivity_matrix", "connectivity_summary"],
                    "derives": ["connectivity_summary"],
                }],
                "claims": [{
                    "id": "C1_fc",
                    "source": "FC Paper Section 3",
                    "prediction": "Within-network functional connectivity exceeds between-network connectivity.",
                    "primary_metric": "within_vs_between_fc_diff",
                    "control_metrics": [],
                    "requires": ["connectivity_matrix", "subject_identity", "connectivity_summary"],
                    "evidence": ["connectivity_matrix", "within_vs_between_fc_diff"],
                }],
                "statistics": [{"test": "paired_t", "n": 6, "alternative": "greater", "alpha": 0.05, "family_size": 1}],
                "checks": ["fc_matrix_symmetry_verified"],
                "result_specs": [{
                    "id": "connectivity_matrix",
                    "claim_id": "C1_fc",
                    "artifact": "results/connectivity_matrix.npz",
                    "kind": "matrix",
                    "format": "npz",
                    "axes": ["subject", "node", "node"],
                    "unit": "correlation",
                    "equivalence_rule": {"method": "max_abs_diff", "atol": 1e-6},
                }],
                "execution_policy": {
                    "check_sampling": {
                        "strategy": "subsample_nodes",
                        "preserve": ["symmetry", "grouping"],
                        "defer_confirmatory_stats": True,
                        "smoke_n": 4,
                    }
                },
                "data_access": {"fc_study": ["timeseries.npz", "connectivity_manifest.json", "nodes.tsv"]},
                "require_figures": False,
            }
            worker_files = {
                "reproduce.sh": "#!/bin/bash\nset -euo pipefail\npython fc_run.py \"${1:-check}\"\n",
                "fc_run.py": textwrap.dedent(
                    """\
                    from __future__ import annotations
                    import csv, sys
                    from pathlib import Path
                    import numpy as np
                    import primitives

                    def main() -> int:
                        mode = sys.argv[1] if len(sys.argv) > 1 else "check"
                        out = Path("/out")
                        out.mkdir(parents=True, exist_ok=True)
                        ts = np.asarray(primitives.load_input_npz("fc_study", "timeseries.npz")["timeseries"], dtype=np.float64)
                        nodes = primitives.load_input_table("fc_study", "nodes.tsv")["rows"]
                        nets = [r["network"] for r in nodes]

                        if mode == "check":
                            keep = [0, 1, 3, 4]
                            ts = ts[:, keep, :]
                            nets = [nets[i] for i in keep]

                        n_subj, n_nodes, _ = ts.shape
                        fc = np.zeros((n_subj, n_nodes, n_nodes), dtype=np.float64)
                        within_vals, between_vals = [], []
                        for s in range(n_subj):
                            mat = np.corrcoef(ts[s])
                            fc[s] = mat
                            w_s, b_s = [], []
                            for i in range(n_nodes):
                                for j in range(i + 1, n_nodes):
                                    (w_s if nets[i] == nets[j] else b_s).append(float(mat[i, j]))
                            within_vals.append(float(np.mean(w_s)))
                            between_vals.append(float(np.mean(b_s)))

                        sym_ok = bool(all(np.allclose(fc[s], fc[s].T, atol=1e-10) for s in range(n_subj)))
                        primitives.record_analysis_check("fc_matrix_symmetry_verified", sym_ok)

                        if mode == "check":
                            primitives.record_deferred_statistic(
                                "paired_t", planned_n=6, smoke_n=4, strategy="subsample_nodes",
                                reason="check_mode_subsampled_nodes",
                            )
                            diff = float(np.mean(np.asarray(within_vals) - np.asarray(between_vals)))
                        else:
                            stat = primitives.paired_inference(within_vals, between_vals, alternative="greater", alpha=0.05)
                            diff = float(stat["effect"])

                        primitives.save_structured_result(
                            "connectivity_matrix",
                            {"fc": fc},
                            claim_id="C1_fc",
                            kind="matrix",
                            axes=["subject", "node", "node"],
                            unit="correlation",
                            uncertainty={"kind": "se", "value": float(np.std(np.asarray(within_vals) - np.asarray(between_vals), ddof=1) / np.sqrt(n_subj))},
                            equivalence_rule={"method": "max_abs_diff", "atol": 1e-6},
                        )

                        fname = "smoke.csv" if mode == "check" else "results.csv"
                        with (out / fname).open("w", encoding="utf-8", newline="") as fh:
                            w = csv.DictWriter(fh, fieldnames=["claim_id", "metric", "value"])
                            w.writeheader()
                            w.writerow({"claim_id": "C1_fc", "metric": "within_vs_between_fc_diff", "value": f"{diff:.6f}"})
                        return 0

                    if __name__ == "__main__":
                        raise SystemExit(main())
                    """
                ),
            }

            out_dir, _ = self._run_cli_paradigm(
                base=base,
                allow_root=allow_root,
                paper_text="# Resting-State Functional Connectivity Network Modularity\nWithin-network FC > Between-network FC.\n",
                asset_args=[f"fc_study={fc_dir}"],
                plan_v2=plan,
                worker_files=worker_files,
                task_id="final_fc",
                summary_text="Within-network functional connectivity reliably exceeded between-network connectivity.",
            )
            ctx = json.loads((out_dir / "execution" / "experiment_context.json").read_text(encoding="utf-8"))
            self.assertIn("prompts/methods/connectivity.md", [c["path"] for c in ctx["prompt_components"]["worker"]["components"]])
            eq = json.loads((out_dir / "execution" / "replay_equivalence.json").read_text(encoding="utf-8"))
            self.assertTrue(eq["passed"])
            ver = json.loads((out_dir / "verification.done.json").read_text(encoding="utf-8"))
            with (out_dir / ver["directory"] / "results.csv").open(encoding="utf-8") as fh:
                rows = {r["metric"]: float(r["value"]) for r in csv.DictReader(fh)}
            self.assertGreater(rows["within_vs_between_fc_diff"], 0.4)
            self.assertIn("connectivity_matrix", (out_dir / "report.md").read_text(encoding="utf-8"))

    def test_computational_cognitive_model_recovery_full_cli_and_replay_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            allow_root = base / "inputs"
            allow_root.mkdir(parents=True)

            plan = {
                "plan_version": 2,
                "experimental_units": {"inference": "model_run", "observation": "simulated_trial"},
                "design": {"type": "simulation", "conditions": ["reward_learning"]},
                "conditions": ["reward_learning"],
                "resources": [],
                "observations": [{
                    "id": "rl_choices",
                    "measure": "binary_choice",
                    "extensions": {"parameter_space": {"alpha": [0.15, 0.85], "beta": 4.0}},
                }],
                "preprocessing": ["Simulate deterministic Rescorla-Wagner trajectories from locked seed."],
                "analyses": [{
                    "id": "rl_param_recovery",
                    "method": "mle_parameter_recovery",
                    "inputs": [],
                    "outputs": ["model_parameters", "param_recovery_r"],
                    "derives": ["simulation_output"],
                }],
                "claims": [{
                    "id": "C1_model",
                    "source": "Computational Modeling Section 4",
                    "prediction": "Maximum-likelihood fitting accurately recovers Rescorla-Wagner learning rates.",
                    "primary_metric": "param_recovery_r",
                    "control_metrics": ["mean_abs_alpha_error"],
                    "requires": ["simulation_model", "simulation_output"],
                    "evidence": ["model_parameters", "param_recovery_r"],
                }],
                "statistics": [{"test": "paired_t", "n": 6, "alternative": "greater", "alpha": 0.05, "family_size": 1}],
                "checks": ["parameter_bounds_and_recovery_verified"],
                "result_specs": [{
                    "id": "model_parameters",
                    "claim_id": "C1_model",
                    "artifact": "results/model_parameters.csv",
                    "kind": "parameters",
                    "format": "csv",
                    "axes": ["run_id", "true_alpha", "recovered_alpha", "abs_error"],
                    "unit": "parameter_value",
                    "equivalence_rule": {"method": "allclose", "atol": 1e-5, "rtol": 1e-4},
                }],
                "execution_policy": {
                    "check_sampling": {
                        "strategy": "subsample_iterations",
                        "preserve": ["pairing"],
                        "defer_confirmatory_stats": True,
                        "smoke_n": 3,
                    }
                },
                "seeds": {"recovery": 42},
                "data_access": {},
                "require_figures": False,
            }
            worker_files = {
                "reproduce.sh": "#!/bin/bash\nset -euo pipefail\npython model_run.py \"${1:-check}\"\n",
                "model_run.py": textwrap.dedent(
                    """\
                    from __future__ import annotations
                    import csv, sys
                    from pathlib import Path
                    import numpy as np
                    import primitives

                    def simulate_and_fit(true_alpha: float, n_trials: int, seed: int, n_grid: int) -> float:
                        rng = np.random.default_rng(seed)
                        beta = 4.0
                        q = np.array([0.5, 0.5], dtype=np.float64)
                        choices = np.zeros(n_trials, dtype=np.int64)
                        rewards = np.zeros(n_trials, dtype=np.float64)
                        probs = np.array([0.8, 0.2])
                        for t in range(n_trials):
                            if t == n_trials // 2:
                                probs = np.array([0.2, 0.8])
                            p1 = 1.0 / (1.0 + np.exp(-beta * (q[1] - q[0])))
                            c = 1 if rng.random() < p1 else 0
                            r = 1.0 if rng.random() < probs[c] else 0.0
                            q[c] += true_alpha * (r - q[c])
                            choices[t] = c
                            rewards[t] = r

                        grid = np.linspace(0.05, 0.95, n_grid)
                        best_a, best_ll = float(grid[0]), -1e18
                        for a in grid:
                            qg = np.array([0.5, 0.5], dtype=np.float64)
                            ll = 0.0
                            for t in range(n_trials):
                                p1 = 1.0 / (1.0 + np.exp(-beta * (qg[1] - qg[0])))
                                pc = p1 if choices[t] == 1 else (1.0 - p1)
                                ll += float(np.log(max(pc, 1e-12)))
                                qg[choices[t]] += a * (rewards[t] - qg[choices[t]])
                            if ll > best_ll:
                                best_ll, best_a = ll, float(a)
                        return best_a

                    def main() -> int:
                        mode = sys.argv[1] if len(sys.argv) > 1 else "check"
                        out = Path("/out")
                        out.mkdir(parents=True, exist_ok=True)
                        true_alphas = [0.15, 0.30, 0.45, 0.60, 0.75, 0.85]
                        if mode == "check":
                            n_trials, n_grid = 80, 19
                        else:
                            n_trials, n_grid = 240, 91

                        rows = []
                        rec_alphas = []
                        abs_errs = []
                        for idx, ta in enumerate(true_alphas):
                            ra_est = simulate_and_fit(ta, n_trials=n_trials, seed=42 + idx, n_grid=n_grid)
                            err = abs(ra_est - ta)
                            rec_alphas.append(ra_est)
                            abs_errs.append(err)
                            rows.append({
                                "run_id": f"run_{idx+1}",
                                "true_alpha": f"{ta:.6f}",
                                "recovered_alpha": f"{ra_est:.6f}",
                                "abs_error": f"{err:.6f}",
                            })

                        bounds_ok = all(0.0 < a < 1.0 for a in rec_alphas)
                        primitives.record_analysis_check("parameter_bounds_and_recovery_verified", bounds_ok)

                        rec_r = float(np.corrcoef(true_alphas, rec_alphas)[0, 1])
                        if mode == "check":
                            primitives.record_deferred_statistic(
                                "paired_t", planned_n=6, smoke_n=3, strategy="subsample_iterations",
                                reason="check_mode_reduced_iterations",
                            )
                        else:
                            # Test that recovered alphas are significantly closer to true values than chance error 0.35
                            primitives.paired_inference(
                                np.full(6, 0.35, dtype=np.float64),
                                np.asarray(abs_errs, dtype=np.float64),
                                alternative="greater",
                                alpha=0.05,
                            )

                        primitives.save_structured_result(
                            "model_parameters",
                            rows,
                            claim_id="C1_model",
                            kind="parameters",
                            axes=["run_id", "true_alpha", "recovered_alpha", "abs_error"],
                            unit="parameter_value",
                            uncertainty={"kind": "sd", "value": float(np.std(abs_errs, ddof=1))},
                            equivalence_rule={"method": "allclose", "atol": 1e-5, "rtol": 1e-4},
                        )

                        fname = "smoke.csv" if mode == "check" else "results.csv"
                        with (out / fname).open("w", encoding="utf-8", newline="") as fh:
                            w = csv.DictWriter(fh, fieldnames=["claim_id", "metric", "value"])
                            w.writeheader()
                            w.writerow({"claim_id": "C1_model", "metric": "param_recovery_r", "value": f"{rec_r:.6f}"})
                            w.writerow({"claim_id": "C1_model", "metric": "mean_abs_alpha_error", "value": f"{float(np.mean(abs_errs)):.6f}"})
                        return 0

                    if __name__ == "__main__":
                        raise SystemExit(main())
                    """
                ),
            }

            out_dir, _ = self._run_cli_paradigm(
                base=base,
                allow_root=allow_root,
                paper_text="# Rescorla-Wagner Reinforcement Learning Parameter Recovery\nMLE recovers learning rate alpha.\n",
                asset_args=[],
                plan_v2=plan,
                worker_files=worker_files,
                task_id="final_model",
                summary_text="Maximum-likelihood fitting recovered Rescorla-Wagner learning rates accurately across all runs.",
            )
            ctx = json.loads((out_dir / "execution" / "experiment_context.json").read_text(encoding="utf-8"))
            self.assertIn("prompts/methods/computational_modeling.md", [c["path"] for c in ctx["prompt_components"]["planner"]["components"]])
            eq = json.loads((out_dir / "execution" / "replay_equivalence.json").read_text(encoding="utf-8"))
            self.assertTrue(eq["passed"])
            ver = json.loads((out_dir / "verification.done.json").read_text(encoding="utf-8"))
            with (out_dir / ver["directory"] / "results.csv").open(encoding="utf-8") as fh:
                rows = {r["metric"]: float(r["value"]) for r in csv.DictReader(fh)}
            self.assertGreater(rows["param_recovery_r"], 0.90)
            self.assertIn("model_parameters", (out_dir / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
