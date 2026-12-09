"""Batch 3b (T05-F) tests: compute performance profiling, numerical equivalence gate, and 5-paradigm benchmark."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from beads_host import open_host_beads
from host_execution import HostExecutionEngine
from performance_profiler import (
    NumericalEquivalenceError,
    assert_numerical_equivalence,
    capture_optimization_baseline,
    evaluate_performance_bottlenecks,
    load_performance_profile,
    record_stage_performance,
    verify_numerical_equivalence,
    verify_stage_optimization_equivalence,
)
from repo_contract import lock_repo_contract
from reproduce_agent import Reproduction
from stage_validation import validate_and_test_staged_tree
from staged_execution import execute_stages
from task_staging import create_task_lease, file_map


def _tool_call(call_id: str, name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        ],
    }


def _make_run(root: Path, *, turns: int = 30, worker_turns: int = 12, gpu: bool = False) -> Reproduction:
    run = Reproduction.__new__(Reproduction)
    run.root = root
    run.work = root / "execution"
    run.code = root / "candidate"
    run.work.mkdir(exist_ok=True)
    run.code.mkdir(exist_ok=True)
    run.assets = {}
    run.inputs = {}
    run.spec = ""
    run.execution_mode = "staged"
    run.staged_coder = "deepseek"
    run.staged_scheduler = "kimi"
    run.worker_turns = worker_turns
    run.retry_count = 0
    run.last_out_dir = None
    run.final_checklist = "Audit cross-paradigm pipeline evidence."
    run.args = SimpleNamespace(gpu=gpu, turns=turns, seconds=180, context_bytes=120_000)
    run.kimi = SimpleNamespace(hostname="kimi.test", model="kimi-k2.5")
    run.reviewer = SimpleNamespace(hostname="deepseek.test", model="deepseek-reasoner")
    return run


def _is_review_call(messages: list[dict]) -> bool:
    return (
        len(messages) == 2
        and messages[0].get("role") == "system"
        and "Reviewer identity:" in messages[0].get("content", "")
    )


def _auto_pass_review(client, messages: list[dict]) -> dict:
    packet = json.loads(messages[-1]["content"])
    return {
        "verdict": "PASS",
        "grade": "fully",
        "summary": "Verified stage patch.",
        "reviewer_host": client.hostname,
        "reviewer_model": client.model,
        "bound_hashes": packet["bound_hashes"],
    }


class T05PerfAndCrossParadigmTests(unittest.TestCase):
    def test_stage_performance_profiling_check_full_cache_and_clean_verify(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "fc_asset"
            data_dir.mkdir(parents=True)
            (data_dir / "nodes.csv").write_text("node_id,region\nn1,V1\nn2,FFA\n", encoding="utf-8")
            np.savez(data_dir / "fc_mats.npz", mats=np.eye(2, dtype=np.float64))

            run = _make_run(root, turns=30, worker_turns=12, gpu=True)
            run.assets = {"conn": data_dir}
            plan = {
                "claims": [{"id": "c_fc", "primary_metric": "fc_mean", "control_metrics": []}],
                "response_source": "none",
                "protocol": "rest",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {"conn": ["nodes.csv", "fc_mats.npz"]},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={"conn": data_dir}, plan=plan)

            calls = {"prep_fc": 0, "final_eval": 0}

            def container(code, output, shards, mode, *, read_only, stage_outputs=None):
                output.mkdir(parents=True, exist_ok=True)
                if (code / "analysis.py").is_file():
                    calls["final_eval"] += 1
                    existing = (
                        json.loads((out_g := output / "guards.json").read_text(encoding="utf-8"))
                        if (output / "guards.json").exists()
                        else {}
                    )
                    existing["called"] = list(existing.get("called", [])) + ["paired_inference"]
                    existing.setdefault("protocols_used", [])
                    existing.setdefault("events", {})
                    out_g.write_text(json.dumps(existing), encoding="utf-8")
                    (output / "subj.csv").write_text("subject_id,val\ns1,0.5\n", encoding="utf-8")
                    (output / ("smoke.csv" if mode == "check" else "results.csv")).write_text(
                        "claim_id,metric,value\nc_fc,fc_mean,0.5\n",
                        encoding="utf-8",
                    )
                else:
                    calls["prep_fc"] += 1
                    (output / "guards.json").write_text(
                        json.dumps({"called": ["load_fc"], "protocols_used": [], "events": {}}),
                        encoding="utf-8",
                    )
                    np.savez(output / "fc.npz", fc=np.ones((2, 2, 2), dtype=np.float64))
                return {"exit_code": 0}

            coord_step = {"n": 0}

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                if client is run.reviewer and len(messages) == 2 and "frozen_source" in messages[-1].get("content", ""):
                    return {
                        "role": "assistant",
                        "content": json.dumps({
                            "verdict": "PASS",
                            "grade": "fully",
                            "summary": "Verified cleanly.",
                            "claims": [{"claim_id": "c_fc", "grade": "fully"}],
                        }),
                    }
                if client is run.kimi:
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    if n == 0:
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Two-stage FC profiling test",
                            "tasks": [
                                {
                                    "id": "prep_fc",
                                    "kind": "artifact_stage",
                                    "title": "Prep FC",
                                    "depends_on": [],
                                    "owned_files": ["stages/prep_fc/reproduce.sh", "stages/prep_fc/run.py"],
                                },
                                {
                                    "id": "final_eval",
                                    "kind": "final_pipeline",
                                    "title": "Final FC eval",
                                    "depends_on": ["prep_fc"],
                                    "owned_files": ["reproduce.sh", "analysis.py"],
                                },
                            ],
                        })
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "prep_fc", "brief": "Prep FC"})
                    if n == 2:
                        return _tool_call("c2", "dispatch_coder", {"task_id": "final_eval", "brief": "Eval FC"})
                    if n == 3:
                        return _tool_call("c3", "run_full_pipeline", {})
                    return _tool_call("c4", "finish_execution", {"summary": "Done"})

                user_txt = messages[-1].get("content", "")
                if "prep_fc" in user_txt:
                    return {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "p0", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "stages/prep_fc/reproduce.sh", "content": "true\n"})}},
                            {"id": "p1", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "stages/prep_fc/run.py", "content": "X = 1\n"})}},
                            {"id": "p2", "type": "function", "function": {"name": "submit_stage_patch", "arguments": "{}"}},
                        ],
                    }
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "f0", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"})}},
                        {"id": "f1", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "analysis.py", "content": "Y = 2\n"})}},
                        {"id": "f2", "type": "function", "function": {"name": "submit_stage_patch", "arguments": "{}"}},
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)

            # Second full run hits cache for `prep_fc`!
            second_out = root / "full_out_2"
            second_shards = root / "full_shards_2"
            second_out.mkdir()
            second_shards.mkdir()
            res2 = run.run_pipeline(run.code, second_out, second_shards, "full", clean=False)
            self.assertEqual(res2["exit_code"], 0)
            self.assertEqual(calls["prep_fc"], 2)  # check + first full; second full was a cache hit!

            # Independent clean_verify must NOT hit cache.
            run.clean_verify(plan, {"tests": []})
            self.assertEqual(calls["prep_fc"], 3)

            prof = load_performance_profile(root)
            prep = prof["tasks"]["prep_fc"]
            fin = prof["tasks"]["final_eval"]
            # check (1 miss) + full1 (1 miss) + full2 (1 hit) + clean_verify (1 miss) = 4 executions
            self.assertEqual(prep["execution_count"], 4)
            self.assertEqual(prep["cache_hits"], 1)
            self.assertEqual(prep["cache_misses"], 3)
            self.assertEqual(prep["cache_hit_ratio"], 0.25)
            self.assertGreater(prep["last_output_bytes"], 0)
            self.assertTrue(prep["gpu_used"])

            # final_eval: check (1) + full1 (1) + full2 (1) + clean_verify (1) = 4
            self.assertEqual(fin["execution_count"], 4)
            self.assertGreaterEqual(len(fin["history"]), 4)

            # Verify validate_and_test_staged_tree report includes execution.performance directly.
            lease_files = sorted((root / "execution" / "leases").glob("*.test_report.json"))
            self.assertTrue(lease_files)
            rep_doc = json.loads(lease_files[0].read_text(encoding="utf-8"))
            self.assertIn("performance", rep_doc["execution"])
            self.assertGreater(rep_doc["execution"]["performance"]["output_bytes"], 0)

            # HostExecutionEngine snapshot surfaces performance_summary.
            engine = HostExecutionEngine(run, open_host_beads(root), plan, {"milestones": [], "notes": []})
            snap = engine.snapshot()
            self.assertIn("performance_summary", snap)
            self.assertIn("prep_fc", snap["performance_summary"]["tasks"])

            # invalidate_task(capture_baseline=True) snapshots frozen output before invalidating,
            # and HostExecutionEngine.verify_optimization_equivalence validates an equivalent candidate.
            inv_res = engine.apply(
                "invalidate_task",
                {"task_id": "prep_fc", "reason": "vectorize prep", "capture_baseline": True},
            )
            self.assertIn("optimization_baseline", inv_res)
            self.assertEqual(inv_res["optimization_baseline"]["task_id"], "prep_fc")
            opt_dir = root / "opt_prep_out"
            opt_dir.mkdir()
            np.savez(opt_dir / "fc.npz", fc=np.ones((2, 2, 2), dtype=np.float64) + 1e-8)
            eq_rep = engine.verify_optimization_equivalence("prep_fc", opt_dir)
            self.assertTrue(eq_rep["equivalent"], msg=eq_rep)

    def test_bottleneck_detection_advisory_thresholds_and_real_subprocess_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "candidate").mkdir()
            (root / "candidate" / "reproduce.sh").write_text("echo ok\n", encoding="utf-8")
            (root / "execution").mkdir()
            plan = {
                "claims": [{"id": "c1", "primary_metric": "m1", "control_metrics": []}],
                "response_source": "none",
                "protocol": "rest",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)

            # Simulate real stage_validation check recording via validate_and_test_staged_tree with dummy runner.
            lease = create_task_lease(root, task_id="final_eval", write_set=["reproduce.sh"], read_set=[])
            (lease.staging_dir / "reproduce.sh").write_text("echo hi\n", encoding="utf-8")
            staged_files = file_map(lease.staging_dir)
            from repo_contract import canonical_sha256

            def ok_runner(code_dir, out_dir, shards_dir, mode, **_kw):
                (out_dir / "guards.json").write_text(
                    json.dumps({"called": [], "protocols_used": [], "events": {}}),
                    encoding="utf-8",
                )
                (out_dir / "smoke.csv").write_text("claim_id,metric,value\nc1,m1,1.0\n", encoding="utf-8")
                return {"exit_code": 0, "log": "check.log", "tail": ""}

            val = validate_and_test_staged_tree(
                run_root=root,
                staging_dir=lease.staging_dir,
                candidate_dir=lease.candidate_dir,
                lease_id=lease.lease_id,
                task_id="final_eval",
                base_tree_hash=lease.base_tree_hash,
                staged_tree_hash=canonical_sha256(staged_files),
                diff_sha256=canonical_sha256({"diff": ""}),
                contract_hash=lease.contract_hash,
                contract_hashes={},
                plan=plan,
                assets={},
                container_runner=ok_runner,
                write_report=True,
            )
            rep_doc = json.loads(Path(val["report_path"]).read_text(encoding="utf-8"))
            self.assertIn("performance", rep_doc["execution"])

            # Inject repeated slow full execution + fast baseline stage to trigger all advisory thresholds.
            for _ in range(3):
                record_stage_performance(
                    root,
                    "slow_stage",
                    mode="full",
                    wall_seconds=350.0,
                    max_rss_mb=20480.0,
                    cache_hit=False,
                    input_bytes=1024,
                    output_bytes=2048,
                )
            record_stage_performance(
                root,
                "slow_stage",
                mode="check",
                wall_seconds=75.0,
                cache_hit=False,
            )

            summary = evaluate_performance_bottlenecks(root)
            self.assertGreaterEqual(summary["bottleneck_count"], 1)
            by_tid = {b["task_id"]: b for b in summary["bottlenecks"]}
            self.assertIn("slow_stage", by_tid)
            joined = " ".join(by_tid["slow_stage"]["triggers"])
            self.assertIn("full_stage_wall", joined)
            self.assertIn("check_stage_wall", joined)
            self.assertIn("stage_wall_share", joined)
            self.assertIn("repeat_recompute", joined)
            self.assertIn("max_rss_mb", joined)

    def test_numerical_equivalence_within_tolerance_and_baseline_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_out = root / "base_out"
            opt_out = root / "opt_out"
            base_out.mkdir()
            opt_out.mkdir()

            (base_out / "guards.json").write_text(json.dumps({"ts": 1}), encoding="utf-8")
            (opt_out / "guards.json").write_text(json.dumps({"ts": 9999}), encoding="utf-8")  # ignored!

            (base_out / "scores.csv").write_text("subject,roi,r\ns1,V1,0.51234567\ns2,V2,0.40000000\n", encoding="utf-8")
            (opt_out / "scores.csv").write_text("subject,roi,r\ns1,V1,0.51234570\ns2,V2,0.40000005\n", encoding="utf-8")

            np.savez(
                base_out / "weights.npz",
                w=np.array([[1.0, -2.0], [3.5, 0.25]], dtype=np.float64),
                idx=np.array([0, 1], dtype=np.int64),
                tags=np.array(["a", "b"]),
            )
            np.savez(
                opt_out / "weights.npz",
                w=np.array([[1.0 + 1e-7, -2.0], [3.5 - 2e-7, 0.25]], dtype=np.float64),
                idx=np.array([0, 1], dtype=np.int64),
                tags=np.array(["a", "b"]),
            )
            (base_out / "meta.json").write_text(
                json.dumps({"ok": True, "n": 2, "mean": 0.456, "rois": ["V1", "V2"]}),
                encoding="utf-8",
            )
            (opt_out / "meta.json").write_text(
                json.dumps({"ok": True, "n": 2, "mean": 0.4560001, "rois": ["V1", "V2"]}),
                encoding="utf-8",
            )
            (base_out / "notes.txt").write_text("exact bytes\n", encoding="utf-8")
            (opt_out / "notes.txt").write_text("exact bytes\n", encoding="utf-8")

            manifest = capture_optimization_baseline(root, "sens_ctrl", base_out, mode="full")
            self.assertEqual(sorted(manifest["files"].keys()), ["meta.json", "notes.txt", "scores.csv", "weights.npz"])

            rep = verify_stage_optimization_equivalence(root, "sens_ctrl", opt_out)
            self.assertTrue(rep["equivalent"], msg=rep)
            self.assertEqual(rep["files_compared"], 4)
            self.assertLess(rep["max_abs_diff"], 1e-5)
            self.assertTrue((root / rep["report_path"]).is_file())

            prof = load_performance_profile(root)
            self.assertTrue(prof["tasks"]["sens_ctrl"]["last_equivalence_check"]["equivalent"])

    def test_numerical_equivalence_fail_closed_rejections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_out = root / "base"
            cand_out = root / "cand"
            base_out.mkdir()
            cand_out.mkdir()

            def reset_pair():
                for d in (base_out, cand_out):
                    for child in list(d.iterdir()):
                        if child.is_symlink() or child.is_file():
                            child.unlink()
                (base_out / "tab.csv").write_text("id,val\na,1.0\nb,2.0\n", encoding="utf-8")
                (cand_out / "tab.csv").write_text("id,val\na,1.0\nb,2.0\n", encoding="utf-8")
                np.savez(base_out / "arr.npz", x=np.array([1.0, 2.0]), ids=np.array([1, 2]))
                np.savez(cand_out / "arr.npz", x=np.array([1.0, 2.0]), ids=np.array([1, 2]))
                (base_out / "meta.json").write_text(json.dumps({"flag": True, "score": 0.5}), encoding="utf-8")
                (cand_out / "meta.json").write_text(json.dumps({"flag": True, "score": 0.5}), encoding="utf-8")

            mutations = [
                ("csv_float_drift", lambda: (cand_out / "tab.csv").write_text("id,val\na,1.0\nb,2.05\n", encoding="utf-8")),
                ("csv_string_mismatch", lambda: (cand_out / "tab.csv").write_text("id,val\na,1.0\nc,2.0\n", encoding="utf-8")),
                ("csv_nan_injection", lambda: (cand_out / "tab.csv").write_text("id,val\na,1.0\nb,nan\n", encoding="utf-8")),
                ("csv_row_count", lambda: (cand_out / "tab.csv").write_text("id,val\na,1.0\n", encoding="utf-8")),
                ("npz_float_drift", lambda: np.savez(cand_out / "arr.npz", x=np.array([1.0, 2.1]), ids=np.array([1, 2]))),
                ("npz_nan", lambda: np.savez(cand_out / "arr.npz", x=np.array([1.0, np.nan]), ids=np.array([1, 2]))),
                ("npz_shape", lambda: np.savez(cand_out / "arr.npz", x=np.array([[1.0, 2.0]]), ids=np.array([1, 2]))),
                ("npz_key_missing", lambda: np.savez(cand_out / "arr.npz", x=np.array([1.0, 2.0]))),
                ("json_bool_vs_int", lambda: (cand_out / "meta.json").write_text(json.dumps({"flag": 1, "score": 0.5}), encoding="utf-8")),
                ("json_float_drift", lambda: (cand_out / "meta.json").write_text(json.dumps({"flag": True, "score": 0.9}), encoding="utf-8")),
                ("missing_file", lambda: (cand_out / "meta.json").unlink()),
                ("extra_file", lambda: (cand_out / "extra.txt").write_text("hi\n", encoding="utf-8")),
            ]
            for label, mutate in mutations:
                with self.subTest(case=label):
                    reset_pair()
                    mutate()
                    rep = verify_numerical_equivalence(base_out, cand_out)
                    self.assertFalse(rep["equivalent"], msg=f"{label} should have failed equivalence")
                    with self.assertRaises(NumericalEquivalenceError) as ctx:
                        assert_numerical_equivalence(base_out, cand_out)
                    self.assertEqual(ctx.exception.error_code, "NUMERICAL_EQUIVALENCE_FAILED")

            # Symlink escape inside candidate directory must raise EQUIVALENCE_SECURITY_ERROR.
            reset_pair()
            secret = root / "secret.txt"
            secret.write_text("secret", encoding="utf-8")
            os.symlink(secret, cand_out / "leak.txt")
            with self.assertRaises(NumericalEquivalenceError) as ctx:
                verify_numerical_equivalence(base_out, cand_out)
            self.assertEqual(ctx.exception.error_code, "EQUIVALENCE_SECURITY_ERROR")

    def test_five_paradigm_cross_domain_benchmark(self):
        """Run 5 cognitive neuroscience paradigms end-to-end without modifying host core code."""
        with tempfile.TemporaryDirectory() as base_tmp:
            base = Path(base_tmp)

            paradigms = [
                "encoding_fmri",
                "rsa",
                "behavioral",
                "eeg_meg",
                "connectivity",
            ]
            benchmark_results: dict[str, dict] = {}

            for paradigm in paradigms:
                with self.subTest(paradigm=paradigm):
                    root = base / paradigm
                    root.mkdir(parents=True)
                    run = _make_run(root, turns=40, worker_turns=12)

                    if paradigm == "encoding_fmri":
                        asset_dir = root / "laion_data"
                        (asset_dir / "stimuli").mkdir(parents=True)
                        (asset_dir / "stimuli" / "task-images_metadata.csv").write_text(
                            "image_name,unique_or_shared,n_reps\nim1,shared,3\nim2,unique,1\n",
                            encoding="utf-8",
                        )
                        run.assets = {"stimuli": asset_dir}
                        expected_mod = "fmri_laion"
                        plan = {
                            "claims": [{"id": "c_enc", "primary_metric": "r_pearson", "control_metrics": ["nc_ratio"]}],
                            "response_source": "none",
                            "protocol": "main",
                            "rois": [],
                            "statistics": [],
                            "checks": [],
                            "data_access": {"stimuli": ["stimuli/task-images_metadata.csv"]},
                            "declarative_checks": [
                                {
                                    "id": "enc_split_disjoint",
                                    "stage": "prep_splits",
                                    "rule": "set_disjoint",
                                    "left": {"artifact": "splits.csv", "column": "image_name", "filter": {"column": "split", "equals": "train"}},
                                    "right": {"artifact": "splits.csv", "column": "image_name", "filter": {"column": "split", "equals": "test"}},
                                },
                                {
                                    "id": "enc_cov",
                                    "rule": "sample_coverage",
                                    "target": {"artifact": "roi_scores.csv", "column": "image_name"},
                                    "reference": {"artifact": "@stages/prep_splits/test_images.json", "json_path": "images"},
                                    "mode": "exact",
                                },
                            ],
                        }
                        task_defs = [
                            {
                                "id": "prep_splits",
                                "kind": "artifact_stage",
                                "title": "Prepare encoding splits",
                                "depends_on": [],
                                "owned_files": ["stages/prep_splits/reproduce.sh", "stages/prep_splits/run.py"],
                            },
                            {
                                "id": "final_eval",
                                "kind": "final_pipeline",
                                "title": "Fit ridge encoding",
                                "depends_on": ["prep_splits"],
                                "owned_files": ["reproduce.sh", "analysis.py"],
                            },
                        ]

                        def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                            out.mkdir(parents=True, exist_ok=True)
                            if (code / "analysis.py").is_file():
                                g = json.loads((out / "guards.json").read_text(encoding="utf-8"))
                                g["called"] = list(g.get("called", [])) + ["ridge_fit", "paired_inference"]
                                (out / "guards.json").write_text(json.dumps(g), encoding="utf-8")
                                (out / "roi_scores.csv").write_text("image_name,r_pearson\nim2,0.42\n", encoding="utf-8")
                                fname = "smoke.csv" if mode == "check" else "results.csv"
                                (out / fname).write_text(
                                    "claim_id,metric,value\nc_enc,r_pearson,0.42\nc_enc,nc_ratio,0.85\n",
                                    encoding="utf-8",
                                )
                            else:
                                (out / "guards.json").write_text(
                                    json.dumps({"called": ["load_metadata"], "protocols_used": [], "events": {}}),
                                    encoding="utf-8",
                                )
                                (out / "splits.csv").write_text("image_name,split\nim1,train\nim2,test\n", encoding="utf-8")
                                (out / "test_images.json").write_text(json.dumps({"images": ["im2"]}), encoding="utf-8")
                            return {"exit_code": 0}

                    elif paradigm == "rsa":
                        asset_dir = root / "rsa_data"
                        asset_dir.mkdir(parents=True)
                        (asset_dir / "stimuli.csv").write_text("stim_id,category\ns1,face\ns2,place\ns3,tool\n", encoding="utf-8")
                        np.savez(asset_dir / "brain_rdm.npz", rdm=np.array([[0.0, 0.5, 0.8], [0.5, 0.0, 0.3], [0.8, 0.3, 0.0]]))
                        run.assets = {"rsa": asset_dir}
                        expected_mod = "generic"
                        plan = {
                            "claims": [{"id": "c_rsa", "primary_metric": "rho", "control_metrics": []}],
                            "response_source": "none",
                            "protocol": "rsa",
                            "rois": [],
                            "statistics": [],
                            "checks": [],
                            "data_access": {"rsa": ["stimuli.csv", "brain_rdm.npz"]},
                            "declarative_checks": [
                                {
                                    "id": "rsa_rdm_square",
                                    "rule": "array_contract",
                                    "artifact": "rdms.npz",
                                    "required_keys": ["brain_rdm", "model_rdm"],
                                    "ndim": {"brain_rdm": 2, "model_rdm": 2},
                                    "axis_equal": {"brain_rdm": [0, 1], "model_rdm": [0, 1]},
                                    "finite": True,
                                },
                                {
                                    "id": "rsa_bounds",
                                    "rule": "value_bounds",
                                    "artifact": "rsa_corr.csv",
                                    "columns": ["rho"],
                                    "min_value": -1.0,
                                    "max_value": 1.0,
                                },
                            ],
                        }
                        task_defs = [{
                            "id": "final_eval",
                            "kind": "final_pipeline",
                            "title": "Run RSA Mantel test",
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                        }]

                        def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                            out.mkdir(parents=True, exist_ok=True)
                            (out / "guards.json").write_text(
                                json.dumps({"called": ["mantel_permutation"], "protocols_used": [], "events": {}}),
                                encoding="utf-8",
                            )
                            m = np.array([[0.0, 0.5, 0.8], [0.5, 0.0, 0.3], [0.8, 0.3, 0.0]], dtype=np.float64)
                            np.savez(out / "rdms.npz", brain_rdm=m, model_rdm=m * 0.9)
                            (out / "rsa_corr.csv").write_text("roi,rho,p\nFFA,0.68,0.002\n", encoding="utf-8")
                            fname = "smoke.csv" if mode == "check" else "results.csv"
                            (out / fname).write_text("claim_id,metric,value\nc_rsa,rho,0.68\n", encoding="utf-8")
                            return {"exit_code": 0}

                    elif paradigm == "behavioral":
                        asset_dir = root / "beh_data"
                        asset_dir.mkdir(parents=True)
                        (asset_dir / "trials.csv").write_text(
                            "subject_id,condition,rt_ms,accuracy\n"
                            "sub-01,congruent,410.0,1\n"
                            "sub-01,incongruent,505.0,1\n"
                            "sub-02,congruent,398.0,1\n"
                            "sub-02,incongruent,492.0,0\n",
                            encoding="utf-8",
                        )
                        run.assets = {"behavior": asset_dir}
                        expected_mod = "behavioral"
                        plan = {
                            "claims": [{"id": "c_beh", "primary_metric": "rt_diff_ms", "control_metrics": []}],
                            "response_source": "none",
                            "protocol": "stroop",
                            "rois": [],
                            "statistics": [],
                            "checks": [],
                            "data_access": {"behavior": ["trials.csv"]},
                            "declarative_checks": [
                                {
                                    "id": "beh_complete",
                                    "rule": "group_completeness",
                                    "artifact": "cells.csv",
                                    "group_columns": ["subject_id", "condition"],
                                    "expected_values": {"condition": ["congruent", "incongruent"]},
                                    "require_full_cartesian": True,
                                    "exact_count_per_group": 1,
                                },
                                {
                                    "id": "beh_bounds",
                                    "rule": "value_bounds",
                                    "artifact": "cells.csv",
                                    "columns": ["mean_rt_ms"],
                                    "min_value": 100.0,
                                    "max_value": 3000.0,
                                },
                            ],
                        }
                        task_defs = [{
                            "id": "final_eval",
                            "kind": "final_pipeline",
                            "title": "Run Behavioral stats",
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                        }]

                        def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                            out.mkdir(parents=True, exist_ok=True)
                            (out / "guards.json").write_text(
                                json.dumps({"called": ["paired_inference"], "protocols_used": [], "events": {}}),
                                encoding="utf-8",
                            )
                            (out / "cells.csv").write_text(
                                "subject_id,condition,mean_rt_ms\n"
                                "sub-01,congruent,410.0\nsub-01,incongruent,505.0\n"
                                "sub-02,congruent,398.0\nsub-02,incongruent,492.0\n",
                                encoding="utf-8",
                            )
                            fname = "smoke.csv" if mode == "check" else "results.csv"
                            (out / fname).write_text("claim_id,metric,value\nc_beh,rt_diff_ms,94.5\n", encoding="utf-8")
                            return {"exit_code": 0}

                    elif paradigm == "eeg_meg":
                        asset_dir = root / "eeg_data"
                        asset_dir.mkdir(parents=True)
                        (asset_dir / "eeg_manifest.json").write_text(json.dumps({"sampling_rate_hz": 250.0}), encoding="utf-8")
                        (asset_dir / "channels.tsv").write_text("channel\ttype\nFz\tEEG\nPz\tEEG\n", encoding="utf-8")
                        (asset_dir / "events.tsv").write_text("subject_id\tevent\tsub-01\ttarget\n", encoding="utf-8")
                        np.savez(asset_dir / "epochs.npz", X=np.zeros((4, 2, 10), dtype=np.float32))
                        run.assets = {"eeg": asset_dir}
                        expected_mod = "eeg_meg"
                        plan = {
                            "claims": [{"id": "c_erp", "primary_metric": "p300_uv", "control_metrics": []}],
                            "response_source": "none",
                            "protocol": "oddball",
                            "rois": [],
                            "statistics": [],
                            "checks": [],
                            "data_access": {"eeg": ["eeg_manifest.json", "channels.tsv", "events.tsv", "epochs.npz"]},
                            "declarative_checks": [
                                {
                                    "id": "eeg_erp_shape",
                                    "rule": "array_contract",
                                    "artifact": "erp.npz",
                                    "required_keys": ["erp", "times"],
                                    "ndim": {"erp": 3, "times": 1},
                                    "same_axis_len": [["erp", 2, "times", 0]],
                                    "finite": True,
                                },
                                {
                                    "id": "eeg_epoch_split",
                                    "rule": "set_disjoint",
                                    "left": {"artifact": "epoch_splits.csv", "column": "epoch_id", "filter": {"column": "split", "equals": "train"}},
                                    "right": {"artifact": "epoch_splits.csv", "column": "epoch_id", "filter": {"column": "split", "equals": "test"}},
                                },
                            ],
                        }
                        task_defs = [{
                            "id": "final_eval",
                            "kind": "final_pipeline",
                            "title": "Run ERP decoding",
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                        }]

                        def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                            out.mkdir(parents=True, exist_ok=True)
                            (out / "guards.json").write_text(
                                json.dumps({"called": ["structured_permutation"], "protocols_used": [], "events": {}}),
                                encoding="utf-8",
                            )
                            np.savez(out / "erp.npz", erp=np.ones((2, 2, 10), dtype=np.float32), times=np.linspace(-0.1, 0.5, 10))
                            (out / "epoch_splits.csv").write_text("epoch_id,split\ne1,train\ne2,test\n", encoding="utf-8")
                            fname = "smoke.csv" if mode == "check" else "results.csv"
                            (out / fname).write_text("claim_id,metric,value\nc_erp,p300_uv,3.9\n", encoding="utf-8")
                            return {"exit_code": 0}

                    else:  # connectivity
                        asset_dir = root / "fc_data"
                        asset_dir.mkdir(parents=True)
                        (asset_dir / "nodes.csv").write_text("node_id,region\nn1,V1\nn2,FFA\n", encoding="utf-8")
                        np.savez(asset_dir / "fc_mats.npz", mats=np.eye(2, dtype=np.float64))
                        run.assets = {"conn": asset_dir}
                        expected_mod = "connectivity"
                        plan = {
                            "claims": [{"id": "c_fc", "primary_metric": "fc_mean", "control_metrics": []}],
                            "response_source": "none",
                            "protocol": "rest",
                            "rois": [],
                            "statistics": [],
                            "checks": [],
                            "data_access": {"conn": ["nodes.csv", "fc_mats.npz"]},
                            "declarative_checks": [
                                {
                                    "id": "fc_sym",
                                    "stage": "prep_fc",
                                    "rule": "array_contract",
                                    "artifact": "fc.npz",
                                    "required_keys": ["fc"],
                                    "ndim": {"fc": 3},
                                    "axis_equal": {"fc": [1, 2]},
                                    "finite": True,
                                },
                                {
                                    "id": "fc_subj_cov",
                                    "rule": "sample_coverage",
                                    "target": {"artifact": "subj_fc.csv", "column": "subject_id"},
                                    "reference": {"artifact": "@stages/prep_fc/subjects.json", "json_path": "subjects"},
                                    "mode": "exact",
                                },
                            ],
                        }
                        task_defs = [
                            {
                                "id": "prep_fc",
                                "kind": "artifact_stage",
                                "title": "Compute FC matrices",
                                "depends_on": [],
                                "owned_files": ["stages/prep_fc/reproduce.sh", "stages/prep_fc/run.py"],
                            },
                            {
                                "id": "final_eval",
                                "kind": "final_pipeline",
                                "title": "Network inference",
                                "depends_on": ["prep_fc"],
                                "owned_files": ["reproduce.sh", "analysis.py"],
                            },
                        ]

                        def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                            out.mkdir(parents=True, exist_ok=True)
                            if (code / "analysis.py").is_file():
                                g = json.loads((out / "guards.json").read_text(encoding="utf-8"))
                                g["called"] = list(g.get("called", [])) + ["paired_inference"]
                                (out / "guards.json").write_text(json.dumps(g), encoding="utf-8")
                                (out / "subj_fc.csv").write_text("subject_id,fc\ns1,0.5\ns2,0.6\n", encoding="utf-8")
                                fname = "smoke.csv" if mode == "check" else "results.csv"
                                (out / fname).write_text("claim_id,metric,value\nc_fc,fc_mean,0.55\n", encoding="utf-8")
                            else:
                                (out / "guards.json").write_text(
                                    json.dumps({"called": ["load_fc"], "protocols_used": [], "events": {}}),
                                    encoding="utf-8",
                                )
                                np.savez(out / "fc.npz", fc=np.ones((2, 2, 2), dtype=np.float64))
                                (out / "subjects.json").write_text(json.dumps({"subjects": ["s1", "s2"]}), encoding="utf-8")
                            return {"exit_code": 0}

                    (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
                    lock_repo_contract(root, assets=run.assets, plan=plan)

                    # Wire Coordinator + Worker mock loop cleanly using task_defs for this paradigm.
                    state = {"step": 0, "dispatched": 0}
                    ready_dispatch_order = [t["id"] for t in task_defs]

                    def model(client, messages, **kwargs):
                        if client is run.kimi and _is_review_call(messages):
                            return _auto_pass_review(client, messages)
                        if client is run.reviewer and len(messages) == 2 and "frozen_source" in messages[-1].get("content", ""):
                            return {
                                "role": "assistant",
                                "content": json.dumps({
                                    "verdict": "PASS",
                                    "grade": "fully",
                                    "summary": f"{paradigm} reproduced.",
                                    "claims": [{"claim_id": plan["claims"][0]["id"], "grade": "fully"}],
                                }),
                            }
                        if client is run.kimi:
                            step = state["step"]
                            state["step"] += 1
                            anchor = json.loads(messages[1]["content"].split("\n", 1)[1])
                            if step == 0:
                                self.assertIn(expected_mod, anchor["dataset_capabilities"]["modalities"])
                                return _tool_call("c0", "propose_task_graph", {
                                    "rationale": f"{paradigm} benchmark DAG",
                                    "tasks": task_defs,
                                })
                            idx = state["dispatched"]
                            if idx < len(ready_dispatch_order):
                                tid = ready_dispatch_order[idx]
                                state["dispatched"] += 1
                                return _tool_call(f"cd{idx}", "dispatch_coder", {"task_id": tid, "brief": f"Implement {tid}"})
                            if not anchor.get("execution_done_current"):
                                return _tool_call("c_full", "run_full_pipeline", {})
                            return _tool_call("c_fin", "finish_execution", {"summary": f"{paradigm} finished"})

                        user_txt = messages[-1].get("content", "")
                        if "prep_" in user_txt and any(t["id"].startswith("prep_") for t in task_defs):
                            prep_tid = [t["id"] for t in task_defs if t["id"].startswith("prep_")][0]
                            return {
                                "role": "assistant",
                                "tool_calls": [
                                    {"id": "w0", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": f"stages/{prep_tid}/reproduce.sh", "content": "true\n"})}},
                                    {"id": "w1", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": f"stages/{prep_tid}/run.py", "content": "X = 1\n"})}},
                                    {"id": "w2", "type": "function", "function": {"name": "submit_stage_patch", "arguments": "{}"}},
                                ],
                            }
                        return {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "wf0", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"})}},
                                {"id": "wf1", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "analysis.py", "content": "RES = 1\n"})}},
                                {"id": "wf2", "type": "function", "function": {"name": "submit_stage_patch", "arguments": "{}"}},
                            ],
                        }

                    run.run_container = container
                    run.model = model
                    execute_stages(run, plan)
                    run.clean_verify(plan, {"tests": []})

                    done_doc = json.loads((root / "execution.done.json").read_text(encoding="utf-8"))
                    ver_doc = json.loads((root / "verification.done.json").read_text(encoding="utf-8"))
                    self.assertTrue((root / done_doc["declarative_checks_evidence_path"]).is_file())
                    self.assertTrue((root / ver_doc["declarative_checks_evidence_path"]).is_file())
                    perf = load_performance_profile(root)
                    self.assertIn("final_eval", perf["tasks"])
                    self.assertGreaterEqual(perf["tasks"]["final_eval"]["execution_count"], 3)
                    benchmark_results[paradigm] = {
                        "modality": expected_mod,
                        "tasks": sorted(perf["tasks"].keys()),
                        "decl_evidence": done_doc["declarative_checks_evidence_path"],
                    }

            self.assertEqual(sorted(benchmark_results.keys()), sorted(paradigms))


if __name__ == "__main__":
    unittest.main()
