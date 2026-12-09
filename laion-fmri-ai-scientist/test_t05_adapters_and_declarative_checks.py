"""Batch 3a (T05-D + T05-E) tests: cross-paradigm neuroscience adapters, capability discovery, and declarative verification."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from beads_host import open_host_beads
from capability_catalog import (
    describe_capabilities,
    describe_dataset,
    inspect_artifact,
    inspect_interface,
    inspect_schema,
    render_capability_hint_for_worker,
)
from declarative_checks import (
    DeclarativeCheckError,
    assert_declarative_checks_pass,
    evaluate_declarative_checks,
    validate_declarative_checks_spec,
)
from repo_contract import lock_repo_contract
from reproduce_agent import Reproduction
from stage_validation import evaluate_ready_for_full
from staged_execution import execute_stages, promote
from task_staging import ExecutorToolGateway, create_task_lease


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


def _make_run(root: Path, *, turns: int = 30, worker_turns: int = 12) -> Reproduction:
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
    run.final_checklist = "Audit non-fMRI pipeline evidence."
    run.args = SimpleNamespace(gpu=False, turns=turns, seconds=180, context_bytes=120_000)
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


class T05AdaptersAndDeclarativeChecksTests(unittest.TestCase):
    def test_behavioral_adapter_discovery_security_and_end_to_end_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            beh_dir = root / "behavior_data"
            beh_dir.mkdir(parents=True)
            (beh_dir / "trials.csv").write_text(
                "subject_id,condition,trial_id,rt_ms,accuracy\n"
                "sub-01,congruent,1,420.5,1\n"
                "sub-01,incongruent,2,510.2,1\n"
                "sub-02,congruent,1,405.0,1\n"
                "sub-02,incongruent,2,495.8,0\n",
                encoding="utf-8",
            )
            (beh_dir / "secret_unlisted.csv").write_text("x\n1\n", encoding="utf-8")

            run = _make_run(root)
            run.assets = {"behavior": beh_dir}
            plan = {
                "claims": [{"id": "c_stroop", "primary_metric": "rt_diff_ms", "control_metrics": []}],
                "response_source": "none",
                "protocol": "stroop",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {"behavior": ["trials.csv"]},
                "declarative_checks": [
                    {
                        "id": "beh_schema",
                        "rule": "schema_columns",
                        "artifact": "trial_summary.csv",
                        "required_columns": ["subject_id", "condition", "mean_rt_ms", "accuracy"],
                        "column_types": {"mean_rt_ms": "float", "accuracy": "float"},
                        "non_null_columns": ["subject_id", "condition"],
                        "min_rows": 4,
                    },
                    {
                        "id": "beh_unique_cell",
                        "rule": "no_duplicate_keys",
                        "artifact": "trial_summary.csv",
                        "key_columns": ["subject_id", "condition"],
                    },
                    {
                        "id": "beh_complete_design",
                        "rule": "group_completeness",
                        "artifact": "trial_summary.csv",
                        "group_columns": ["subject_id", "condition"],
                        "expected_values": {"condition": ["congruent", "incongruent"]},
                        "require_full_cartesian": True,
                        "exact_count_per_group": 1,
                    },
                    {
                        "id": "beh_rt_bounds",
                        "rule": "value_bounds",
                        "artifact": "trial_summary.csv",
                        "columns": ["mean_rt_ms"],
                        "min_value": 100.0,
                        "max_value": 3000.0,
                    },
                ],
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={"behavior": beh_dir}, plan=plan)

            # 1) Adapter discovery & non-fMRI worker hint.
            desc = describe_dataset(root, assets={"behavior": beh_dir}, plan=plan)
            self.assertEqual(desc["modalities"], ["behavioral"])
            b_info = desc["datasets"]["behavior"]
            self.assertEqual(b_info["adapter"], "BehavioralAdapter")
            self.assertEqual(b_info["units"]["subjects"], ["sub-01", "sub-02"])
            self.assertEqual(b_info["units"]["conditions"], ["congruent", "incongruent"])
            self.assertEqual(b_info["units"]["rt_columns"], ["rt_ms"])
            self.assertEqual(b_info["units"]["accuracy_columns"], ["accuracy"])

            hint = render_capability_hint_for_worker(root, plan, assets={"behavior": beh_dir})
            self.assertIn("BehavioralAdapter", hint)
            self.assertNotIn("load_noise_ceiling", hint)
            self.assertNotIn("load_nc_values", hint)

            # 2) inspect_schema respects data_access and bans symlinks; inspect_interface + describe_capabilities work.
            sch = inspect_schema(root, "/inputs/behavior/trials.csv", assets={"behavior": beh_dir}, plan=plan)
            self.assertEqual(sch["columns"], ["subject_id", "condition", "trial_id", "rt_ms", "accuracy"])
            with self.assertRaises(PermissionError):
                inspect_schema(root, "/inputs/behavior/secret_unlisted.csv", assets={"behavior": beh_dir}, plan=plan)
            caps = describe_capabilities(root, assets={"behavior": beh_dir}, plan=plan)
            self.assertIn("behavioral", caps["modalities"])
            self.assertIn("group_completeness", caps["declarative_rules"])
            iface = inspect_interface("paired_inference")
            self.assertEqual(iface["symbol"], "paired_inference")
            self.assertIn("paired_inference", iface["signature"])
            with self.assertRaises(KeyError):
                inspect_interface("nonexistent_primitive_xyz")

            # 3) Full Coordinator E2E execution + clean_verify on Behavioral fixture (no LAION files needed!).
            def container(code, output, shards, mode, *, read_only, stage_outputs=None):
                output.mkdir(parents=True, exist_ok=True)
                (output / "guards.json").write_text(
                    json.dumps({"called": ["paired_inference"], "protocols_used": [], "events": {}}),
                    encoding="utf-8",
                )
                (output / "trial_summary.csv").write_text(
                    "subject_id,condition,mean_rt_ms,accuracy\n"
                    "sub-01,congruent,420.5,1.0\n"
                    "sub-01,incongruent,510.2,1.0\n"
                    "sub-02,congruent,405.0,1.0\n"
                    "sub-02,incongruent,495.8,0.0\n",
                    encoding="utf-8",
                )
                fname = "smoke.csv" if mode == "check" else "results.csv"
                (output / fname).write_text("claim_id,metric,value\nc_stroop,rt_diff_ms,90.25\n", encoding="utf-8")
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
                            "summary": "Behavioral pipeline reproduced cleanly.",
                            "claims": [{"claim_id": "c_stroop", "grade": "fully"}],
                        }),
                    }
                if client is run.kimi:
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    anchor = json.loads(messages[1]["content"].split("\n", 1)[1])
                    if n == 0:
                        self.assertEqual(anchor["dataset_capabilities"]["modalities"], ["behavioral"])
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Single-stage behavioral analysis",
                            "tasks": [{
                                "id": "final_eval",
                                "kind": "final_pipeline",
                                "title": "Stroop analysis",
                                "depends_on": [],
                                "owned_files": ["reproduce.sh", "analysis.py"],
                            }],
                        })
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "final_eval", "brief": "Run Stroop stats"})
                    if n == 2:
                        return _tool_call("c2", "run_full_pipeline", {})
                    return _tool_call("c3", "finish_execution", {"summary": "Behavioral complete"})

                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "w0", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"})}},
                        {"id": "w1", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "analysis.py", "content": "RT_DIFF = 90.25\n"})}},
                        {"id": "w2", "type": "function", "function": {"name": "submit_stage_patch", "arguments": "{}"}},
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)

            done_doc = json.loads((root / "execution.done.json").read_text(encoding="utf-8"))
            self.assertTrue((root / done_doc["declarative_checks_evidence_path"]).is_file())
            run.clean_verify(plan, {"tests": []})
            ver_doc = json.loads((root / "verification.done.json").read_text(encoding="utf-8"))
            self.assertTrue((root / ver_doc["declarative_checks_evidence_path"]).is_file())

    def test_eeg_meg_adapter_and_declarative_negative_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            eeg_dir = root / "eeg_bundle"
            eeg_dir.mkdir(parents=True)
            (eeg_dir / "eeg_manifest.json").write_text(json.dumps({"sampling_rate_hz": 250.0}), encoding="utf-8")
            (eeg_dir / "channels.tsv").write_text("channel\ttype\nFz\tEEG\nCz\tEEG\nPz\tEEG\n", encoding="utf-8")
            (eeg_dir / "events.tsv").write_text(
                "subject_id\tevent_type\tonset\nsub-01\ttarget\t0.5\nsub-01\tnontarget\t1.5\n",
                encoding="utf-8",
            )
            np.savez(
                eeg_dir / "epochs_sub01.npz",
                X=np.zeros((4, 3, 20), dtype=np.float32),
                labels=np.array(["target", "nontarget", "target", "nontarget"]),
            )

            plan = {
                "claims": [{"id": "c_erp", "primary_metric": "p300_amp", "control_metrics": []}],
                "response_source": "none",
                "protocol": "oddball",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {"eeg_data": ["eeg_manifest.json", "channels.tsv", "events.tsv", "epochs_sub01.npz"]},
                "declarative_checks": [
                    {
                        "id": "eeg_npz_contract",
                        "rule": "array_contract",
                        "artifact": "erp.npz",
                        "required_keys": ["erp", "times"],
                        "ndim": {"erp": 3, "times": 1},
                        "dtype_kind": {"erp": "float"},
                        "same_axis_len": [["erp", 2, "times", 0]],
                        "finite": True,
                    },
                    {
                        "id": "eeg_split_disjoint",
                        "rule": "set_disjoint",
                        "left": {"artifact": "splits.csv", "column": "epoch_id", "filter": {"column": "split", "equals": "train"}},
                        "right": {"artifact": "splits.csv", "column": "epoch_id", "filter": {"column": "split", "equals": "test"}},
                    },
                    {
                        "id": "eeg_subj_coverage",
                        "rule": "sample_coverage",
                        "target": {"artifact": "summary.csv", "column": "subject_id"},
                        "reference": {"artifact": "roster.json", "json_path": "subjects"},
                        "mode": "exact",
                    },
                    {
                        "id": "eeg_unique_subj",
                        "rule": "no_duplicate_keys",
                        "artifact": "summary.csv",
                        "key_columns": ["subject_id"],
                    },
                    {
                        "id": "eeg_amp_bounds",
                        "rule": "value_bounds",
                        "artifact": "summary.csv",
                        "columns": ["p300_uv"],
                        "min_value": -50.0,
                        "max_value": 50.0,
                    },
                ],
            }
            desc = describe_dataset(root, assets={"eeg_data": eeg_dir}, plan=plan)
            self.assertEqual(desc["modalities"], ["eeg_meg"])
            info = desc["datasets"]["eeg_data"]
            self.assertEqual(info["adapter"], "EegMegAdapter")
            self.assertEqual(info["units"]["sampling_rate_hz"], 250.0)
            self.assertEqual(info["units"]["channels_sample"], ["Cz", "Fz", "Pz"])
            self.assertEqual(info["arrays"]["epochs_sub01.npz"]["X"]["shape"], [4, 3, 20])

            out = root / "out_ok"
            out.mkdir()
            np.savez(out / "erp.npz", erp=np.ones((2, 3, 15), dtype=np.float32), times=np.linspace(-0.2, 0.8, 15))
            (out / "splits.csv").write_text("epoch_id,split\ne1,train\ne2,train\ne3,test\n", encoding="utf-8")
            (out / "roster.json").write_text(json.dumps({"subjects": ["sub-01", "sub-02"]}), encoding="utf-8")
            (out / "summary.csv").write_text("subject_id,p300_uv\nsub-01,4.2\nsub-02,3.8\n", encoding="utf-8")

            report = assert_declarative_checks_pass(plan, task_id="final_eval", out_dir=out, mode="full", is_final=True)
            self.assertTrue(report["passed"])
            self.assertEqual(report["checked_count"], 5)

            # Mutate each invariant individually and confirm fail-closed!
            # 1) Overlap between train & test splits
            (out / "splits.csv").write_text("epoch_id,split\ne1,train\ne2,train\ne2,test\n", encoding="utf-8")
            res_dup = evaluate_declarative_checks(plan, task_id="final_eval", out_dir=out, mode="full", is_final=True)
            self.assertFalse(res_dup["passed"])
            self.assertIn("eeg_split_disjoint", res_dup["failed_ids"])
            (out / "splits.csv").write_text("epoch_id,split\ne1,train\ne2,train\ne3,test\n", encoding="utf-8")

            # 2) Duplicate subject + NaN amplitude + missing coverage
            (out / "summary.csv").write_text("subject_id,p300_uv\nsub-01,4.2\nsub-01,nan\n", encoding="utf-8")
            res_bad_tab = evaluate_declarative_checks(plan, task_id="final_eval", out_dir=out, mode="full", is_final=True)
            self.assertEqual(
                set(res_bad_tab["failed_ids"]),
                {"eeg_subj_coverage", "eeg_unique_subj", "eeg_amp_bounds"},
            )
            (out / "summary.csv").write_text("subject_id,p300_uv\nsub-01,4.2\nsub-02,3.8\n", encoding="utf-8")

            # 3) Wrong NPZ ndim / axis mismatch
            np.savez(out / "erp.npz", erp=np.ones((2, 3), dtype=np.float32), times=np.linspace(-0.2, 0.8, 15))
            res_bad_arr = evaluate_declarative_checks(plan, task_id="final_eval", out_dir=out, mode="full", is_final=True)
            self.assertEqual(res_bad_arr["failed_ids"], ["eeg_npz_contract"])

    def test_connectivity_laion_adapters_cross_stage_refs_mode_filter_and_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fc_dir = root / "fc_asset"
            fc_dir.mkdir(parents=True)
            (fc_dir / "nodes.csv").write_text("node_id,region\nn1,V1\nn2,FFA\n", encoding="utf-8")
            np.savez(fc_dir / "fc_mats.npz", mats=np.eye(2, dtype=np.float64))

            laion_dir = root / "laion_asset"
            (laion_dir / "stimuli").mkdir(parents=True)
            (laion_dir / "stimuli" / "task-images_metadata.csv").write_text("image_name,n_reps\nim1,3\n", encoding="utf-8")

            desc_fc = describe_dataset(root, assets={"conn": fc_dir}, plan={"data_access": {"conn": ["nodes.csv", "fc_mats.npz"]}})
            self.assertEqual(desc_fc["modalities"], ["connectivity"])
            self.assertEqual(desc_fc["datasets"]["conn"]["adapter"], "ConnectivityAdapter")

            desc_laion = describe_dataset(
                root,
                assets={"laion": laion_dir},
                plan={"data_access": {"laion": ["stimuli/task-images_metadata.csv"]}},
            )
            self.assertEqual(desc_laion["modalities"], ["fmri_laion"])
            self.assertEqual(desc_laion["datasets"]["laion"]["adapter"], "LaionFmriAdapter")
            hint_laion = render_capability_hint_for_worker(
                root,
                {"data_access": {"laion": ["stimuli/task-images_metadata.csv"]}},
                assets={"laion": laion_dir},
            )
            self.assertIn("load_noise_ceiling", hint_laion)

            # Invalid declarative specs fail closed!
            with self.assertRaises(DeclarativeCheckError):
                validate_declarative_checks_spec({"declarative_checks": [{"id": "bad", "rule": "unknown_rule", "artifact": "x.csv"}]})
            with self.assertRaises(DeclarativeCheckError):
                validate_declarative_checks_spec({"declarative_checks": [{"id": "g", "rule": "schema_columns", "artifact": "guards.json"}]})
            with self.assertRaises(DeclarativeCheckError):
                validate_declarative_checks_spec({"declarative_checks": [{"id": "tr", "rule": "schema_columns", "artifact": "../etc/passwd"}]})

            # Multi-stage DAG with @stages/<dep_id>/<rel> cross-stage coverage, mode filtering, and inspect_artifact tamper check!
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "fc_mean", "control_metrics": []}],
                "response_source": "none",
                "protocol": "rest",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {"conn": ["nodes.csv", "fc_mats.npz"]},
                "declarative_checks": [
                    {
                        "id": "prep_fc_matrix",
                        "stage": "prep_fc",
                        "rule": "array_contract",
                        "artifact": "fc.npz",
                        "required_keys": ["fc"],
                        "ndim": {"fc": 3},
                        "axis_equal": {"fc": [1, 2]},
                        "finite": True,
                    },
                    {
                        "id": "final_cov_against_prep",
                        "rule": "sample_coverage",
                        "target": {"artifact": "subj_scores.csv", "column": "subject_id"},
                        "reference": {"artifact": "@stages/prep_fc/subjects.json", "json_path": "subjects"},
                        "mode": "exact",
                    },
                    {
                        "id": "full_only_min_rows",
                        "rule": "schema_columns",
                        "artifact": "results.csv",
                        "required_columns": ["claim_id", "metric", "value"],
                        "min_rows": 1,
                        "modes": ["full", "clean_verify"],
                    },
                ],
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={"conn": fc_dir}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "prep_fc", "kind": "artifact_stage", "title": "Prep FC",
                            "claims": [], "checks": [], "depends_on": [],
                            "owned_files": ["stages/prep_fc/reproduce.sh", "stages/prep_fc/run.py"],
                        },
                        {
                            "id": "final_eval", "kind": "final_pipeline", "title": "Final",
                            "claims": ["c1"], "checks": [], "depends_on": ["prep_fc"],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                        },
                    ]
                },
            )

            def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                out.mkdir(parents=True, exist_ok=True)
                if (code / "analysis.py").is_file():
                    existing = json.loads((out / "guards.json").read_text(encoding="utf-8")) if (out / "guards.json").exists() else {}
                    existing["called"] = list(existing.get("called", [])) + ["mantel_permutation"]
                    (out / "guards.json").write_text(json.dumps(existing), encoding="utf-8")
                    (out / "subj_scores.csv").write_text("subject_id,score\ns1,0.5\ns2,0.6\n", encoding="utf-8")
                    (out / ("smoke.csv" if mode == "check" else "results.csv")).write_text(
                        "claim_id,metric,value\nc1,fc_mean,0.55\n", encoding="utf-8"
                    )
                else:
                    (out / "guards.json").write_text(json.dumps({"called": ["load_fc"], "protocols_used": [], "events": {}}), encoding="utf-8")
                    np.savez(out / "fc.npz", fc=np.ones((2, 2, 2), dtype=np.float64))
                    (out / "subjects.json").write_text(json.dumps({"subjects": ["s1", "s2"]}), encoding="utf-8")
                return {"exit_code": 0}

            run.run_container = container
            run.model = lambda client, messages, **kwargs: _auto_pass_review(client, messages)

            # Freeze prep_fc cleanly
            store.transition_task("prep_fc", "in_progress", actor="host")
            lease_p = create_task_lease(root, task_id="prep_fc", write_set=["stages/prep_fc/reproduce.sh", "stages/prep_fc/run.py"], read_set=[])
            gw_p = ExecutorToolGateway(lease_p, beads_view=store.read_only_view(), container_runner=container)
            gw_p.dispatch("stage_write_file", {"path": "stages/prep_fc/reproduce.sh", "content": "true\n"})
            gw_p.dispatch("stage_write_file", {"path": "stages/prep_fc/run.py", "content": "X = 1\n"})
            self.assertTrue(gw_p.dispatch("submit_stage_patch", {})["ok"])
            self.assertTrue(promote(run, store, lease_p.lease_id)["frozen"])

            # inspect_artifact verifies frozen stage files and blocks guards.json + tampering!
            art_npz = inspect_artifact(root, "prep_fc", "fc.npz")
            self.assertEqual(art_npz["arrays"]["fc"]["shape"], [2, 2, 2])
            with self.assertRaises(PermissionError):
                inspect_artifact(root, "prep_fc", "guards.json")

            # final_eval runs check mode: cross-stage @stages/prep_fc/subjects.json passes and full-only rule skips!
            store.transition_task("final_eval", "in_progress", actor="host")
            lease_f = create_task_lease(root, task_id="final_eval", write_set=["reproduce.sh", "analysis.py"], read_set=[])
            gw_f = ExecutorToolGateway(lease_f, beads_view=store.read_only_view(), container_runner=container)
            gw_f.dispatch("stage_write_file", {"path": "reproduce.sh", "content": "true\n"})
            gw_f.dispatch("stage_write_file", {"path": "analysis.py", "content": "Y = 2\n"})
            sub_f = gw_f.dispatch("submit_stage_patch", {})
            self.assertTrue(sub_f["ok"], msg=sub_f)
            self.assertTrue(promote(run, store, lease_f.lease_id)["frozen"])

            # Verify evaluate_ready_for_full blocks if a subject is missing vs @stages/prep_fc/subjects.json.
            rep_f = json.loads((root / "execution" / "leases" / f"{lease_f.lease_id}.test_report.json").read_text(encoding="utf-8"))
            fin_out = root / rep_f["execution"]["out_dir"]
            (fin_out / "subj_scores.csv").write_text("subject_id,score\ns1,0.5\n", encoding="utf-8")
            ready_bad = evaluate_ready_for_full(
                code_dir=run.code, out_dir=fin_out, plan=plan, run_root=root, task_id="final_eval", lease_id=lease_f.lease_id,
            )
            self.assertFalse(ready_bad["ready"])
            self.assertTrue(any("final_cov_against_prep" in r for r in ready_bad["blocking_reasons"]))

            # Restore full mode pipeline execution (also enforces full_only_min_rows on results.csv).
            full_out = root / "full_out"
            full_shards = root / "full_shards"
            full_out.mkdir()
            full_shards.mkdir()
            full_res = run.run_pipeline(run.code, full_out, full_shards, "full", clean=False)
            self.assertEqual(full_res["exit_code"], 0)
            self.assertEqual(full_res["declarative_checks_evidence"]["tasks"]["final_eval"]["checked_count"], 2)

            # Tampering frozen prep_fc subjects.json causes inspect_artifact to reject hash mismatch!
            rep_p = json.loads((root / "execution" / "leases" / f"{lease_p.lease_id}.test_report.json").read_text(encoding="utf-8"))
            prep_out = root / rep_p["execution"]["out_dir"]
            (prep_out / "subjects.json").write_text(json.dumps({"subjects": ["s1", "s2", "s3"]}), encoding="utf-8")
            with self.assertRaises(Exception):
                inspect_artifact(root, "prep_fc", "subjects.json")


if __name__ == "__main__":
    unittest.main()
