"""T06 batch 1: check-coverage closure, no implicit mounts, and real-sandbox check runs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from declarative_checks import (
    DeclarativeCheckError,
    close_check_coverage,
    evaluate_declarative_checks,
)
from primitives import sha256_file
from stage_validation import StageExecutionFailure
import reproduce_agent as ra


ROOT = Path(__file__).resolve().parent


def _coverage_plan() -> dict:
    return {
        "declarative_checks": [
            {
                "id": "beh_schema",
                "stage": "extract_trials",
                "artifact_id": "trial_summary",
                "rule": "schema_columns",
                "artifact": "trial_summary.csv",
                "required_columns": ["subject_id", "condition"],
                "min_rows": 1,
            },
            {
                "id": "full_only",
                "stage": "extract_trials",
                "artifact_id": "trial_summary",
                "rule": "schema_columns",
                "artifact": "trial_summary.csv",
                "required_columns": ["subject_id"],
                "min_rows": 1,
                "modes": ["full", "clean_verify"],
            },
        ]
    }


class CheckCoverageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        (self.out / "trial_summary.csv").write_text(
            "subject_id,condition\ns1,congruent\n",
            encoding="utf-8",
        )
        self.plan = _coverage_plan()
        (self.root / "plan.locked.json").write_text(json.dumps(self.plan), encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def test_renamed_task_zero_match_is_not_coverage(self):
        missed = evaluate_declarative_checks(
            self.plan,
            task_id="extract_trials_v2",
            out_dir=self.out,
            mode="check",
            is_final=False,
        )
        self.assertEqual(missed["checked_count"], 0)
        self.assertTrue(missed["passed"])
        sibling = evaluate_declarative_checks(
            self.plan,
            task_id="stats_only",
            out_dir=self.out,
            mode="check",
            is_final=False,
        )
        self.assertEqual(sibling["checked_count"], 0)
        self.assertTrue(sibling["passed"])
        with self.assertRaises(DeclarativeCheckError) as caught:
            close_check_coverage(self.plan, mode="check", reports=[missed, sibling])
        self.assertEqual(caught.exception.error_code, "CHECK_COVERAGE_GAP")

        owner = evaluate_declarative_checks(
            self.plan,
            task_id="extract_trials_v2",
            out_dir=self.out,
            mode="check",
            produced_artifact_ids=["trial_summary"],
        )
        self.assertEqual(owner["checked_count"], 1)
        self.assertEqual(owner["results"][0]["artifact_id"], "trial_summary")
        self.assertNotEqual(owner["results"][0]["artifact_id"], "extract_trials")
        self.assertEqual(
            owner["results"][0]["artifact_hashes"]["trial_summary.csv"],
            sha256_file(self.out / "trial_summary.csv"),
        )
        coverage = close_check_coverage(self.plan, mode="check", reports=[sibling, owner])
        self.assertTrue(coverage["closed"])
        self.assertEqual(coverage["expected"], ["beh_schema"])
        self.assertEqual(coverage["executed"], ["beh_schema"])
        self.assertEqual(len(coverage["evidence_ids"]), 1)

    def test_every_mode_closes_and_stale_or_duplicate_evidence_fails(self):
        reports = {}
        for mode in ("check", "full", "clean_verify"):
            report = evaluate_declarative_checks(
                self.plan,
                task_id="extract_trials_v2",
                out_dir=self.out,
                mode=mode,
                produced_artifact_ids=["trial_summary"],
            )
            coverage = close_check_coverage(self.plan, mode=mode, reports=[report])
            self.assertTrue(coverage["closed"])
            reports[mode] = report
        self.assertEqual(reports["check"]["checked_count"], 1)
        self.assertEqual(set(item["id"] for item in reports["full"]["results"]), {"beh_schema", "full_only"})
        self.assertEqual(
            set(item["id"] for item in reports["clean_verify"]["results"]),
            {"beh_schema", "full_only"},
        )
        with self.assertRaises(DeclarativeCheckError) as duplicate:
            close_check_coverage(self.plan, mode="check", reports=[reports["check"], reports["check"]])
        self.assertEqual(duplicate.exception.error_code, "CHECK_EVIDENCE_DUPLICATE")
        (self.out / "trial_summary.csv").write_text(
            "subject_id,condition\ns1,incongruent\n",
            encoding="utf-8",
        )
        with self.assertRaises(DeclarativeCheckError) as stale:
            close_check_coverage(self.plan, mode="check", reports=[reports["check"]])
        self.assertEqual(stale.exception.error_code, "CHECK_EVIDENCE_STALE")

    def test_pipeline_summary_rejects_passed_flag_without_coverage(self):
        run = ra.Reproduction.__new__(ra.Reproduction)
        run.root = self.root
        run.work = self.root / "execution"
        run.code = self.root / "candidate"
        run.work.mkdir()
        run.code.mkdir()
        (run.code / "reproduce.sh").write_text("true\n", encoding="utf-8")
        empty = {"exit_code": 0}
        with self.assertRaises(StageExecutionFailure) as caught:
            run._attach_final_declarative_evidence(
                empty,
                code=run.code,
                output=self.out,
                ev_mode="check",
                final_id="final_pipeline",
            )
        self.assertIn("CHECK_COVERAGE_GAP", str(caught.exception))
        self.assertNotIn("declarative_checks_evidence", empty)

        (self.out / "trial_summary.csv").write_text(
            "subject_id,condition\ns1,congruent\n",
            encoding="utf-8",
        )
        for mode in ("check", "full", "clean_verify"):
            result = {"exit_code": 0}
            run._attach_final_declarative_evidence(
                result,
                code=run.code,
                output=self.out,
                ev_mode=mode,
                final_id="final_pipeline",
                produced_artifact_ids=["trial_summary"],
            )
            evidence = result["declarative_checks_evidence"]
            self.assertTrue(evidence["passed"])
            self.assertTrue(evidence["coverage"]["closed"])
            self.assertEqual(evidence["coverage"]["mode"], mode)
            self.assertGreater(evidence["tasks"]["final_pipeline"]["checked_count"], 0)


class ImplicitMountTests(unittest.TestCase):
    def _run(self, home: Path, *, domain: str, asset: str):
        paper_dir = home / "papers"
        paper_dir.mkdir(parents=True, exist_ok=True)
        paper = paper_dir / "note.md"
        paper.write_text("# note\n", encoding="utf-8")
        env = {
            "KIMI_BASE_URL": "https://kimi.example/v1",
            "KIMI_API_KEY": "fixture",
            "KIMI_MODEL": "kimi-test",
            "DEEPSEEK_BASE_URL": "https://deepseek.example/v1",
            "DEEPSEEK_API_KEY": "fixture",
            "DEEPSEEK_MODEL": "deepseek-test",
        }
        old = {key: os.environ.get(key) for key in env}
        os.environ.update(env)
        try:
            with mock.patch.object(ra, "resolve_runtime", return_value=("docker", None, "fixture")), mock.patch.object(
                ra.Path, "home", staticmethod(lambda: home)
            ):
                return ra.Reproduction(SimpleNamespace(
                    paper=paper,
                    output=home / f"run-{domain}",
                    runtime="fixture",
                    allow_root=[home],
                    asset=[asset],
                    figure=[],
                    seconds=60,
                    tokens=1000,
                    turns=1,
                    gpu=False,
                    domain=domain,
                    execution_mode="legacy",
                ))
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_generic_and_auto_do_not_mount_a_host_laion_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            bundle = home / "projects" / "revision" / "laion_bundle"
            bundle.mkdir(parents=True)
            (bundle / "stimuli").mkdir()
            brain = home / "projects" / "revision" / "laion_individual_bundle"
            brain.mkdir()
            behavior = home / "behavior"
            behavior.mkdir()
            (behavior / "trials.tsv").write_text("subject_id\ts1\n", encoding="utf-8")
            for domain in ("generic", "auto"):
                run = self._run(home, domain=domain, asset=f"behavior={behavior}")
                self.assertEqual(run.domain, "generic")
                self.assertEqual(set(run.assets), {"behavior"})
                self.assertNotIn("laion", run.assets)
                self.assertNotIn("brain", run.assets)


def _provider_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "KIMI_BASE_URL": "https://kimi.example/v1",
        "KIMI_API_KEY": "fixture",
        "KIMI_MODEL": "kimi-test",
        "DEEPSEEK_BASE_URL": "https://deepseek.example/v1",
        "DEEPSEEK_API_KEY": "fixture",
        "DEEPSEEK_MODEL": "deepseek-test",
    })
    return env


def _run_lock_and_check(root: Path, *, paper: Path, asset: str, plan: dict, script: str) -> dict:
    if shutil.which("bwrap") is None:
        raise AssertionError("bwrap is not available; the real sandbox did not run and this case is not passed")
    out = root / "run"
    candidate = out / "candidate"
    candidate.mkdir(parents=True)
    (candidate / "reproduce.sh").write_text("#!/bin/bash\nset -eu\npython3 analysis.py \"$@\"\n", encoding="utf-8")
    (candidate / "analysis.py").write_text(textwrap.dedent(script), encoding="utf-8")
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    command = [
        sys.executable,
        str(ROOT / "reproduce_agent.py"),
        str(paper),
        "--output", str(out),
        "--runtime", sys.executable,
        "--backend", "bwrap",
        "--allow-root", str(root),
        "--asset", asset,
        "--seconds", "120",
        "--tokens", "1000",
        "--turns", "1",
        "--domain", "generic",
        "--execution-mode", "legacy",
        "--lock-and-check", str(plan_path),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=_provider_env(),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(
            "lock-and-check failed\n"
            + completed.stdout[-2000:]
            + "\n"
            + completed.stderr[-2000:]
        )
    done = json.loads((out / "execution" / "lock_and_check.done.json").read_text(encoding="utf-8"))
    done["output"] = str(out)
    return done


class RealSandboxTests(unittest.TestCase):
    def test_behavioral_tsv_and_eeg_check_use_the_real_sandbox(self):
        if shutil.which("bwrap") is None:
            self.fail("bwrap is not available; the real sandbox did not run and this case is not passed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paper = root / "paper.md"
            paper.write_text("# A small behavioral note\n", encoding="utf-8")
            behavior = root / "behavior"
            behavior.mkdir()
            trials = "subject_id\tcondition\trt_ms\ns1\tcongruent\t400\ns1\tincongruent\t500\ns2\tcongruent\t410\ns2\tincongruent\t520\n"
            (behavior / "trials.tsv").write_text(trials, encoding="utf-8")
            self.assertFalse(any(path.suffix.lower() in {".nii", ".nii.gz"} for path in behavior.rglob("*")))
            plan = {
                "claims": [{
                    "id": "c_rt",
                    "source": "methods",
                    "prediction": "incongruent responses are slower",
                    "primary_metric": "rt_diff_ms",
                }],
                "rois": [],
                "conditions": ["congruent", "incongruent"],
                "preprocessing_chain": [],
                "paper_code_conflicts": [],
                "undisclosed_assumptions": [],
                "response_source": "none",
                "statistics": [],
                "checks": ["used_trials"],
                "data_access": {"behavior": ["trials.tsv"]},
                "declarative_checks": [{
                    "id": "beh_schema",
                    "stage": "extract_trials",
                    "artifact_id": "trial_summary",
                    "rule": "schema_columns",
                    "artifact": "trial_summary.csv",
                    "required_columns": ["subject_id", "condition", "mean_rt_ms"],
                    "min_rows": 4,
                    "modes": ["check", "full", "clean_verify"],
                }],
            }
            done = _run_lock_and_check(
                root,
                paper=paper,
                asset=f"behavior={behavior}",
                plan=plan,
                script='''
                    import sys
                    from pathlib import Path
                    import primitives
                    mode = sys.argv[1]
                    table = primitives.load_input_table(
                        "behavior", "trials.tsv",
                        required_columns=["subject_id", "condition", "rt_ms"],
                    )
                    groups = {}
                    for row in table["rows"]:
                        groups.setdefault((row["subject_id"], row["condition"]), []).append(float(row["rt_ms"]))
                    lines = ["subject_id,condition,mean_rt_ms"]
                    incongruent, congruent = [], []
                    for (subject, condition), values in sorted(groups.items()):
                        mean = sum(values) / len(values)
                        lines.append(f"{subject},{condition},{mean}")
                        (incongruent if condition == "incongruent" else congruent).append(mean)
                    diff = (sum(incongruent) / len(incongruent)) - (sum(congruent) / len(congruent))
                    Path("/out/trial_summary.csv").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
                    name = "smoke.csv" if mode == "check" else "results.csv"
                    Path("/out", name).write_text(
                        f"claim_id,metric,value\\nc_rt,rt_diff_ms,{diff}\\n",
                        encoding="utf-8",
                    )
                    primitives.record_analysis_check("used_trials", True)
                    print(f"sandbox_inputs_ok diff={diff}")
                ''',
            )
            self._assert_production_check(done, root, asset_name="behavior", source=behavior / "trials.tsv")
            discovery = json.loads((root / "run" / "execution" / "dataset_discovery.json").read_text(encoding="utf-8"))
            self.assertEqual(discovery["modalities"], ["behavioral"])
            out_dir = Path(done["out_dir"])
            smoke = (out_dir / "smoke.csv").read_text(encoding="utf-8")
            self.assertIn("105", smoke)
            log = (root / "run" / "logs" / done["check_log"]).read_text(encoding="utf-8")
            self.assertIn("sandbox_inputs_ok", log)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paper = root / "paper.md"
            paper.write_text("# A small ERP note\n", encoding="utf-8")
            eeg = root / "eeg"
            eeg.mkdir()
            epochs = np.zeros((4, 2, 8), dtype=np.float64)
            epochs[0] = 0.5
            epochs[2] = 0.5
            epochs[1] = 2.25
            epochs[3] = 2.25
            times = np.linspace(0.0, 0.7, 8)
            np.savez(eeg / "epochs.npz", X=epochs, times=times)
            (eeg / "events.tsv").write_text(
                "trial_id\tcondition\n0\tstandard\n1\tdeviant\n2\tstandard\n3\tdeviant\n",
                encoding="utf-8",
            )
            expected = float((epochs[[1, 3]].mean(axis=0) - epochs[[0, 2]].mean(axis=0)).mean())
            plan = {
                "claims": [{
                    "id": "c_erp",
                    "source": "methods",
                    "prediction": "deviant responses differ from standard responses",
                    "primary_metric": "erp_diff",
                }],
                "rois": [],
                "conditions": ["standard", "deviant"],
                "preprocessing_chain": [],
                "paper_code_conflicts": [],
                "undisclosed_assumptions": [],
                "response_source": "none",
                "statistics": [],
                "checks": ["used_epochs"],
                "data_access": {"eeg": ["epochs.npz", "events.tsv"]},
                "declarative_checks": [{
                    "id": "erp_contract",
                    "stage": "epoch_old",
                    "artifact_id": "erp_wave",
                    "rule": "array_contract",
                    "artifact": "erp.npz",
                    "required_keys": ["erp", "times"],
                    "ndim": {"erp": 2, "times": 1},
                    "dtype_kind": {"erp": "float"},
                    "same_axis_len": [["erp", 1, "times", 0]],
                    "finite": True,
                    "modes": ["check", "full", "clean_verify"],
                }],
            }
            done = _run_lock_and_check(
                root,
                paper=paper,
                asset=f"eeg={eeg}",
                plan=plan,
                script='''
                    import sys
                    from pathlib import Path
                    import numpy as np
                    import primitives
                    mode = sys.argv[1]
                    signal = primitives.load_input_array("eeg", "epochs.npz", key="X")
                    times = primitives.load_input_array("eeg", "epochs.npz", key="times")
                    events = primitives.load_input_table(
                        "eeg", "events.tsv", required_columns=["trial_id", "condition"],
                    )
                    conditions = [row["condition"] for row in events["rows"]]
                    if len(conditions) != signal.shape[0]:
                        raise SystemExit("trial count does not match the signal")
                    deviant = [i for i, condition in enumerate(conditions) if condition == "deviant"]
                    standard = [i for i, condition in enumerate(conditions) if condition == "standard"]
                    erp = signal[deviant].mean(axis=0) - signal[standard].mean(axis=0)
                    primitives.save_stage_artifact("erp", erp=np.asarray(erp), times=np.asarray(times))
                    diff = float(np.asarray(erp).mean())
                    name = "smoke.csv" if mode == "check" else "results.csv"
                    Path("/out", name).write_text(
                        f"claim_id,metric,value\\nc_erp,erp_diff,{diff}\\n",
                        encoding="utf-8",
                    )
                    primitives.record_analysis_check("used_epochs", True)
                    print(f"sandbox_inputs_ok diff={diff}")
                ''',
            )
            self._assert_production_check(done, root, asset_name="eeg", source=eeg / "epochs.npz")
            discovery = json.loads((root / "run" / "execution" / "dataset_discovery.json").read_text(encoding="utf-8"))
            self.assertEqual(discovery["modalities"], ["eeg_meg"])
            self.assertNotIn("fmri_laion", discovery["modalities"])
            smoke_value = float((Path(done["out_dir"]) / "smoke.csv").read_text(encoding="utf-8").strip().splitlines()[1].split(",")[2])
            self.assertAlmostEqual(smoke_value, expected, places=6)

    def _assert_production_check(self, done: dict, root: Path, *, asset_name: str, source: Path) -> None:
        out = Path(done["output"])
        self.assertEqual(done["sandbox_backend"], "bwrap")
        self.assertFalse(done["independent_model_review"])
        locked = json.loads((out / "plan.locked.json").read_text(encoding="utf-8"))
        audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(locked["domain"], "generic")
        self.assertEqual(audit["plan_sha256"], sha256_file(out / "plan.locked.json"))
        self.assertFalse(audit["independent_model_review"])
        inputs = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
        self.assertEqual(inputs.get("domain"), "generic")
        self.assertIn(f"asset:{asset_name}", inputs)
        self.assertNotIn("asset:laion", inputs)
        self.assertNotIn("asset:brain", inputs)
        evidence_path = out / done["declarative_checks_evidence_path"]
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        self.assertTrue(evidence["coverage"]["closed"])
        self.assertEqual(evidence["coverage"]["expected"], evidence["coverage"]["executed"])
        self.assertGreater(evidence["tasks"]["final_pipeline"]["checked_count"], 0)
        guards = json.loads((Path(done["out_dir"]) / "guards.json").read_text(encoding="utf-8"))
        matched = [item for item in guards["input_reads"] if item["path"] == source.name]
        self.assertTrue(matched)
        self.assertEqual(matched[0]["sha256"], sha256_file(source))
        self.assertEqual(matched[0]["read_mode"], "full")
        log = (out / "logs" / done["check_log"]).read_text(encoding="utf-8")
        self.assertIn("sandbox_inputs_ok", log)


class FollowupFixTests(unittest.TestCase):
    def test_produces_does_not_drop_stage_named_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "events.csv").write_text("subject_id\ns1\n", encoding="utf-8")
            (out / "epochs.csv").write_text("subject_id\ns1\n", encoding="utf-8")
            plan = {
                "declarative_checks": [
                    {
                        "id": "events_schema",
                        "stage": "extract_v2",
                        "artifact_id": "events",
                        "rule": "schema_columns",
                        "artifact": "events.csv",
                        "required_columns": ["subject_id"],
                        "min_rows": 1,
                    },
                    {
                        "id": "epochs_schema",
                        "stage": "old_epoch_task",
                        "artifact_id": "epochs",
                        "rule": "schema_columns",
                        "artifact": "epochs.csv",
                        "required_columns": ["subject_id"],
                        "min_rows": 1,
                    },
                ]
            }
            report = evaluate_declarative_checks(
                plan,
                task_id="extract_v2",
                out_dir=out,
                mode="check",
                produced_artifact_ids=["epochs"],
            )
            self.assertEqual({item["id"] for item in report["results"]}, {"events_schema", "epochs_schema"})
            (out / "events.csv").write_text("subject_id\n", encoding="utf-8")
            failed = evaluate_declarative_checks(
                plan,
                task_id="extract_v2",
                out_dir=out,
                mode="check",
                produced_artifact_ids=["epochs"],
            )
            self.assertFalse(failed["passed"])
            self.assertIn("events_schema", failed["failed_ids"])

            (out / "events.csv").write_text("subject_id\ns1\n", encoding="utf-8")
            claimed = ["epochs"]
            producer = evaluate_declarative_checks(
                plan,
                task_id="extract_v2",
                out_dir=out,
                mode="check",
                produced_artifact_ids=["epochs"],
                claimed_artifact_ids=claimed,
            )
            named = evaluate_declarative_checks(
                plan,
                task_id="old_epoch_task",
                out_dir=out,
                mode="check",
                claimed_artifact_ids=claimed,
            )
            self.assertEqual([item["id"] for item in producer["results"]], ["events_schema", "epochs_schema"])
            self.assertEqual(named["checked_count"], 0)
            self.assertTrue(named["passed"])
            coverage = close_check_coverage(plan, mode="check", reports=[producer, named])
            self.assertEqual(coverage["executed"], ["events_schema", "epochs_schema"])


    def test_produces_round_trips_through_task_metadata(self):
        from beads_host import _issue_to_plan_task, _task_metadata_payload

        meta = _task_metadata_payload({
            "claims": ["c1"],
            "checks": [],
            "owned_files": ["analysis.py"],
            "produces": ["trial_summary", "trial_summary"],
        })
        self.assertEqual(meta["produces"], ["trial_summary"])
        restored = _issue_to_plan_task({
            "id": "extract_v2",
            "title": "Extract",
            "metadata": meta,
            "depends_on": [],
        })
        self.assertEqual(restored["produces"], ["trial_summary"])
        self.assertEqual(_task_metadata_payload(restored)["produces"], ["trial_summary"])
        untouched = _task_metadata_payload({"claims": [], "checks": [], "owned_files": []})
        self.assertNotIn("produces", untouched)
        with self.assertRaises(ValueError):
            _task_metadata_payload({"produces": ["../old"]})

    def test_single_file_asset_accepts_its_own_name(self):
        from primitives import load_input_table

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            target = inputs / "events"
            target.write_text("subject_id,rt\ns1,400\n", encoding="utf-8")
            out = root / "out"
            out.mkdir()
            old_guards = os.environ.get("LAION_GUARDS_PATH")
            os.environ["LAION_GUARDS_PATH"] = str(out / "guards.json")
            try:
                plan = root / "plan.json"
                plan.write_text(json.dumps({"data_access": {"events": ["events"]}}), encoding="utf-8")
                table = load_input_table("events", "events", inputs_root=inputs, plan_path=plan)
                self.assertEqual(table["n_rows"], 1)
                plan.write_text(json.dumps({"data_access": {"events": [""]}}), encoding="utf-8")
                self.assertEqual(load_input_table("events", "", inputs_root=inputs, plan_path=plan)["n_rows"], 1)
                plan.write_text(json.dumps({"data_access": {"events": ["other"]}}), encoding="utf-8")
                with self.assertRaises(PermissionError):
                    load_input_table("events", "events", inputs_root=inputs, plan_path=plan)
            finally:
                if old_guards is None:
                    os.environ.pop("LAION_GUARDS_PATH", None)
                else:
                    os.environ["LAION_GUARDS_PATH"] = old_guards


class ReadyForFullCoverageTests(unittest.TestCase):
    def test_ready_for_full_closes_coverage_after_task_rename(self):
        from stage_validation import evaluate_ready_for_full

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = root / "candidate"
            code.mkdir()
            (code / "reproduce.sh").write_text("#!/bin/bash\ntrue\n", encoding="utf-8")
            out = root / "out"
            out.mkdir()
            (out / "guards.json").write_text(
                json.dumps({"called": [], "protocols_used": [], "events": {}}),
                encoding="utf-8",
            )
            (out / "smoke.csv").write_text("claim_id,metric,value\nc1,m1,1.0\n", encoding="utf-8")
            plan = {
                "claims": [{"id": "c1", "source": "s", "prediction": "p", "primary_metric": "m1"}],
                "rois": [],
                "conditions": [],
                "preprocessing_chain": [],
                "paper_code_conflicts": [],
                "undisclosed_assumptions": [],
                "response_source": "none",
                "statistics": [],
                "checks": [],
                "data_access": {},
                "declarative_checks": [{
                    "id": "beh_schema",
                    "stage": "extract_trials",
                    "artifact_id": "trial_summary",
                    "rule": "schema_columns",
                    "artifact": "trial_summary.csv",
                    "required_columns": ["subject_id"],
                    "min_rows": 1,
                    "modes": ["check"],
                }],
            }
            (root / "initial_code_plan.json").write_text(json.dumps({
                "tasks": [{
                    "id": "prep_only",
                    "kind": "artifact_stage",
                    "stage_dir": "stages/prep_only",
                    "claims": [],
                    "checks": [],
                    "owned_files": ["stages/prep_only/reproduce.sh"],
                }],
            }), encoding="utf-8")

            blocked = evaluate_ready_for_full(
                code_dir=code, out_dir=out, plan=plan, run_root=root, task_id="final_now",
            )
            local = blocked["declarative_checks"]
            self.assertEqual(local["checked_count"], 0)
            self.assertTrue(local["passed"])
            self.assertFalse(blocked["ready"])
            self.assertTrue(any("CHECK_COVERAGE_GAP" in reason for reason in blocked["blocking_reasons"]))

            intermediate = evaluate_ready_for_full(
                code_dir=code, out_dir=out, plan=plan, run_root=root, task_id="prep_only",
            )
            self.assertTrue(intermediate["ready"], intermediate["blocking_reasons"])
            self.assertFalse(any("CHECK_COVERAGE_GAP" in reason for reason in intermediate["blocking_reasons"]))

            retired_out = root / "retired_out"
            retired_out.mkdir()
            (retired_out / "trial_summary.csv").write_text("subject_id\ns1\n", encoding="utf-8")
            retired = evaluate_declarative_checks(
                plan, task_id="extract_trials", out_dir=retired_out, mode="check", is_final=False,
            )
            leases = root / "execution" / "leases"
            leases.mkdir(parents=True)
            (leases / "lease-old.test_report.json").write_text(json.dumps({
                "task_id": "extract_trials",
                "execution": {"out_dir": "retired_out"},
                "declarative_checks_verification": retired,
            }), encoding="utf-8")
            stale = evaluate_ready_for_full(
                code_dir=code, out_dir=out, plan=plan, run_root=root, task_id="final_now",
            )
            self.assertFalse(stale["ready"])
            self.assertTrue(any("CHECK_COVERAGE_GAP" in reason for reason in stale["blocking_reasons"]))

            stage_out = root / "stage_out"
            stage_out.mkdir()
            (stage_out / "trial_summary.csv").write_text("subject_id\ns1\n", encoding="utf-8")
            executed = evaluate_declarative_checks(
                plan,
                task_id="extract_v2",
                out_dir=stage_out,
                mode="check",
                produced_artifact_ids=["trial_summary"],
                claimed_artifact_ids=["trial_summary"],
            )
            (root / "initial_code_plan.json").write_text(json.dumps({
                "tasks": [
                    {
                        "id": "prep_only",
                        "kind": "artifact_stage",
                        "stage_dir": "stages/prep_only",
                        "claims": [],
                        "checks": [],
                        "owned_files": ["stages/prep_only/reproduce.sh"],
                    },
                    {
                        "id": "extract_v2",
                        "kind": "artifact_stage",
                        "stage_dir": "stages/extract_v2",
                        "claims": [],
                        "checks": [],
                        "owned_files": ["stages/extract_v2/reproduce.sh"],
                        "produces": ["trial_summary"],
                    },
                ],
            }), encoding="utf-8")
            report_path = leases / "lease-current.test_report.json"
            report_path.write_text(json.dumps({
                "task_id": "extract_v2",
                "execution": {"out_dir": "stage_out"},
                "declarative_checks_verification": executed,
            }), encoding="utf-8")
            (root / "execution" / "freeze_manifest.json").write_text(json.dumps({
                "files": {
                    "stages/extract_v2/reproduce.sh": {
                        "task_id": "extract_v2",
                        "lease_id": "lease-current",
                        "bound_hashes": {"test_report_sha256": sha256_file(report_path)},
                    },
                },
            }), encoding="utf-8")
            opened = evaluate_ready_for_full(
                code_dir=code, out_dir=out, plan=plan, run_root=root, task_id="final_now",
            )
            self.assertTrue(opened["ready"], opened["blocking_reasons"])
            self.assertFalse(any("CHECK_EVIDENCE_DUPLICATE" in reason for reason in opened["blocking_reasons"]))

            report_path.write_text(report_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            replaced = evaluate_ready_for_full(
                code_dir=code, out_dir=out, plan=plan, run_root=root, task_id="final_now",
            )
            self.assertFalse(replaced["ready"])
            self.assertTrue(any("CHECK_COVERAGE_GAP" in reason for reason in replaced["blocking_reasons"]))


class Batch1ReviewFixesTests(unittest.TestCase):
    @staticmethod
    def _generic_plan(**extra) -> dict:
        base = {
            "domain": "generic",
            "response_source": "none",
            "rois": [],
            "conditions": [],
            "preprocessing_chain": [],
            "paper_code_conflicts": [],
            "undisclosed_assumptions": [],
            "claims": [{"id": "c1", "source": "s", "prediction": "p", "primary_metric": "m1"}],
            "statistics": [],
            "checks": [],
            "data_access": {},
        }
        base.update(extra)
        return base

    def test_plan_and_audit_rejects_lock_and_check_structural_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = ra.Reproduction.__new__(ra.Reproduction)
            run.root = root
            run.work = root / "execution"
            run.code = root / "candidate"
            run.work.mkdir()
            run.code.mkdir()
            run.assets = {}
            run.domain = "generic"
            run.args = SimpleNamespace(gpu=False, turns=10, seconds=60)

            plan = self._generic_plan()
            plan_path = root / "plan.locked.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            (root / "audit.json").write_text(json.dumps({
                "verdict": "PASS",
                "blocking_issues": [],
                "plan_sha256": sha256_file(plan_path),
                "reviewer": "host-structural-lock",
                "independent_model_review": False,
            }), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "independent model review"):
                run.plan_and_audit()

    def test_coordinator_propose_and_split_preserve_produces_and_reject_duplicate_owner(self):
        from beads_host import open_host_beads
        from host_execution import HostExecutionEngine
        from repo_contract import lock_repo_contract

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = ra.Reproduction.__new__(ra.Reproduction)
            run.root = root
            run.work = root / "execution"
            run.code = root / "candidate"
            run.work.mkdir()
            run.code.mkdir()
            run.assets = {}
            run.inputs = {}
            run.domain = "generic"
            run.worker_turns = 8
            run.args = SimpleNamespace(gpu=False, turns=20, seconds=60, context_bytes=64_000)

            plan = self._generic_plan(
                declarative_checks=[{
                    "id": "c_summary",
                    "artifact_id": "trial_summary",
                    "rule": "schema_columns",
                    "artifact": "trial_summary.csv",
                    "required_columns": ["subject_id"],
                }],
            )
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            engine = HostExecutionEngine(run, store, plan, {"milestones": [], "notes": []})

            # Duplicate produces across two tasks must fail closed upfront.
            with self.assertRaisesRegex(ValueError, "both claim produces"):
                engine.apply("propose_task_graph", {
                    "rationale": "Duplicate produces should fail",
                    "tasks": [
                        {
                            "id": "prep_a",
                            "kind": "artifact_stage",
                            "title": "Prep A",
                            "depends_on": [],
                            "owned_files": ["stages/prep_a/reproduce.sh", "stages/prep_a/run.py"],
                            "produces": ["trial_summary"],
                        },
                        {
                            "id": "final_eval",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "depends_on": ["prep_a"],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "produces": ["trial_summary"],
                        },
                    ],
                })

            # Valid proposes preserves `produces` in Beads metadata and snapshot().
            res = engine.apply("propose_task_graph", {
                "rationale": "Single producer owns trial_summary",
                "tasks": [
                    {
                        "id": "prep_a",
                        "kind": "artifact_stage",
                        "title": "Prep A",
                        "depends_on": [],
                        "owned_files": ["stages/prep_a/reproduce.sh", "stages/prep_a/run.py"],
                        "produces": ["trial_summary"],
                    },
                    {
                        "id": "final_eval",
                        "kind": "final_pipeline",
                        "title": "Final",
                        "depends_on": ["prep_a"],
                        "owned_files": ["reproduce.sh", "analysis.py"],
                    },
                ],
            })
            self.assertTrue(res["ok"])
            snap = engine.snapshot()
            by_id = {t["id"]: t for t in snap["beads_dag"]}
            self.assertEqual(by_id["prep_a"]["produces"], ["trial_summary"])
            self.assertEqual(by_id["final_eval"]["produces"], [])

            # Splitting prep_a preserves `produces` onto the renamed child task.
            split_res = engine.apply("split_task", {
                "parent_task_id": "prep_a",
                "reason": "Separate loading and summary",
                "handoff_task_ids": ["prep_summary"],
                "subtasks": [
                    {
                        "id": "prep_load",
                        "kind": "artifact_stage",
                        "title": "Load raw",
                        "depends_on": [],
                        "owned_files": ["stages/prep_load/reproduce.sh", "stages/prep_load/run.py"],
                    },
                    {
                        "id": "prep_summary",
                        "kind": "artifact_stage",
                        "title": "Build summary",
                        "depends_on": ["prep_load"],
                        "owned_files": ["stages/prep_summary/reproduce.sh", "stages/prep_summary/run.py"],
                        "produces": ["trial_summary"],
                    },
                ],
            })
            self.assertTrue(split_res["ok"])
            snap2 = engine.snapshot()
            by_id2 = {t["id"]: t for t in snap2["beads_dag"]}
            self.assertEqual(by_id2["prep_summary"]["produces"], ["trial_summary"])
            self.assertEqual(by_id2["prep_load"]["produces"], [])

    def test_split_rejects_child_claiming_a_surviving_task_artifact(self):
        from beads_host import open_host_beads
        from host_execution import HostExecutionEngine
        from repo_contract import lock_repo_contract

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = ra.Reproduction.__new__(ra.Reproduction)
            run.root = root
            run.work = root / "execution"
            run.code = root / "candidate"
            run.work.mkdir()
            run.code.mkdir()
            run.assets = {}
            run.inputs = {}
            run.domain = "generic"
            run.worker_turns = 8
            run.args = SimpleNamespace(gpu=False, turns=20, seconds=60, context_bytes=64_000)
            plan = self._generic_plan()
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            engine = HostExecutionEngine(run, store, plan, {"milestones": [], "notes": []})
            engine.apply("propose_task_graph", {
                "rationale": "Sibling already owns the artifact",
                "tasks": [
                    {
                        "id": "keep_owner",
                        "kind": "artifact_stage",
                        "title": "Keep owner",
                        "depends_on": [],
                        "owned_files": ["stages/keep_owner/reproduce.sh", "stages/keep_owner/run.py"],
                        "produces": ["trial_summary"],
                    },
                    {
                        "id": "split_me",
                        "kind": "artifact_stage",
                        "title": "Split me",
                        "depends_on": [],
                        "owned_files": ["stages/split_me/reproduce.sh", "stages/split_me/run.py"],
                    },
                    {
                        "id": "final_eval",
                        "kind": "final_pipeline",
                        "title": "Final",
                        "depends_on": ["keep_owner", "split_me"],
                        "owned_files": ["reproduce.sh", "analysis.py"],
                    },
                ],
            })
            with self.assertRaisesRegex(ValueError, "both claim produces"):
                engine.apply("split_task", {
                    "parent_task_id": "split_me",
                    "reason": "Child must not steal the sibling artifact",
                    "handoff_task_ids": ["child_b"],
                    "subtasks": [
                        {
                            "id": "child_a",
                            "kind": "artifact_stage",
                            "title": "Child A",
                            "depends_on": [],
                            "owned_files": ["stages/child_a/reproduce.sh", "stages/child_a/run.py"],
                            "produces": ["trial_summary"],
                        },
                        {
                            "id": "child_b",
                            "kind": "artifact_stage",
                            "title": "Child B",
                            "depends_on": ["child_a"],
                            "owned_files": ["stages/child_b/reproduce.sh", "stages/child_b/run.py"],
                        },
                    ],
                })


if __name__ == "__main__":
    unittest.main()
