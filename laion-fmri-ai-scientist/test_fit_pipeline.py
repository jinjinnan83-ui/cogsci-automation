import os
import time
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from reproduce_agent import FitStageFailure, Reproduction


class FitPipelineTests(unittest.TestCase):
    def test_repair_and_independent_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = Reproduction.__new__(Reproduction)
            run.root = run.work = root
            run.inputs = {}
            run.args = SimpleNamespace(gpu=False)
            (root / "plan.locked.json").write_text('{"response_source":"none","rois":[]}')
            code = root / "candidate"
            fit = code / "fit"
            fit.mkdir(parents=True)
            script = fit / "reproduce.sh"
            script.write_text("fit v1")
            calls = []

            def container(stage, output, shards, mode, *, read_only, fit_output=None):
                calls.append(stage)
                if stage == fit:
                    (output / "roi.csv").write_text(script.read_text())
                else:
                    self.assertEqual((fit_output / "roi.csv").read_text(), script.read_text())
                return {"exit_code": 0}

            run.run_container = container
            for i in range(4):
                out = root / f"out-{i}"
                out.mkdir()
                if i == 1:
                    (code / "stats.py").write_text("changed downstream")
                if i == 2:
                    script.write_text("changed fold")
                run.run_pipeline(code, out, root, "full", clean=(i == 3))
            self.assertEqual(calls, [fit, code, code, fit, code, fit, code])

    def test_reviewed_graph_dispatch_and_repair(self):
        self.reviewed_graph(staged_coder="deepseek")
        self.reviewed_graph(staged_coder="kimi")

    @unittest.skipUnless(os.environ.get("TEST_BWRAP_RUNTIME"), "requires a Linux bwrap Python runtime")
    def test_reviewed_graph_in_bwrap(self):
        self.reviewed_graph(runtime=os.environ["TEST_BWRAP_RUNTIME"])

    def reviewed_graph(self, runtime=None, staged_coder="deepseek"):
        import json
        from staged_execution import execute_stages

        with tempfile.TemporaryDirectory() as directory:
            run = Reproduction.__new__(Reproduction)
            run.root = Path(directory)
            run.work = run.root / "execution"
            run.code = run.root / "candidate"
            run.work.mkdir()
            run.code.mkdir()
            run.assets = run.inputs = {}
            run.spec = ""
            run.staged_coder = staged_coder
            run.args = SimpleNamespace(gpu=False, turns=20)
            run.kimi = SimpleNamespace(hostname="kimi.test", model="kimi")
            run.reviewer = SimpleNamespace(hostname="deepseek.test", model="deepseek")
            expected_reviewer = run.kimi if staged_coder == "deepseek" else run.reviewer
            expected_coder = run.reviewer if staged_coder == "deepseek" else run.kimi
            plan = {"claims": [{"id": "c", "primary_metric": "m", "control_metrics": []}],
                    "response_source": "none", "protocol": "main",
                    "rois": [], "statistics": [], "data_access": {}}
            if runtime:
                plan["statistics"] = [{"test": "exact_sign_flip", "n": 5, "alternative": "greater"}]
            (run.root / "plan.locked.json").write_text(json.dumps(plan))
            if runtime:
                run.backend = "bwrap"
                run.env_root = Path(runtime).resolve()
                run.logs = run.root / "logs"
                run.logs.mkdir()
                run.laion_asset = None
                run.started = time.monotonic()
                run.args.seconds = 120
            fit_calls = []
            reviews = []
            version = 1
            fold = 1
            rejected = []

            def container(code, output, shards, mode, *, read_only, fit_output=None):
                if runtime:
                    if fit_output is None:
                        fit_calls.append(mode)
                    return Reproduction.run_container(run, code, output, shards, mode,
                                                      read_only=True, fit_output=fit_output)
                (output / "guards.json").write_text('{"protocols_used":[],"events":{}}')
                if fit_output is None:
                    fit_calls.append(mode)
                    (output / "scores.csv").write_text("subject,score\na,1\n")
                else:
                    name = "smoke.csv" if mode == "check" else "results.csv"
                    (output / name).write_text("claim_id,metric,value\nc,m,1\n")
                return {"exit_code": 0}

            def model(client, messages, **kwargs):
                if client is expected_reviewer:
                    packet = json.loads(messages[-1]["content"])
                    reviews.append(packet["touched_files"])
                    if packet.get("task_scope") == "upstream_fit":
                        self.assertIn("preview", packet["intermediate_artifacts"]["scores.csv"])
                    return {"verdict": "PASS", "grade": "fully", "summary": "Verified.",
                            "reviewer_host": client.hostname, "reviewer_model": client.model,
                            "bound_hashes": packet["bound_hashes"]}
                self.assertIs(client, expected_coder)
                if messages[-1]["role"] == "tool":
                    error = messages[-1]["content"]
                    if runtime and not rejected and "exact_sign_flip" in error:
                        rejected.append(error)
                        self.assertEqual(fit_calls, ["check"])
                    else:
                        self.fail(error)
                fit_only = "task_id: fit" in messages[0]["content"].splitlines()
                files = {"fit/reproduce.sh": "true\n"} if fit_only else {"reproduce.sh": "true\n", "analysis.py": f"x={version}\n"}
                if runtime and fit_only:
                    files = {"fit/reproduce.sh": "python model.py\n",
                             "fit/model.py": "from primitives import holm_adjust\nfrom pathlib import Path\n"
                                             "Path('/out/scores.csv').write_text(str(holm_adjust([0.5])[0]))\n"}
                elif runtime:
                    files = {"reproduce.sh": 'python analysis.py "$1"\n',
                             "analysis.py": "import sys\nfrom pathlib import Path\n"
                                            "value = Path('/fit/scores.csv').read_text()\n"
                                            "name = 'smoke' if sys.argv[1] == 'check' else 'results'\n"
                                            "Path('/out', name + '.csv').write_text(f'claim_id,metric,value\\nc,m,{value}\\n')\n"
                                            + f"# revision {version}\n"}
                if runtime and not fit_only and rejected:
                    files["analysis.py"] = files["analysis.py"].replace(
                        "name = ", "from primitives import paired_inference\n"
                        "value = paired_inference([float(value)] * 5, [0] * 5, alternative='greater')['p_exact']\nname = ")
                if fit_only:
                    files["fit/reproduce.sh"] += f"# fold {fold}\n"
                calls = [("stage_write_file", {"path": path, "content": data}) for path, data in files.items()]
                calls.append(("submit_stage_patch", {}))
                return {"role": "assistant", "tool_calls": [
                    {"id": str(i), "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                    for i, (name, args) in enumerate(calls)]}

            run.model = model
            run.run_container = container
            execute_stages(run, plan)
            version = 2
            execute_stages(run, plan, "Repair downstream statistic")
            self.assertEqual(fit_calls, ["check", "full"])
            self.assertEqual(len(reviews), 3)
            fold = 2
            version = 3
            execute_stages(run, plan, FitStageFailure("split changed"))
            self.assertEqual(fit_calls, ["check", "full", "check", "full"])
            self.assertEqual(len(reviews), 5)
            if runtime:
                self.assertEqual(len(rejected), 1)
                clean = run.root / "clean"
                shards = run.root / "clean-shards"
                clean.mkdir()
                shards.mkdir()
                result = run.run_pipeline(run.code, clean, shards, "full", clean=True)
                self.assertEqual(result["exit_code"], 0, result["tail"])
                self.assertIn("0.03125", (clean / "results.csv").read_text())
                self.assertEqual(fit_calls[-2:], ["full", "full"])

    def test_staged_handles_missing_file_error_nudge_and_not_testable_delta7(self):
        import json
        from staged_execution import execute_stages

        with tempfile.TemporaryDirectory() as directory:
            run = Reproduction.__new__(Reproduction)
            run.root = Path(directory)
            run.work = run.root / "execution"
            run.code = run.root / "candidate"
            run.work.mkdir()
            run.code.mkdir()
            asset_dir = run.root / "laion_asset"
            asset_dir.mkdir()
            (asset_dir / "meta.csv").write_text("image_name\na\n", encoding="utf-8")
            run.assets = {"laion": asset_dir}
            run.inputs = {}
            run.spec = ""
            run.staged_coder = "deepseek"
            run.args = SimpleNamespace(gpu=False, turns=20)
            run.kimi = SimpleNamespace(hostname="kimi.test", model="kimi")
            run.reviewer = SimpleNamespace(hostname="deepseek.test", model="deepseek")
            plan = {
                "claims": [
                    {"id": "c_ok", "primary_metric": "m_ok", "control_metrics": []},
                    {"id": "c_nt", "primary_metric": "m_nt", "control_metrics": []},
                ],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {"laion": ["meta.csv"]},
            }
            (run.root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")

            def container(code, output, shards, mode, *, read_only, fit_output=None):
                (output / "guards.json").write_text('{"protocols_used":[],"events":{}}', encoding="utf-8")
                if fit_output is None:
                    (output / "scores.csv").write_text("subject,score\na,1\n", encoding="utf-8")
                else:
                    name = "smoke.csv" if mode == "check" else "results.csv"
                    (output / name).write_text(
                        "claim_id,metric,value\nc_ok,m_ok,1.0\nc_nt,not_testable,Missing voxel map\n",
                        encoding="utf-8",
                    )
                    (output / "not_testable_evidence.json").write_text(
                        json.dumps({
                            "claims": {
                                "c_nt": {
                                    "kind": "missing_asset_path",
                                    "asset": "laion",
                                    "target": "voxels/missing_bold.npy",
                                }
                            }
                        }),
                        encoding="utf-8",
                    )
                return {"exit_code": 0}

            seen_nudge = []
            seen_err = []
            seen_check = []
            seen_spin_guard = []
            fit_step = {"n": 0}
            seen_instruction = []

            def model(client, messages, **kwargs):
                if client is run.kimi:
                    packet = json.loads(messages[-1]["content"])
                    reply = {
                        "verdict": "PASS",
                        "grade": "partially" if packet["rows"] else "fully",
                        "summary": "Verified staged artifacts.",
                        "reviewer_host": client.hostname,
                        "reviewer_model": client.model,
                        "bound_hashes": packet["bound_hashes"],
                    }
                    if packet.get("not_testable_evidence"):
                        reply["not_testable_confirmations"] = [
                            {**item, "decision": "objective_data_boundary"}
                            for item in packet["not_testable_evidence"]
                        ]
                    return reply

                self.assertIs(client, run.reviewer)
                seen_instruction.append(messages[-1]["content"])
                fit_only = "task_id: fit" in messages[0]["content"].splitlines()
                if fit_only:
                    fit_step["n"] += 1
                    if fit_step["n"] == 1:
                        # Trigger FileNotFoundError via stage_edit_blocks on missing file: must not crash!
                        return {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "bad_edit",
                                "type": "function",
                                "function": {
                                    "name": "stage_edit_blocks",
                                    "arguments": json.dumps({
                                        "path": "fit/model.py",
                                        "base_file_hash": "0" * 64,
                                        "edits": [{"anchor_line": 1, "old_text": "x", "new_text": "y"}],
                                    }),
                                },
                            }],
                        }
                    if fit_step["n"] == 2:
                        seen_err.append(messages[-1]["content"])
                        # Text-only reply to verify staged nudge mentions submit_stage_patch (not run_experiment)
                        return {"role": "assistant", "content": "Thinking about fit."}
                    if fit_step["n"] == 3:
                        seen_nudge.append(messages[-1]["content"])
                        # Write fit/reproduce.sh, fit/model.py, and fit/helpers.py, then dry-run stage_run_check
                        files = {
                            "fit/reproduce.sh": "true\n",
                            "fit/model.py": "# fit\n",
                            "fit/helpers.py": "# helper\n",
                        }
                        calls = [("stage_write_file", {"path": p, "content": d}) for p, d in files.items()]
                        calls.append(("stage_run_check", {}))
                        return {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": f"w{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                                for i, (n, a) in enumerate(calls)
                            ],
                        }
                    if fit_step["n"] == 4:
                        seen_check.append(messages[-1]["content"])
                    if fit_step["n"] in (4, 5, 6, 7):
                        # 4 consecutive read-only turns should trigger anti-spin guardrail on next turn
                        return {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": f"ro{fit_step['n']}",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "fit/model.py"})},
                            }],
                        }
                    seen_spin_guard.append(messages[-1]["content"])
                    return {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "sub_fit",
                            "type": "function",
                            "function": {"name": "submit_stage_patch", "arguments": "{}"},
                        }],
                    }
                else:
                    files = {"reproduce.sh": "true\n", "analysis.py": "# analysis\n"}
                calls = [("stage_write_file", {"path": p, "content": d}) for p, d in files.items()]
                calls.append(("stage_run_check", {}))
                calls.append(("submit_stage_patch", {}))
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": str(i), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                        for i, (n, a) in enumerate(calls)
                    ],
                }

            run.model = model
            run.run_container = container
            execute_stages(run, plan)
            self.assertTrue(seen_err and "does not exist" in seen_err[0])
            self.assertTrue(seen_nudge and "submit_stage_patch" in seen_nudge[0])
            self.assertNotIn("run_experiment", seen_nudge[0])
            self.assertTrue(seen_check and '"stage_status": "CHECK_PASSED"' in seen_check[0])
            self.assertTrue(seen_spin_guard and "consecutive turns only reading" in seen_spin_guard[0])
            self.assertTrue(any("not_testable_evidence.json" in text for text in seen_instruction))
            self.assertTrue((run.root / "execution.done.json").is_file())
            self.assertTrue((run.code / "fit" / "helpers.py").is_file())

    def test_failed_large_write_is_compacted_in_execution_messages(self):
        import json
        from reproduce_agent import execution_messages

        prefix = [{"role": "system", "content": "sys"}]
        big_content = "x" * 70_000
        turns = [{
            "reply": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "w1",
                    "type": "function",
                    "function": {
                        "name": "stage_write_file",
                        "arguments": json.dumps({"path": "fit/model.py", "content": big_content}),
                    },
                }],
            },
            "results": [{
                "role": "tool",
                "tool_call_id": "w1",
                "content": json.dumps({"error": "Content size exceeds single-write cap (65536 bytes)"}),
            }],
        }]
        msgs = execution_messages(prefix, turns, max_bytes=20_000)
        encoded = json.dumps(msgs)
        self.assertLess(len(encoded), 2_000)
        self.assertIn("omitted failed write", encoded)
        # Original turn object is not mutated
        self.assertIn(big_content, turns[0]["reply"]["tool_calls"][0]["function"]["arguments"])
