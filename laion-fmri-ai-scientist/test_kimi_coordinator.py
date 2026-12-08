import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from beads_host import INITIAL_CODE_PLAN_FILENAME, TASK_GRAPH_REVISIONS_FILENAME, open_host_beads
from llm import LLMContextLimit
from repo_contract import sha256_file
from reproduce_agent import Reproduction
from staged_execution import execute_stages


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


def _make_run(root: Path, *, runtime: str | None = None, turns: int = 30, worker_turns: int = 12):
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
    run.args = SimpleNamespace(gpu=False, turns=turns, seconds=180, context_bytes=120_000)
    run.kimi = SimpleNamespace(hostname="kimi.test", model="kimi-k2.5")
    run.reviewer = SimpleNamespace(hostname="deepseek.test", model="deepseek-reasoner")
    if runtime:
        run.backend = "bwrap"
        run.env_root = Path(runtime).resolve()
        run.logs = root / "logs"
        run.logs.mkdir(exist_ok=True)
        run.laion_asset = None
        run.started = time.monotonic()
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


class KimiCoordinatorTests(unittest.TestCase):
    def test_diamond_multistage_pipeline_and_clean_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")

            stage_calls: list[tuple[str, str, list[str]]] = []
            review_scopes: list[str] = []
            coord_prompts: list[list[dict]] = []

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                deps = sorted((stage_outputs or {}).keys())
                stage_calls.append((code.name, mode, deps))
                if code.name == "stage_a":
                    (output / "guards.json").write_text(
                        json.dumps({"called": ["load_a"], "protocols_used": [], "events": {}}),
                        encoding="utf-8",
                    )
                    (output / "a.csv").write_text("k,v\nx,2\n", encoding="utf-8")
                elif code.name == "stage_b":
                    (output / "guards.json").write_text(
                        json.dumps({"called": ["load_b"], "protocols_used": [], "events": {}}),
                        encoding="utf-8",
                    )
                    (output / "b.csv").write_text("k,v\ny,3\n", encoding="utf-8")
                else:
                    self.assertEqual(deps, ["stage_a", "stage_b"])
                    merged = json.loads((output / "guards.json").read_text(encoding="utf-8"))
                    self.assertEqual(set(merged["called"]), {"load_a", "load_b"})
                    a_val = (stage_outputs["stage_a"] / "a.csv").read_text(encoding="utf-8")
                    b_val = (stage_outputs["stage_b"] / "b.csv").read_text(encoding="utf-8")
                    self.assertIn("x,2", a_val)
                    self.assertIn("y,3", b_val)
                    fname = "smoke.csv" if mode == "check" else "results.csv"
                    (output / fname).write_text("claim_id,metric,value\nc1,r_main,5.0\n", encoding="utf-8")
                return {"exit_code": 0}

            coord_step = {"n": 0}

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    packet = json.loads(messages[-1]["content"])
                    review_scopes.append(packet.get("task_scope", "final"))
                    return _auto_pass_review(client, messages)
                if client is run.kimi:
                    coord_prompts.append(messages)
                    # Verify raw diffs never enter the coordinator conversation.
                    full_text = json.dumps(messages, ensure_ascii=False)
                    self.assertNotIn("+++ b/stages/", full_text)
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    if n == 0:
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Two independent upstream stages feeding final evaluation",
                            "tasks": [
                                {
                                    "id": "stage_a", "kind": "artifact_stage", "title": "Produce A",
                                    "depends_on": [],
                                    "owned_files": ["stages/stage_a/reproduce.sh", "stages/stage_a/run.py"],
                                },
                                {
                                    "id": "stage_b", "kind": "artifact_stage", "title": "Produce B",
                                    "depends_on": [],
                                    "owned_files": ["stages/stage_b/reproduce.sh", "stages/stage_b/run.py"],
                                },
                                {
                                    "id": "final_eval", "kind": "final_pipeline", "title": "Combine A and B",
                                    "depends_on": ["stage_a", "stage_b"],
                                    "owned_files": ["reproduce.sh", "analysis.py"],
                                },
                            ],
                        })
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "stage_a", "brief": "Write stage_a"})
                    if n == 2:
                        return _tool_call("c2", "dispatch_coder", {"task_id": "stage_b", "brief": "Write stage_b"})
                    if n == 3:
                        return _tool_call("c3", "dispatch_coder", {"task_id": "final_eval", "brief": "Write final"})
                    if n == 4:
                        return _tool_call("c4", "run_full_pipeline", {})
                    return _tool_call("c5", "finish_execution", {"summary": "Diamond DAG completed"})

                self.assertIs(client, run.reviewer)
                header = messages[0]["content"]
                if "task_id: stage_a" in header:
                    files = {"stages/stage_a/reproduce.sh": "true\n", "stages/stage_a/run.py": "A = 2\n"}
                elif "task_id: stage_b" in header:
                    files = {"stages/stage_b/reproduce.sh": "true\n", "stages/stage_b/run.py": "B = 3\n"}
                else:
                    files = {"reproduce.sh": "true\n", "analysis.py": "OUT = 5\n"}
                calls = [("stage_write_file", {"path": p, "content": c}) for p, c in files.items()]
                calls.append(("submit_stage_patch", {}))
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": f"w{i}", "type": "function", "function": {"name": nm, "arguments": json.dumps(ar)}}
                        for i, (nm, ar) in enumerate(calls)
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)

            self.assertEqual(review_scopes, ["artifact_stage:stage_a", "artifact_stage:stage_b", "final"])
            self.assertTrue((root / "execution.done.json").is_file())
            ledger = json.loads((run.work / "coordinator_ledger.json").read_text(encoding="utf-8"))
            kinds = [m["kind"] for m in ledger["milestones"]]
            self.assertIn("task_graph_locked", kinds)
            self.assertEqual(kinds.count("task_frozen"), 3)
            self.assertIn("full_pipeline_passed", kinds)
            self.assertIn("execution_finished", kinds)
            self.assertTrue((run.work / "coordinator_archive.jsonl").is_file())

            # Clean replay re-executes both stages + final cleanly.
            clean_out = root / "clean_out"
            clean_shards = root / "clean_shards"
            clean_out.mkdir()
            clean_shards.mkdir()
            before = len(stage_calls)
            res = run.run_pipeline(run.code, clean_out, clean_shards, "full", clean=True)
            self.assertEqual(res["exit_code"], 0)
            self.assertEqual(len(stage_calls) - before, 3)

    def test_single_stage_lightweight_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "m1", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                self.assertIsNone(stage_outputs)
                (output / "guards.json").write_text('{"called":["ok"],"protocols_used":[],"events":{}}', encoding="utf-8")
                fname = "smoke.csv" if mode == "check" else "results.csv"
                (output / fname).write_text("claim_id,metric,value\nc1,m1,1.0\n", encoding="utf-8")
                return {"exit_code": 0}

            step = {"n": 0}

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                if client is run.kimi:
                    n = step["n"]
                    step["n"] += 1
                    if n == 0:
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Simple lightweight reproduction fits in 1 stage",
                            "tasks": [{
                                "id": "single_eval", "kind": "final_pipeline", "title": "Run full lightweight eval",
                                "depends_on": [], "owned_files": ["reproduce.sh", "analysis.py"],
                            }],
                        })
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "single_eval", "brief": "Implement"})
                    if n == 2:
                        return _tool_call("c2", "run_full_pipeline", {})
                    return _tool_call("c3", "finish_execution", {"summary": "Single stage done"})

                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "w0", "type": "function", "function": {"name": "stage_write_file",
                         "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"})}},
                        {"id": "w1", "type": "function", "function": {"name": "stage_write_file",
                         "arguments": json.dumps({"path": "analysis.py", "content": "x = 1\n"})}},
                        {"id": "w2", "type": "function", "function": {"name": "submit_stage_patch", "arguments": "{}"}},
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)
            self.assertTrue((root / "execution.done.json").is_file())

    def test_runtime_dynamic_split_on_worker_context_limit_and_blocker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "m1", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                if code.name in {"fit_a", "fit_b"}:
                    (output / f"{code.name}.csv").write_text("v\n1\n", encoding="utf-8")
                else:
                    self.assertEqual(sorted((stage_outputs or {}).keys()), ["fit_a", "fit_b"])
                    fname = "smoke.csv" if mode == "check" else "results.csv"
                    (output / fname).write_text("claim_id,metric,value\nc1,m1,2.0\n", encoding="utf-8")
                return {"exit_code": 0}

            coord_step = {"n": 0}
            heavy_attempts = {"n": 0}
            initial_plan_sha = {}
            observed_tool_results: list[dict] = []

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                if client is run.kimi:
                    if messages[-1].get("role") == "tool":
                        observed_tool_results.append(json.loads(messages[-1]["content"]))
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    if n == 0:
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Initial 2-stage plan",
                            "tasks": [
                                {
                                    "id": "heavy_fit", "kind": "artifact_stage", "title": "Fit both models",
                                    "depends_on": [],
                                    "owned_files": ["stages/heavy_fit/reproduce.sh", "stages/heavy_fit/run.py"],
                                },
                                {
                                    "id": "final_eval", "kind": "final_pipeline", "title": "Evaluate",
                                    "depends_on": ["heavy_fit"],
                                    "owned_files": ["reproduce.sh", "analysis.py"],
                                },
                            ],
                        })
                    if n == 1:
                        initial_plan_sha["before"] = sha256_file(root / INITIAL_CODE_PLAN_FILENAME)
                        return _tool_call("c1", "dispatch_coder", {"task_id": "heavy_fit", "brief": "Fit all"})
                    if n == 2:
                        # Worker escalated LLMContextLimit directly without sliding window!
                        self.assertEqual(observed_tool_results[-1]["status"], "context_limit_exceeded")
                        return _tool_call("c2", "dispatch_coder", {"task_id": "heavy_fit", "brief": "Retry shorter"})
                    if n == 3:
                        # Worker called report_blocker(task_too_large)!
                        self.assertEqual(observed_tool_results[-1]["status"], "blocked")
                        self.assertEqual(observed_tool_results[-1]["blocker"]["blocker_type"], "task_too_large")
                        return _tool_call("c3", "split_task", {
                            "parent_task_id": "heavy_fit",
                            "reason": "Too large for one stage; split into fit_a and fit_b",
                            "subtasks": [
                                {
                                    "id": "fit_a", "kind": "artifact_stage", "title": "Fit A",
                                    "depends_on": [],
                                    "owned_files": ["stages/fit_a/reproduce.sh", "stages/fit_a/run.py"],
                                },
                                {
                                    "id": "fit_b", "kind": "artifact_stage", "title": "Fit B",
                                    "depends_on": [],
                                    "owned_files": ["stages/fit_b/reproduce.sh", "stages/fit_b/run.py"],
                                },
                            ],
                        })
                    if n == 4:
                        return _tool_call("c4", "dispatch_coder", {"task_id": "fit_a", "brief": "Write fit_a"})
                    if n == 5:
                        return _tool_call("c5", "dispatch_coder", {"task_id": "fit_b", "brief": "Write fit_b"})
                    if n == 6:
                        return _tool_call("c6", "dispatch_coder", {"task_id": "final_eval", "brief": "Write final"})
                    if n == 7:
                        return _tool_call("c7", "run_full_pipeline", {})
                    return _tool_call("c8", "finish_execution", {"summary": "Split succeeded"})

                header = messages[0]["content"]
                if "task_id: heavy_fit" in header:
                    heavy_attempts["n"] += 1
                    if heavy_attempts["n"] == 1:
                        raise LLMContextLimit("simulated 400 context limit")
                    return _tool_call("b0", "report_blocker", {
                        "blocker_type": "task_too_large",
                        "reason": "Two heavy models exceed one clean stage",
                        "suggestion": "Split into fit_a and fit_b",
                    })
                if "task_id: fit_a" in header:
                    files = {"stages/fit_a/reproduce.sh": "true\n", "stages/fit_a/run.py": "a=1\n"}
                elif "task_id: fit_b" in header:
                    files = {"stages/fit_b/reproduce.sh": "true\n", "stages/fit_b/run.py": "b=1\n"}
                else:
                    files = {"reproduce.sh": "true\n", "analysis.py": "c=2\n"}
                calls = [("stage_write_file", {"path": p, "content": c}) for p, c in files.items()]
                calls.append(("submit_stage_patch", {}))
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": f"w{i}", "type": "function", "function": {"name": nm, "arguments": json.dumps(ar)}}
                        for i, (nm, ar) in enumerate(calls)
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)

            # initial_code_plan.json remained byte-identical despite runtime split!
            self.assertEqual(sha256_file(root / INITIAL_CODE_PLAN_FILENAME), initial_plan_sha["before"])
            # task_graph_revisions.jsonl recorded the split!
            rev_lines = (run.work / TASK_GRAPH_REVISIONS_FILENAME).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(rev_lines), 1)
            rev = json.loads(rev_lines[0])
            self.assertEqual(rev["parent_task_id"], "heavy_fit")
            self.assertEqual(rev["subtask_ids"], ["fit_a", "fit_b"])
            self.assertEqual(rev["rewired_downstream"], ["final_eval"])
            # Beads active graph has rewired final_eval depending on fit_a and fit_b!
            view = open_host_beads(root).read_only_view()
            self.assertEqual(sorted(t["id"] for t in view.list_tasks()), ["final_eval", "fit_a", "fit_b"])
            self.assertEqual(sorted(view.get_task("final_eval")["depends_on"]), ["fit_a", "fit_b"])

    def test_freeze_invalidate_split_cleans_orphaned_files_and_compacts_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "m1", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                if code.name == "mono" and mode == "full":
                    return {"exit_code": 1, "log": "mono.log", "tail": "OOM in full mode"}
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                if code.name in {"mono", "part1", "part2"}:
                    (output / f"{code.name}.csv").write_text("k,v\na,1\n", encoding="utf-8")
                else:
                    fname = "smoke.csv" if mode == "check" else "results.csv"
                    (output / fname).write_text("claim_id,metric,value\nc1,m1,3.0\n", encoding="utf-8")
                return {"exit_code": 0}

            coord_step = {"n": 0}
            seen_tool: list[dict] = []

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                if client is run.kimi:
                    if messages[-1].get("role") == "tool":
                        seen_tool.append(json.loads(messages[-1]["content"]))
                    # Verify working window stays tightly bounded after milestone folding / compact_history.
                    self.assertLessEqual(len(messages), 2 + 12)
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    if n == 0:
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Start with 1 upstream stage",
                            "tasks": [
                                {
                                    "id": "mono", "kind": "artifact_stage", "title": "Monolithic fit",
                                    "depends_on": [],
                                    "owned_files": ["stages/mono/reproduce.sh", "stages/mono/run.py"],
                                },
                                {
                                    "id": "final_eval", "kind": "final_pipeline", "title": "Final",
                                    "depends_on": ["mono"],
                                    "owned_files": ["reproduce.sh", "analysis.py"],
                                },
                            ],
                        })
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "mono", "brief": "Write mono"})
                    if n == 2:
                        return _tool_call("c2", "dispatch_coder", {"task_id": "final_eval", "brief": "Write final"})
                    if n == 3:
                        return _tool_call("c3", "run_full_pipeline", {})
                    if n == 4:
                        # mono failed in full mode -> inspect, invalidate, split!
                        self.assertFalse(seen_tool[-1]["ok"])
                        self.assertEqual(seen_tool[-1]["failed_task_id"], "mono")
                        return _tool_call("c4", "inspect_stage_artifact", {
                            "scope": "candidate", "path": "stages/mono/run.py",
                        })
                    if n == 5:
                        self.assertTrue(seen_tool[-1]["ok"])
                        self.assertIn("mono=1", seen_tool[-1]["text"])
                        return _tool_call("c5", "invalidate_task", {
                            "task_id": "mono", "reason": "mono OOMs in full mode; will split",
                        })
                    if n == 6:
                        return _tool_call("c6", "split_task", {
                            "parent_task_id": "mono",
                            "reason": "Split mono into sequential part1 -> part2",
                            "subtasks": [
                                {
                                    "id": "part1", "kind": "artifact_stage", "title": "Part 1",
                                    "depends_on": [],
                                    "owned_files": ["stages/part1/reproduce.sh", "stages/part1/run.py"],
                                },
                                {
                                    "id": "part2", "kind": "artifact_stage", "title": "Part 2",
                                    "depends_on": ["part1"],
                                    "owned_files": ["stages/part2/reproduce.sh", "stages/part2/run.py"],
                                },
                            ],
                        })
                    if n == 7:
                        self.assertEqual(
                            seen_tool[-1]["cleaned_unfrozen_files"],
                            ["stages/mono/reproduce.sh", "stages/mono/run.py"],
                        )
                        self.assertFalse((run.code / "stages" / "mono").exists())
                        return _tool_call("c7", "compact_history", {
                            "summary": "Invalidated mono and split into part1 -> part2",
                        })
                    if n == 8:
                        return _tool_call("c8", "dispatch_coder", {"task_id": "part1", "brief": "Write part1"})
                    if n == 9:
                        return _tool_call("c9", "dispatch_coder", {"task_id": "part2", "brief": "Write part2"})
                    if n == 10:
                        return _tool_call("c10", "dispatch_coder", {"task_id": "final_eval", "brief": "Re-freeze final"})
                    if n == 11:
                        return _tool_call("c11", "run_full_pipeline", {})
                    return _tool_call("c12", "finish_execution", {"summary": "Recovered after split"})

                header = messages[0]["content"]
                if "task_id: mono" in header:
                    files = {"stages/mono/reproduce.sh": "true\n", "stages/mono/run.py": "mono=1\n"}
                elif "task_id: part1" in header:
                    files = {"stages/part1/reproduce.sh": "true\n", "stages/part1/run.py": "p1=1\n"}
                elif "task_id: part2" in header:
                    files = {"stages/part2/reproduce.sh": "true\n", "stages/part2/run.py": "p2=2\n"}
                else:
                    files = {"reproduce.sh": "true\n", "analysis.py": f"v={coord_step['n']}\n"}
                calls = [("stage_write_file", {"path": p, "content": c}) for p, c in files.items()]
                calls.append(("submit_stage_patch", {}))
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": f"w{i}", "type": "function", "function": {"name": nm, "arguments": json.dumps(ar)}}
                        for i, (nm, ar) in enumerate(calls)
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)
            self.assertFalse((run.code / "stages" / "mono").exists())
            self.assertTrue((run.code / "stages" / "part1" / "reproduce.sh").is_file())
            self.assertTrue((run.code / "stages" / "part2" / "reproduce.sh").is_file())

    def test_worker_zero_proactive_sliding_window_preserves_all_turns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Even with tiny context_bytes=10_000, worker MUST NOT fold turns proactively!
            run = _make_run(root)
            run.args.context_bytes = 10_000
            plan = {
                "claims": [{"id": "c1", "primary_metric": "m1", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                fname = "smoke.csv" if mode == "check" else "results.csv"
                (output / fname).write_text("claim_id,metric,value\nc1,m1,1.0\n", encoding="utf-8")
                return {"exit_code": 0}

            coord_step = {"n": 0}
            worker_step = {"n": 0}
            worker_seen_lens: list[int] = []

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                if client is run.kimi:
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    if n == 0:
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Single stage",
                            "tasks": [{
                                "id": "single", "kind": "final_pipeline", "title": "Single",
                                "depends_on": [], "owned_files": ["reproduce.sh", "analysis.py"],
                            }],
                        })
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "single", "brief": "Go"})
                    if n == 2:
                        return _tool_call("c2", "run_full_pipeline", {})
                    return _tool_call("c3", "finish_execution", {"summary": "Done"})

                worker_seen_lens.append(len(messages))
                full_str = json.dumps(messages, ensure_ascii=False)
                self.assertNotIn("Folded ", full_str)
                w = worker_step["n"]
                worker_step["n"] += 1
                if w == 0:
                    return _tool_call("w0", "stage_write_file", {
                        "path": "analysis.py", "content": "# " + ("A" * 20_000) + "\n",
                    })
                if w == 1:
                    return _tool_call("w1", "stage_write_file", {
                        "path": "reproduce.sh", "content": "# " + ("B" * 15_000) + "\ntrue\n",
                    })
                return _tool_call("w2", "submit_stage_patch", {})

            run.run_container = container
            run.model = model
            execute_stages(run, plan)
            # Strictly growing append-only sequence (prefix -> +2 -> +4), zero drops!
            self.assertEqual(len(worker_seen_lens), 3)
            self.assertEqual(worker_seen_lens[1], worker_seen_lens[0] + 2)
            self.assertEqual(worker_seen_lens[2], worker_seen_lens[1] + 2)

    def test_save_and_load_stage_artifact_guards_and_confinement(self):
        import numpy as np
        from primitives import load_stage_artifact, save_stage_artifact

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out_dir = root / "stages" / "stage_a"
            out_dir.mkdir(parents=True)
            guards = out_dir / "guards.json"
            old_env = {k: os.environ.get(k) for k in ("LAION_OUT_DIR", "LAION_STAGES_DIR", "LAION_GUARDS_PATH")}
            try:
                os.environ["LAION_OUT_DIR"] = str(out_dir)
                os.environ["LAION_STAGES_DIR"] = str(root / "stages")
                os.environ["LAION_GUARDS_PATH"] = str(guards)
                saved = save_stage_artifact("weights", w=np.array([1.5, 2.5]))
                self.assertEqual(saved.name, "weights.npz")
                loaded = load_stage_artifact("stage_a", "weights")
                self.assertTrue(np.allclose(loaded["w"], [1.5, 2.5]))
                gdoc = json.loads(guards.read_text(encoding="utf-8"))
                self.assertIn("save_stage_artifact", gdoc["called"])
                self.assertIn("load_stage_artifact", gdoc["called"])
                with self.assertRaises(ValueError):
                    save_stage_artifact("../escape", x=np.array([1.0]))
                with self.assertRaises(ValueError):
                    load_stage_artifact("../escape", "weights")
                with self.assertRaises(ValueError):
                    load_stage_artifact("stage_a", "../escape")
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    @unittest.skipUnless(os.environ.get("TEST_BWRAP_RUNTIME"), "requires a Linux bwrap Python runtime")
    def test_kimi_coordinator_multistage_and_split_in_bwrap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, runtime=os.environ["TEST_BWRAP_RUNTIME"])
            plan = {
                "claims": [{"id": "c1", "primary_metric": "p_val", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [{"test": "exact_sign_flip", "n": 5, "alternative": "greater"}],
                "checks": ["upstream_arrays_finite"],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")

            coord_step = {"n": 0}

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                if client is run.kimi:
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    if n == 0:
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Initial coarse stage",
                            "tasks": [
                                {
                                    "id": "prep_all", "kind": "artifact_stage", "title": "Prepare everything",
                                    "depends_on": [],
                                    "owned_files": ["stages/prep_all/reproduce.sh", "stages/prep_all/run.py"],
                                },
                                {
                                    "id": "final_eval", "kind": "final_pipeline", "title": "Final stats",
                                    "depends_on": ["prep_all"],
                                    "owned_files": ["reproduce.sh", "analysis.py"],
                                },
                            ],
                        })
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "prep_all", "brief": "Prep"})
                    if n == 2:
                        return _tool_call("c2", "split_task", {
                            "parent_task_id": "prep_all",
                            "reason": "Split into prep_a -> prep_b",
                            "subtasks": [
                                {
                                    "id": "prep_a", "kind": "artifact_stage", "title": "Prep A",
                                    "depends_on": [],
                                    "owned_files": ["stages/prep_a/reproduce.sh", "stages/prep_a/run.py"],
                                },
                                {
                                    "id": "prep_b", "kind": "artifact_stage", "title": "Prep B",
                                    "depends_on": ["prep_a"],
                                    "owned_files": ["stages/prep_b/reproduce.sh", "stages/prep_b/run.py"],
                                },
                            ],
                        })
                    if n == 3:
                        return _tool_call("c3", "dispatch_coder", {"task_id": "prep_a", "brief": "Write prep_a"})
                    if n == 4:
                        return _tool_call("c4", "dispatch_coder", {"task_id": "prep_b", "brief": "Write prep_b"})
                    if n == 5:
                        return _tool_call("c5", "dispatch_coder", {"task_id": "final_eval", "brief": "Write final"})
                    if n == 6:
                        return _tool_call("c6", "run_full_pipeline", {})
                    return _tool_call("c7", "finish_execution", {"summary": "bwrap multi-stage complete"})

                header = messages[0]["content"]
                if "task_id: prep_all" in header:
                    return _tool_call("b0", "report_blocker", {
                        "blocker_type": "task_too_large",
                        "reason": "Split prep_all into prep_a and prep_b",
                    })
                if "task_id: prep_a" in header:
                    files = {
                        "stages/prep_a/reproduce.sh": "python run.py\n",
                        "stages/prep_a/run.py": (
                            "import numpy as np\n"
                            "from primitives import save_stage_artifact\n"
                            "save_stage_artifact('scores_a', diffs=np.array([1.0, 2.0, 3.0, 4.0, 5.0]))\n"
                        ),
                    }
                elif "task_id: prep_b" in header:
                    files = {
                        "stages/prep_b/reproduce.sh": "python run.py\n",
                        "stages/prep_b/run.py": (
                            "import numpy as np\n"
                            "from primitives import load_stage_artifact, save_stage_artifact\n"
                            "a = load_stage_artifact('prep_a', 'scores_a')['diffs']\n"
                            "save_stage_artifact('scores_b', paired=a + 0.5, baseline=np.zeros_like(a))\n"
                        ),
                    }
                else:
                    files = {
                        "reproduce.sh": 'python analysis.py "$1"\n',
                        "analysis.py": (
                            "import sys\n"
                            "import numpy as np\n"
                            "from pathlib import Path\n"
                            "from primitives import load_stage_artifact, paired_inference, record_analysis_check\n"
                            "b = load_stage_artifact('prep_b', 'scores_b')\n"
                            "ok = bool(np.isfinite(b['paired']).all() and len(b['paired']) == 5)\n"
                            "record_analysis_check('upstream_arrays_finite', ok)\n"
                            "res = paired_inference(b['paired'], b['baseline'], alternative='greater')\n"
                            "fname = 'smoke.csv' if sys.argv[1] == 'check' else 'results.csv'\n"
                            "Path('/out', fname).write_text(f\"claim_id,metric,value\\nc1,p_val,{res['p_exact']}\\n\")\n"
                        ),
                    }
                calls = [("stage_write_file", {"path": p, "content": c}) for p, c in files.items()]
                calls.append(("submit_stage_patch", {}))
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": f"w{i}", "type": "function", "function": {"name": nm, "arguments": json.dumps(ar)}}
                        for i, (nm, ar) in enumerate(calls)
                    ],
                }

            run.model = model
            execute_stages(run, plan)

            clean_out = root / "clean_out"
            clean_shards = root / "clean_shards"
            clean_out.mkdir()
            clean_shards.mkdir()
            res = run.run_pipeline(run.code, clean_out, clean_shards, "full", clean=True)
            self.assertEqual(res["exit_code"], 0, res.get("tail", ""))
            self.assertIn("0.03125", (clean_out / "results.csv").read_text(encoding="utf-8"))

    def test_orphaned_in_progress_task_recovery_and_installed_journal_preservation(self):
        from repo_contract import atomic_json, lock_repo_contract, read_json
        from stage_review import resume_staged_transactions
        from task_staging import prepare_scheduled_task_session

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)

            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "root_task",
                            "kind": "final_pipeline",
                            "title": "Root pipeline",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )
            session = prepare_scheduled_task_session(
                root,
                beads_store=store,
                task_id="root_task",
                objective="Orphaned worker session",
                dynamic_instruction="Crash before submission",
                read_set=[],
                assets={},
            )
            lease_id = session["lease"].lease_id
            self.assertEqual(store.read_only_view().get_task("root_task")["status"], "in_progress")

            pending = resume_staged_transactions(root, store)
            self.assertEqual(pending, [])
            self.assertEqual(store.read_only_view().get_task("root_task")["status"], "open")
            self.assertIn("root_task", [t["id"] for t in store.read_only_view().ready_tasks()])
            lease_doc = read_json(root / "execution" / "leases" / f"{lease_id}.json")
            self.assertTrue(lease_doc.get("stale"))
            self.assertEqual(lease_doc.get("stale_reason"), "orphaned_in_progress_recovery")

            split_res = store.split_task(
                plan,
                "root_task",
                [
                    {
                        "id": "prep_step",
                        "kind": "artifact_stage",
                        "stage_dir": "stages/prep_step",
                        "title": "Prep",
                        "claims": [],
                        "checks": [],
                        "depends_on": [],
                        "owned_files": ["stages/prep_step/reproduce.sh", "stages/prep_step/prep.py"],
                        "contract_slices": [("plan", "claim:c1")],
                    },
                    {
                        "id": "final_eval",
                        "kind": "final_pipeline",
                        "title": "Final",
                        "claims": ["c1"],
                        "checks": [],
                        "depends_on": ["prep_step"],
                        "owned_files": ["reproduce.sh", "analysis.py"],
                        "contract_slices": [("plan", "claim:c1")],
                    },
                ],
                handoff_task_ids=["final_eval"],
                reason="Split recovered root task",
                actor="host",
            )
            self.assertTrue(split_res["ok"])

            prep_session = prepare_scheduled_task_session(
                root,
                beads_store=store,
                task_id="prep_step",
                objective="Prep with installed journal",
                dynamic_instruction="Simulate installed awaiting review",
                read_set=[],
                assets={},
            )
            prep_lease = prep_session["lease"].lease_id
            (root / "candidate" / "stages" / "prep_step").mkdir(parents=True, exist_ok=True)
            (root / "candidate" / "stages" / "prep_step" / "reproduce.sh").write_text("true\n", encoding="utf-8")
            (root / "candidate" / "stages" / "prep_step" / "prep.py").write_text("X = 1\n", encoding="utf-8")
            from stage_review import _paths_for, _tree_hash

            tree_hash = _tree_hash(root / "candidate")
            incoming, backup = _paths_for(root / "candidate", prep_lease)
            atomic_json(
                root / "execution" / "promotion" / f"{prep_lease}.txn.json",
                {
                    "lease_id": prep_lease,
                    "task_id": "prep_step",
                    "state": "installed",
                    "candidate_dir": str(root / "candidate"),
                    "incoming_dir": str(incoming),
                    "backup_dir": str(backup),
                    "expected_tree_hash": tree_hash,
                    "previous_tree_hash": tree_hash,
                },
            )
            pending_installed = resume_staged_transactions(root, store)
            self.assertEqual(pending_installed, [prep_lease])
            self.assertEqual(store.read_only_view().get_task("prep_step")["status"], "in_progress")

    def test_merge_guards_strips_upstream_checks_and_statistical_events(self):
        from reproduce_agent import merge_guards_files, verify_guards, verify_statistical_events

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            up = root / "upstream"
            out = root / "final_out"
            up.mkdir()
            out.mkdir()
            (up / "guards.json").write_text(
                json.dumps(
                    {
                        "called": ["load_metadata", "analysis_check", "exact_sign_flip", "holm_adjust", "predict_roi"],
                        "protocols_used": ["main"],
                        "checks": {
                            "load_metadata": {"n": 5},
                            "analysis_check": {"check": "chk_a", "passed": True},
                            "exact_sign_flip": {"n": 5, "alternative": "greater"},
                        },
                        "events": {
                            "predict_roi": [{"roi": "FFA1"}],
                            "analysis_check": [{"check": "chk_a", "passed": True}],
                            "exact_sign_flip": [{"n": 5, "alternative": "greater", "p_exact": 0.03125}],
                            "holm_adjust": [{"family_size": 2}],
                        },
                    }
                ),
                encoding="utf-8",
            )
            merge_guards_files([up], out)
            merged = json.loads((out / "guards.json").read_text(encoding="utf-8"))
            self.assertEqual(merged["protocols_used"], ["main"])
            self.assertIn("load_metadata", merged["called"])
            self.assertNotIn("analysis_check", merged["called"])
            self.assertNotIn("exact_sign_flip", merged["called"])
            self.assertEqual(list(merged["events"].keys()), ["predict_roi"])
            self.assertEqual(merged["upstream_provenance"]["protocols_used"], ["main"])

            plan = {
                "response_source": "both",
                "protocol": "main",
                "rois": ["FFA1"],
                "checks": ["chk_a"],
                "statistics": [{"test": "exact_sign_flip", "n": 5, "alternative": "greater"}],
            }
            with self.assertRaisesRegex(ValueError, "Missing planned analysis checks"):
                verify_guards(out / "guards.json", plan, full=True)
            with self.assertRaisesRegex(ValueError, "exact_sign_flip"):
                verify_statistical_events(out / "guards.json", plan)

    def test_finish_execution_halts_trailing_tool_calls_and_rechecks_invariants(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                fname = "smoke.csv" if mode == "check" else "results.csv"
                (output / fname).write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                (output / "guards.json").write_text('{"called":[],"protocols_used":[],"events":{}}', encoding="utf-8")
                return {"exit_code": 0}

            coord_step = {"n": 0}
            seen_coord_results: list[list[dict]] = []

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                if client is run.kimi:
                    for msg in messages:
                        if msg.get("role") == "tool":
                            seen_coord_results.append(json.loads(msg["content"]))
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    if n == 0:
                        return _tool_call(
                            "c0",
                            "propose_task_graph",
                            {
                                "rationale": "Single stage",
                                "tasks": [
                                    {
                                        "id": "final_only",
                                        "kind": "final_pipeline",
                                        "title": "Final",
                                        "depends_on": [],
                                        "owned_files": ["reproduce.sh", "analysis.py"],
                                    }
                                ],
                            },
                        )
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "final_only", "brief": "Implement"})
                    if n == 2:
                        return _tool_call("c2", "run_full_pipeline", {})
                    return {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "c3_finish",
                                "type": "function",
                                "function": {"name": "finish_execution", "arguments": json.dumps({"summary": "Done"})},
                            },
                            {
                                "id": "c3_inv",
                                "type": "function",
                                "function": {
                                    "name": "invalidate_task",
                                    "arguments": json.dumps({"task_id": "final_only", "reason": "sabotage"}),
                                },
                            },
                        ],
                    }

                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "w0",
                            "type": "function",
                            "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "reproduce.sh", "content": "python analysis.py \"$1\"\n"})},
                        },
                        {
                            "id": "w1",
                            "type": "function",
                            "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "analysis.py", "content": "print('ok')\n"})},
                        },
                        {"id": "w2", "type": "function", "function": {"name": "submit_stage_patch", "arguments": "{}"}},
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)

            import kimi_coordinator

            store = open_host_beads(root)
            self.assertEqual(store.read_only_view().get_task("final_only")["status"], "frozen")
            self.assertTrue((root / "execution.done.json").is_file())
            cstate = json.loads(
                (root / "execution" / kimi_coordinator.COORDINATOR_STATE_FILENAME).read_text(encoding="utf-8")
            )
            last_results = [json.loads(r["content"]) for r in cstate["working_turns"][-1]["results"]]
            self.assertTrue(last_results[0]["ok"])
            self.assertTrue(last_results[1].get("skipped"))

            # Now test exit-time invariant recheck refusing premature exit if execution.done.json disappears.
            (root / "execution.done.json").unlink(missing_ok=True)
            orig_verify = kimi_coordinator._verify_final_frozen_invariants
            calls_verify = {"count": 0}
            exit_coord_step = {"n": 0}

            def flaky_verify(r, st, done_p, repair_n):
                calls_verify["count"] += 1
                if calls_verify["count"] == 2:
                    done_p.unlink(missing_ok=True)
                return orig_verify(r, st, done_p, repair_n)

            def model_recheck(client, messages, **kwargs):
                n = exit_coord_step["n"]
                exit_coord_step["n"] += 1
                if n == 0:
                    return _tool_call("f0", "run_full_pipeline", {})
                if n == 1:
                    return _tool_call("f1", "finish_execution", {"summary": "Attempt 1"})
                if n == 2:
                    self.assertIn("Final frozen invariant check failed", messages[-1]["content"])
                    return _tool_call("f2", "run_full_pipeline", {})
                return _tool_call("f3", "finish_execution", {"summary": "Attempt 2"})

            run.model = model_recheck
            with patch.object(kimi_coordinator, "_verify_final_frozen_invariants", side_effect=flaky_verify):
                kimi_coordinator.run_kimi_coordinator(run, plan)
            self.assertEqual(exit_coord_step["n"], 4)
            self.assertTrue((root / "execution.done.json").is_file())

    def test_split_task_crash_recovery_via_pending_split_journal(self):
        from unittest.mock import patch
        import beads_host
        from repo_contract import atomic_json, lock_repo_contract
        from stage_review import resume_staged_transactions

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)

            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "big_final",
                            "kind": "final_pipeline",
                            "title": "Big final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py", "legacy_parent_only.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )
            (root / "candidate").mkdir(parents=True, exist_ok=True)
            (root / "candidate" / "legacy_parent_only.py").write_text("OLD = 1\n", encoding="utf-8")
            atomic_json(root / "execution.done.json", {"code": {"legacy_parent_only.py": "deadbeef"}})

            with patch.object(beads_host, "finalize_pending_split", side_effect=RuntimeError("simulated crash after sqlite commit")):
                with self.assertRaisesRegex(RuntimeError, "simulated crash"):
                    store.split_task(
                        plan,
                        "big_final",
                        [
                            {
                                "id": "prep_u",
                                "kind": "artifact_stage",
                                "stage_dir": "stages/prep_u",
                                "title": "Prep",
                                "claims": [],
                                "checks": [],
                                "depends_on": [],
                                "owned_files": ["stages/prep_u/reproduce.sh", "stages/prep_u/prep.py"],
                                "contract_slices": [("plan", "claim:c1")],
                            },
                            {
                                "id": "final_s",
                                "kind": "final_pipeline",
                                "title": "Final",
                                "claims": ["c1"],
                                "checks": [],
                                "depends_on": ["prep_u"],
                                "owned_files": ["reproduce.sh", "analysis.py"],
                                "contract_slices": [("plan", "claim:c1")],
                            },
                        ],
                        handoff_task_ids=["final_s"],
                        reason="Crash recovery split test",
                        actor="host",
                    )

            self.assertTrue((root / "execution" / beads_host.PENDING_SPLIT_FILENAME).is_file())
            self.assertTrue((root / "candidate" / "legacy_parent_only.py").is_file())
            self.assertFalse((root / "execution" / TASK_GRAPH_REVISIONS_FILENAME).exists())

            resume_staged_transactions(root, store)
            resume_staged_transactions(root, store)  # idempotent on second call

            self.assertFalse((root / "execution" / beads_host.PENDING_SPLIT_FILENAME).exists())
            self.assertFalse((root / "candidate" / "legacy_parent_only.py").exists())
            self.assertFalse((root / "execution.done.json").exists())
            rev_lines = (root / "execution" / TASK_GRAPH_REVISIONS_FILENAME).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rev_lines), 1)

    def test_multistage_source_budget_omits_upstream_overflow_and_rejects_oversized_owned(self):
        from repo_contract import canonical_sha256, lock_repo_contract
        from stage_review import build_stage_review_packet
        from stage_validation import GuardValidationError, validate_and_test_staged_tree
        from task_staging import prepare_scheduled_task_session

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)

            (root / "candidate" / "stages" / "prep").mkdir(parents=True)
            (root / "candidate" / "stages" / "prep" / "reproduce.sh").write_text("true\n", encoding="utf-8")
            (root / "candidate" / "stages" / "prep" / "big.py").write_text("# " + ("U" * 205_000) + "\n", encoding="utf-8")

            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "prep",
                            "kind": "artifact_stage",
                            "stage_dir": "stages/prep",
                            "title": "Prep",
                            "claims": [],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["stages/prep/reproduce.sh", "stages/prep/big.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        },
                        {
                            "id": "final_task",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": ["prep"],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        },
                    ]
                },
            )
            store.transition_task("prep", "in_progress", actor="host")
            store.transition_task("prep", "frozen", actor="host")

            def container(code, output, shards, mode, *, read_only):
                (output / "smoke.csv").write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                (output / "guards.json").write_text('{"called":[],"protocols_used":[],"events":{}}', encoding="utf-8")
                return {"exit_code": 0}

            session = prepare_scheduled_task_session(
                root,
                beads_store=store,
                task_id="final_task",
                objective="Test source budget",
                dynamic_instruction="Stay under owned budget",
                read_set=[],
                assets={},
                container_runner=container,
                max_write_bytes=300_000,
            )
            gw = session["gateway"]
            gw.dispatch("stage_write_file", {"path": "reproduce.sh", "content": "python analysis.py \"$1\"\n"})
            gw.dispatch("stage_write_file", {"path": "analysis.py", "content": "# " + ("F" * 50_000) + "\n"})
            sub = gw.dispatch("submit_stage_patch", {})
            self.assertTrue(sub["ok"], sub.get("failure_summary"))
            packet = build_stage_review_packet(root, session["lease"].lease_id)
            self.assertIn("analysis.py", packet["frozen_source"])
            self.assertIn("stages/prep/big.py", packet.get("omitted_frozen_sources", {}))

            # Owned files themselves > 240 KB must fail early in validate_and_test_staged_tree.
            gw.dispatch("stage_write_file", {"path": "analysis.py", "content": "# " + ("X" * 245_000) + "\n"})
            staged_files = {
                p.relative_to(session["lease"].staging_dir).as_posix(): sha256_file(p)
                for p in session["lease"].staging_dir.rglob("*")
                if p.is_file()
            }
            with self.assertRaises(GuardValidationError) as ctx:
                validate_and_test_staged_tree(
                    run_root=root,
                    staging_dir=session["lease"].staging_dir,
                    candidate_dir=root / "candidate",
                    lease_id=session["lease"].lease_id,
                    task_id="final_task",
                    base_tree_hash=session["lease"].base_tree_hash,
                    staged_tree_hash=canonical_sha256(staged_files),
                    diff_sha256="0" * 64,
                    contract_hash=session["lease"].contract_hash,
                    contract_hashes=session["lease"].contract_hashes,
                    plan=plan,
                    assets={},
                    task_checks=[],
                    task_primary_claims=["c1"],
                    container_runner=container,
                    write_report=False,
                    task_owned_files=["reproduce.sh", "analysis.py"],
                )
            self.assertEqual(ctx.exception.error_code, "SOURCE_TOO_LARGE")

    def test_dispatch_coder_clamps_max_turns_to_worker_turns(self):
        from unittest.mock import patch
        import kimi_coordinator

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, worker_turns=5)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            observed_limits: list[int] = []
            coord_step = {"n": 0}

            def fake_implement_task(r, store, pl, issue, brief, **kwargs):
                observed_limits.append(kwargs["max_turns"])
                return {"status": "turn_limit_reached", "task_id": issue["id"], "turns_used": kwargs["max_turns"]}

            def model(client, messages, **kwargs):
                n = coord_step["n"]
                coord_step["n"] += 1
                if n == 0:
                    return _tool_call(
                        "c0",
                        "propose_task_graph",
                        {
                            "rationale": "Single",
                            "tasks": [
                                {
                                    "id": "final_only",
                                    "kind": "final_pipeline",
                                    "title": "Final",
                                    "depends_on": [],
                                    "owned_files": ["reproduce.sh", "analysis.py"],
                                }
                            ],
                        },
                    )
                if n == 1:
                    return _tool_call(
                        "c1",
                        "dispatch_coder",
                        {"task_id": "final_only", "brief": "Go", "max_turns": 20},
                    )
                if n == 2:
                    return _tool_call(
                        "c2",
                        "dispatch_coder",
                        {"task_id": "final_only", "brief": "Go again", "max_turns": 1},
                    )
                raise StopIteration("stop after clamp check")

            run.model = model
            with patch.object(kimi_coordinator, "implement_task", side_effect=fake_implement_task):
                with self.assertRaises(StopIteration):
                    execute_stages(run, plan)
            self.assertEqual(observed_limits, [5, 5])

    def test_worker_propagates_failure_summary_into_last_check(self):
        from repo_contract import lock_repo_contract
        from staged_execution import implement_task

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, worker_turns=4)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )
            step = {"n": 0}

            def model(client, messages, **kwargs):
                n = step["n"]
                step["n"] += 1
                if n == 0:
                    return _tool_call(
                        "w0",
                        "stage_write_file",
                        {"path": "analysis.py", "content": "import h5py\n"},
                    )
                if n == 1:
                    return _tool_call("w1", "stage_run_check", {})
                return _tool_call(
                    "w2",
                    "report_blocker",
                    {"blocker_type": "check_failed", "reason": "RAW_DATA_IO_FORBIDDEN"},
                )

            run.model = model
            res = implement_task(
                run,
                store,
                plan,
                store.read_only_view().get_task("final_only"),
                "Check failure_summary propagation",
                allow_report_blocker=True,
                raise_on_failure=False,
            )
            self.assertEqual(res["status"], "blocked")
            self.assertIn("RAW_DATA_IO_FORBIDDEN", res["last_check"]["failure_summary"])
            self.assertIn("RAW_DATA_IO_FORBIDDEN", res["last_check"]["detail"])

    def test_split_task_recovery_heals_truncated_revision_jsonl_tail(self):
        from unittest.mock import patch
        import beads_host
        from repo_contract import lock_repo_contract
        from stage_review import resume_staged_transactions

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)

            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "big_final",
                            "kind": "final_pipeline",
                            "title": "Big final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py", "legacy_parent_only.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )
            (root / "candidate").mkdir(parents=True, exist_ok=True)
            (root / "candidate" / "legacy_parent_only.py").write_text("OLD = 1\n", encoding="utf-8")
            rev_path = root / "execution" / TASK_GRAPH_REVISIONS_FILENAME
            rev_path.parent.mkdir(parents=True, exist_ok=True)
            prior_rec = {"revision_id": "prior-001", "kind": "split_task", "parent_task_id": "earlier"}
            rev_path.write_text(
                json.dumps(prior_rec, sort_keys=True) + '\n{"kind": "split_task", "parent_task_id": "half',
                encoding="utf-8",
            )

            with patch.object(beads_host, "finalize_pending_split", side_effect=RuntimeError("crash after sqlite commit")):
                with self.assertRaisesRegex(RuntimeError, "crash after sqlite commit"):
                    store.split_task(
                        plan,
                        "big_final",
                        [
                            {
                                "id": "prep_u",
                                "kind": "artifact_stage",
                                "stage_dir": "stages/prep_u",
                                "title": "Prep",
                                "claims": [],
                                "checks": [],
                                "depends_on": [],
                                "owned_files": ["stages/prep_u/reproduce.sh", "stages/prep_u/prep.py"],
                                "contract_slices": [("plan", "claim:c1")],
                            },
                            {
                                "id": "final_s",
                                "kind": "final_pipeline",
                                "title": "Final",
                                "claims": ["c1"],
                                "checks": [],
                                "depends_on": ["prep_u"],
                                "owned_files": ["reproduce.sh", "analysis.py"],
                                "contract_slices": [("plan", "claim:c1")],
                            },
                        ],
                        handoff_task_ids=["final_s"],
                        reason="Truncated tail healing test",
                        actor="host",
                    )

            resume_staged_transactions(root, store)
            resume_staged_transactions(root, store)

            self.assertFalse((root / "execution" / beads_host.PENDING_SPLIT_FILENAME).exists())
            self.assertFalse((root / "candidate" / "legacy_parent_only.py").exists())
            raw_lines = rev_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)
            parsed = [json.loads(line) for line in raw_lines]
            self.assertEqual(parsed[0]["revision_id"], "prior-001")
            self.assertEqual(parsed[1]["parent_task_id"], "big_final")

    def test_staging_write_edit_and_check_callbacks_do_not_deadlock_serial_lock(self):
        import signal
        from host_execution import HOST_STATE_FILENAME
        from repo_contract import lock_repo_contract, read_json
        from staged_execution import implement_task

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=10, worker_turns=6)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                (output / "smoke.csv").write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0, "tail": "ok"}

            run.run_container = container
            step = {"n": 0}
            observed_statuses: list[str] = []

            def _snapshot_attempt_status() -> dict:
                return read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]

            def model(client, messages, **kwargs):
                n = step["n"]
                step["n"] += 1
                if n == 0:
                    return {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "w0a",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"}),
                                },
                            },
                            {
                                "id": "w0b",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "analysis.py", "content": "VAL = 1\n"}),
                                },
                            },
                        ],
                    }
                if n == 1:
                    observed_statuses.append(_snapshot_attempt_status()["status"])
                    return _tool_call("w1", "stage_run_check", {})
                if n == 2:
                    att = _snapshot_attempt_status()
                    observed_statuses.append(att["status"])
                    self.assertTrue(att.get("checked_tree_hash"))
                    self.assertTrue(att.get("checked_report_sha256"))
                    file_hash = sha256_file(Path(att["staging_dir"]) / "analysis.py")
                    return _tool_call(
                        "w2",
                        "stage_edit_blocks",
                        {
                            "path": "analysis.py",
                            "base_file_hash": file_hash,
                            "edits": [
                                {
                                    "start_line": 1,
                                    "end_line": 1,
                                    "old_text": "VAL = 1",
                                    "new_text": "VAL = 2",
                                }
                            ],
                        },
                    )
                if n == 3:
                    att = _snapshot_attempt_status()
                    observed_statuses.append(att["status"])
                    self.assertIsNone(att.get("checked_tree_hash"))
                    return _tool_call("w3", "stage_run_check", {})
                if n == 4:
                    observed_statuses.append(_snapshot_attempt_status()["status"])
                    return _tool_call(
                        "w4",
                        "stage_write_file",
                        {"path": "analysis.py", "content": "VAL = 3\n"},
                    )
                observed_statuses.append(_snapshot_attempt_status()["status"])
                return _tool_call(
                    "w5",
                    "report_blocker",
                    {"blocker_type": "runtime_error", "reason": "done checking callbacks"},
                )

            run.model = model

            def _alarm_handler(_signum, _frame):
                raise TimeoutError("Nested _serial_lock deadlock detected in implement_task")

            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(10)
            try:
                res = implement_task(
                    run,
                    store,
                    plan,
                    store.read_only_view().get_task("final_only"),
                    "Exercise write/edit/check callbacks",
                    allow_report_blocker=True,
                    raise_on_failure=False,
                )
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

            self.assertEqual(res["status"], "blocked")
            self.assertEqual(res["attempt_status"], "DRAFT")
            self.assertEqual(observed_statuses, ["DRAFT", "CHECKED", "DRAFT", "CHECKED", "DRAFT"])

    def test_checked_submission_rejects_when_demoted_before_serial_lock(self):
        from unittest.mock import patch
        from host_execution import (
            HOST_STATE_FILENAME,
            HostExecutionEngine,
            demote_attempt_to_draft,
        )
        from repo_contract import lock_repo_contract, read_json
        from staged_execution import implement_task
        from task_staging import ExecutorToolGateway

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=10, worker_turns=4)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                (output / "smoke.csv").write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0, "tail": "ok"}

            run.run_container = container
            step = {"n": 0}

            def model(client, messages, **kwargs):
                n = step["n"]
                step["n"] += 1
                if n == 0:
                    return {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "w0a",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"}),
                                },
                            },
                            {
                                "id": "w0b",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "analysis.py", "content": "OK = 1\n"}),
                                },
                            },
                        ],
                    }
                if n == 1:
                    return _tool_call("w1", "stage_run_check", {})
                return _tool_call(
                    "w2",
                    "report_blocker",
                    {"blocker_type": "runtime_error", "reason": "pause with CHECKED attempt"},
                )

            run.model = model
            paused = implement_task(
                run,
                store,
                plan,
                store.read_only_view().get_task("final_only"),
                "Produce CHECKED attempt",
                allow_report_blocker=True,
                raise_on_failure=False,
            )
            self.assertEqual(paused["attempt_status"], "CHECKED")
            lease_id = paused["lease_id"]
            leases_dir = root / "execution" / "leases"

            engine = HostExecutionEngine(run, store, plan, {"version": 1, "milestones": [], "notes": []})
            orig_submit = ExecutorToolGateway.submit_verified_checked_attempt

            def racing_submit(gw, **kw):
                # Inject a demotion AFTER engine's unlocked verify_checked_attempt_binding passed
                # and BEFORE submit_verified_checked_attempt acquires _serial_lock.
                demote_attempt_to_draft(root, gw.lease, clear_check_binding=True)
                return orig_submit(gw, **kw)

            with (
                patch.object(ExecutorToolGateway, "submit_verified_checked_attempt", racing_submit),
                patch("staged_execution.promote") as promote_mock,
            ):
                res = engine.apply("submit_checked_attempt", {"task_id": "final_only"})

            self.assertFalse(res["ok"])
            self.assertEqual(res["error_code"], "ATTEMPT_NOT_CHECKED")
            promote_mock.assert_not_called()
            self.assertFalse((leases_dir / f"{lease_id}.submission.json").exists())
            self.assertFalse((leases_dir / f"{lease_id}.test_report.json").exists())
            self.assertEqual(
                read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]["status"],
                "DRAFT",
            )

    def test_crash_recovery_preserves_valid_attempt_lease_and_resumes_same_draft(self):
        from host_execution import (
            HOST_STATE_FILENAME,
            HostExecutionEngine,
            register_active_attempt,
            reconcile_host_state_unlocked,
        )
        from repo_contract import lock_repo_contract, read_json
        from stage_review import _serial_lock, resume_staged_transactions
        from task_staging import create_task_lease

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=10, worker_turns=4)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )
            store.transition_task("final_only", "in_progress", actor="host")
            lease = create_task_lease(
                root,
                task_id="final_only",
                write_set=["reproduce.sh", "analysis.py"],
                read_set=[],
                match_window_lines=20,
            )
            (lease.staging_dir / "analysis.py").write_text("DRAFT_MARKER = 42\n", encoding="utf-8")
            register_active_attempt(root, lease)

            # Simulate crash recovery: resume_staged_transactions preserves the valid attempt lease
            # while transitioning in_progress -> open so the engine can resume it.
            pending = resume_staged_transactions(root, store)
            self.assertEqual(pending, [])
            self.assertEqual(store.read_only_view().get_task("final_only")["status"], "open")
            lease_doc = read_json(root / "execution" / "leases" / f"{lease.lease_id}.json")
            self.assertFalse(lease_doc.get("stale"))

            observed: dict[str, object] = {}

            def model(client, messages, **kwargs):
                if "resume" not in observed:
                    observed["prompt"] = json.dumps(messages, ensure_ascii=False)
                # Read existing draft created before the simulated crash.
                step_calls = len(observed.get("calls", []))
                observed.setdefault("calls", []).append(step_calls)
                if step_calls == 0:
                    return _tool_call("r0", "read_file", {"path": "analysis.py"})
                return _tool_call(
                    "r1",
                    "report_blocker",
                    {"blocker_type": "runtime_error", "reason": "verified resume"},
                )

            run.model = model
            engine = HostExecutionEngine(run, store, plan, {"version": 1, "milestones": [], "notes": []})
            res = engine.apply("dispatch_coder", {"task_id": "final_only", "brief": "Continue draft"})
            self.assertEqual(res["lease_id"], lease.lease_id)
            self.assertIn("RESUMING EXISTING STAGING DRAFT", str(observed["prompt"]))
            self.assertIn("analysis.py", str(observed["prompt"]))

            # Negative check: base_tree drift invalidates the orphaned lease and clears the stale attempt.
            store.transition_task("final_only", "in_progress", actor="host")
            (root / "candidate" / "drift.txt").write_text("drifted\n", encoding="utf-8")
            resume_staged_transactions(root, store)
            self.assertTrue(read_json(root / "execution" / "leases" / f"{lease.lease_id}.json").get("stale"))
            with _serial_lock(root):
                rec = reconcile_host_state_unlocked(root, store)
            self.assertEqual(rec["state"]["attempts"], {})
            self.assertTrue((root / "execution" / HOST_STATE_FILENAME).is_file())

    def test_zero_budget_submit_checked_attempt_and_terminal_exhaustion(self):
        from host_execution import HOST_STATE_FILENAME, LEGACY_STAGED_TURNS_FILENAME, HostExecutionEngine
        from repo_contract import atomic_json, lock_repo_contract, read_json
        from staged_execution import implement_task

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Total worker turns = 2; legacy staged_turns.json starts at 1 -> only 1 turn remaining!
            run = _make_run(root, turns=2, worker_turns=4)
            atomic_json(root / "execution" / LEGACY_STAGED_TURNS_FILENAME, {"used": 1})
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                fname = "smoke.csv" if mode == "check" else "results.csv"
                (output / fname).write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0, "tail": "ok"}

            run.run_container = container

            def worker_last_turn_only_check(client, messages, **kwargs):
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "w0a",
                            "type": "function",
                            "function": {
                                "name": "stage_write_file",
                                "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"}),
                            },
                        },
                        {
                            "id": "w0b",
                            "type": "function",
                            "function": {
                                "name": "stage_write_file",
                                "arguments": json.dumps({"path": "analysis.py", "content": "PASS = 1\n"}),
                            },
                        },
                        {
                            "id": "w0c",
                            "type": "function",
                            "function": {"name": "stage_run_check", "arguments": "{}"},
                        },
                    ],
                }

            run.model = worker_last_turn_only_check
            res = implement_task(
                run,
                store,
                plan,
                store.read_only_view().get_task("final_only"),
                "Write and check on last turn",
                allow_report_blocker=True,
                raise_on_failure=False,
            )
            self.assertEqual(res["status"], "turn_limit_reached")
            self.assertEqual(res["attempt_status"], "CHECKED")
            self.assertEqual(res["turns_used"], 1)
            # Legacy staged_turns.json must NOT be dual-written after migration into host_state.json.
            self.assertEqual(read_json(root / "execution" / LEGACY_STAGED_TURNS_FILENAME)["used"], 1)
            self.assertEqual(read_json(root / "execution" / HOST_STATE_FILENAME)["worker_turns_used"], 2)

            engine = HostExecutionEngine(run, store, plan, {"version": 1, "milestones": [], "notes": []})
            snap = engine.snapshot()
            self.assertEqual(snap["budgets"]["worker_turns_remaining"], 0)
            self.assertFalse(snap["terminal"])
            self.assertEqual(snap["submittable_task_ids"], ["final_only"])
            self.assertIn("submit_checked_attempt", snap["allowed_actions"])
            self.assertNotIn("dispatch_coder", snap["allowed_actions"])
            with self.assertRaises(ValueError):
                engine.apply("dispatch_coder", {"task_id": "final_only", "brief": "Impossible"})

            # Now run Kimi Coordinator at 0 remaining worker turns: submit -> full -> finish!
            coord_calls = {"n": 0}

            def coord_model(client, messages, **kwargs):
                if _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                n = coord_calls["n"]
                coord_calls["n"] += 1
                if n == 0:
                    return _tool_call("c0", "submit_checked_attempt", {"task_id": "final_only"})
                if n == 1:
                    return _tool_call("c1", "run_full_pipeline", {})
                return _tool_call("c2", "finish_execution", {"summary": "Submitted CHECKED attempt at zero budget"})

            run.model = coord_model
            execute_stages(run, plan)
            self.assertEqual(store.read_only_view().get_task("final_only")["status"], "frozen")
            self.assertTrue((root / "execution.done.json").is_file())

        # Separate workspace: 0 worker turns left and only DRAFT -> 0 coordinator model calls, immediate terminal!
        with tempfile.TemporaryDirectory() as directory2:
            root2 = Path(directory2)
            run2 = _make_run(root2, turns=1, worker_turns=4)
            plan2 = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root2 / "plan.locked.json").write_text(json.dumps(plan2), encoding="utf-8")
            lock_repo_contract(root2, assets={}, plan=plan2)
            store2 = open_host_beads(root2)
            store2.import_initial_code_plan(
                plan2,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )
            atomic_json(
                root2 / "execution" / HOST_STATE_FILENAME,
                {"version": 1, "worker_turns_used": 1, "attempts": {}},
            )
            coord_invocations = {"n": 0}

            def never_called_model(client, messages, **kwargs):
                coord_invocations["n"] += 1
                raise AssertionError("Coordinator model must NOT be invoked in terminal 0-budget state")

            run2.model = never_called_model
            with self.assertRaisesRegex(RuntimeError, "Worker turn budget exhausted"):
                execute_stages(run2, plan2)
            self.assertEqual(coord_invocations["n"], 0)

    def test_frozen_stage_outputs_shared_manifest_permissions_and_tamper_rejection(self):
        import primitives
        from host_execution import inspect_stage_artifact
        from repo_contract import lock_repo_contract
        from staged_execution import implement_task, resolve_frozen_upstream_outputs
        from task_staging import LeaseViolationError, prepare_scheduled_task_session

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=10, worker_turns=4)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            dep_task = {
                "id": "dep_s1",
                "kind": "artifact_stage",
                "stage_dir": "stages/dep_s1",
                "title": "Upstream dep",
                "claims": [],
                "checks": [],
                "depends_on": [],
                "owned_files": ["stages/dep_s1/reproduce.sh", "stages/dep_s1/build.py"],
                "contract_slices": [("plan", "claim:c1")],
            }
            final_task = {
                "id": "final_s2",
                "kind": "final_pipeline",
                "title": "Final",
                "claims": ["c1"],
                "checks": [],
                "depends_on": ["dep_s1"],
                "owned_files": ["reproduce.sh", "analysis.py"],
                "contract_slices": [("plan", "claim:c1")],
            }
            store.import_initial_code_plan(plan, {"tasks": [dep_task, final_task]})

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                (output / "manifest.csv").write_text("image_id,group\n1,train\n2,test\n", encoding="utf-8")
                import numpy as np
                np.savez(output / "arrays.npz", x=np.array([1.0, 2.0]))
                return {"exit_code": 0, "tail": "ok"}

            run.run_container = container

            def dep_model(client, messages, **kwargs):
                if _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "d0",
                            "type": "function",
                            "function": {
                                "name": "stage_write_file",
                                "arguments": json.dumps({"path": "stages/dep_s1/reproduce.sh", "content": "true\n"}),
                            },
                        },
                        {
                            "id": "d1",
                            "type": "function",
                            "function": {
                                "name": "stage_write_file",
                                "arguments": json.dumps({"path": "stages/dep_s1/build.py", "content": "OK = 1\n"}),
                            },
                        },
                        {
                            "id": "d2",
                            "type": "function",
                            "function": {"name": "submit_stage_patch", "arguments": "{}"},
                        },
                    ],
                }

            run.model = dep_model
            res = implement_task(
                run, store, plan, store.read_only_view().get_task("dep_s1"), "Freeze dep_s1"
            )
            self.assertEqual(res["status"], "promoted_frozen")

            # 1) Sandbox path gets full directory (including .npz & guards.json).
            up_dirs, _ = resolve_frozen_upstream_outputs(run, final_task)
            manifest_csv = up_dirs["dep_s1"] / "manifest.csv"
            self.assertTrue((up_dirs["dep_s1"] / "arrays.npz").is_file())
            self.assertTrue((up_dirs["dep_s1"] / "guards.json").is_file())

            # 2) Worker gateway reads CSV/text, searches /stages/dep_s1/, but rejects guards.json and .npz.
            from host_execution import resolve_frozen_stage_manifest

            frozen_manifest = resolve_frozen_stage_manifest(root, ["dep_s1"])
            session = prepare_scheduled_task_session(
                root,
                beads_store=store,
                task_id="final_s2",
                objective="Downstream",
                dynamic_instruction="Read upstream",
                read_set=["stages/dep_s1/"],
                assets={},
                frozen_stage_manifest=frozen_manifest,
            )
            gw = session["gateway"]
            r_csv = gw.dispatch("read_file", {"path": "/stages/dep_s1/manifest.csv"})
            self.assertEqual(r_csv["source"], "stage_output")
            self.assertIn("image_id,group", r_csv["text"])
            s_csv = gw.dispatch("search_code", {"query": "train", "path": "/stages/dep_s1/"})
            self.assertEqual(len(s_csv["matches"]), 1)
            with self.assertRaises(LeaseViolationError):
                gw.dispatch("read_file", {"path": "/stages/dep_s1/guards.json"})
            with self.assertRaisesRegex(ValueError, "Binary artifact"):
                gw.dispatch("read_file", {"path": "/stages/dep_s1/arrays.npz"})

            # 3) Coordinator inspect reads manifest.csv cleanly and rejects guards.json.
            insp = inspect_stage_artifact(
                run, {"scope": "stage_output", "task_id": "dep_s1", "path": "manifest.csv"}
            )
            self.assertIn("image_id,group", insp["text"])
            with self.assertRaises(LeaseViolationError):
                inspect_stage_artifact(
                    run, {"scope": "stage_output", "task_id": "dep_s1", "path": "guards.json"}
                )

            # 4) Tamper with manifest.csv on disk -> ALL THREE paths consistently reject!
            manifest_csv.write_text("image_id,group\n1,TAMPERED\n", encoding="utf-8")
            with self.assertRaisesRegex(LeaseViolationError, "tampered"):
                gw.dispatch("read_file", {"path": "/stages/dep_s1/manifest.csv"})
            with self.assertRaisesRegex(LeaseViolationError, "diverged|tampered"):
                gw.dispatch("search_code", {"query": "TAMPERED", "path": "/stages/dep_s1/"})
            with self.assertRaisesRegex(ValueError, "Frozen check artifacts changed"):
                inspect_stage_artifact(
                    run, {"scope": "stage_output", "task_id": "dep_s1", "path": "manifest.csv"}
                )
            with self.assertRaisesRegex(ValueError, "Frozen check artifacts changed"):
                resolve_frozen_upstream_outputs(run, final_task)

    def test_staged_edit_window_20_preserves_t04a_default_and_docstring_guard_exemption(self):
        from host_execution import STAGED_MATCH_WINDOW_LINES
        from repo_contract import lock_repo_contract
        from stage_validation import GuardValidationError, run_host_static_guards
        from task_staging import (
            DEFAULT_MATCH_WINDOW_LINES,
            mvp_tool_schemas,
            prepare_scheduled_task_session,
        )

        self.assertEqual(DEFAULT_MATCH_WINDOW_LINES, 2)
        self.assertEqual(STAGED_MATCH_WINDOW_LINES, 20)
        default_desc = next(s["function"]["description"] for s in mvp_tool_schemas() if s["function"]["name"] == "stage_edit_blocks")
        self.assertIn("±2 lines", default_desc)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_w",
                            "kind": "final_pipeline",
                            "title": "Window test",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )
            lines_content = "\n".join(f"LINE_{i} = {i}" for i in range(1, 31)) + "\n"

            # Default prepare_scheduled_task_session preserves ±2 and rejects a +10 line shift.
            s_default = prepare_scheduled_task_session(
                root, beads_store=store, task_id="final_w", objective="Obj", dynamic_instruction="Go"
            )
            w_res = s_default["gateway"].dispatch("stage_write_file", {"path": "analysis.py", "content": lines_content})
            with self.assertRaisesRegex(ValueError, "±2 lines"):
                s_default["gateway"].dispatch(
                    "stage_edit_blocks",
                    {
                        "path": "analysis.py",
                        "base_file_hash": w_res["staged_file_hash"],
                        "edits": [{"start_line": 2, "end_line": 2, "old_text": "LINE_12 = 12", "new_text": "LINE_12 = 999"}],
                    },
                )

            # Staged session with match_window_lines=20 exposes ±20 and accepts the +10 shift.
            s_staged = prepare_scheduled_task_session(
                root,
                beads_store=store,
                task_id="final_w",
                objective="Obj",
                dynamic_instruction="Go",
                match_window_lines=STAGED_MATCH_WINDOW_LINES,
            )
            staged_desc = next(s["function"]["description"] for s in s_staged["tools"] if s["function"]["name"] == "stage_edit_blocks")
            self.assertIn("±20 lines", staged_desc)
            w2 = s_staged["gateway"].dispatch("stage_write_file", {"path": "analysis.py", "content": lines_content})
            ed = s_staged["gateway"].dispatch(
                "stage_edit_blocks",
                {
                    "path": "analysis.py",
                    "base_file_hash": w2["staged_file_hash"],
                    "edits": [{"start_line": 2, "end_line": 2, "old_text": "LINE_12 = 12", "new_text": "LINE_12 = 999"}],
                },
            )
            self.assertEqual(ed["edits_applied"], 1)

            # Docstring exemption: pure module/class/function docstrings mentioning guards.json pass,
            # while non-docstring strings / assignments / f-strings / shell still raise GUARD_SPOOF_FORBIDDEN.
            code_dir = root / "guard_doc_ok"
            code_dir.mkdir()
            (code_dir / "reproduce.sh").write_text("#!/bin/bash\npython3 mod.py \"$1\"\n", encoding="utf-8")
            (code_dir / "mod.py").write_text(
                '"""Module summary: primitives handles guards.json and LAION_GUARDS_PATH."""\n'
                "class Helper:\n"
                '    """Class docstring mentioning guards.json safely."""\n'
                "    def run(self):\n"
                '        """Method docstring mentioning LAION_GUARDS_PATH."""\n'
                "        return 1\n",
                encoding="utf-8",
            )
            run_host_static_guards(code_dir)

            (code_dir / "mod.py").write_text("BAD = 'guards.json'\n", encoding="utf-8")
            with self.assertRaises(GuardValidationError) as ctx_assign:
                run_host_static_guards(code_dir)
            self.assertEqual(ctx_assign.exception.error_code, "GUARD_SPOOF_FORBIDDEN")

            (code_dir / "mod.py").write_text("print(f'x={1} guards.json')\n", encoding="utf-8")
            with self.assertRaises(GuardValidationError) as ctx_fstr:
                run_host_static_guards(code_dir)
            self.assertEqual(ctx_fstr.exception.error_code, "GUARD_SPOOF_FORBIDDEN")

    def test_inputs_stage_modules_includes_host_execution(self):
        import ast
        from repo_contract import ROOT

        ra_src = (ROOT / "reproduce_agent.py").read_text(encoding="utf-8")
        tree = ast.parse(ra_src)
        found_tuple = None
        for node in ast.walk(tree):
            if isinstance(node, ast.DictComp):
                for comp in node.generators:
                    if isinstance(comp.iter, ast.Tuple):
                        elts = [getattr(e, "value", None) for e in comp.iter.elts]
                        if "kimi_coordinator.py" in elts and "task_staging.py" in elts:
                            found_tuple = set(elts)
        self.assertIsNotNone(found_tuple)
        self.assertIn("host_execution.py", found_tuple)

    def test_stale_check_and_mutation_callbacks_do_not_overwrite_newer_lease(self):
        from unittest.mock import patch
        from host_execution import (
            HOST_STATE_FILENAME,
            demote_attempt_to_draft,
            register_active_attempt,
        )
        from repo_contract import lock_repo_contract, read_json
        from staged_execution import implement_task
        from task_staging import ExecutorToolGateway, create_task_lease, load_task_lease

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=10, worker_turns=4)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                (output / "smoke.csv").write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0, "tail": "ok"}

            run.run_container = container
            lease_new_holder: dict[str, object] = {}
            orig_finish_check = ExecutorToolGateway._finish_check_result

            def supersede_before_check_callback(gw, check_res):
                # Runs AFTER sandbox check finishes (outside _guarded_runner_call) and
                # BEFORE _on_check_completed records CHECKED for the old lease.
                if "lease_new" not in lease_new_holder:
                    lease_new = create_task_lease(
                        root,
                        task_id="final_only",
                        write_set=["reproduce.sh", "analysis.py"],
                        read_set=[],
                    )
                    (lease_new.staging_dir / "analysis.py").write_text("NEW_LEASE = 2\n", encoding="utf-8")
                    register_active_attempt(root, lease_new)
                    lease_new_holder["lease_new"] = lease_new
                return orig_finish_check(gw, check_res)

            step = {"n": 0}

            def model(client, messages, **kwargs):
                n = step["n"]
                step["n"] += 1
                if n == 0:
                    return {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "w0a",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"}),
                                },
                            },
                            {
                                "id": "w0b",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "analysis.py", "content": "OLD_LEASE = 1\n"}),
                                },
                            },
                        ],
                    }
                if n == 1:
                    return _tool_call("w1", "stage_run_check", {})
                if n == 2:
                    # Also exercise _on_staging_mutated (unlocked under _serial_lock) while superseded!
                    return _tool_call(
                        "w2",
                        "stage_write_file",
                        {"path": "analysis.py", "content": "OLD_LEASE = 11\n"},
                    )
                return _tool_call(
                    "w3",
                    "report_blocker",
                    {"blocker_type": "runtime_error", "reason": "stop after superseded check and write"},
                )

            run.model = model
            with patch.object(ExecutorToolGateway, "_finish_check_result", supersede_before_check_callback):
                res = implement_task(
                    run,
                    store,
                    plan,
                    store.read_only_view().get_task("final_only"),
                    "Verify stale callbacks do not overwrite new lease",
                    allow_report_blocker=True,
                    raise_on_failure=False,
                )
            lease_new = lease_new_holder["lease_new"]
            att = read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]
            self.assertNotEqual(res["lease_id"], lease_new.lease_id)
            self.assertEqual(att["lease_id"], lease_new.lease_id)
            self.assertEqual(att["status"], "DRAFT")
            self.assertIsNone(att.get("checked_tree_hash"))
            old_lease_obj = load_task_lease(root, res["lease_id"], actor="host")
            self.assertIsNone(demote_attempt_to_draft(root, old_lease_obj, last_check={"err": "late"}))
            att_after = read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]
            self.assertEqual(att_after["lease_id"], lease_new.lease_id)
            self.assertEqual(att_after["status"], "DRAFT")
            self.assertIsNone(att_after.get("last_check"))

    def test_superseded_checked_submission_preserves_new_attempt_and_beads_status(self):
        from unittest.mock import patch
        from host_execution import (
            HOST_STATE_FILENAME,
            HostExecutionEngine,
            register_active_attempt,
        )
        from repo_contract import lock_repo_contract, read_json
        from staged_execution import implement_task
        from task_staging import ExecutorToolGateway, create_task_lease

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=10, worker_turns=4)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                (output / "smoke.csv").write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0, "tail": "ok"}

            run.run_container = container
            step = {"n": 0}

            def model(client, messages, **kwargs):
                n = step["n"]
                step["n"] += 1
                if n == 0:
                    return {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "w0a",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"}),
                                },
                            },
                            {
                                "id": "w0b",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "analysis.py", "content": "OK = 1\n"}),
                                },
                            },
                        ],
                    }
                if n == 1:
                    return _tool_call("w1", "stage_run_check", {})
                return _tool_call(
                    "w2",
                    "report_blocker",
                    {"blocker_type": "runtime_error", "reason": "checked pause"},
                )

            run.model = model
            paused = implement_task(
                run,
                store,
                plan,
                store.read_only_view().get_task("final_only"),
                "Create old CHECKED attempt",
                allow_report_blocker=True,
                raise_on_failure=False,
            )
            self.assertEqual(paused["attempt_status"], "CHECKED")
            old_lease_id = paused["lease_id"]
            leases_dir = root / "execution" / "leases"
            engine = HostExecutionEngine(run, store, plan, {"version": 1, "milestones": [], "notes": []})

            # Part A: new lease takes over + task is in_progress BEFORE submit_verified_checked_attempt's lock.
            lease_new_a = create_task_lease(
                root, task_id="final_only", write_set=["reproduce.sh", "analysis.py"], read_set=[]
            )
            (lease_new_a.staging_dir / "analysis.py").write_text("NEW_A = 1\n", encoding="utf-8")
            orig_submit = ExecutorToolGateway.submit_verified_checked_attempt

            def supersede_before_submit(gw, **kw):
                register_active_attempt(root, lease_new_a)
                return orig_submit(gw, **kw)

            with patch.object(ExecutorToolGateway, "submit_verified_checked_attempt", supersede_before_submit):
                res_a = engine.apply("submit_checked_attempt", {"task_id": "final_only"})

            self.assertFalse(res_a["ok"])
            self.assertEqual(res_a["error_code"], "ATTEMPT_LEASE_SUPERSEDED")
            self.assertFalse((leases_dir / f"{old_lease_id}.submission.json").exists())
            self.assertEqual(store.read_only_view().get_task("final_only")["status"], "in_progress")
            self.assertEqual(
                read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]["lease_id"],
                lease_new_a.lease_id,
            )

            # Part B: reset old lease as CHECKED; during promote() review rejection, lease_new_b supersedes!
            from task_staging import load_task_lease

            store.transition_task("final_only", "open", actor="host")
            old_lease_obj = load_task_lease(root, old_lease_id, actor="host")
            old_check_doc = read_json(leases_dir / f"{old_lease_id}.check_report.json")
            from host_execution import record_attempt_checked

            register_active_attempt(root, old_lease_obj, preserve_checked_if_same_lease=False)
            record_attempt_checked(
                root,
                old_lease_obj,
                {
                    "stage_status": "CHECK_PASSED",
                    "staged_tree_hash": old_check_doc["staged_tree_hash"],
                    "diff_sha256": old_check_doc["diff_sha256"],
                    "check_report_sha256": sha256_file(leases_dir / f"{old_lease_id}.check_report.json"),
                    "check_report_artifact": f"{old_lease_id}.check_report.json",
                    "out_dir": old_check_doc["execution"]["out_dir"],
                    "out_artifacts": sorted(old_check_doc["execution"]["out_artifacts"].keys()),
                    "ready_for_full": old_check_doc["ready_for_full"],
                },
            )
            lease_new_b = create_task_lease(
                root, task_id="final_only", write_set=["reproduce.sh", "analysis.py"], read_set=[]
            )
            (lease_new_b.staging_dir / "analysis.py").write_text("NEW_B = 2\n", encoding="utf-8")

            def fake_promote_superseded(r, st, lid):
                register_active_attempt(root, lease_new_b)
                return {
                    "ok": False,
                    "status": "review_rejected",
                    "error_code": "REVIEW_REVISE",
                    "summary": "superseded during review",
                }

            with patch("staged_execution.promote", fake_promote_superseded):
                res_b = engine.apply("submit_checked_attempt", {"task_id": "final_only"})

            self.assertFalse(res_b["ok"])
            self.assertEqual(store.read_only_view().get_task("final_only")["status"], "in_progress")
            att_b = read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]
            self.assertEqual(att_b["lease_id"], lease_new_b.lease_id)
            self.assertEqual(att_b["status"], "DRAFT")
            self.assertIsNone(att_b.get("last_review"))

    def test_clear_task_attempts_expected_lease_id_preserves_newer_lease_after_promote(self):
        from unittest.mock import patch
        from host_execution import (
            HOST_STATE_FILENAME,
            HostExecutionEngine,
            clear_task_attempts,
            register_active_attempt,
        )
        from repo_contract import lock_repo_contract, read_json
        from staged_execution import implement_task
        from task_staging import create_task_lease

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=10, worker_turns=4)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )

            # 1) Direct unit check on expected_lease_id conditional clear.
            l1 = create_task_lease(root, task_id="final_only", write_set=["reproduce.sh", "analysis.py"], read_set=[])
            l2 = create_task_lease(root, task_id="final_only", write_set=["reproduce.sh", "analysis.py"], read_set=[])
            register_active_attempt(root, l2)
            self.assertFalse(clear_task_attempts(root, ["final_only"], expected_lease_id=l1.lease_id))
            self.assertEqual(
                read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]["lease_id"],
                l2.lease_id,
            )
            self.assertTrue(clear_task_attempts(root, ["final_only"], expected_lease_id=l2.lease_id))
            self.assertEqual(read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"], {})

            # 2) Integration check: promote() succeeds, newer lease takes over before clear_task_attempts runs.
            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                (output / "smoke.csv").write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0, "tail": "ok"}

            run.run_container = container
            step = {"n": 0}

            def model(client, messages, **kwargs):
                n = step["n"]
                step["n"] += 1
                if n == 0:
                    return {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "w0a",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"}),
                                },
                            },
                            {
                                "id": "w0b",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({"path": "analysis.py", "content": "OK = 1\n"}),
                                },
                            },
                        ],
                    }
                if n == 1:
                    return _tool_call("w1", "stage_run_check", {})
                return _tool_call(
                    "w2",
                    "report_blocker",
                    {"blocker_type": "runtime_error", "reason": "pause CHECKED"},
                )

            run.model = model
            paused = implement_task(
                run,
                store,
                plan,
                store.read_only_view().get_task("final_only"),
                "Create CHECKED attempt",
                allow_report_blocker=True,
                raise_on_failure=False,
            )
            self.assertEqual(paused["attempt_status"], "CHECKED")
            lease_new_after = create_task_lease(
                root, task_id="final_only", write_set=["reproduce.sh", "analysis.py"], read_set=[]
            )

            def fake_promote_with_takeover(r, st, lid):
                register_active_attempt(root, lease_new_after)
                return {
                    "ok": True,
                    "status": "promoted_frozen",
                    "promoted": True,
                    "frozen": True,
                }

            engine = HostExecutionEngine(run, store, plan, {"version": 1, "milestones": [], "notes": []})
            with patch("staged_execution.promote", fake_promote_with_takeover):
                res = engine.apply("submit_checked_attempt", {"task_id": "final_only"})
            self.assertTrue(res["ok"])
            self.assertEqual(
                read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]["lease_id"],
                lease_new_after.lease_id,
            )

    def test_submit_stage_patch_and_promote_reject_when_superseded_by_active_lease(self):
        from host_execution import HOST_STATE_FILENAME, register_active_attempt
        from repo_contract import lock_repo_contract, read_json
        from staged_execution import promote
        from task_staging import ExecutorToolGateway, create_task_lease

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=10, worker_turns=4)
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "final_only",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        }
                    ]
                },
            )
            store.transition_task("final_only", "in_progress", actor="host")

            def container(code, output, shards, mode, *, read_only, fit_output=None, stage_outputs=None):
                (output / "guards.json").write_text('{"called":["p"],"protocols_used":[],"events":{}}', encoding="utf-8")
                (output / "smoke.csv").write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0, "tail": "ok"}

            run.run_container = container
            leases_dir = root / "execution" / "leases"

            # Path 1: submit_stage_patch writes nothing and returns ATTEMPT_LEASE_SUPERSEDED when superseded before final lock.
            lease_old_1 = create_task_lease(
                root, task_id="final_only", write_set=["reproduce.sh", "analysis.py"], read_set=[]
            )
            register_active_attempt(root, lease_old_1)
            lease_new_1 = create_task_lease(
                root, task_id="final_only", write_set=["reproduce.sh", "analysis.py"], read_set=[]
            )

            def take_over_during_validation(_lease_obj, _staged_map, _diff):
                register_active_attempt(root, lease_new_1)
                return {"ok": True}

            gw1 = ExecutorToolGateway(
                lease_old_1,
                beads_view=store.read_only_view(),
                container_runner=container,
                post_stage_validator=take_over_during_validation,
            )
            gw1.dispatch("stage_write_file", {"path": "reproduce.sh", "content": "true\n"})
            gw1.dispatch("stage_write_file", {"path": "analysis.py", "content": "A = 1\n"})
            sub_res_1 = gw1.dispatch("submit_stage_patch", {})
            self.assertFalse(sub_res_1["ok"])
            self.assertEqual(sub_res_1["error_code"], "ATTEMPT_LEASE_SUPERSEDED")
            self.assertFalse((leases_dir / f"{lease_old_1.lease_id}.submission.json").exists())
            self.assertFalse((leases_dir / f"{lease_old_1.lease_id}.diff").exists())

            # Path 2: promote() rejects ATTEMPT_LEASE_SUPERSEDED when a newer lease takes over after submit_stage_patch.
            lease_old_2 = lease_new_1
            gw2 = ExecutorToolGateway(
                lease_old_2,
                beads_view=store.read_only_view(),
                container_runner=container,
            )
            gw2.dispatch("stage_write_file", {"path": "reproduce.sh", "content": "true\n"})
            gw2.dispatch("stage_write_file", {"path": "analysis.py", "content": "B = 2\n"})
            sub_res_2 = gw2.dispatch("submit_stage_patch", {})
            self.assertTrue(sub_res_2["ok"])

            lease_new_2 = create_task_lease(
                root, task_id="final_only", write_set=["reproduce.sh", "analysis.py"], read_set=[]
            )
            register_active_attempt(root, lease_new_2)

            review_calls = {"n": 0}

            def rev_model(client, messages, **kwargs):
                review_calls["n"] += 1
                return _auto_pass_review(client, messages)

            run.model = rev_model
            promo_res = promote(run, store, lease_old_2.lease_id)
            self.assertFalse(promo_res["ok"])
            self.assertEqual(promo_res["error_code"], "ATTEMPT_LEASE_SUPERSEDED")
            self.assertEqual(review_calls["n"], 0)
            self.assertEqual(store.read_only_view().get_task("final_only")["status"], "in_progress")
            self.assertEqual(
                read_json(root / "execution" / HOST_STATE_FILENAME)["attempts"]["final_only"]["lease_id"],
                lease_new_2.lease_id,
            )


if __name__ == "__main__":
    unittest.main()
