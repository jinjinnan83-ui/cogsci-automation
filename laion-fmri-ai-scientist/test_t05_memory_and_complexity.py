"""Batch 2 (T05-B + T05-C) tests: dual-tier task memory, complexity diagnostics, and split draft inheritance."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from beads_host import open_host_beads
from host_execution import (
    HostExecutionEngine,
    inspect_stage_artifact,
    record_attempt_checked,
    register_active_attempt,
)
from repo_contract import lock_repo_contract
from reproduce_agent import Reproduction
from staged_execution import execute_stages
from task_memory import (
    COMPLEXITY_THRESHOLDS,
    evaluate_task_complexity,
    has_pending_inherited_draft,
    load_task_memory,
    materialize_inherited_draft_for_task,
    record_check_outcome,
    record_verified_probe_fact,
    record_worker_turn_telemetry,
    render_task_memory_for_worker,
    update_task_memory_advisory,
)
from task_staging import MVP_TOOL_NAMES, ExecutorToolGateway, create_task_lease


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


def _make_run(root: Path, *, turns: int = 40, worker_turns: int = 12) -> Reproduction:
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


class T05MemoryAndComplexityTests(unittest.TestCase):
    def test_dual_tier_memory_trust_boundaries_and_hash_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            laion = root / "laion_asset"
            (laion / "stimuli").mkdir(parents=True)
            meta_csv = laion / "stimuli" / "task-images_metadata.csv"
            meta_csv.write_text("image_id,n_reps,unique_or_shared\nim1,rep3,unique\n", encoding="utf-8")

            run = _make_run(root)
            run.assets = {"laion": laion}
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {"laion": ["stimuli/task-images_metadata.csv"]},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={"laion": laion}, plan=plan)

            # Default ExecutorToolGateway must expose strictly MVP_TOOL_NAMES.
            lease = create_task_lease(
                root,
                task_id="task-1",
                write_set=["reproduce.sh", "analysis.py"],
                read_set=["inputs/laion"],
            )
            default_gw = ExecutorToolGateway(lease, assets={"laion": laion})
            self.assertEqual(tuple(t["function"]["name"] for t in default_gw.tool_schemas()), MVP_TOOL_NAMES)

            # With host probe callback enabled, probe_input_schema promotes fact to verified_facts.
            gw = ExecutorToolGateway(
                lease,
                assets={"laion": laion},
                include_probe_tool=True,
                on_probe_completed=lambda l_obj, norm, tgt, res: record_verified_probe_fact(
                    root,
                    l_obj.task_id,
                    probe_path=norm,
                    file_sha256=res["file_hash"],
                    probe_result=res,
                    host_file_path=tgt,
                ),
            )
            probe_res = gw.dispatch("probe_input_schema", {"path": "/inputs/laion/stimuli/task-images_metadata.csv"})
            self.assertEqual(probe_res["columns"], ["image_id", "n_reps", "unique_or_shared"])

            mem1 = load_task_memory(root, "task-1")
            self.assertEqual(len(mem1["verified_facts"]), 1)
            self.assertEqual(mem1["verified_facts"][0]["file_sha256"], probe_res["file_hash"])

            # Worker advisory tool cannot inject verified_facts / authoritative / unknown keys.
            with self.assertRaisesRegex(ValueError, "rejected keys"):
                update_task_memory_advisory(root, "task-1", {"verified_facts": [{"path": "/x", "file_sha256": "abc"}]})
            with self.assertRaisesRegex(ValueError, "rejected keys"):
                update_task_memory_advisory(root, "task-1", {"authoritative": {"checks": []}})

            # Worker notes citing a sha256 never promote into verified_facts.
            adv_res = update_task_memory_advisory(
                root,
                "task-1",
                {
                    "completed": ["Parsed stimulus IDs"],
                    "pending": ["Write regression"],
                    "next_action": "Add Ridge CV",
                    "notes": ["Observed sha256=deadbeef in readme"],
                },
            )
            self.assertTrue(adv_res["ok"])
            mem2 = load_task_memory(root, "task-1")
            self.assertEqual(len(mem2["verified_facts"]), 1)
            self.assertEqual(mem2["advisory"]["next_action"], "Add Ridge CV")

            # Mutating the underlying probed file invalidates stale verified_fact on read/render!
            meta_csv.write_text("image_id,n_reps,unique_or_shared,extra\nim1,rep3,unique,1\n", encoding="utf-8")
            mem3 = load_task_memory(root, "task-1")
            self.assertEqual(mem3["verified_facts"], [])
            rendered = render_task_memory_for_worker(root, "task-1")
            self.assertNotIn("HOST-VERIFIED PROBE FACTS", rendered)
            self.assertIn("ADVISORY WORKER NOTES", rendered)

    def test_cross_dispatch_incremental_resume_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            laion = root / "laion_asset"
            (laion / "stimuli").mkdir(parents=True)
            (laion / "stimuli" / "meta.csv").write_text("image_id,n_reps\nim1,3\n", encoding="utf-8")

            run = _make_run(root, turns=12, worker_turns=1)
            run.assets = {"laion": laion}
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {"laion": ["stimuli/meta.csv"]},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={"laion": laion}, plan=plan)

            def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                out.mkdir(parents=True, exist_ok=True)
                if "FAIL_MARKER" in (code / "analysis.py").read_text(encoding="utf-8"):
                    return {"exit_code": 1, "tail": 'File "/code/analysis.py", line 2, in build_features\nValueError: intentional check fail\n'}
                (out / "guards.json").write_text(
                    json.dumps({"called": ["load_a"], "protocols_used": [], "events": {}}),
                    encoding="utf-8",
                )
                fname = "smoke.csv" if mode == "check" else "results.csv"
                (out / fname).write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0}

            coord_step = {"n": 0}
            worker_dispatches: list[str] = []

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
                                "id": "final_eval",
                                "kind": "final_pipeline",
                                "title": "Main pipeline",
                                "depends_on": [],
                                "owned_files": ["reproduce.sh", "analysis.py"],
                                "contract_slices": [{"source": "plan", "selector": "claim:c1"}],
                            }],
                        })
                    if n in (1, 2):
                        return _tool_call(f"c{n}", "dispatch_coder", {"task_id": "final_eval", "brief": f"Attempt {n}"})
                    if n == 3:
                        return _tool_call("c3", "run_full_pipeline", {})
                    return _tool_call("c4", "finish_execution", {"summary": "OK"})

                sys_prompt = messages[0]["content"] + "\n" + messages[1]["content"]
                worker_dispatches.append(sys_prompt)
                if len(worker_dispatches) == 1:
                    calls = [
                        ("probe_input_schema", {"path": "/inputs/laion/stimuli/meta.csv"}),
                        ("stage_write_file", {"path": "reproduce.sh", "content": "#!/bin/bash\npython3 analysis.py \"$1\"\n"}),
                        ("stage_write_file", {"path": "analysis.py", "content": "FAIL_MARKER = True\ndef build_features():\n    return 1\n"}),
                        ("update_task_memory", {
                            "completed": ["Probed meta.csv columns"],
                            "pending": ["Remove FAIL_MARKER in build_features"],
                            "next_action": "Edit analysis.py line 1 and submit",
                        }),
                        ("stage_run_check", {}),
                    ]
                else:
                    # Assert incremental memory + verified probe fact + AST symbols + error location delivered!
                    self.assertIn("HOST-VERIFIED PROBE FACTS", sys_prompt)
                    self.assertIn("inputs/laion/stimuli/meta.csv", sys_prompt)
                    self.assertIn("def build_features", sys_prompt)
                    self.assertIn("Remove FAIL_MARKER in build_features", sys_prompt)
                    self.assertIn("intentional check fail", sys_prompt)
                    calls = [
                        ("stage_write_file", {"path": "analysis.py", "content": "def build_features():\n    return 1\n"}),
                        ("submit_stage_patch", {}),
                    ]
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": f"w{len(worker_dispatches)}_{i}", "type": "function", "function": {"name": nm, "arguments": json.dumps(ar)}}
                        for i, (nm, ar) in enumerate(calls)
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)
            self.assertEqual(len(worker_dispatches), 2)
            self.assertTrue((root / "execution.done.json").is_file())

    def test_complexity_diagnostics_all_7_signals_and_near_completion_guard(self):
        # Unit check covering all 7 trigger thresholds cleanly.
        all_triggers_mem = {
            "telemetry": {
                "dispatch_count": COMPLEXITY_THRESHOLDS["dispatch_count_gt"] + 1,
                "worker_turns_used": COMPLEXITY_THRESHOLDS["task_turns_gt"] + 1,
                "readonly_turns": 20,
                "consecutive_readonly_turns": COMPLEXITY_THRESHOLDS["consecutive_readonly_gt"] + 1,
                "repeated_error_streak": COMPLEXITY_THRESHOLDS["repeated_error_gte"],
                "max_owned_file_bytes": COMPLEXITY_THRESHOLDS["max_file_bytes_gt"] + 10,
            }
        }
        res_open = evaluate_task_complexity(
            all_triggers_mem,
            task_status="open",
            attempt_status="DRAFT",
            global_worker_turns_total=60,
        )
        self.assertTrue(res_open["reevaluation_required"])
        self.assertEqual(
            {t["signal"] for t in res_open["triggers"]},
            {
                "task_turns_gt",
                "consecutive_readonly_gt",
                "readonly_ratio_gt",
                "repeated_error_gte",
                "max_file_bytes_gt",
                "dispatch_count_gt",
                "global_budget_share_gt",
            },
        )

        # Near-completion guard suppresses alerts for CHECKED and frozen tasks!
        res_checked = evaluate_task_complexity(
            all_triggers_mem, task_status="open", attempt_status="CHECKED", global_worker_turns_total=60
        )
        self.assertFalse(res_checked["reevaluation_required"])
        self.assertTrue(res_checked["near_completion"])
        self.assertEqual(res_checked["recommended_actions"], ["submit_checked_attempt"])

        res_frozen = evaluate_task_complexity(
            all_triggers_mem, task_status="frozen", attempt_status=None, global_worker_turns_total=60
        )
        self.assertFalse(res_frozen["reevaluation_required"])
        self.assertTrue(res_frozen["near_completion"])

        # Integration check: update_task_memory-only turns do NOT reset consecutive_readonly_turns,
        # snapshot() surfaces complexity_alerts, and dispatch_coder is NEVER hard-blocked by alerts!
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=25, worker_turns=1)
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
                    "tasks": [{
                        "id": "t_heavy",
                        "kind": "final_pipeline",
                        "title": "Heavy task",
                        "claims": ["c1"],
                        "checks": [],
                        "depends_on": [],
                        "owned_files": ["reproduce.sh", "analysis.py"],
                        "contract_slices": [("plan", "claim:c1")],
                    }]
                },
            )
            lease = create_task_lease(root, task_id="t_heavy", write_set=["reproduce.sh", "analysis.py"], read_set=[])
            register_active_attempt(root, lease)

            # Simulate 6 readonly / advisory-only turns and 3 identical errors.
            for _ in range(6):
                tel_mem = record_worker_turn_telemetry(root, "t_heavy", is_readonly=True, lease=lease)
            self.assertEqual(tel_mem["telemetry"]["consecutive_readonly_turns"], 6)
            for _ in range(3):
                record_check_outcome(
                    root,
                    "t_heavy",
                    {"stage_status": "CHECK_FAILED", "error_code": "TEST_EXECUTION_FAILED", "failure_summary": "KeyError: 'beta_idx'"},
                )

            engine = HostExecutionEngine(run, store, plan, {"version": 1, "milestones": [], "notes": []})
            snap = engine.snapshot()
            self.assertEqual([a["task_id"] for a in snap["complexity_alerts"]], ["t_heavy"])
            signals = {t["signal"] for t in snap["complexity_alerts"][0]["triggers"]}
            self.assertTrue({"consecutive_readonly_gt", "readonly_ratio_gt", "repeated_error_gte"} <= signals)

            # Alert MUST NOT block dispatch_coder; and if check passes -> alert clears immediately!
            def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                out.mkdir(parents=True, exist_ok=True)
                (out / "guards.json").write_text(json.dumps({"called": ["ok"], "protocols_used": [], "events": {}}), encoding="utf-8")
                (out / ("smoke.csv" if mode == "check" else "results.csv")).write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0}

            run.run_container = container
            run.model = lambda client, messages, **kwargs: (
                _auto_pass_review(client, messages)
                if _is_review_call(messages)
                else {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "w0", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "reproduce.sh", "content": "true\n"})}},
                        {"id": "w1", "type": "function", "function": {"name": "stage_write_file", "arguments": json.dumps({"path": "analysis.py", "content": "X = 1\n"})}},
                        {"id": "w2", "type": "function", "function": {"name": "submit_stage_patch", "arguments": "{}"}},
                    ],
                }
            )
            res = engine.apply("dispatch_coder", {"task_id": "t_heavy", "brief": "Proceed directly"})
            self.assertTrue(res["ok"])
            snap2 = engine.snapshot()
            self.assertEqual(snap2["complexity_alerts"], [])

    def test_split_task_draft_inheritance_ready_deferred_tamper_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            laion = root / "laion_asset"
            (laion / "stimuli").mkdir(parents=True)
            (laion / "stimuli" / "meta.csv").write_text("image_id,n_reps\nim1,3\n", encoding="utf-8")

            run = _make_run(root, turns=20, worker_turns=4)
            run.assets = {"laion": laion}
            plan = {
                "claims": [{"id": "c1", "primary_metric": "r_main", "control_metrics": []}],
                "response_source": "none",
                "protocol": "main",
                "rois": [],
                "statistics": [],
                "checks": [],
                "data_access": {"laion": ["stimuli/meta.csv"]},
            }
            (root / "plan.locked.json").write_text(json.dumps(plan), encoding="utf-8")
            lock_repo_contract(root, assets={"laion": laion}, plan=plan)
            store = open_host_beads(root)
            store.import_initial_code_plan(
                plan,
                {
                    "tasks": [
                        {
                            "id": "stage_big",
                            "kind": "artifact_stage",
                            "title": "Big upstream stage",
                            "claims": [],
                            "checks": [],
                            "depends_on": [],
                            "owned_files": ["stages/stage_big/reproduce.sh", "stages/stage_big/part1.py", "stages/stage_big/part2.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        },
                        {
                            "id": "final_eval",
                            "kind": "final_pipeline",
                            "title": "Final",
                            "claims": ["c1"],
                            "checks": [],
                            "depends_on": ["stage_big"],
                            "owned_files": ["reproduce.sh", "analysis.py"],
                            "contract_slices": [("plan", "claim:c1")],
                        },
                    ]
                },
            )
            store.transition_task("stage_big", "in_progress", actor="host")
            parent_lease = create_task_lease(
                root,
                task_id="stage_big",
                write_set=["stages/stage_big/reproduce.sh", "stages/stage_big/part1.py", "stages/stage_big/part2.py"],
                read_set=["inputs/laion"],
            )

            def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                out.mkdir(parents=True, exist_ok=True)
                (out / "guards.json").write_text(json.dumps({"called": ["ok"], "protocols_used": [], "events": {}}), encoding="utf-8")
                (out / "a.csv").write_text("k,v\nx,1\n", encoding="utf-8")
                (out / ("smoke.csv" if mode == "check" else "results.csv")).write_text("claim_id,metric,value\nc1,r_main,1.0\n", encoding="utf-8")
                return {"exit_code": 0}

            gw_p = ExecutorToolGateway(
                parent_lease,
                assets={"laion": laion},
                beads_view=store.read_only_view(),
                container_runner=container,
                include_probe_tool=True,
                on_probe_completed=lambda l_obj, norm, tgt, res: record_verified_probe_fact(
                    root, l_obj.task_id, probe_path=norm, file_sha256=res["file_hash"], probe_result=res, host_file_path=tgt
                ),
            )
            gw_p.dispatch("probe_input_schema", {"path": "/inputs/laion/stimuli/meta.csv"})
            gw_p.dispatch("stage_write_file", {"path": "stages/stage_big/reproduce.sh", "content": "true\n"})
            gw_p.dispatch("stage_write_file", {"path": "stages/stage_big/part1.py", "content": "PART1_VAL = 10\n"})
            gw_p.dispatch("stage_write_file", {"path": "stages/stage_big/part2.py", "content": "PART2_VAL = 20\n"})
            update_task_memory_advisory(root, "stage_big", {"notes": ["Keep alpha grid small"]})
            record_check_outcome(
                root, "stage_big", {"stage_status": "CHECK_FAILED", "error_code": "TIMEOUT", "failure_summary": "Too slow"}
            )
            chk_parent = gw_p.dispatch("stage_run_check", {})
            self.assertEqual(chk_parent["stage_status"], "CHECK_PASSED")
            register_active_attempt(root, parent_lease)
            record_attempt_checked(root, parent_lease, chk_parent)
            store.transition_task("stage_big", "open", note="Paused before split", actor="host")

            engine = HostExecutionEngine(run, store, plan, {"version": 1, "milestones": [], "notes": []})

            # Validation guards reject invalid inherit_files BEFORE touching Beads!
            with self.assertRaisesRegex(ValueError, "must belong to subtask.owned_files"):
                engine.apply("split_task", {
                    "parent_task_id": "stage_big",
                    "reason": "bad dest",
                    "subtasks": [
                        {
                            "id": "sub_1", "kind": "artifact_stage", "title": "S1", "depends_on": [],
                            "owned_files": ["stages/sub_1/reproduce.sh", "stages/sub_1/part1.py"],
                            "inherit_files": {"stages/sub_2/evil.py": "stages/stage_big/part1.py"},
                        },
                        {
                            "id": "sub_2", "kind": "artifact_stage", "title": "S2", "depends_on": ["sub_1"],
                            "owned_files": ["stages/sub_2/reproduce.sh", "stages/sub_2/part2.py"],
                        },
                    ],
                })
            with self.assertRaisesRegex(ValueError, "not present in captured parent files"):
                engine.apply("split_task", {
                    "parent_task_id": "stage_big",
                    "reason": "missing src",
                    "subtasks": [
                        {
                            "id": "sub_1", "kind": "artifact_stage", "title": "S1", "depends_on": [],
                            "owned_files": ["stages/sub_1/reproduce.sh", "stages/sub_1/part1.py"],
                            "inherit_files": {"stages/sub_1/part1.py": "stages/stage_big/nonexistent.py"},
                        },
                        {
                            "id": "sub_2", "kind": "artifact_stage", "title": "S2", "depends_on": ["sub_1"],
                            "owned_files": ["stages/sub_2/reproduce.sh", "stages/sub_2/part2.py"],
                        },
                    ],
                })
            self.assertEqual([t["id"] for t in store.read_only_view().list_tasks()], ["stage_big", "final_eval"])

            # Valid split_task inherits staging files cleanly!
            split_res = engine.apply("split_task", {
                "parent_task_id": "stage_big",
                "reason": "split into ready part1 and downstream part2",
                "subtasks": [
                    {
                        "id": "sub_a", "kind": "artifact_stage", "title": "Part 1", "depends_on": [],
                        "owned_files": ["stages/sub_a/reproduce.sh", "stages/sub_a/part1.py"],
                        "inherit_files": {
                            "stages/sub_a/reproduce.sh": "stages/stage_big/reproduce.sh",
                            "stages/sub_a/part1.py": "stages/stage_big/part1.py",
                        },
                    },
                    {
                        "id": "sub_b", "kind": "artifact_stage", "title": "Part 2", "depends_on": ["sub_a"],
                        "owned_files": ["stages/sub_b/reproduce.sh", "stages/sub_b/part2.py"],
                        "inherit_files": {
                            "stages/sub_b/reproduce.sh": "stages/stage_big/reproduce.sh",
                            "stages/sub_b/part2.py": "stages/stage_big/part2.py",
                        },
                    },
                ],
            })
            inh = split_res["inherited_drafts"]
            self.assertIn("sub_a", inh["materialized"])
            self.assertEqual(inh["materialized"]["sub_a"]["attempt_status"], "DRAFT")
            self.assertNotEqual(inh["materialized"]["sub_a"]["lease_id"], parent_lease.lease_id)
            self.assertIn("sub_b", inh["deferred"])
            self.assertTrue(has_pending_inherited_draft(root, "sub_b"))

            # Ready child sub_a MUST be DRAFT (never CHECKED/frozen), NOT submittable directly via submit_checked_attempt!
            snap = engine.snapshot()
            self.assertEqual(snap["submittable_task_ids"], [])
            self.assertEqual(snap["active_draft_task_ids"], ["sub_a"])
            with self.assertRaisesRegex(ValueError, "No verified CHECKED attempt"):
                engine.apply("submit_checked_attempt", {"task_id": "sub_a"})

            # Inspect sub_a inherited staging draft immediately via Coordinator tool!
            insp = inspect_stage_artifact(run, {"scope": "staging", "task_id": "sub_a", "path": "stages/sub_a/part1.py"})
            self.assertEqual(insp["attempt_status"], "DRAFT")
            self.assertEqual(insp["text"], "PART1_VAL = 10")

            # Verify child memories inherited verified_facts + tagged parent failures + advisory, with reset telemetry!
            mem_a = load_task_memory(root, "sub_a")
            self.assertEqual(len(mem_a["verified_facts"]), 1)
            self.assertEqual(mem_a["telemetry"]["worker_turns_used"], 0)
            self.assertEqual(mem_a["inherited"]["from_parent_task_id"], "stage_big")
            self.assertIn("Keep alpha grid small", mem_a["inherited"]["parent_advisory_notes"])

            # Complete sub_a through check + review -> freezes sub_a.
            run.run_container = container
            run.model = lambda client, messages, **kwargs: (
                _auto_pass_review(client, messages)
                if _is_review_call(messages)
                else _tool_call("w_sub_a", "submit_stage_patch", {})
            )
            res_a = engine.apply("dispatch_coder", {"task_id": "sub_a", "brief": "Check and submit inherited sub_a"})
            self.assertTrue(res_a["ok"])

            # Now tamper sub_b's snapshot file on disk before materializing -> MUST fail closed with hash mismatch!
            snap_part2 = root / "execution" / "split_snapshots" / inh["split_id"] / "sub_b" / "stages" / "sub_b" / "part2.py"
            snap_part2.write_text("PART2_VAL = 999  # tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash drifted"):
                materialize_inherited_draft_for_task(root, store, "sub_b", plan=plan)

    def test_split_task_auto_match_and_opt_out_inheritance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=15, worker_turns=4)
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
                    "tasks": [{
                        "id": "final_eval",
                        "kind": "final_pipeline",
                        "title": "Mono final",
                        "claims": ["c1"],
                        "checks": [],
                        "depends_on": [],
                        "owned_files": ["reproduce.sh", "analysis.py"],
                        "contract_slices": [("plan", "claim:c1")],
                    }]
                },
            )
            parent_lease = create_task_lease(root, task_id="final_eval", write_set=["reproduce.sh", "analysis.py"], read_set=[])
            (parent_lease.staging_dir / "reproduce.sh").write_text("true\n", encoding="utf-8")
            (parent_lease.staging_dir / "analysis.py").write_text("VAL = 7\n", encoding="utf-8")
            register_active_attempt(root, parent_lease)

            engine = HostExecutionEngine(run, store, plan, {"version": 1, "milestones": [], "notes": []})
            split_res = engine.apply("split_task", {
                "parent_task_id": "final_eval",
                "reason": "test auto-match and opt-out",
                "subtasks": [
                    {
                        "id": "sub_pre", "kind": "artifact_stage", "title": "Pre", "depends_on": [],
                        "owned_files": ["stages/sub_pre/reproduce.sh", "stages/sub_pre/pre.py"],
                        "inherit_files": {},  # explicit opt-out
                    },
                    {
                        "id": "sub_fin", "kind": "final_pipeline", "title": "Fin", "depends_on": ["sub_pre"],
                        "claims": ["c1"],
                        # omitted inherit_files -> auto-matches exact candidate/staging paths ('reproduce.sh', 'analysis.py')
                        "owned_files": ["reproduce.sh", "analysis.py"],
                    },
                ],
            })
            inh = split_res["inherited_drafts"]
            self.assertNotIn("sub_pre", inh["materialized"])
            self.assertNotIn("sub_pre", inh["deferred"])
            self.assertEqual(inh["deferred"]["sub_fin"], ["analysis.py", "reproduce.sh"])

    def test_end_to_end_coordinator_inspect_complexity_split_inherit_and_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = _make_run(root, turns=25, worker_turns=4)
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

            def container(code, out, shards, mode, *, read_only, stage_outputs=None):
                out.mkdir(parents=True, exist_ok=True)
                if (code / "analysis.py").is_file():
                    existing = json.loads((out / "guards.json").read_text(encoding="utf-8")) if (out / "guards.json").exists() else {}
                    existing["called"] = list(existing.get("called", [])) + ["load_final"]
                    (out / "guards.json").write_text(json.dumps(existing), encoding="utf-8")
                    (out / ("smoke.csv" if mode == "check" else "results.csv")).write_text("claim_id,metric,value\nc1,r_main,42.0\n", encoding="utf-8")
                else:
                    (out / "guards.json").write_text(json.dumps({"called": ["load_stage"], "protocols_used": [], "events": {}}), encoding="utf-8")
                    (out / f"{code.name}.csv").write_text("k,v\nok,1\n", encoding="utf-8")
                return {"exit_code": 0}

            coord_step = {"n": 0}
            seen_sub_a_prompt = {"text": ""}
            seen_sub_b_prompt = {"text": ""}

            def model(client, messages, **kwargs):
                if client is run.kimi and _is_review_call(messages):
                    return _auto_pass_review(client, messages)
                if client is run.kimi:
                    n = coord_step["n"]
                    coord_step["n"] += 1
                    anchor = json.loads(messages[1]["content"].split("\n", 1)[1])
                    if n == 0:
                        return _tool_call("c0", "propose_task_graph", {
                            "rationale": "Initial 2-stage DAG",
                            "tasks": [
                                {
                                    "id": "stage_big", "kind": "artifact_stage", "title": "Combined stage",
                                    "depends_on": [],
                                    "owned_files": ["stages/stage_big/reproduce.sh", "stages/stage_big/p1.py", "stages/stage_big/p2.py"],
                                },
                                {
                                    "id": "final_eval", "kind": "final_pipeline", "title": "Final",
                                    "depends_on": ["stage_big"],
                                    "owned_files": ["reproduce.sh", "analysis.py"],
                                },
                            ],
                        })
                    if n == 1:
                        return _tool_call("c1", "dispatch_coder", {"task_id": "stage_big", "brief": "Implement stage_big"})
                    if n == 2:
                        # No frozen tasks yet, yet active draft allows inspect_stage_artifact!
                        self.assertIn("inspect_stage_artifact", anchor["allowed_actions"])
                        return _tool_call("c2", "inspect_stage_artifact", {
                            "scope": "staging", "task_id": "stage_big", "path": "stages/stage_big/p1.py",
                        })
                    if n == 3:
                        return _tool_call("c3", "split_task", {
                            "parent_task_id": "stage_big",
                            "reason": "Split stage_big while keeping draft files",
                            "subtasks": [
                                {
                                    "id": "sub_a", "kind": "artifact_stage", "title": "Sub A", "depends_on": [],
                                    "owned_files": ["stages/sub_a/reproduce.sh", "stages/sub_a/p1.py"],
                                    "inherit_files": {
                                        "stages/sub_a/reproduce.sh": "stages/stage_big/reproduce.sh",
                                        "stages/sub_a/p1.py": "stages/stage_big/p1.py",
                                    },
                                },
                                {
                                    "id": "sub_b", "kind": "artifact_stage", "title": "Sub B", "depends_on": ["sub_a"],
                                    "owned_files": ["stages/sub_b/reproduce.sh", "stages/sub_b/p2.py"],
                                    "inherit_files": {
                                        "stages/sub_b/reproduce.sh": "stages/stage_big/reproduce.sh",
                                        "stages/sub_b/p2.py": "stages/stage_big/p2.py",
                                    },
                                },
                            ],
                        })
                    if n == 4:
                        return _tool_call("c4", "dispatch_coder", {"task_id": "sub_a", "brief": "Finish sub_a from inherited draft"})
                    if n == 5:
                        return _tool_call("c5", "dispatch_coder", {"task_id": "sub_b", "brief": "Finish sub_b from inherited draft"})
                    if n == 6:
                        return _tool_call("c6", "dispatch_coder", {"task_id": "final_eval", "brief": "Finish final_eval"})
                    if n == 7:
                        return _tool_call("c7", "run_full_pipeline", {})
                    return _tool_call("c8", "finish_execution", {"summary": "E2E split inheritance complete"})

                header = messages[0]["content"] + "\n" + messages[1]["content"]
                if "task_id: stage_big" in header:
                    calls = [
                        ("stage_write_file", {"path": "stages/stage_big/reproduce.sh", "content": "true\n"}),
                        ("stage_write_file", {"path": "stages/stage_big/p1.py", "content": "A = 1\n"}),
                        ("stage_write_file", {"path": "stages/stage_big/p2.py", "content": "B = 2\n"}),
                        ("report_blocker", {"blocker_type": "task_too_large", "reason": "Split p1 and p2"}),
                    ]
                elif "task_id: sub_a" in header:
                    seen_sub_a_prompt["text"] = header
                    calls = [("submit_stage_patch", {})]
                elif "task_id: sub_b" in header:
                    seen_sub_b_prompt["text"] = header
                    calls = [("submit_stage_patch", {})]
                else:
                    calls = [
                        ("stage_write_file", {"path": "reproduce.sh", "content": "true\n"}),
                        ("stage_write_file", {"path": "analysis.py", "content": "OUT = 42\n"}),
                        ("submit_stage_patch", {}),
                    ]
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": f"w{coord_step['n']}_{i}", "type": "function", "function": {"name": nm, "arguments": json.dumps(ar)}}
                        for i, (nm, ar) in enumerate(calls)
                    ],
                }

            run.run_container = container
            run.model = model
            execute_stages(run, plan)

            self.assertIn("INHERITED CONTEXT FROM stage_big", seen_sub_a_prompt["text"])
            self.assertIn("stages/sub_a/p1.py", seen_sub_a_prompt["text"])
            self.assertIn("INHERITED CONTEXT FROM stage_big", seen_sub_b_prompt["text"])
            self.assertIn("stages/sub_b/p2.py", seen_sub_b_prompt["text"])
            self.assertTrue((root / "execution.done.json").is_file())
            self.assertTrue((root / "candidate" / "stages" / "sub_a" / "p1.py").is_file())
            self.assertTrue((root / "candidate" / "stages" / "sub_b" / "p2.py").is_file())


if __name__ == "__main__":
    unittest.main()
