"""Kimi LLM Coordinator Agent: thin snapshot -> model -> HostExecutionEngine.apply(command) loop."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Sequence

from beads_host import open_host_beads
from host_execution import HostExecutionEngine, inspect_stage_artifact as _host_inspect_stage_artifact
from llm import LLMContextLimit
from repo_contract import lock_repo_contract
from reproduce_agent import (
    atomic_json,
    file_map,
    read_json,
)
from stage_review import resume_staged_transactions
from staged_execution import implement_task, promote


COORDINATOR_LEDGER_FILENAME = "coordinator_ledger.json"
COORDINATOR_ARCHIVE_FILENAME = "coordinator_archive.jsonl"
COORDINATOR_STATE_FILENAME = "coordinator_state.json"
COORDINATOR_MAX_WORKING_TURNS = 6
COORDINATOR_MAX_WORKING_BYTES = 48_000
COORDINATOR_KEEP_RECENT_TURNS = 2

COORDINATOR_SYSTEM_PROMPT = """You are the Kimi Coordinator Agent orchestrating a reproducible scientific computation pipeline.

Architecture & Hard Boundaries:
1. Pure Multi-Stage Artifact Pipeline:
   - Every intermediate stage (`kind="artifact_stage"`) is a self-contained stage directory `stages/<task_id>/` (must own `stages/<task_id>/reproduce.sh` + one or more `.py` files exclusively inside `stages/<task_id>/`, with `claims=[]`). An `artifact_stage` MAY own a disjoint subset of `plan.checks` (`checks=[...]`) verified and recorded inside that stage when that check naturally validates the stage's data/splits/preprocessing. For complex data/modeling stages, allocate 2–3 cohesive `.py` files (e.g., `run.py` + helper module(s)) in `owned_files` so workers never hit the 64 KB single-file cap.
   - There are NO cross-task Python imports. Stages communicate exclusively via read-only frozen output directories mounted at `/stages/<dep_task_id>/` (use CSV/JSON or `primitives.save_stage_artifact` / `primitives.load_stage_artifact` for `.npz` arrays).
   - Every locked `plan.checks` item MUST have exactly ONE unique primary responsible task across active `artifact_stage`s and `final_pipeline` (duplicate owners are rejected; Host validates and aggregates per-stage static+runtime evidence across the active DAG).
   - Exactly ONE terminal sink task (`kind="final_pipeline"`) owns top-level `reproduce.sh` and top-level `.py` files (outside `stages/`), depends directly or transitively on every `artifact_stage`, owns all `plan.claims`, exercises `plan.statistics` and Δ7, verifies its assigned `checks`, writes `/out/smoke.csv` (check) or `/out/results.csv` (full) + figures, and passes the full-readiness gate.
   - For lightweight reproductions, a 1-task DAG (`[final_pipeline]`) is completely valid; for complex multi-model / heavy-fit papers, decompose cleanly into focused `artifact_stage`s feeding `final_pipeline`.
2. Role Separation & Host-Managed Attempts:
   - You NEVER write candidate code directly and NEVER mutate `.beads` directly; all actions go through Host-validated commands listed in `allowed_actions`.
   - DeepSeek coding workers are ephemeral conversations operating on a Host-persisted staging attempt (`DRAFT` or `CHECKED`) bound to a `TaskLease`. When a task is paused mid-work and re-dispatched, the Host resumes the SAME staging draft automatically and gives the worker the Host-computed turn slice (`worker_turns_per_dispatch`).
   - Scheduling priority: submit `CHECKED` tasks (`submittable_task_ids`) first; if an unblocked task already has an active `DRAFT` attempt (`active_draft_task_ids`), finish or freeze it (or split it if `blocked`) before switching to another root task so freezing never invalidates an in-flight draft's `base_tree_hash`.
   - You can read bounded slices of frozen code (`scope="candidate"`), frozen stage check outputs (`scope="stage_output"`), or an active staging draft (`scope="staging"`, requires `task_id`) via `inspect_stage_artifact` to diagnose blocked/paused work. Workers can inspect input/upstream schemas with `probe_input_schema` and read frozen upstream text/CSV/JSON artifacts via `read_file('/stages/<dep_id>/<file>')` or `search_code(..., path='/stages/<dep_id>/')`.
3. Dynamic Recovery, Complexity Alerts & Splitting:
   - The Host monitors complexity & stall signals (`complexity_alerts`: turns > 30, consecutive readonly > 5, readonly ratio > 50%, repeated identical error >= 3, file > 40 KB, dispatches > 3, budget share > 30%). Treat alerts as a signal to inspect (`inspect_stage_artifact(scope="staging")`) and re-evaluate — NEVER split a `CHECKED` / nearly finished task mechanically.
   - If a coding worker reports `blocked`, hits `context_limit_exceeded`, or a complexity alert shows genuine over-scoping/stalling:
     * Split a non-frozen task into 2..6 smaller stages via `split_task` (Host automatically preserves verified facts & task memory and can inherit staged files via exact path match or explicit `inherit_files: {"stages/sub/file.py": "stages/parent/file.py"}`, always forcing inherited child code back to `DRAFT`), OR
     * Invalidate a frozen upstream stage via `invalidate_task` if its exported artifacts are missing required evidence, OR
     * Refine the brief and re-dispatch via `dispatch_coder` (resuming its staging draft).
   - Once ALL active Beads tasks are `frozen`, call `run_full_pipeline`. If a specific stage fails in full mode, `invalidate_task` that stage, fix or split it, re-freeze downstream tasks, and re-run `run_full_pipeline`.
   - Once `run_full_pipeline` succeeds (`execution_done_current=true`), immediately call `finish_execution`.
4. Context Governance, Dataset Capabilities & Compute Performance:
   - Your authoritative memory is the live External State Anchor (`dataset_capabilities` reporting active modality/adapters and host-enforced `declarative_checks`, Beads DAG, persistent attempt state, `complexity_alerts`, `performance_summary` / `performance_bottlenecks`, `allowed_actions`, frozen artifact inventory, and `coordinator_ledger`) regenerated every turn.
   - When `performance_bottlenecks` flags a slow or repeatedly recomputed stage, you may call `invalidate_task(task_id=..., capture_baseline=True)` so an optimization preserves numerical equivalence while keeping `clean_verify` independent.
   - Completed milestones are automatically archived; call `compact_history` anytime you want to record a concise strategic note and fold old turns.
"""

COORDINATOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "propose_task_graph",
            "description": (
                "Propose the initial multi-stage DAG (0..N `artifact_stage` tasks + 1 `final_pipeline` task) "
                "when Beads is empty. Host validates unique per-check ownership across active stages, full claim/check "
                "coverage, acyclic DAG, file disjointness, and locks it into Beads."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rationale": {"type": "string"},
                    "tasks": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 12,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "kind": {"type": "string", "enum": ["artifact_stage", "final_pipeline"]},
                                "title": {"type": "string"},
                                "description": {"type": "string"},
                                "stage_dir": {"type": "string"},
                                "depends_on": {"type": "array", "items": {"type": "string"}},
                                "owned_files": {"type": "array", "items": {"type": "string"}},
                                "produces": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Optional stable logical artifact_ids produced by this task "
                                        "(binds plan.declarative_checks[*].artifact_id across renames/splits)."
                                    ),
                                },
                                "claims": {"type": "array", "items": {"type": "string"}},
                                "checks": {"type": "array", "items": {"type": "string"}},
                                "inherit_files": {
                                    "type": "object",
                                    "additionalProperties": {"type": "string"},
                                    "description": (
                                        "Optional map {subtask_dst_path: parent_src_path} to carry forward staged/candidate "
                                        "files as a fresh DRAFT on the child lease (omit for exact path auto-match; {} to skip)."
                                    ),
                                },
                                "contract_slices": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "source": {"type": "string"},
                                            "selector": {"type": "string"},
                                        },
                                        "required": ["source", "selector"],
                                    },
                                },
                            },
                            "required": ["id", "kind", "title", "depends_on", "owned_files"],
                        },
                    },
                },
                "required": ["tasks", "rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dispatch_coder",
            "description": (
                "Launch a DeepSeek coding worker for a ready task using the Host-managed staging attempt "
                "(resumes an existing draft automatically if present) and Host-computed turn budget."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "brief": {"type": "string"},
                    "extra_slices": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source": {"type": "string"},
                                "selector": {"type": "string"},
                            },
                            "required": ["source", "selector"],
                        },
                    },
                },
                "required": ["task_id", "brief"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_checked_attempt",
            "description": (
                "Submit an existing verified CHECKED staging attempt for independent review and freeze "
                "using 0 worker turns (usable even when worker_turns_remaining == 0)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                },
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "split_task",
            "description": (
                "Dynamically split a non-frozen (`open`, `blocked`, or `stale`) task into 2..6 smaller tasks. "
                "Host validates unique per-check ownership, full claim/check coverage, and acyclic DAG, rewires downstream "
                "dependencies, keeps initial_code_plan.json immutable, and logs the revision."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "parent_task_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "handoff_task_ids": {"type": "array", "items": {"type": "string"}},
                    "subtasks": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 6,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "kind": {"type": "string", "enum": ["artifact_stage", "final_pipeline"]},
                                "title": {"type": "string"},
                                "description": {"type": "string"},
                                "stage_dir": {"type": "string"},
                                "depends_on": {"type": "array", "items": {"type": "string"}},
                                "owned_files": {"type": "array", "items": {"type": "string"}},
                                "produces": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Optional stable logical artifact_ids produced by this task "
                                        "(binds plan.declarative_checks[*].artifact_id across renames/splits)."
                                    ),
                                },
                                "claims": {"type": "array", "items": {"type": "string"}},
                                "checks": {"type": "array", "items": {"type": "string"}},
                                "inherit_files": {
                                    "type": "object",
                                    "additionalProperties": {"type": "string"},
                                    "description": (
                                        "Optional map {subtask_dst_path: parent_src_path} to carry forward staged/candidate "
                                        "files as a fresh DRAFT on the child lease (omit for exact path auto-match; {} to skip)."
                                    ),
                                },
                                "contract_slices": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "source": {"type": "string"},
                                            "selector": {"type": "string"},
                                        },
                                        "required": ["source", "selector"],
                                    },
                                },
                            },
                            "required": ["id", "kind", "title", "depends_on", "owned_files"],
                        },
                    },
                },
                "required": ["parent_task_id", "subtasks", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "invalidate_task",
            "description": (
                "Invalidate a frozen task and cascade `stale` to all downstream dependent tasks, "
                "unfreezing their files so they can be repaired or split."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "capture_baseline": {
                        "type": "boolean",
                        "description": "Optional: snapshot current frozen outputs before invalidating so an optimization can verify numerical equivalence.",
                    },
                },
                "required": ["task_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_stage_artifact",
            "description": (
                "Read a bounded slice (<= 8 KB) of a frozen candidate code file (`scope='candidate'`), "
                "a frozen stage check output file (`scope='stage_output'`, requires `task_id`), "
                "or an active DRAFT/CHECKED staging draft (`scope='staging'`, requires `task_id`, returns status + file_sha256) "
                "for diagnosis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "enum": ["candidate", "stage_output", "staging"]},
                    "task_id": {"type": "string"},
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "max_lines": {"type": "integer", "minimum": 1, "maximum": 200},
                },
                "required": ["scope", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_full_pipeline",
            "description": (
                "Execute the full multi-stage pipeline (`mode='full'`) once ALL active Beads tasks are frozen. "
                "Returns ok=True when execution.done.json is recorded, or failed_task_id + error tail on failure."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compact_history",
            "description": (
                "Record a concise strategic note in coordinator_ledger and archive older working turns "
                "to keep coordinator context tight."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                },
                "required": ["summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_execution",
            "description": (
                "Finish staged execution after ALL active tasks are frozen and run_full_pipeline succeeded."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                },
                "required": ["summary"],
            },
        },
    },
]

_MILESTONE_COMMANDS = frozenset({
    "propose_task_graph",
    "split_task",
    "invalidate_task",
    "finish_execution",
})
_CLOSING_COMMANDS = frozenset({
    "submit_checked_attempt",
    "run_full_pipeline",
    "finish_execution",
})


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _coordinator_client(run):
    if getattr(run, "stage_coordinator", None) is not None:
        return run.stage_coordinator
    return run.kimi


def _load_ledger(run) -> dict:
    path = run.work / COORDINATOR_LEDGER_FILENAME
    if path.is_file():
        return read_json(path)
    return {"version": 1, "milestones": [], "notes": []}


def _save_ledger(run, ledger: dict) -> None:
    atomic_json(run.work / COORDINATOR_LEDGER_FILENAME, ledger)


def _append_milestone(run, ledger: dict, kind: str, detail: dict) -> None:
    ledger["milestones"].append({"time": _utc_now_iso(), "kind": kind, **detail})
    _save_ledger(run, ledger)


def _archive_turns(run, turns: Sequence[dict]) -> None:
    if not turns:
        return
    path = run.work / COORDINATOR_ARCHIVE_FILENAME
    with path.open("a", encoding="utf-8") as handle:
        for turn in turns:
            handle.write(json.dumps(turn, ensure_ascii=False) + "\n")


def _turns_utf8_bytes(turns: Sequence[dict]) -> int:
    return len(json.dumps(list(turns), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _fold_working_turns(run, working_turns: list[dict], *, keep: int = COORDINATOR_KEEP_RECENT_TURNS) -> list[dict]:
    if len(working_turns) <= keep:
        return working_turns
    older = working_turns[:-keep] if keep > 0 else list(working_turns)
    kept = working_turns[-keep:] if keep > 0 else []
    _archive_turns(run, older)
    return kept


def _next_action_nudge(anchor: dict) -> str:
    if not anchor["beads_dag"]:
        return "Beads is empty. Call `propose_task_graph` now to lock the multi-stage pipeline DAG."
    if "finish_execution" in anchor.get("allowed_actions", []):
        return "All tasks are frozen and full pipeline succeeded. Call `finish_execution` now."
    if "run_full_pipeline" in anchor.get("allowed_actions", []):
        return "All active tasks are frozen. Call `run_full_pipeline` now."
    if anchor.get("submittable_task_ids"):
        return f"Call `submit_checked_attempt` for {anchor['submittable_task_ids']} to review/freeze with 0 worker turns."
    alerts = anchor.get("complexity_alerts") or []
    alert_note = (
        f" Note: complexity_alerts active for {[a.get('task_id') for a in alerts]} — consider inspecting staging draft or splitting if stalled."
        if alerts
        else ""
    )
    if anchor["ready_task_ids"] and "dispatch_coder" in anchor.get("allowed_actions", []):
        return (
            f"Call `dispatch_coder` for one of the ready tasks {anchor['ready_task_ids']} "
            f"(or `split_task` / `invalidate_task` if repairing).{alert_note}"
        )
    return f"Choose one of allowed_actions={anchor.get('allowed_actions', [])}."


def _inspect_stage_artifact(run, store, args: dict) -> dict:
    return _host_inspect_stage_artifact(run, args)


def _build_coordinator_messages(anchor: dict, working_turns: Sequence[dict]) -> list[dict]:
    messages: list[dict] = [
        {"role": "system", "content": COORDINATOR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "[LIVE EXTERNAL STATE ANCHOR | authoritative host view]\n"
                + json.dumps(anchor, ensure_ascii=False)
            ),
        },
    ]
    for turn in working_turns:
        messages.append(turn["reply"])
        messages.extend(turn["results"])
        if turn.get("nudge"):
            messages.append({"role": "user", "content": turn["nudge"]})
    return messages


def _verify_final_frozen_invariants(
    run,
    store,
    done_path: Path,
    active_repair_note: str,
) -> None:
    cur_issues = store.read_only_view().list_tasks()
    if not cur_issues or not all(i["status"] == "frozen" for i in cur_issues):
        raise ValueError("Cannot finish_execution: not all active tasks are frozen")
    manifest_path = run.work / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Cannot finish_execution: freeze_manifest.json is missing")
    code = file_map(run.code)
    manifest = (read_json(manifest_path) or {}).get("files") or {}
    if code != {path: entry["sha256"] for path, entry in manifest.items()}:
        raise ValueError("Candidate does not match freeze_manifest.json")
    if not done_path.is_file() or read_json(done_path).get("code") != code:
        raise ValueError("Cannot finish_execution: run_full_pipeline has not succeeded on current frozen code")
    if active_repair_note:
        raise ValueError("Cannot finish_execution while active_repair_note is unresolved")


def run_kimi_coordinator(run, plan: dict, repair_note: str | Exception = "") -> None:
    """Thin Kimi Coordinator loop delegating all validation, budgets, and state changes to HostExecutionEngine."""
    lock_repo_contract(run.root, assets=run.assets, plan=plan)
    from prompt_composer import write_experiment_context

    write_experiment_context(run.root, plan=plan, domain=getattr(run, "domain", plan.get("domain")))
    store = open_host_beads(run.root)
    for lease in resume_staged_transactions(run.root, store):
        result = promote(run, store, lease)
        if not result["ok"]:
            raise RuntimeError(f"Could not finish pending promotion: {result}")

    ledger = _load_ledger(run)
    state_path = run.work / COORDINATOR_STATE_FILENAME
    state = read_json(state_path) if state_path.is_file() else {"turns_used": 0, "working_turns": []}
    working_turns: list[dict] = list(state.get("working_turns") or [])
    coord_turns_used = int(state.get("turns_used") or 0)
    coord_turns_max = max(24, int(run.args.turns) * 2)
    active_repair_note = str(repair_note or "").strip()

    if active_repair_note:
        done_path = run.root / "execution.done.json"
        done_path.unlink(missing_ok=True)
        _append_milestone(run, ledger, "repair_requested", {"reason": active_repair_note[:500]})

    # Fast-path if already cleanly finished and no repair requested.
    view = store.read_only_view()
    issues = view.list_tasks()
    done_path = run.root / "execution.done.json"
    if (
        not active_repair_note
        and issues
        and all(i["status"] == "frozen" for i in issues)
        and done_path.is_file()
    ):
        manifest_path = run.work / "freeze_manifest.json"
        if manifest_path.is_file():
            manifest_files = read_json(manifest_path).get("files", {})
            code = file_map(run.code)
            if code == {p: m["sha256"] for p, m in manifest_files.items()} and read_json(done_path).get("code") == code:
                return

    engine = HostExecutionEngine(
        run,
        store,
        plan,
        ledger,
        active_repair_note=active_repair_note,
        implement_task_fn=lambda *a, **kw: implement_task(*a, **kw),
        verify_final_invariants_fn=lambda *a, **kw: _verify_final_frozen_invariants(*a, **kw),
        append_milestone_fn=lambda led, kind, det: _append_milestone(run, led, kind, det),
        save_ledger_fn=lambda led: _save_ledger(run, led),
    )

    coordinator = _coordinator_client(run)
    zero_budget_no_progress_streak = 0

    while coord_turns_used < coord_turns_max:
        anchor = engine.snapshot(
            coord_turns_used=coord_turns_used,
            coord_turns_max=coord_turns_max,
        )
        if anchor["terminal"]:
            _append_milestone(
                run,
                ledger,
                "budget_exhausted_terminal",
                {"reason": anchor["terminal_reason"][:400]},
            )
            atomic_json(state_path, {"turns_used": coord_turns_used, "working_turns": working_turns})
            raise RuntimeError(anchor["terminal_reason"])

        coord_turns_used += 1
        reply = None
        for attempt in range(2):
            messages = _build_coordinator_messages(anchor, working_turns)
            try:
                reply = run.model(coordinator, messages, tools=COORDINATOR_TOOLS)
                break
            except LLMContextLimit:
                if attempt == 1 or not working_turns:
                    raise
                working_turns = _fold_working_turns(run, working_turns, keep=0)

        assert reply is not None
        results: list[dict] = []
        calls = reply.get("tool_calls") or []
        turn_record: dict[str, Any] = {"reply": reply, "results": results}
        if not calls:
            turn_record["nudge"] = _next_action_nudge(anchor)
        working_turns.append(turn_record)
        milestone_hit = False
        explicit_compact = False
        finished = False
        had_closing_progress = False

        for call in calls:
            if finished:
                results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(
                            {
                                "ok": False,
                                "skipped": True,
                                "reason": "execution already finished in this turn",
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                continue
            name = call["function"]["name"]
            try:
                raw_args = call["function"]["arguments"]
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(args, dict):
                    raise ValueError(f"Tool {name} arguments must be a JSON object")
                result = engine.apply(name, args)
                if name in _MILESTONE_COMMANDS and result.get("ok", True):
                    milestone_hit = True
                elif name in {"dispatch_coder", "submit_checked_attempt"} and result.get("status") == "promoted_frozen":
                    milestone_hit = True
                elif name == "run_full_pipeline" and result.get("ok"):
                    milestone_hit = True
                if name == "compact_history" and result.get("ok"):
                    explicit_compact = True
                if name == "finish_execution" and result.get("ok"):
                    finished = True
                if name in _CLOSING_COMMANDS and result.get("ok"):
                    had_closing_progress = True
            except (KeyError, ValueError, PermissionError, OSError, TypeError, IndexError) as exc:
                result = {"ok": False, "error": str(exc)}

            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)})

        if anchor["budgets"]["worker_turns_remaining"] == 0 and not had_closing_progress:
            zero_budget_no_progress_streak += 1
        else:
            zero_budget_no_progress_streak = 0

        if explicit_compact:
            working_turns = _fold_working_turns(run, working_turns, keep=1)
        elif (
            milestone_hit
            or len(working_turns) > COORDINATOR_MAX_WORKING_TURNS
            or _turns_utf8_bytes(working_turns) > COORDINATOR_MAX_WORKING_BYTES
        ):
            working_turns = _fold_working_turns(run, working_turns, keep=COORDINATOR_KEEP_RECENT_TURNS)

        if finished:
            try:
                engine.verify_final_invariants()
            except (ValueError, OSError, KeyError) as exc:
                finished = False
                if working_turns:
                    working_turns[-1]["nudge"] = (
                        f"Final frozen invariant check failed ({exc}); resolve and rerun before finish_execution."
                    )
                atomic_json(state_path, {"turns_used": coord_turns_used, "working_turns": working_turns})
            else:
                atomic_json(state_path, {"turns_used": coord_turns_used, "working_turns": working_turns})
                return
        else:
            atomic_json(state_path, {"turns_used": coord_turns_used, "working_turns": working_turns})

        if zero_budget_no_progress_streak >= 3:
            raise RuntimeError(
                "Worker turn budget is exhausted and coordinator made no closing progress for 3 consecutive turns."
            )

    raise RuntimeError(f"Kimi Coordinator exhausted its turn budget ({coord_turns_max} turns)")
