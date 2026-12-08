"""Kimi LLM Coordinator Agent: dynamic multi-stage DAG scheduling, runtime task splitting, and context governance."""
from __future__ import annotations

import collections
import copy
import datetime
import json
import shutil
from pathlib import Path
from typing import Any, Sequence

from beads_host import TASK_ID_RE, open_host_beads, validate_plan_coverage
from llm import LLMContextLimit
from prompt_assembler import validate_assembler_slice_specs
from repo_contract import lock_repo_contract
from reproduce_agent import (
    FitStageFailure,
    StageExecutionFailure,
    atomic_json,
    file_map,
    read_json,
)
from stage_review import (
    invalidate_task_and_propagate_stale,
    resume_staged_transactions,
)
from stage_validation import STAGE_DIR_RE, get_intermediate_stage_info
from staged_execution import implement_task, preview_stage_artifacts, promote


COORDINATOR_LEDGER_FILENAME = "coordinator_ledger.json"
COORDINATOR_ARCHIVE_FILENAME = "coordinator_archive.jsonl"
COORDINATOR_STATE_FILENAME = "coordinator_state.json"
COORDINATOR_MAX_WORKING_TURNS = 6
COORDINATOR_MAX_WORKING_BYTES = 48_000
COORDINATOR_KEEP_RECENT_TURNS = 2

COORDINATOR_SYSTEM_PROMPT = """You are the Kimi Coordinator Agent orchestrating a reproducible scientific computation pipeline.

Architecture & Hard Boundaries:
1. Pure Multi-Stage Artifact Pipeline:
   - Every intermediate stage (`kind="artifact_stage"`) is a self-contained stage directory `stages/<task_id>/` (must own `stages/<task_id>/reproduce.sh` + one or more `.py` files exclusively inside `stages/<task_id>/`, with `claims=[]`, `checks=[]`).
   - There are NO cross-task Python imports. Stages communicate exclusively via read-only frozen output directories mounted at `/stages/<dep_task_id>/` (use CSV/JSON or `primitives.save_stage_artifact` / `primitives.load_stage_artifact` for `.npz` arrays).
   - Exactly ONE terminal sink task (`kind="final_pipeline"`) owns top-level `reproduce.sh` and top-level `.py` files (outside `stages/`), depends directly or transitively on every `artifact_stage`, verifies all `plan.checks` and `plan.statistics`, writes `/out/smoke.csv` (check) or `/out/results.csv` (full) + figures, and passes the full-readiness gate.
   - For lightweight reproductions, a 1-task DAG (`[final_pipeline]`) is completely valid; for complex multi-model / heavy-fit papers, decompose cleanly into focused `artifact_stage`s feeding `final_pipeline`.
2. Role Separation:
   - You NEVER write candidate code directly and NEVER mutate `.beads` directly; all actions go through Host-validated tools.
   - DeepSeek coding workers are ephemeral, stateless, and run append-only without sliding windows. Write crisp, self-contained task briefs specifying exact input mount paths (`/stages/<dep_id>/...`), exact output file names/columns/array keys, and `check` vs `full` subsampling strategy (always preserving locked subject/ROI counts needed by `plan.statistics`).
   - Stage code reviews are executed independently by the Host after `submit_stage_patch`; you only receive concise pass/failure/blocker diagnostics.
3. Dynamic Recovery & Splitting:
   - If a coding worker reports `blocked` (`task_too_large` / `upstream_contract_mismatch`), hits `context_limit_exceeded`, or struggles within its turn cap:
     * Split a non-frozen task into 2..6 smaller stages via `split_task`, OR
     * Invalidate a frozen upstream stage via `invalidate_task` if its exported artifacts are missing required evidence, OR
     * Refine the brief and re-dispatch via `dispatch_coder`.
   - Once ALL active Beads tasks are `frozen`, call `run_full_pipeline`. If a specific stage fails in full mode, `invalidate_task` that stage, fix or split it, re-freeze downstream tasks, and re-run `run_full_pipeline`.
   - Once `run_full_pipeline` succeeds (`execution_done_current=true`), immediately call `finish_execution`.
4. Context Governance:
   - Your authoritative memory is the live External State Anchor (Beads DAG, frozen artifact inventory, and `coordinator_ledger`) regenerated every turn.
   - Completed milestones are automatically archived; call `compact_history` anytime you want to record a concise strategic note and fold old turns.
"""

COORDINATOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "propose_task_graph",
            "description": (
                "Propose the initial multi-stage DAG (0..N `artifact_stage` tasks + 1 `final_pipeline` task) "
                "when Beads is empty. Host validates coverage, acyclic DAG, file disjointness, and locks it into Beads."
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
                                "claims": {"type": "array", "items": {"type": "string"}},
                                "checks": {"type": "array", "items": {"type": "string"}},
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
                "Launch a fresh 0-turn DeepSeek coding worker for a ready task. "
                "On submit_stage_patch, Host runs T04-B check + independent Kimi review and freezes on PASS."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "brief": {"type": "string"},
                    "max_turns": {"type": "integer", "minimum": 1, "maximum": 20},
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
            "name": "split_task",
            "description": (
                "Dynamically split a non-frozen (`open`, `blocked`, or `stale`) task into 2..6 smaller tasks. "
                "Host validates full claim/check coverage and acyclic DAG, rewires downstream dependencies, "
                "keeps initial_code_plan.json immutable, and logs the revision."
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
                                "claims": {"type": "array", "items": {"type": "string"}},
                                "checks": {"type": "array", "items": {"type": "string"}},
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
                "Read a bounded slice (<= 8 KB) of a frozen candidate code file or a frozen stage check output file "
                "for diagnosis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "enum": ["candidate", "stage_output"]},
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


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _coordinator_client(run):
    if getattr(run, "stage_coordinator", None) is not None:
        return run.stage_coordinator
    return run.kimi


def _default_claim_slices(plan: dict) -> list[dict]:
    return [{"source": "plan", "selector": "claim:" + c["id"]} for c in plan["claims"]]


def _normalize_single_stage_task(raw: dict, plan: dict, *, run_root: Path) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("Each task must be a JSON object")
    tid = raw.get("id")
    if not isinstance(tid, str) or not TASK_ID_RE.fullmatch(tid.strip()):
        raise ValueError(f"Invalid task id: {tid!r}")
    tid = tid.strip()
    kind = str(raw.get("kind") or "").strip()
    if kind not in {"artifact_stage", "final_pipeline", "fit_artifacts"}:
        raise ValueError(f"Task {tid!r} kind must be 'artifact_stage' or 'final_pipeline', got {kind!r}")
    title = str(raw.get("title") or "").strip()
    if not title:
        raise ValueError(f"Task {tid!r} requires a non-empty title")
    deps = list(raw.get("depends_on") or [])
    if not all(isinstance(d, str) and d.strip() for d in deps):
        raise ValueError(f"Task {tid!r} depends_on must be a list of task IDs")
    deps = [d.strip() for d in deps]
    owned = list(raw.get("owned_files") or [])
    if not owned or not all(isinstance(p, str) and p.strip() for p in owned):
        raise ValueError(f"Task {tid!r} owned_files must be a non-empty list of relative paths")
    owned = [p.strip().lstrip("./") for p in owned]

    all_claims = [c["id"] for c in plan["claims"]]
    all_checks = list(plan.get("checks") or [])

    task: dict[str, Any] = {
        "id": tid,
        "kind": kind,
        "title": title[:200],
        "description": str(raw.get("description") or "").strip(),
        "depends_on": deps,
        "owned_files": owned,
    }

    if kind in {"artifact_stage", "fit_artifacts"}:
        if raw.get("claims") or raw.get("checks"):
            raise ValueError(f"Intermediate stage {tid!r} must have empty claims=[] and checks=[]")
        raw_dir = raw.get("stage_dir")
        if kind == "fit_artifacts":
            stage_dir = "fit"
        else:
            stage_dir = (
                str(raw_dir).strip().rstrip("/")
                if isinstance(raw_dir, str) and raw_dir.strip()
                else f"stages/{tid}"
            )
        if not STAGE_DIR_RE.fullmatch(stage_dir):
            raise ValueError(
                f"Intermediate stage {tid!r} stage_dir {stage_dir!r} must match 'stages/<name>' (or 'fit')"
            )
        prefix = stage_dir + "/"
        entry = prefix + "reproduce.sh"
        if entry not in owned:
            raise ValueError(f"Intermediate stage {tid!r} owned_files must include {entry!r}")
        outside = [p for p in owned if not p.startswith(prefix) or ".." in p.split("/")]
        if outside:
            raise ValueError(f"Intermediate stage {tid!r} owned_files must stay inside {prefix!r}: {outside}")
        if not any(p.endswith(".py") for p in owned) and len(owned) < 1:
            raise ValueError(f"Intermediate stage {tid!r} must own at least its entrypoint script")
        task["stage_dir"] = stage_dir
        task["claims"] = []
        task["checks"] = []
    else:
        if "reproduce.sh" not in owned:
            raise ValueError(f"final_pipeline task {tid!r} owned_files must include 'reproduce.sh'")
        bad_paths = [p for p in owned if p.startswith(("stages/", "fit/")) or p.startswith("/") or ".." in p.split("/")]
        if bad_paths:
            raise ValueError(f"final_pipeline task {tid!r} cannot own intermediate stage paths: {bad_paths}")
        claims = list(raw["claims"]) if "claims" in raw and raw["claims"] is not None else list(all_claims)
        checks = list(raw["checks"]) if "checks" in raw and raw["checks"] is not None else list(all_checks)
        task["claims"] = claims
        task["checks"] = checks

    slices = list(_default_claim_slices(plan))
    seen_slices = {(s["source"], s["selector"]) for s in slices}
    for extra in raw.get("contract_slices") or []:
        if isinstance(extra, dict) and isinstance(extra.get("source"), str) and isinstance(extra.get("selector"), str):
            key = (extra["source"], extra["selector"])
            if key not in seen_slices:
                seen_slices.add(key)
                slices.append({"source": extra["source"], "selector": extra["selector"]})
        else:
            raise ValueError(f"Task {tid!r} has invalid contract_slices entry: {extra!r}")
    validate_assembler_slice_specs(run_root, slices)
    task["contract_slices"] = slices
    return task


def validate_pipeline_dag_topology(plan: dict, tasks: Sequence[dict]) -> dict:
    """Validate pure multi-stage artifact pipeline invariants on the complete active DAG."""
    coverage = validate_plan_coverage(plan, {"tasks": list(tasks)})
    finals = [t for t in tasks if t.get("kind") == "final_pipeline" or not t.get("kind")]
    inters = [t for t in tasks if t.get("kind") in {"artifact_stage", "fit_artifacts"}]
    if len(finals) != 1:
        raise ValueError(f"Pipeline DAG must have exactly 1 final_pipeline task, got {[t['id'] for t in finals]}")
    stage_dirs: dict[str, str] = {}
    for st in inters:
        sdir = st.get("stage_dir") or ("fit" if st["id"] == "fit" else f"stages/{st['id']}")
        if sdir in stage_dirs:
            raise ValueError(f"Stages {stage_dirs[sdir]!r} and {st['id']!r} collide on stage_dir {sdir!r}")
        stage_dirs[sdir] = st["id"]

    # Every intermediate stage must reach final_pipeline (no orphan stages).
    final_id = finals[0]["id"]
    deps_by_id = {t["id"]: list(t.get("depends_on") or []) for t in tasks}
    reachable: set[str] = {final_id}
    queue = collections.deque([final_id])
    while queue:
        cur = queue.popleft()
        for dep in deps_by_id.get(cur, []):
            if dep not in reachable:
                reachable.add(dep)
                queue.append(dep)
    orphans = sorted(st["id"] for st in inters if st["id"] not in reachable)
    if orphans:
        raise ValueError(
            f"Orphan intermediate stages are not depended on (directly or transitively) by {final_id!r}: {orphans}"
        )
    return coverage


def _cleanup_unfrozen_parent_files(run, parent_owned: Sequence[str], remaining_owned: set[str]) -> list[str]:
    """Delete leftover unfrozen files in candidate/ that belonged exclusively to a split parent task."""
    manifest_path = run.work / "freeze_manifest.json"
    frozen_files = set(read_json(manifest_path).get("files", {}).keys()) if manifest_path.is_file() else set()
    removed: list[str] = []
    for rel in parent_owned:
        if rel in frozen_files or rel in remaining_owned:
            continue
        target = (run.code / rel).resolve()
        if not target.is_relative_to(run.code.resolve()) or target.is_symlink():
            continue
        if target.is_file():
            target.unlink()
            removed.append(rel)
            cur = target.parent
            while cur != run.code.resolve() and cur.is_dir():
                try:
                    cur.rmdir()
                except OSError:
                    break
                cur = cur.parent
    return sorted(removed)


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


def _frozen_artifact_inventory(run, issues: Sequence[dict]) -> dict[str, dict]:
    manifest_path = run.work / "freeze_manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest_files = read_json(manifest_path).get("files") or {}
    inv: dict[str, dict] = {}
    for issue in issues:
        if issue["status"] != "frozen":
            continue
        tid = issue["id"]
        lease_id = None
        for meta in manifest_files.values():
            if isinstance(meta, dict) and meta.get("task_id") == tid:
                lease_id = meta.get("lease_id")
                break
        if not lease_id:
            continue
        report_path = run.work / "leases" / f"{lease_id}.test_report.json"
        if not report_path.is_file():
            continue
        execution = read_json(report_path).get("execution") or {}
        out_artifacts = dict(execution.get("out_artifacts") or {})
        out_rel = execution.get("out_dir")
        previews = preview_stage_artifacts(run.root / out_rel, out_artifacts, max_previews=3) if out_rel else {}
        for item in previews.values():
            if "preview" in item and len(item["preview"]) > 240:
                item["preview"] = item["preview"][:240] + "..."
        inv[tid] = {
            "mount_path": f"/stages/{tid}" + (" (and /fit)" if tid == "fit" else ""),
            "out_artifacts": sorted(out_artifacts.keys()),
            "previews": previews,
        }
    return inv


def _render_state_anchor(
    run,
    store,
    plan: dict,
    ledger: dict,
    *,
    coord_turns_used: int,
    coord_turns_max: int,
    active_repair_note: str,
) -> dict:
    view = store.read_only_view()
    issues = view.list_tasks()
    ready_ids = {t["id"] for t in view.ready_tasks()}
    frozen_inv = _frozen_artifact_inventory(run, issues)
    budget_path = run.work / "staged_turns.json"
    worker_used = read_json(budget_path)["used"] if budget_path.exists() else 0
    manifest_path = run.work / "freeze_manifest.json"
    manifest_files = read_json(manifest_path).get("files", {}) if manifest_path.is_file() else {}
    code = file_map(run.code)
    candidate_matches = bool(manifest_files) and code == {p: m["sha256"] for p, m in manifest_files.items()}
    done_path = run.root / "execution.done.json"
    done_current = bool(done_path.is_file() and candidate_matches and read_json(done_path).get("code") == code)

    dag_view = []
    for issue in issues:
        meta = issue.get("metadata") or {}
        dag_view.append({
            "id": issue["id"],
            "kind": meta.get("kind") or ("final_pipeline" if meta.get("claims") else "artifact_stage"),
            "stage_dir": meta.get("stage_dir"),
            "title": issue["title"],
            "status": issue["status"],
            "ready": issue["id"] in ready_ids,
            "depends_on": list(issue.get("depends_on") or []),
            "owned_files": list(meta.get("owned_files") or []),
            "frozen_artifacts": frozen_inv.get(issue["id"]),
        })

    return {
        "locked_plan_summary": {
            "response_source": plan.get("response_source", "measured"),
            "protocol": plan.get("protocol"),
            "rois": plan.get("rois", []),
            "claims": [
                {
                    "id": c["id"],
                    "primary_metric": c.get("primary_metric"),
                    "control_metrics": c.get("control_metrics", []),
                    "prediction": str(c.get("prediction") or "")[:240],
                }
                for c in plan["claims"]
            ],
            "checks": plan.get("checks", []),
            "statistics": plan.get("statistics", []),
            "require_figures": plan.get("require_figures", False),
            "data_access": plan.get("data_access", {}),
        },
        "environment": run.environment_note(plan),
        "beads_dag": dag_view,
        "ready_task_ids": sorted(ready_ids),
        "all_tasks_frozen": bool(issues) and all(i["status"] == "frozen" for i in issues),
        "candidate_matches_freeze_manifest": candidate_matches,
        "execution_done_current": done_current,
        "active_repair_note": active_repair_note,
        "budgets": {
            "coordinator_turns_used": coord_turns_used,
            "coordinator_turns_max": coord_turns_max,
            "worker_turns_used": worker_used,
            "worker_turns_total": int(run.args.turns),
            "default_worker_max_turns": int(getattr(run, "worker_turns", 12)),
        },
        "coordinator_ledger": {
            "milestones": ledger.get("milestones", [])[-20:],
            "notes": ledger.get("notes", [])[-10:],
        },
    }


def _next_action_nudge(anchor: dict) -> str:
    if not anchor["beads_dag"]:
        return "Beads is empty. Call `propose_task_graph` now to lock the multi-stage pipeline DAG."
    if anchor["execution_done_current"] and anchor["all_tasks_frozen"] and not anchor["active_repair_note"]:
        return "All tasks are frozen and full pipeline succeeded. Call `finish_execution` now."
    if anchor["all_tasks_frozen"] and not anchor["active_repair_note"]:
        return "All active tasks are frozen. Call `run_full_pipeline` now."
    if anchor["ready_task_ids"]:
        return f"Call `dispatch_coder` for one of the ready tasks {anchor['ready_task_ids']} (or `split_task` / `invalidate_task` if repairing)."
    return "Inspect the DAG state and call a tool (`invalidate_task`, `split_task`, `dispatch_coder`, or `run_full_pipeline`)."


def _inspect_stage_artifact(run, store, args: dict) -> dict:
    scope = str(args.get("scope") or "").strip()
    rel = str(args.get("path") or "").strip().lstrip("/")
    if not rel or ".." in rel.split("/"):
        raise ValueError(f"Invalid relative path: {rel!r}")
    start_line = max(1, int(args.get("start_line") or 1))
    max_lines = min(200, max(1, int(args.get("max_lines") or 120)))

    if scope == "candidate":
        base = run.code.resolve()
        target = (base / rel).resolve()
    elif scope == "stage_output":
        tid = str(args.get("task_id") or "").strip()
        if not tid:
            raise ValueError("scope='stage_output' requires task_id")
        manifest_path = run.work / "freeze_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("freeze_manifest.json does not exist yet")
        manifest_files = read_json(manifest_path).get("files") or {}
        lease_id = None
        for meta in manifest_files.values():
            if isinstance(meta, dict) and meta.get("task_id") == tid:
                lease_id = meta.get("lease_id")
                break
        if not lease_id:
            raise KeyError(f"Task {tid!r} has no frozen output in freeze_manifest.json")
        report_path = run.work / "leases" / f"{lease_id}.test_report.json"
        out_dir = (run.root / read_json(report_path)["execution"]["out_dir"]).resolve()
        base = out_dir
        target = (base / rel).resolve()
    else:
        raise ValueError(f"Unsupported inspect scope: {scope!r}")

    if not target.is_relative_to(base) or target.is_symlink() or not target.is_file():
        raise FileNotFoundError(f"Artifact not found: {scope}:{rel}")
    raw = target.read_text(encoding="utf-8", errors="replace").splitlines()
    slice_lines = raw[start_line - 1 : start_line - 1 + max_lines]
    text = "\n".join(slice_lines)
    return {
        "ok": True,
        "scope": scope,
        "path": rel,
        "start_line": start_line,
        "end_line": start_line + len(slice_lines) - 1,
        "total_lines": len(raw),
        "text": text[:8000],
        "truncated": len(text) > 8000,
    }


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
    """Host-guarded Kimi Coordinator loop for dynamic multi-stage execution."""
    lock_repo_contract(run.root, assets=run.assets, plan=plan)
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

    coordinator = _coordinator_client(run)

    while coord_turns_used < coord_turns_max:
        anchor = _render_state_anchor(
            run,
            store,
            plan,
            ledger,
            coord_turns_used=coord_turns_used,
            coord_turns_max=coord_turns_max,
            active_repair_note=active_repair_note,
        )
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

                if name == "propose_task_graph":
                    if store.read_only_view().list_tasks():
                        raise ValueError("Beads already contains a task graph; use split_task or invalidate_task instead")
                    raw_tasks = args.get("tasks")
                    if not isinstance(raw_tasks, list) or not raw_tasks:
                        raise ValueError("tasks must be a non-empty list")
                    normalized = [_normalize_single_stage_task(t, plan, run_root=run.root) for t in raw_tasks]
                    coverage = validate_pipeline_dag_topology(plan, normalized)
                    graph = {"tasks": normalized}
                    store.import_initial_code_plan(plan, graph)
                    _append_milestone(
                        run,
                        ledger,
                        "task_graph_locked",
                        {
                            "task_order": coverage["task_order"],
                            "rationale": str(args.get("rationale") or "")[:300],
                        },
                    )
                    milestone_hit = True
                    result = {"ok": True, "status": "task_graph_locked", "task_order": coverage["task_order"]}

                elif name == "dispatch_coder":
                    tid = str(args.get("task_id") or "").strip()
                    brief = str(args.get("brief") or "").strip()
                    if not tid or not brief:
                        raise ValueError("dispatch_coder requires non-empty task_id and brief")
                    cur_issue = store.read_only_view().get_task(tid)
                    if cur_issue["status"] == "frozen":
                        raise ValueError(f"Task {tid!r} is already frozen; call invalidate_task first to modify it")
                    if cur_issue["status"] in {"stale", "blocked"}:
                        store.transition_task(tid, "open", note="Reopened by Kimi Coordinator", actor="host")
                    ready_ids = {t["id"] for t in store.read_only_view().ready_tasks()}
                    if tid not in ready_ids:
                        raise ValueError(
                            f"Task {tid!r} is not ready (status={cur_issue['status']!r}, ready={sorted(ready_ids)})"
                        )
                    configured_cap = max(1, int(getattr(run, "worker_turns", 12)))
                    requested_turns = args.get("max_turns")
                    worker_limit = (
                        configured_cap
                        if requested_turns is None
                        else max(1, min(configured_cap, int(requested_turns)))
                    )
                    extra_slices = args.get("extra_slices")
                    dispatch_res = implement_task(
                        run,
                        store,
                        plan,
                        cur_issue,
                        brief,
                        extra_slices=extra_slices,
                        max_turns=worker_limit,
                        allow_report_blocker=True,
                        raise_on_failure=False,
                    )
                    if dispatch_res.get("status") == "promoted_frozen":
                        _append_milestone(
                            run,
                            ledger,
                            "task_frozen",
                            {
                                "task_id": tid,
                                "turns_used": dispatch_res.get("turns_used"),
                                "frozen_files": dispatch_res.get("frozen_files"),
                                "out_artifacts": dispatch_res.get("out_artifacts"),
                            },
                        )
                        milestone_hit = True
                    else:
                        _append_milestone(
                            run,
                            ledger,
                            "dispatch_unfrozen",
                            {
                                "task_id": tid,
                                "status": dispatch_res.get("status"),
                                "turns_used": dispatch_res.get("turns_used"),
                                "blocker": dispatch_res.get("blocker"),
                            },
                        )
                    result = {"ok": dispatch_res.get("status") == "promoted_frozen", **dispatch_res}

                elif name == "split_task":
                    parent_id = str(args.get("parent_task_id") or "").strip()
                    reason = str(args.get("reason") or "").strip()
                    raw_subs = args.get("subtasks")
                    handoff = args.get("handoff_task_ids")
                    if not isinstance(raw_subs, list) or not (2 <= len(raw_subs) <= 6):
                        raise ValueError("split_task requires 2..6 subtasks")
                    cur_issues = store.read_only_view().list_tasks()
                    by_id = {t["id"]: t for t in cur_issues}
                    if parent_id not in by_id:
                        raise KeyError(f"Unknown task {parent_id!r}")
                    parent_owned = list((by_id[parent_id].get("metadata") or {}).get("owned_files") or [])
                    normalized_subs = [_normalize_single_stage_task(t, plan, run_root=run.root) for t in raw_subs]
                    # Pre-validate pure multi-stage topology on post-split active DAG before committing Beads.
                    sub_ids = [s["id"] for s in normalized_subs]
                    if handoff is None:
                        sub_id_set = set(sub_ids)
                        internal_deps = {
                            dep for st in normalized_subs for dep in st["depends_on"] if dep in sub_id_set
                        }
                        eff_handoff = [sid for sid in sub_ids if sid not in internal_deps]
                    else:
                        eff_handoff = [str(x).strip() for x in handoff]
                    candidate_active: list[dict] = []
                    for issue in cur_issues:
                        if issue["id"] == parent_id:
                            continue
                        meta = issue.get("metadata") or {}
                        deps = list(issue.get("depends_on") or [])
                        if parent_id in deps:
                            rewired: list[str] = []
                            for d in deps:
                                for tgt in (eff_handoff if d == parent_id else [d]):
                                    if tgt not in rewired:
                                        rewired.append(tgt)
                            deps = rewired
                        candidate_active.append({
                            "id": issue["id"],
                            "kind": meta.get("kind"),
                            "stage_dir": meta.get("stage_dir"),
                            "title": issue["title"],
                            "claims": list(meta.get("claims") or []),
                            "primary_claims": list(meta.get("primary_claims") or meta.get("claims") or []),
                            "checks": list(meta.get("checks") or []),
                            "owned_files": list(meta.get("owned_files") or []),
                            "depends_on": deps,
                        })
                    candidate_active.extend(normalized_subs)
                    validate_pipeline_dag_topology(plan, candidate_active)

                    split_res = store.split_task(
                        plan,
                        parent_id,
                        normalized_subs,
                        handoff_task_ids=eff_handoff,
                        reason=reason,
                        actor="host",
                    )
                    remaining_owned = {
                        p
                        for issue in store.read_only_view().list_tasks()
                        for p in (issue.get("metadata") or {}).get("owned_files") or []
                    }
                    fallback_cleaned = _cleanup_unfrozen_parent_files(run, parent_owned, remaining_owned)
                    cleaned_files = sorted(
                        set(split_res.get("cleaned_unfrozen_files") or []) | set(fallback_cleaned)
                    )
                    done_path.unlink(missing_ok=True)
                    _append_milestone(
                        run,
                        ledger,
                        "task_split",
                        {
                            "parent_task_id": parent_id,
                            "subtask_ids": split_res["subtask_ids"],
                            "handoff_task_ids": split_res["handoff_task_ids"],
                            "reason": reason[:300],
                            "cleaned_files": cleaned_files,
                        },
                    )
                    milestone_hit = True
                    result = {**split_res, "cleaned_unfrozen_files": cleaned_files}

                elif name == "invalidate_task":
                    tid = str(args.get("task_id") or "").strip()
                    reason = str(args.get("reason") or "").strip()
                    inv_res = invalidate_task_and_propagate_stale(
                        run.root, tid, beads_store=store, reason=reason, actor="host"
                    )
                    done_path.unlink(missing_ok=True)
                    active_repair_note = ""
                    _append_milestone(
                        run,
                        ledger,
                        "task_invalidated",
                        {
                            "root_task_id": tid,
                            "downstream_task_ids": inv_res.get("downstream_task_ids", []),
                            "reason": reason[:300],
                        },
                    )
                    milestone_hit = True
                    result = inv_res

                elif name == "inspect_stage_artifact":
                    result = _inspect_stage_artifact(run, store, args)

                elif name == "run_full_pipeline":
                    if active_repair_note:
                        raise ValueError(
                            "active_repair_note is unresolved; call invalidate_task on the culprit stage "
                            "and fix it before re-running the full pipeline"
                        )
                    cur_issues = store.read_only_view().list_tasks()
                    if not cur_issues or not all(i["status"] == "frozen" for i in cur_issues):
                        unfrozen = [f"{i['id']}:{i['status']}" for i in cur_issues if i["status"] != "frozen"]
                        raise ValueError(f"Cannot run_full_pipeline until all tasks are frozen: {unfrozen}")
                    code = file_map(run.code)
                    manifest = read_json(run.work / "freeze_manifest.json")["files"]
                    if code != {path: entry["sha256"] for path, entry in manifest.items()}:
                        raise ValueError("Candidate contains code outside the reviewed freeze manifest")
                    if done_path.exists() and read_json(done_path).get("code") == code:
                        active_repair_note = ""
                        result = {"ok": True, "cached": True, "path": read_json(done_path).get("path")}
                    else:
                        run.known_code = code
                        try:
                            exp_res = run.dispatch("run_experiment", {}, plan)
                            if exp_res.get("exit_code"):
                                final_ids = [
                                    i["id"] for i in cur_issues
                                    if get_intermediate_stage_info(run.root, i["id"]) is None
                                ]
                                result = {
                                    "ok": False,
                                    "failed_task_id": final_ids[0] if final_ids else "final_pipeline",
                                    "error": str(exp_res.get("tail") or "Full run exited non-zero")[-1200:],
                                }
                            else:
                                active_repair_note = ""
                                out_dir = Path(read_json(done_path)["path"])
                                figs = sorted(p.name for p in (out_dir / "figures").glob("*.png")) if (out_dir / "figures").is_dir() else []
                                res_preview = (
                                    (out_dir / "results.csv").read_text(encoding="utf-8", errors="replace")[:1000]
                                    if (out_dir / "results.csv").is_file()
                                    else ""
                                )
                                _append_milestone(
                                    run,
                                    ledger,
                                    "full_pipeline_passed",
                                    {"out_dir": out_dir.name, "figures": figs},
                                )
                                milestone_hit = True
                                result = {
                                    "ok": True,
                                    "out_dir": out_dir.name,
                                    "figures": figs,
                                    "results_preview": res_preview,
                                }
                        except StageExecutionFailure as exc:
                            result = {
                                "ok": False,
                                "failed_task_id": exc.task_id,
                                "error": str(exc)[-1200:],
                            }
                        except FitStageFailure as exc:
                            result = {
                                "ok": False,
                                "failed_task_id": "fit",
                                "error": str(exc)[-1200:],
                            }
                        except ValueError as exc:
                            final_ids = [
                                i["id"] for i in cur_issues
                                if get_intermediate_stage_info(run.root, i["id"]) is None
                            ]
                            result = {
                                "ok": False,
                                "failed_task_id": final_ids[0] if final_ids else "final_pipeline",
                                "error": str(exc)[-1200:],
                            }

                elif name == "compact_history":
                    summary = str(args.get("summary") or "").strip()
                    if not summary:
                        raise ValueError("compact_history requires a non-empty summary")
                    ledger["notes"].append({"time": _utc_now_iso(), "summary": summary[:600]})
                    _save_ledger(run, ledger)
                    explicit_compact = True
                    result = {"ok": True, "status": "history_compacted", "ledger_notes": len(ledger["notes"])}

                elif name == "finish_execution":
                    _verify_final_frozen_invariants(run, store, done_path, active_repair_note)
                    _append_milestone(
                        run,
                        ledger,
                        "execution_finished",
                        {"summary": str(args.get("summary") or "")[:400]},
                    )
                    finished = True
                    result = {"ok": True, "status": "execution_finished"}

                else:
                    raise ValueError(f"Unknown coordinator tool: {name!r}")

            except (KeyError, ValueError, PermissionError, OSError, TypeError, IndexError) as exc:
                result = {"ok": False, "error": str(exc)}

            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)})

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
                _verify_final_frozen_invariants(run, store, done_path, active_repair_note)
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

    raise RuntimeError(f"Kimi Coordinator exhausted its turn budget ({coord_turns_max} turns)")
