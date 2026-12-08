"""Host orchestration of multi-stage artifact tasks and the DeepSeek coding worker."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any, Sequence

from beads_host import open_host_beads
from llm import LLMContextLimit
from repo_contract import lock_repo_contract
from reproduce_agent import (
    STAGED_EXECUTION_CONTEXT_BYTES,
    FitStageFailure,
    StageExecutionFailure,
    atomic_json,
    execution_messages,
    file_map,
    merge_guards_files,
    read_json,
    sha256_file,
    verify_statistical_events,
)
from stage_review import (
    ModelEndpoint,
    invalidate_task_and_propagate_stale,
    review_promote_and_freeze,
    resume_staged_transactions,
)
from stage_validation import get_intermediate_stage_info
from task_staging import prepare_scheduled_task_session


_READ_ONLY_TOOLS = frozenset({"read_file", "search_code"})
_MAX_READONLY_STREAK = 4

REPORT_BLOCKER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "report_blocker",
        "description": (
            "Report an unresolvable blocker back to the Kimi Coordinator instead of looping: "
            "use when the task should be split into smaller stages, an upstream stage output "
            "lacks a needed field, or a contract/data boundary prevents completion."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "blocker_type": {
                    "type": "string",
                    "enum": [
                        "task_too_large",
                        "upstream_contract_mismatch",
                        "missing_data_or_feature",
                        "runtime_error",
                    ],
                },
                "reason": {"type": "string"},
                "suggestion": {"type": "string"},
            },
            "required": ["blocker_type", "reason"],
            "additionalProperties": False,
        },
    },
}


def _coder_client(run):
    if getattr(run, "stage_coder", None) is not None:
        return run.stage_coder
    return run.reviewer if getattr(run, "staged_coder", "deepseek") == "deepseek" else run.kimi


def _reviewer_client(run):
    if getattr(run, "stage_reviewer", None) is not None:
        return run.stage_reviewer
    return run.kimi if getattr(run, "staged_coder", "deepseek") == "deepseek" else run.reviewer


def task_graph(plan):
    claims = [claim["id"] for claim in plan["claims"]]
    slices = [{"source": "plan", "selector": "claim:" + cid} for cid in claims]
    return {"tasks": [
        {"id": "fit", "kind": "fit_artifacts", "title": "Fit models and freeze intermediate data",
         "claims": [], "checks": [], "depends_on": [], "contract_slices": slices,
         "owned_files": ["fit/reproduce.sh", "fit/model.py", "fit/helpers.py"]},
        {"id": "analysis", "title": "Verify statistics and produce result tables and figures",
         "claims": claims, "checks": plan.get("checks", []), "depends_on": ["fit"], "contract_slices": slices,
         "owned_files": ["reproduce.sh", "analysis.py", "figures.py"]},
    ]}


def preview_stage_artifacts(out_dir: Path, out_artifacts: dict[str, str], *, max_previews: int = 8) -> dict[str, dict]:
    """Return compact metadata and bounded previews for a stage's frozen check output files."""
    summary: dict[str, dict] = {}
    previews = 0
    for name in sorted(out_artifacts):
        if name == "guards.json":
            continue
        path = out_dir / name
        if not path.is_file():
            continue
        entry: dict[str, Any] = {"bytes": path.stat().st_size, "sha256": out_artifacts[name][:16]}
        if previews < max_previews and path.suffix.lower() in {".csv", ".json", ".tsv", ".txt"}:
            with path.open("rb") as handle:
                entry["preview"] = handle.read(600).decode("utf-8", errors="replace")
            previews += 1
        summary[name] = entry
    return summary


def resolve_frozen_upstream_outputs(
    run,
    task: dict,
) -> tuple[dict[str, Path], dict[str, dict]]:
    """Verify and resolve frozen check output directories for every upstream dependency of `task`."""
    deps = list(task.get("depends_on") or [])
    if not deps:
        return {}, {}
    manifest_path = run.work / "freeze_manifest.json"
    manifest_files = read_json(manifest_path)["files"] if manifest_path.is_file() else {}
    upstream_dirs: dict[str, Path] = {}
    upstream_inventory: dict[str, dict] = {}
    for dep_id in deps:
        stage_info = get_intermediate_stage_info(run.root, dep_id)
        entry_path = stage_info["entry"] if stage_info is not None else None
        frozen = manifest_files.get(entry_path) if entry_path else None
        if frozen is None:
            for meta in manifest_files.values():
                if isinstance(meta, dict) and meta.get("task_id") == dep_id:
                    frozen = meta
                    break
        if frozen is None:
            raise ValueError(f"Upstream dependency {dep_id!r} has no frozen record in freeze_manifest.json")
        report_path = run.work / "leases" / (frozen["lease_id"] + ".test_report.json")
        if sha256_file(report_path) != frozen["bound_hashes"]["test_report_sha256"]:
            raise ValueError(f"Frozen check report changed for upstream stage {dep_id!r}")
        execution = read_json(report_path)["execution"]
        dep_out = run.root / execution["out_dir"]
        if file_map(dep_out) != execution["out_artifacts"]:
            raise ValueError(f"Frozen check artifacts changed for upstream stage {dep_id!r}")
        upstream_dirs[dep_id] = dep_out
        mount_note = f"/stages/{dep_id}" + (" (and /fit)" if dep_id == "fit" else "")
        upstream_inventory[dep_id] = {
            "mount_path": mount_note,
            "stage_dir": stage_info["stage_dir"] if stage_info else "",
            "artifacts": preview_stage_artifacts(dep_out, execution["out_artifacts"]),
        }
    return upstream_dirs, upstream_inventory


def promote(run, store, lease):
    coder = _coder_client(run)
    rev = _reviewer_client(run)
    executor = ModelEndpoint(role="executor", hostname=coder.hostname, model=coder.model)
    reviewer = ModelEndpoint(role="reviewer", hostname=rev.hostname, model=rev.model)

    def review(endpoint, messages):
        header = dict(messages[0])
        header["content"] += (
            f"\nReviewer identity: reviewer_host={endpoint.hostname!r}, reviewer_model={endpoint.model!r}. "
            "Return reviewer_host, reviewer_model, and bound_hashes verbatim in your JSON reply. "
            "Intermediate artifact stages (`fit` or `stages/<id>`) are intermediate artifact reviews; "
            "the final pipeline task owns the complete smoke table, checks and figures."
        )
        return run.model(rev, [header, *messages[1:]], json_output=True)

    return review_promote_and_freeze(
        run.root,
        lease,
        executor=executor,
        reviewer=reviewer,
        beads_store=store,
        assets=run.assets,
        complete_fn=review,
    )


def _normalize_task_record(task: dict) -> dict:
    """Accept either a raw plan task dict or a Beads issue dict with nested metadata."""
    if "metadata" in task and isinstance(task["metadata"], dict):
        meta = task["metadata"]
        return {
            "id": task["id"],
            "title": task.get("title", task["id"]),
            "depends_on": list(task.get("depends_on") or []),
            "owned_files": list(meta.get("owned_files") or []),
            "claims": list(meta.get("claims") or []),
            "checks": list(meta.get("checks") or []),
            "contract_slices": list(meta.get("contract_slices") or []),
            "kind": meta.get("kind"),
            "stage_dir": meta.get("stage_dir"),
        }
    return dict(task)


def implement_task(
    run,
    store,
    plan: dict,
    task: dict,
    feedback: str = "",
    *,
    extra_slices: Sequence[dict | tuple[str, str]] | None = None,
    max_turns: int | None = None,
    allow_report_blocker: bool = False,
    raise_on_failure: bool = True,
) -> dict:
    """Run a single bounded, append-only (no proactive sliding window) coding worker session."""
    norm_task = _normalize_task_record(task)
    tid = norm_task["id"]
    stage_info = get_intermediate_stage_info(run.root, tid)
    is_intermediate = stage_info is not None

    upstream_dirs_initial, upstream_inventory = resolve_frozen_upstream_outputs(run, norm_task)

    def runner(code, output, shards, mode, *, read_only):
        live_upstream, _ = resolve_frozen_upstream_outputs(run, norm_task)
        if is_intermediate:
            stage_code = code / stage_info["stage_dir"]
            if live_upstream:
                merge_guards_files(live_upstream.values(), output)
                return run.run_container(
                    stage_code, output, shards, mode, read_only=True, stage_outputs=live_upstream
                )
            return run.run_container(stage_code, output, shards, mode, read_only=True)
        if live_upstream:
            non_fit = {k: v for k, v in live_upstream.items() if k != "fit"}
            if not non_fit and "fit" in live_upstream:
                result = run.run_analysis(code, output, shards, mode, live_upstream["fit"])
            else:
                result = run.run_analysis(code, output, shards, mode, stage_outputs=live_upstream)
        else:
            result = run.run_container(code, output, shards, mode, read_only=True)
        if not result["exit_code"]:
            verify_statistical_events(output / "guards.json", plan)
        return result

    stage_contract_note = (
        f"This task is an intermediate artifact stage at `{stage_info['stage_dir']}/`. "
        f"`{stage_info['entry']}` runs from `{stage_info['stage_dir']}` mounted at `/code`. "
        "It must accept `check` and `full` and write reusable artifacts (CSV/JSON and/or numpy arrays via "
        "`primitives.save_stage_artifact(name, **arrays)` which saves `/out/<name>.npz`) to `/out`. "
        "Never use bare `np.load` / `h5py` / `pickle.load`; read upstream stage `.npz` arrays with "
        "`primitives.load_stage_artifact('<dep_task_id>', '<name>')` or CSV/JSON from `/stages/<dep_task_id>/` "
        "(and `/fit/` for legacy `fit`). "
        "For `check`, preserve the locked number of statistical units (e.g., all subjects/ROIs needed by "
        "`plan.statistics`); speed up `check` by subsampling images/folds/grid rather than dropping subjects. "
        "Use supported `primitives` loaders/helpers so `/out/guards.json` is written. "
        "Do NOT call `primitives.record_analysis_check` in intermediate stages."
        if is_intermediate
        else (
            "This task is the final pipeline stage owning top-level `reproduce.sh` (mounted at `/code`). "
            "It accepts `check` and `full`, reads upstream frozen artifacts read-only from `/stages/<dep_id>/` "
            "(or `/fit/` for legacy `fit`, and `primitives.load_stage_artifact('<dep_id>', '<name>')` for `.npz` arrays), "
            "verifies and records every declared `plan.checks` item with an explicit literal string call "
            "`primitives.record_analysis_check('<check_name>', passed)` (no dynamic loop over variable names), "
            "writes `/out/smoke.csv` (in `check`) or `/out/results.csv` (in `full`) with columns "
            "`claim_id,metric,value`, and produces required figures under `/out/figures/`. "
            "If any row uses `metric='not_testable'`, also write `/out/not_testable_evidence.json` with "
            "{\"claims\": {\"<claim_id>\": {\"kind\": \"missing_asset_path\"|\"unmounted_asset\"|\"missing_contract_feature\", "
            "\"asset\": \"<asset_name>\", \"target\": \"<relative_path_or_feature>\"}}} (omit `target` only for `unmounted_asset`). "
            "Exercise all locked `plan.statistics` primitives (including `paired_inference` for `exact_sign_flip`) in BOTH `check` and `full`."
        )
    )
    blocker_note = (
        "If this stage is too complex for one clean patch, an upstream stage output is missing a required field, "
        "or you hit an unresolvable blocker, call `report_blocker` immediately so the Coordinator can split or repair upstream."
        if allow_report_blocker
        else ""
    )
    upstream_block = (
        "\nFrozen upstream stage mounts (read-only): "
        + json.dumps(upstream_inventory, ensure_ascii=False)
        if upstream_inventory
        else ""
    )
    instruction = (
        "You are the coding agent for this stage; the coordinator/reviewer will inspect your patch after you submit. "
        "Your newly owned files start absent in staging—do NOT probe nonexistent owned files or `/support/primitives.py` "
        "with `read_file` (use the primitives list in the spec below). Single-file write cap is 64 KB; split helper "
        "code across your owned files if a script approaches 50 KB. "
        "Workflow: write your files with `stage_write_file`/`stage_edit_blocks` -> run `stage_run_check` ONCE to execute "
        "static guards and the isolated sandbox `check` run and inspect real output/errors -> fix any error -> "
        "as soon as `stage_run_check` returns `CHECK_PASSED`, immediately call `submit_stage_patch` (do NOT loop `read_file` "
        "to desk-check). "
        + blocker_note
        + "\n"
        + stage_contract_note
        + "\nOwned files: " + json.dumps(norm_task["owned_files"], ensure_ascii=False)
        + upstream_block
        + "\n" + run.spec
        + "\nEnvironment: " + json.dumps(run.environment_note(plan), ensure_ascii=False)
        + "\nLocked plan: " + json.dumps({k: v for k, v in plan.items() if k != "claims"}, ensure_ascii=False)
        + ("\nCoordinator brief / feedback:\n" + feedback if feedback else "")
    )

    reads = [f"inputs/{asset}" for asset, paths in plan.get("data_access", {}).items() if paths]
    for dep_id in upstream_dirs_initial:
        dep_info = get_intermediate_stage_info(run.root, dep_id)
        if dep_info is not None:
            dep_read = dep_info["stage_dir"].rstrip("/") + "/"
            if dep_read not in reads:
                reads.append(dep_read)

    slice_specs = None
    if extra_slices:
        base_slices = list(norm_task.get("contract_slices") or [])
        seen = {(s["source"], s["selector"]) if isinstance(s, dict) else tuple(s) for s in base_slices}
        merged_slices = list(base_slices)
        for item in extra_slices:
            key = (item["source"], item["selector"]) if isinstance(item, dict) else tuple(item)
            if key not in seen:
                seen.add(key)
                merged_slices.append(item)
        slice_specs = merged_slices

    session = prepare_scheduled_task_session(
        run.root,
        beads_store=store,
        task_id=tid,
        objective=norm_task["title"],
        dynamic_instruction=instruction,
        read_set=reads,
        allow_overwrite=norm_task["owned_files"],
        slice_specs=slice_specs,
        assets=run.assets,
        container_runner=runner,
    )
    prefix = session["prompt"]["messages"]
    tools = list(session["tools"])
    if allow_report_blocker:
        tools.append(REPORT_BLOCKER_SCHEMA)

    turns: list[dict] = []
    lease = session["lease"].lease_id
    log = run.work / (lease + ".turns.json")
    budget = run.work / "staged_turns.json"
    used = read_json(budget)["used"] if budget.exists() else 0
    global_remaining = max(0, int(run.args.turns) - used)
    dispatch_limit = global_remaining if max_turns is None else min(global_remaining, max(1, int(max_turns)))

    coder = _coder_client(run)
    readonly_streak = 0
    turns_used = 0
    last_check: dict[str, Any] | None = None
    last_review: dict[str, Any] | None = None
    fallback_max_bytes: int | None = None
    raw_ctx = getattr(run.args, "context_bytes", None)
    emergency_ctx = raw_ctx if isinstance(raw_ctx, int) and raw_ctx > 0 else STAGED_EXECUTION_CONTEXT_BYTES

    def _finish_unfrozen(status: str, **extra) -> dict:
        if store.read_only_view().get_task(tid)["status"] == "in_progress":
            store.transition_task(tid, "open", note=f"Worker returned {status}; awaiting coordinator", actor="host")
        staged_files = sorted(file_map(session["lease"].staging_dir).keys())
        return {
            "status": status,
            "task_id": tid,
            "lease_id": lease,
            "turns_used": turns_used,
            "files_in_staging": staged_files,
            "last_check": last_check,
            "last_review": last_review,
            **extra,
        }

    for step in range(dispatch_limit):
        turns_used = step + 1
        atomic_json(budget, {"used": used + turns_used})
        reply = None
        for attempt in range(3):
            messages = execution_messages(
                prefix,
                turns,
                fallback_max_bytes,
                nudge="Call tools (stage_write_file, stage_run_check, or submit_stage_patch) until promoted and frozen.",
            )
            if readonly_streak >= _MAX_READONLY_STREAK:
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            f"You spent {readonly_streak} consecutive turns only reading/searching without "
                            "writing, running stage_run_check, or submitting. Stop re-reading files: "
                            "immediately write/edit your staged code, call stage_run_check to run a real check, "
                            "or call submit_stage_patch."
                        ),
                    },
                ]
            try:
                reply = run.model(coder, messages, tools=tools)
                break
            except LLMContextLimit as exc:
                if not raise_on_failure:
                    return _finish_unfrozen("context_limit_exceeded", detail=str(exc))
                if attempt == 2 or messages == prefix:
                    raise
                if fallback_max_bytes is None:
                    fallback_max_bytes = emergency_ctx
                else:
                    fallback_max_bytes = max(
                        len(json.dumps(prefix, ensure_ascii=False).encode()) + 256,
                        fallback_max_bytes // 2,
                    )

        assert reply is not None
        results: list[dict] = []
        turns.append({"reply": reply, "results": results})
        atomic_json(log, turns)
        calls = reply.get("tool_calls") or []
        turn_tool_names = [
            call["function"]["name"]
            for call in calls
            if isinstance(call, dict) and isinstance(call.get("function"), dict)
        ]
        if turn_tool_names and all(name in _READ_ONLY_TOOLS for name in turn_tool_names):
            readonly_streak += 1
        else:
            readonly_streak = 0

        for call in calls:
            name = call["function"]["name"]
            try:
                raw_args = call["function"]["arguments"]
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if allow_report_blocker and name == "report_blocker":
                    if not isinstance(parsed_args, dict) or not str(parsed_args.get("reason") or "").strip():
                        raise ValueError("report_blocker requires a non-empty reason")
                    ack = {"ok": True, "status": "blocker_reported"}
                    results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(ack)})
                    atomic_json(log, turns)
                    return _finish_unfrozen("blocked", blocker=parsed_args)
                result = session["gateway"].dispatch(name, parsed_args)
                if name == "stage_run_check" or (
                    name == "submit_stage_patch" and result.get("stage_status") != "VALIDATED_AWAITING_REVIEW"
                ):
                    summary_text = str(result.get("failure_summary") or "")[:600]
                    detail_text = str(
                        result.get("detail") or result.get("failure_summary") or result.get("error") or ""
                    )[:600]
                    last_check = {
                        "stage_status": result.get("stage_status"),
                        "error_code": result.get("error_code"),
                        "failure_summary": summary_text,
                        "detail": detail_text,
                        "out_artifacts": result.get("out_artifacts"),
                        "tail": str(result.get("tail") or "")[-600:],
                    }
                if result.get("stage_status") == "VALIDATED_AWAITING_REVIEW":
                    result = promote(run, store, lease)
                    last_review = {
                        "ok": result.get("ok"),
                        "status": result.get("status"),
                        "error_code": result.get("error_code"),
                        "summary": str(result.get("summary") or "")[:600],
                    }
            except (KeyError, ValueError, PermissionError, OSError, TypeError, IndexError) as exc:
                result = {"error": str(exc)}
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
            atomic_json(log, turns)
            if result.get("status") == "promoted_frozen":
                report_path = run.work / "leases" / f"{lease}.test_report.json"
                out_artifacts: dict[str, str] = {}
                previews: dict[str, dict] = {}
                if report_path.is_file():
                    execution = read_json(report_path).get("execution") or {}
                    out_artifacts = dict(execution.get("out_artifacts") or {})
                    out_rel = execution.get("out_dir")
                    if out_rel:
                        previews = preview_stage_artifacts(run.root / out_rel, out_artifacts)
                return {
                    "status": "promoted_frozen",
                    "task_id": tid,
                    "lease_id": lease,
                    "turns_used": turns_used,
                    "frozen_files": sorted(norm_task["owned_files"]),
                    "out_artifacts": sorted(out_artifacts.keys()),
                    "artifact_previews": previews,
                }

    if raise_on_failure:
        raise RuntimeError(f"Task {tid} exhausted its execution turn budget")
    return _finish_unfrozen("turn_limit_reached")


def implement(run, store, plan, task, feedback):
    """Legacy static-scheduler wrapper around implement_task()."""
    return implement_task(
        run,
        store,
        plan,
        task,
        feedback,
        allow_report_blocker=False,
        raise_on_failure=True,
    )


def execute_stages(run, plan, repair_note=""):
    with (run.work / "scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if getattr(run, "staged_scheduler", "static") == "kimi":
            from kimi_coordinator import run_kimi_coordinator

            run_kimi_coordinator(run, plan, repair_note=repair_note)
            return
        _execute_stages(run, plan, repair_note)


def _execute_stages(run, plan, repair_note):
    lock_repo_contract(run.root, assets=run.assets, plan=plan)
    graph = task_graph(plan)
    store = open_host_beads(run.root)
    store.import_initial_code_plan(plan, graph)
    for lease in resume_staged_transactions(run.root, store):
        result = promote(run, store, lease)
        if not result["ok"]:
            raise RuntimeError(f"Could not finish pending promotion: {result}")
    view = store.read_only_view()
    done = run.root / "execution.done.json"
    for attempt in range(3):
        if repair_note and view.get_task("analysis")["status"] == "frozen":
            target = (
                repair_note.task_id
                if isinstance(repair_note, StageExecutionFailure)
                else "fit" if isinstance(repair_note, FitStageFailure) else "analysis"
            )
            invalidate_task_and_propagate_stale(run.root, target, beads_store=store, reason=str(repair_note))
            done.unlink(missing_ok=True)
        for task in graph["tasks"]:
            tid = task["id"]
            status = view.get_task(tid)["status"]
            if status == "frozen":
                continue
            if status in {"stale", "blocked"}:
                store.transition_task(tid, "open", note="Repair after invalidation")
            implement(run, store, plan, task, str(repair_note))
        code = file_map(run.code)
        manifest = read_json(run.work / "freeze_manifest.json")["files"]
        if code != {path: entry["sha256"] for path, entry in manifest.items()}:
            raise ValueError("Candidate contains code outside the reviewed freeze manifest")
        if done.exists() and read_json(done).get("code") == code:
            return
        run.known_code = code
        try:
            result = run.dispatch("run_experiment", {}, plan)
            if result["exit_code"]:
                raise ValueError(result["tail"])
            return
        except ValueError as exc:
            repair_note = exc
            if attempt == 2:
                raise
