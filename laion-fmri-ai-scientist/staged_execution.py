"""Host orchestration of multi-stage artifact tasks and the DeepSeek coding worker."""
from __future__ import annotations

import fcntl
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from beads_host import open_host_beads
from host_execution import (
    STAGED_MATCH_WINDOW_LINES,
    clear_task_attempts,
    demote_attempt_to_draft,
    demote_attempt_to_draft_unlocked,
    get_worker_turns_used,
    normalize_review_outcome,
    reconcile_host_state_unlocked,
    record_attempt_checked,
    register_active_attempt,
    reserve_worker_turn,
    resolve_frozen_stage_manifest,
)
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
    verify_statistical_events,
)
from stage_review import (
    ModelEndpoint,
    _serial_lock,
    invalidate_task_and_propagate_stale,
    review_promote_and_freeze,
    resume_staged_transactions,
)
from stage_validation import get_intermediate_stage_info
from task_memory import (
    record_check_outcome,
    record_dispatch_start,
    record_review_outcome,
    record_verified_probe_fact,
    record_worker_turn_telemetry,
    sync_task_memory_authoritative_unlocked,
    update_task_memory_advisory,
)
from task_staging import TaskLease, prepare_scheduled_task_session


_READ_ONLY_TOOLS = frozenset({"read_file", "search_code", "probe_input_schema"})
_NON_PROGRESS_TOOLS = _READ_ONLY_TOOLS | {"update_task_memory"}
_MAX_READONLY_STREAK = 4
_TRACEBACK_LOC_RE = re.compile(r'File "([^"]+)", line (\d+)(?:, in ([^\n]+))?')


def _extract_error_locations(*texts: object, limit: int = 6) -> list[dict[str, Any]]:
    seen: set[tuple[str, int, str]] = set()
    locations: list[dict[str, Any]] = []
    for raw in texts:
        if not raw:
            continue
        for match in _TRACEBACK_LOC_RE.finditer(str(raw)):
            fpath = match.group(1)
            line_no = int(match.group(2))
            func = str(match.group(3) or "").strip()
            key = (fpath, line_no, func)
            if key in seen:
                continue
            seen.add(key)
            locations.append({"file": fpath, "line": line_no, **({"func": func} if func else {})})
            if len(locations) >= limit:
                return locations
    return locations


def _build_primitive_schema_hint(run_root: Path, plan: Mapping[str, Any]) -> str:
    """Summarize locked primitives return contracts and discovered table columns for Turn 1."""
    lines = [
        "Verified `/support/primitives.py` return schemas (do NOT guess alternative field names):",
        "- `load_metadata()` -> `{'path': str, 'n': int, 'image_name': ndarray(str), 'dataset': ndarray(str), 'participant': ndarray(str), 'unique_or_shared': ndarray(str), 'n_reps': ndarray(str), 'index': dict}`.",
        "- `load_responses(subject, roi, protocol='main')` -> `{'y': float64(N,), 'image_id': str(N,), 'session': str(N,), 'run': str(N,), 'beta_index': ndarray, 'meta': {'subject', 'roi', 'protocol', 'target_key', 'n_support', 'n_trials', 'normalization', 'normalization_pool'}}` (`meta['normalization_pool']` is a protocol-level string label; no per-trial mask).",
        "- `load_noise_ceiling(roi=None)` -> `{'path': str, 'units': 'correlation', 'rows': [{'roi': str, 'across_subject_nc_mean': float, ...}]}`.",
        "- `load_nc_values(subject, roi, protocol='main')` -> `{'nc_all': float64, 'support_index': int64, 'nc_support': float64, 'n_support': int, 'n_mask': int, 'nc_threshold': float, 'units': 'percent_variance'}`.",
        "- Use `probe_input_schema(path)` on authorized `/inputs/<asset>/...` or `/stages/<dep_id>/...` JSON/CSV/NPZ artifacts whenever you need exact keys, columns, or array shapes/dtypes without reading full files.",
    ]
    rc_path = Path(run_root) / "repo_contract.locked.json"
    if rc_path.is_file() and not rc_path.is_symlink():
        try:
            rc = read_json(rc_path)
            laion_tables = ((rc.get("assets") or {}).get("laion") or {}).get("tables") or {}
            meta_tbl = laion_tables.get("stimuli/task-images_metadata.csv")
            if isinstance(meta_tbl, Mapping):
                n_reps_schema = (meta_tbl.get("schema") or {}).get("n_reps") or {}
                vals = list((n_reps_schema.get("value_counts") or {}).keys())
                if vals:
                    lines.append(
                        f"- Locked metadata table `n_reps` values are encoded strings {vals} (parse with digits/str, never direct float cast)."
                    )
            nc_tbl = laion_tables.get("noise_ceiling/noise_ceiling_summary.csv")
            if isinstance(nc_tbl, Mapping):
                cols = list((nc_tbl.get("schema") or {}).keys())
                if cols:
                    lines.append(f"- Locked `noise_ceiling_summary.csv` columns: {cols}.")
        except (ValueError, OSError):
            pass
    return "\n".join(lines)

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

UPDATE_TASK_MEMORY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "update_task_memory",
        "description": (
            "Record brief advisory progress notes (`completed`, `pending`, `next_action`, `notes`) in persistent "
            "task memory for future resume dispatches. Advisory only: never accepted as verified facts or checks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "completed": {"type": "array", "items": {"type": "string"}},
                "pending": {"type": "array", "items": {"type": "string"}},
                "next_action": {"type": "string"},
                "notes": {"type": "array", "items": {"type": "string"}},
            },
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


def _inventory_from_frozen_manifest(manifest: dict[str, dict]) -> tuple[dict[str, Path], dict[str, dict]]:
    upstream_dirs: dict[str, Path] = {}
    upstream_inventory: dict[str, dict] = {}
    for dep_id, entry in manifest.items():
        dep_out = Path(entry["out_dir"])
        out_artifacts = dict(entry.get("out_artifacts") or {})
        upstream_dirs[dep_id] = dep_out
        upstream_inventory[dep_id] = {
            "mount_path": entry["mount_path"],
            "stage_dir": entry.get("stage_dir") or "",
            "artifacts": preview_stage_artifacts(dep_out, out_artifacts),
        }
    return upstream_dirs, upstream_inventory


def resolve_frozen_upstream_outputs(
    run,
    task: dict,
) -> tuple[dict[str, Path], dict[str, dict]]:
    """Verify and resolve frozen check output directories for every upstream dependency of `task`."""
    deps = list(task.get("depends_on") or [])
    if not deps:
        return {}, {}
    manifest = resolve_frozen_stage_manifest(run.root, deps)
    return _inventory_from_frozen_manifest(manifest)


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


def _make_stage_runner(run, plan: dict, task: dict):
    norm_task = _normalize_task_record(task)
    stage_info = get_intermediate_stage_info(run.root, norm_task["id"])
    is_intermediate = stage_info is not None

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

    return runner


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
    resume_lease: TaskLease | None = None,
    resume_context: str = "",
    match_window_lines: int = STAGED_MATCH_WINDOW_LINES,
) -> dict:
    """Run a single bounded, append-only (no proactive sliding window) coding worker session."""
    norm_task = _normalize_task_record(task)
    tid = norm_task["id"]
    stage_info = get_intermediate_stage_info(run.root, tid)
    is_intermediate = stage_info is not None
    assigned_checks = list(norm_task.get("checks") or [])

    frozen_manifest = resolve_frozen_stage_manifest(run.root, norm_task.get("depends_on") or [])
    upstream_dirs_initial, upstream_inventory = _inventory_from_frozen_manifest(frozen_manifest)
    runner = _make_stage_runner(run, plan, norm_task)

    if is_intermediate:
        inter_checks_note = (
            f"Verify and record ONLY your assigned checks {assigned_checks} using explicit literal string calls "
            "`primitives.record_analysis_check('<check_name>', passed)` (no dynamic loop over variable names; "
            "do NOT record checks assigned to other tasks)."
            if assigned_checks
            else "Do NOT call `primitives.record_analysis_check` in this stage (`checks=[]`)."
        )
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
            + inter_checks_note
        )
    else:
        final_checks_note = (
            f"Verify and record ONLY this final stage's assigned checks {assigned_checks} with explicit literal string calls "
            "`primitives.record_analysis_check('<check_name>', passed)` (no dynamic loop over variable names; "
            "do NOT duplicate checks owned by upstream stages). "
            if assigned_checks
            else "All `plan.checks` are owned by upstream stages—do NOT duplicate `primitives.record_analysis_check` here. "
        )
        stage_contract_note = (
            "This task is the final pipeline stage owning top-level `reproduce.sh` (mounted at `/code`). "
            "It accepts `check` and `full`, reads upstream frozen artifacts read-only from `/stages/<dep_id>/` "
            "(or `/fit/` for legacy `fit`, and `primitives.load_stage_artifact('<dep_id>', '<name>')` for `.npz` arrays), "
            + final_checks_note
            + "Writes `/out/smoke.csv` (in `check`) or `/out/results.csv` (in `full`) with columns "
            "`claim_id,metric,value`, and produces required figures under `/out/figures/`. "
            "If any row uses `metric='not_testable'`, also write `/out/not_testable_evidence.json` with "
            "{\"claims\": {\"<claim_id>\": {\"kind\": \"missing_asset_path\"|\"unmounted_asset\"|\"missing_contract_feature\", "
            "\"asset\": \"<asset_name>\", \"target\": \"<relative_path_or_feature>\"}}} (omit `target` only for `unmounted_asset`). "
            "Exercise all locked `plan.statistics` primitives (including `paired_inference` for `exact_sign_flip`) in BOTH `check` and `full`."
        )
    blocker_note = (
        "Use `update_task_memory` sparingly to save advisory `pending`/`next_action` notes across dispatches. "
        "If this stage is too complex for one clean patch, an upstream stage output is missing a required field, "
        "or you hit an unresolvable blocker, call `report_blocker` immediately so the Coordinator can split or repair upstream."
        if allow_report_blocker
        else ""
    )
    upstream_block = (
        "\nFrozen upstream stage mounts (read-only; you may read text/CSV/JSON outputs directly with "
        "`read_file('/stages/<dep_id>/<file>')` or `search_code(..., path='/stages/<dep_id>/')`, "
        "excluding binary `.npz` and protected `guards.json`): "
        + json.dumps(upstream_inventory, ensure_ascii=False)
        if upstream_inventory
        else ""
    )
    staging_start_note = (
        "Inspect existing staged files with `read_file` before editing with `stage_edit_blocks`. "
        if resume_lease is not None
        else "Your newly owned files start absent in staging—do NOT probe nonexistent owned files or `/support/primitives.py` with `read_file` (use the primitives list in the spec below). "
    )
    owned_py = [p for p in norm_task["owned_files"] if p.endswith(".py")]
    split_cap_note = (
        f"Single-file write cap is 64 KB; keep helper logic cleanly organized across your owned `.py` files {owned_py} if code approaches 50 KB. "
        if len(owned_py) >= 2
        else (
            f"Single-file write cap is 64 KB (you currently own only {owned_py or norm_task['owned_files']}); keep your script concise "
            "and strictly grounded in verified schemas (avoid speculative fallback parsers), or call `report_blocker` if a module split is required. "
        )
    )
    schema_hint = _build_primitive_schema_hint(run.root, plan)
    instruction = (
        "You are the coding agent for this stage; the coordinator/reviewer will inspect your patch after you submit. "
        + staging_start_note
        + split_cap_note
        + "Workflow: inspect schema/upstream contracts (`probe_input_schema` / contract slices) -> write files with "
        "`stage_write_file`/`stage_edit_blocks` -> run `stage_run_check` ONCE to execute "
        "static guards and the isolated sandbox `check` run and inspect real output/errors -> fix any error -> "
        "as soon as `stage_run_check` returns `CHECK_PASSED`, immediately call `submit_stage_patch` (do NOT loop `read_file` "
        "to desk-check). "
        + blocker_note
        + "\n"
        + stage_contract_note
        + "\n"
        + schema_hint
        + "\nOwned files: " + json.dumps(norm_task["owned_files"], ensure_ascii=False)
        + upstream_block
        + ("\n" + resume_context if resume_context else "")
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

    def _compact_check(res: dict) -> dict[str, Any]:
        summary_text = str(res.get("failure_summary") or "")[:1000]
        detail_text = str(res.get("detail") or res.get("failure_summary") or res.get("error") or "")[:1000]
        tail_text = str(res.get("tail") or "")[-1000:]
        return {
            "stage_status": res.get("stage_status"),
            "error_code": res.get("error_code"),
            "failure_summary": summary_text,
            "detail": detail_text,
            "error_locations": _extract_error_locations(detail_text, summary_text, tail_text),
            "out_artifacts": res.get("out_artifacts"),
            "tail": tail_text,
        }

    gw_box: dict[str, Any] = {}

    def _on_staging_mutated(lease_obj: TaskLease, _rel_path: str) -> None:
        # ExecutorToolGateway.dispatch() already holds _serial_lock across staging writes/edits.
        recent_edit = getattr(gw_box.get("gw"), "last_mutation_detail", None)
        demote_attempt_to_draft_unlocked(
            run.root,
            lease_obj,
            recent_edit=recent_edit,
            clear_check_binding=True,
            only_if_same_lease=True,
        )
        sync_task_memory_authoritative_unlocked(run.root, norm_task, lease=lease_obj)

    def _on_check_completed(lease_obj: TaskLease, check_res: dict) -> None:
        record_check_outcome(run.root, lease_obj.task_id, check_res)
        if check_res.get("stage_status") == "CHECK_PASSED":
            record_attempt_checked(run.root, lease_obj, check_res)
        else:
            demote_attempt_to_draft(
                run.root,
                lease_obj,
                last_check=_compact_check(check_res),
                clear_check_binding=True,
                only_if_same_lease=True,
            )

    def _on_probe_completed(lease_obj: TaskLease, norm_label: str, target: Path, probe_out: dict) -> None:
        fhash = str(probe_out.get("file_hash") or "")
        if fhash:
            record_verified_probe_fact(
                run.root,
                lease_obj.task_id,
                probe_path=norm_label,
                file_sha256=fhash,
                probe_result=probe_out,
                host_file_path=target,
            )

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
        match_window_lines=match_window_lines,
        container_runner=runner,
        resume_lease=resume_lease,
        frozen_stage_manifest=frozen_manifest,
        on_staging_mutated=_on_staging_mutated,
        on_check_completed=_on_check_completed,
        on_probe_completed=_on_probe_completed,
        include_probe_tool=True,
    )
    gw_box["gw"] = session["gateway"]
    active_attempt = register_active_attempt(run.root, session["lease"], preserve_checked_if_same_lease=True)
    record_dispatch_start(run.root, norm_task, session["lease"])
    prefix = session["prompt"]["messages"]
    tools = list(session["tools"])
    if allow_report_blocker:
        tools.append(REPORT_BLOCKER_SCHEMA)
        tools.append(UPDATE_TASK_MEMORY_SCHEMA)

    turns: list[dict] = []
    lease = session["lease"].lease_id
    log = run.work / (lease + ".turns.json")
    prior_turns: list[dict] = []
    if log.is_file() and not log.is_symlink():
        try:
            loaded_prior = read_json(log)
            if isinstance(loaded_prior, list):
                prior_turns = list(loaded_prior)
        except (ValueError, OSError):
            prior_turns = []
    existing_dispatches = list(run.work.glob(f"{lease}.dispatch-*.turns.json"))
    dispatch_idx = len(existing_dispatches) + 1
    while (run.work / f"{lease}.dispatch-{dispatch_idx:02d}.turns.json").exists():
        dispatch_idx += 1
    dispatch_log = run.work / f"{lease}.dispatch-{dispatch_idx:02d}.turns.json"
    used = get_worker_turns_used(run.root)
    global_remaining = max(0, int(run.args.turns) - used)
    dispatch_limit = global_remaining if max_turns is None else min(global_remaining, max(1, int(max_turns)))

    coder = _coder_client(run)
    readonly_streak = 0
    turns_used = 0
    last_check: dict[str, Any] | None = active_attempt.get("last_check") if isinstance(active_attempt, dict) else None
    last_review: dict[str, Any] | None = active_attempt.get("last_review") if isinstance(active_attempt, dict) else None
    fallback_max_bytes: int | None = None
    raw_ctx = getattr(run.args, "context_bytes", None)
    emergency_ctx = raw_ctx if isinstance(raw_ctx, int) and raw_ctx > 0 else STAGED_EXECUTION_CONTEXT_BYTES

    def _finish_unfrozen(status: str, **extra) -> dict:
        with _serial_lock(run.root):
            rec = reconcile_host_state_unlocked(run.root, store)
            att_info = (rec["state"].get("attempts") or {}).get(tid)
            owns_task = not isinstance(att_info, dict) or att_info.get("lease_id") == lease
            if owns_task and store.read_only_view().get_task(tid)["status"] == "in_progress":
                store.transition_task(tid, "open", note=f"Worker returned {status}; awaiting coordinator", actor="host")
        att_info = (rec["state"].get("attempts") or {}).get(tid) or {}
        staged_files = sorted(file_map(session["lease"].staging_dir).keys())
        return {
            "status": status,
            "task_id": tid,
            "lease_id": lease,
            "attempt_status": att_info.get("status") or "DRAFT",
            "turns_used": turns_used,
            "files_in_staging": staged_files,
            "last_check": last_check,
            "last_review": last_review,
            **extra,
        }

    for step in range(dispatch_limit):
        reservation = reserve_worker_turn(run.root, total_worker_turns=int(run.args.turns))
        if not reservation["ok"]:
            break
        turns_used = step + 1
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
        atomic_json(dispatch_log, turns)
        atomic_json(log, prior_turns + turns)
        calls = reply.get("tool_calls") or []
        turn_tool_names = [
            call["function"]["name"]
            for call in calls
            if isinstance(call, dict) and isinstance(call.get("function"), dict)
        ]
        is_readonly_turn = bool(turn_tool_names) and all(name in _NON_PROGRESS_TOOLS for name in turn_tool_names)
        if is_readonly_turn:
            readonly_streak += 1
        else:
            readonly_streak = 0
        turn_telemetry_recorded = False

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
                    atomic_json(dispatch_log, turns)
                    atomic_json(log, prior_turns + turns)
                    if not turn_telemetry_recorded:
                        record_worker_turn_telemetry(run.root, tid, is_readonly=False, lease=session["lease"])
                        turn_telemetry_recorded = True
                    return _finish_unfrozen("blocked", blocker=parsed_args)
                if allow_report_blocker and name == "update_task_memory":
                    result = update_task_memory_advisory(run.root, tid, parsed_args)
                else:
                    result = session["gateway"].dispatch(name, parsed_args)
                if name == "stage_run_check" or (
                    name == "submit_stage_patch" and result.get("stage_status") != "VALIDATED_AWAITING_REVIEW"
                ):
                    last_check = _compact_check(result)
                    if name == "submit_stage_patch":
                        record_check_outcome(run.root, tid, result)
                if result.get("stage_status") == "VALIDATED_AWAITING_REVIEW":
                    result = promote(run, store, lease)
                    last_review = normalize_review_outcome(result)
                    record_review_outcome(run.root, tid, last_review)
                    if result.get("status") != "promoted_frozen":
                        demote_attempt_to_draft(
                            run.root,
                            session["lease"],
                            last_review=last_review,
                            clear_check_binding=True,
                            only_if_same_lease=True,
                        )
            except (KeyError, ValueError, PermissionError, OSError, TypeError, IndexError) as exc:
                result = {"error": str(exc)}
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
            atomic_json(dispatch_log, turns)
            atomic_json(log, prior_turns + turns)
            if result.get("status") == "promoted_frozen":
                if not turn_telemetry_recorded:
                    record_worker_turn_telemetry(run.root, tid, is_readonly=is_readonly_turn, lease=session["lease"])
                    turn_telemetry_recorded = True
                clear_task_attempts(run.root, [tid], expected_lease_id=lease)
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
        if not turn_telemetry_recorded:
            record_worker_turn_telemetry(run.root, tid, is_readonly=is_readonly_turn, lease=session["lease"])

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
