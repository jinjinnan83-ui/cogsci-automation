"""Unified Host Execution Engine (`snapshot()` + `apply(command)`), persistent attempt state, and frozen manifest views.

Enforces single host authority over:
1. Control state (`execution/host_state.json`): global worker turn budget and per-task resumable attempts
   bound strictly to host-minted `TaskLease`s (`DRAFT` / `CHECKED` + verified hashes).
   Never modifies `.beads/beads.db` schema; reconciles with Beads and persisted leases under `_serial_lock`.
2. Unified frozen upstream artifact manifest verification and role-scoped path views
   (worker Read Set text artifacts excluding `guards.json`, coordinator `inspect_stage_artifact`,
   and container mount directories).
3. Authoritative `snapshot()` + `apply(command, args)` loop interface for `kimi_coordinator.py`,
   allowing zero-budget host closing actions (`submit_checked_attempt`, `run_full_pipeline`,
   `finish_execution`) while refusing zero-budget worker/split/invalidation commands cleanly.
"""
from __future__ import annotations

import ast
import collections
import datetime
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from beads_host import BEADS_DB_FILENAME, BEADS_DIRNAME, COMPLETED_STATUSES, HostBeadsStore, open_host_beads
from capability_catalog import describe_dataset
from declarative_checks import validate_declarative_checks_spec
from performance_profiler import (
    DEFAULT_EQUIV_ATOL,
    DEFAULT_EQUIV_RTOL,
    PERFORMANCE_PROFILE_FILENAME,
    capture_optimization_baseline,
    evaluate_performance_bottlenecks,
    verify_stage_optimization_equivalence,
)
from prompt_assembler import validate_assembler_slice_specs
from repo_contract import (
    atomic_json,
    canonical_sha256,
    read_json,
    sha256_file,
)
from stage_review import (
    _serial_lock,
    invalidate_task_and_propagate_stale,
)
from stage_validation import (
    STAGE_DIR_RE,
    compute_task_contract_slices_hash,
    get_intermediate_stage_info,
)
from task_memory import (
    _task_memory_path,
    apply_split_inheritance_to_children,
    evaluate_task_complexity,
    has_pending_inherited_draft,
    load_task_memory,
    materialize_inherited_draft_for_task,
    prepare_split_inheritance_plan,
    record_review_outcome,
    render_task_memory_for_worker,
    summarize_task_memory_for_coordinator,
)
from task_staging import (
    ExecutorToolGateway,
    LeaseViolationError,
    TaskLease,
    _assert_no_symlink_chain,
    _has_binary_extension,
    file_map,
    is_stage_output_path,
    load_task_lease,
    normalize_stage_output_path,
)

HOST_STATE_FILENAME = "host_state.json"
LEGACY_STAGED_TURNS_FILENAME = "staged_turns.json"
STAGED_MATCH_WINDOW_LINES = 20

_PROGRESS_ACTIONS = frozenset({
    "propose_task_graph",
    "submit_checked_attempt",
    "dispatch_coder",
    "split_task",
    "invalidate_task",
    "run_full_pipeline",
    "finish_execution",
})


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _host_state_path(run_root: Path) -> Path:
    return Path(run_root).resolve() / "execution" / HOST_STATE_FILENAME


def _empty_host_state(worker_turns_used: int = 0) -> dict[str, Any]:
    return {
        "version": 1,
        "worker_turns_used": max(0, int(worker_turns_used)),
        "attempts": {},
    }


def _load_or_migrate_host_state_unlocked(run_root: Path) -> tuple[dict[str, Any], bool]:
    """Load `execution/host_state.json` or perform a one-time migration from legacy `staged_turns.json`."""
    resolved_root = Path(run_root).resolve()
    state_path = _host_state_path(resolved_root)
    if state_path.is_file():
        raw = read_json(state_path)
        if not isinstance(raw, dict):
            raise ValueError("host_state.json must be a JSON object")
        used = max(0, int(raw.get("worker_turns_used") or 0))
        attempts = raw.get("attempts")
        if not isinstance(attempts, dict):
            attempts = {}
        return {"version": 1, "worker_turns_used": used, "attempts": dict(attempts)}, False

    legacy_path = resolved_root / "execution" / LEGACY_STAGED_TURNS_FILENAME
    migrated_used = 0
    if legacy_path.is_file():
        legacy_doc = read_json(legacy_path)
        if isinstance(legacy_doc, dict):
            migrated_used = max(0, int(legacy_doc.get("used") or 0))
    return _empty_host_state(migrated_used), legacy_path.is_file()


def _save_host_state_unlocked(run_root: Path, state: Mapping[str, Any]) -> None:
    payload = {
        "version": 1,
        "worker_turns_used": max(0, int(state.get("worker_turns_used") or 0)),
        "attempts": dict(state.get("attempts") or {}),
    }
    atomic_json(_host_state_path(run_root), payload)


def get_worker_turns_used(run_root: Path) -> int:
    """Return global worker turns consumed (with one-time legacy migration under `_serial_lock`)."""
    resolved_root = Path(run_root).resolve()
    with _serial_lock(resolved_root):
        state, migrated = _load_or_migrate_host_state_unlocked(resolved_root)
        if migrated:
            _save_host_state_unlocked(resolved_root, state)
        return int(state["worker_turns_used"])


def reserve_worker_turn(run_root: Path, *, total_worker_turns: int) -> dict[str, int | bool]:
    """Atomically reserve one global worker turn under `_serial_lock` before invoking the model."""
    resolved_root = Path(run_root).resolve()
    cap = max(0, int(total_worker_turns))
    with _serial_lock(resolved_root):
        state, _ = _load_or_migrate_host_state_unlocked(resolved_root)
        used = int(state["worker_turns_used"])
        if used >= cap:
            _save_host_state_unlocked(resolved_root, state)
            return {"ok": False, "used": used, "remaining": 0}
        new_used = used + 1
        state["worker_turns_used"] = new_used
        _save_host_state_unlocked(resolved_root, state)
        return {"ok": True, "used": new_used, "remaining": max(0, cap - new_used)}


def resolve_frozen_stage_manifest(
    run_root: Path | str,
    task_ids: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Verify and resolve frozen output directories + artifact sha256 manifests for frozen stages."""
    resolved_root = Path(run_root).resolve()
    if task_ids is not None:
        target_ids = list(dict.fromkeys(str(tid).strip() for tid in task_ids if str(tid).strip()))
        if not target_ids:
            return {}
    else:
        target_ids = None

    manifest_path = resolved_root / "execution" / "freeze_manifest.json"
    if not manifest_path.is_file():
        if target_ids:
            raise ValueError(
                f"Upstream dependency {target_ids[0]!r} has no frozen record in freeze_manifest.json"
            )
        return {}

    manifest_files = (read_json(manifest_path) or {}).get("files") or {}
    if not isinstance(manifest_files, dict):
        raise ValueError("freeze_manifest.json 'files' must be an object")

    if target_ids is None:
        seen: list[str] = []
        for meta in manifest_files.values():
            if isinstance(meta, dict):
                tid = str(meta.get("task_id") or "").strip()
                if tid and tid not in seen:
                    seen.append(tid)
        target_ids = seen

    leases_dir = resolved_root / "execution" / "leases"
    manifest: dict[str, dict[str, Any]] = {}
    for tid in target_ids:
        stage_info = get_intermediate_stage_info(resolved_root, tid)
        entry_path = stage_info["entry"] if stage_info is not None else None
        frozen = manifest_files.get(entry_path) if entry_path else None
        if frozen is None or (isinstance(frozen, dict) and frozen.get("task_id") != tid):
            frozen = None
            for meta in manifest_files.values():
                if isinstance(meta, dict) and meta.get("task_id") == tid:
                    frozen = meta
                    break
        if not isinstance(frozen, dict):
            raise ValueError(f"Upstream dependency {tid!r} has no frozen record in freeze_manifest.json")

        lease_id = str(frozen.get("lease_id") or "").strip()
        if not lease_id:
            raise ValueError(f"Frozen record for stage {tid!r} lacks lease_id")
        report_path = leases_dir / f"{lease_id}.test_report.json"
        bound = frozen.get("bound_hashes") or {}
        if (
            not report_path.is_file()
            or report_path.is_symlink()
            or sha256_file(report_path) != bound.get("test_report_sha256")
        ):
            raise ValueError(f"Frozen check report changed for upstream stage {tid!r}")

        report_doc = read_json(report_path)
        execution = (report_doc or {}).get("execution") or {}
        out_rel = str(execution.get("out_dir") or "").strip()
        if not out_rel:
            raise ValueError(f"Frozen check report for stage {tid!r} lacks execution.out_dir")
        dep_out = resolved_root / out_rel
        _assert_no_symlink_chain(resolved_root, dep_out)
        if not dep_out.is_dir():
            raise ValueError(f"Frozen check output directory missing for stage {tid!r}: {out_rel}")

        expected_artifacts = dict(execution.get("out_artifacts") or {})
        live_artifacts = file_map(dep_out)
        if live_artifacts != expected_artifacts:
            raise ValueError(f"Frozen check artifacts changed for upstream stage {tid!r}")
        if "out_tree_hash" in execution and canonical_sha256(live_artifacts) != execution["out_tree_hash"]:
            raise ValueError(f"Frozen check artifact tree hash changed for upstream stage {tid!r}")

        mount_note = f"/stages/{tid}" + (" (and /fit)" if tid == "fit" else "")
        manifest[tid] = {
            "task_id": tid,
            "lease_id": lease_id,
            "out_dir": dep_out.resolve(),
            "out_dir_rel": out_rel,
            "out_artifacts": expected_artifacts,
            "stage_dir": stage_info["stage_dir"] if stage_info else "",
            "mount_path": mount_note,
        }
    return manifest


def resolve_frozen_stage_file(
    manifest: Mapping[str, Mapping[str, Any]],
    *,
    dep_id: str,
    rel_path: str,
    view: str = "worker",
) -> tuple[str, Path, str]:
    """Resolve and sha256-verify a single file inside a verified frozen stage artifact manifest."""
    if view not in {"worker", "coordinator", "sandbox"}:
        raise ValueError(f"Unsupported frozen artifact view: {view!r}")
    if dep_id not in manifest:
        raise LeaseViolationError(
            f"Frozen upstream stage {dep_id!r} is not mounted or authorized for this task"
        )
    entry = manifest[dep_id]
    clean_rel = rel_path.strip().lstrip("/")
    if not clean_rel or "\\" in clean_rel or ".." in clean_rel.split("/"):
        raise LeaseViolationError(f"Illegal stage output path: {rel_path!r}")
    if view in {"worker", "coordinator"} and Path(clean_rel).name == "guards.json":
        raise LeaseViolationError(
            f"/stages/{dep_id}/guards.json is protected and cannot be read via tool views"
        )

    out_dir = Path(entry["out_dir"])
    out_artifacts = dict(entry.get("out_artifacts") or {})
    if clean_rel not in out_artifacts:
        raise FileNotFoundError(f"Frozen stage artifact not found: /stages/{dep_id}/{clean_rel}")
    if view == "worker" and _has_binary_extension(clean_rel):
        raise ValueError(
            f"Binary artifact /stages/{dep_id}/{clean_rel} cannot be read with text tools; "
            f"load .npz via primitives.load_stage_artifact({dep_id!r}, ...)"
        )

    target = out_dir / clean_rel
    _assert_no_symlink_chain(out_dir, target)
    if not target.is_file():
        raise LeaseViolationError(
            f"Frozen stage artifact missing on disk: /stages/{dep_id}/{clean_rel}"
        )
    expected_sha = str(out_artifacts[clean_rel])
    actual_sha = sha256_file(target)
    if actual_sha != expected_sha:
        raise LeaseViolationError(
            f"Frozen stage artifact tampered on disk (/stages/{dep_id}/{clean_rel}): "
            f"expected {expected_sha[:16]}, got {actual_sha[:16]}"
        )
    return f"/stages/{dep_id}/{clean_rel}", target, expected_sha


def verify_checked_attempt_binding(
    run_root: Path | str,
    lease: TaskLease,
    attempt: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify a `CHECKED` attempt matches exact disk staging tree, check report, and check outputs."""
    resolved_root = Path(run_root).resolve()
    if str(attempt.get("status") or "") != "CHECKED":
        raise ValueError("Attempt status is not CHECKED")
    expected_staged_hash = str(attempt.get("checked_tree_hash") or "")
    expected_diff_sha = str(attempt.get("checked_diff_sha256") or "")
    expected_report_sha = str(attempt.get("checked_report_sha256") or "")
    if not expected_staged_hash or not expected_diff_sha or not expected_report_sha:
        raise ValueError("CHECKED attempt lacks required binding hashes")

    live_staged_map = file_map(lease.staging_dir)
    if canonical_sha256(live_staged_map) != expected_staged_hash:
        raise ValueError("Staging files changed after last stage_run_check")

    leases_dir = resolved_root / "execution" / "leases"
    report_artifact = str(attempt.get("checked_report_artifact") or f"{lease.lease_id}.check_report.json")
    if Path(report_artifact).name != report_artifact:
        raise ValueError(f"Invalid check report artifact name: {report_artifact!r}")
    report_path = leases_dir / report_artifact
    if not report_path.is_file() or report_path.is_symlink():
        raise ValueError(f"Check report artifact missing: {report_artifact}")
    if sha256_file(report_path) != expected_report_sha:
        raise ValueError("Check report sha256 mismatch against host_state binding")

    report_doc = read_json(report_path)
    if (
        report_doc.get("lease_id") != lease.lease_id
        or report_doc.get("task_id") != lease.task_id
        or report_doc.get("base_tree_hash") != lease.base_tree_hash
        or report_doc.get("staged_tree_hash") != expected_staged_hash
        or report_doc.get("diff_sha256") != expected_diff_sha
        or report_doc.get("contract_hash") != lease.contract_hash
    ):
        raise ValueError("Check report metadata no longer binds to current TaskLease")

    _, live_slices_hash = compute_task_contract_slices_hash(
        resolved_root, lease.task_id, lease.contract_hashes
    )
    if live_slices_hash != report_doc.get("contract_slices_sha256"):
        raise ValueError("Task contract slices changed after stage_run_check")

    execution = report_doc.get("execution") or {}
    out_rel = str(execution.get("out_dir") or "")
    if not out_rel:
        raise ValueError("Check report lacks execution.out_dir")
    out_dir = resolved_root / out_rel
    _assert_no_symlink_chain(resolved_root, out_dir)
    if not out_dir.is_dir():
        raise ValueError("Check output directory missing on disk")
    live_out_map = file_map(out_dir)
    if (
        live_out_map != execution.get("out_artifacts")
        or canonical_sha256(live_out_map) != execution.get("out_tree_hash")
    ):
        raise ValueError("Check output artifacts diverged from check report")

    return {
        "report_path": report_path,
        "report_doc": report_doc,
        "staged_map": live_staged_map,
    }


def _reconcile_attempt_record(
    resolved_root: Path,
    tid: str,
    raw_att: Any,
    issue: Mapping[str, Any] | None,
    *,
    pending_promotion_tasks: set[str],
    frozen_cache: dict[str, bool],
) -> tuple[dict[str, Any] | None, bool, bool]:
    """Validate one persisted attempt against Beads, persisted `TaskLease`, and upstream freeze state.

    Returns `(updated_attempt_or_none, preserved_for_recovery, mutated)`.
    """
    if not isinstance(raw_att, dict) or issue is None:
        return None, False, True
    task_status = str(issue.get("status") or "")
    if task_status == "frozen":
        return None, False, True
    if tid in pending_promotion_tasks:
        return dict(raw_att), True, False

    lease_id = str(raw_att.get("lease_id") or "").strip()
    if not lease_id:
        return None, False, True
    try:
        lease = load_task_lease(resolved_root, lease_id, actor="host")
    except (LeaseViolationError, FileNotFoundError, ValueError, OSError):
        return None, False, True
    if lease.task_id != tid:
        return None, False, True

    deps = [str(d).strip() for d in (issue.get("depends_on") or []) if str(d).strip()]
    if deps:
        try:
            resolve_frozen_stage_manifest(resolved_root, deps)
        except (ValueError, LeaseViolationError, FileNotFoundError, OSError):
            return None, False, True

    att = dict(raw_att)
    mutated = False
    try:
        live_staged_hash = canonical_sha256(file_map(lease.staging_dir))
    except (ValueError, OSError, LeaseViolationError):
        return None, False, True
    if att.get("staged_tree_hash") != live_staged_hash:
        att["staged_tree_hash"] = live_staged_hash
        mutated = True

    if att.get("status") == "CHECKED":
        try:
            verify_checked_attempt_binding(resolved_root, lease, att)
        except (ValueError, OSError, LeaseViolationError):
            att["status"] = "DRAFT"
            for key in (
                "checked_tree_hash",
                "checked_diff_sha256",
                "checked_report_sha256",
                "checked_report_artifact",
                "checked_out_dir",
            ):
                att.pop(key, None)
            att["updated_at"] = _utc_now_iso()
            mutated = True
    elif att.get("status") != "DRAFT":
        att["status"] = "DRAFT"
        mutated = True

    return att, True, mutated


def reconcile_host_state_unlocked(
    run_root: Path | str,
    store: HostBeadsStore,
    *,
    pending_promotion_tasks: Sequence[str] | set[str] = (),
) -> dict[str, Any]:
    """Reconcile `host_state.json` against Beads and persisted leases while holding `_serial_lock`."""
    resolved_root = Path(run_root).resolve()
    state, migrated = _load_or_migrate_host_state_unlocked(resolved_root)
    issues = {t["id"]: t for t in store.read_only_view().list_tasks()}
    pending_set = set(pending_promotion_tasks)

    new_attempts: dict[str, dict[str, Any]] = {}
    preserved_leases: dict[str, str] = {}
    mutated = migrated
    frozen_cache: dict[str, bool] = {}

    for tid, raw_att in list((state.get("attempts") or {}).items()):
        updated, keep_lease, rec_mutated = _reconcile_attempt_record(
            resolved_root,
            tid,
            raw_att,
            issues.get(tid),
            pending_promotion_tasks=pending_set,
            frozen_cache=frozen_cache,
        )
        if rec_mutated:
            mutated = True
        if updated is not None:
            new_attempts[tid] = updated
            if keep_lease:
                preserved_leases[tid] = updated["lease_id"]

    if new_attempts != (state.get("attempts") or {}):
        mutated = True
    state["attempts"] = new_attempts
    if mutated:
        _save_host_state_unlocked(resolved_root, state)
    return {"state": state, "preserved_leases": preserved_leases}


def register_active_attempt(
    run_root: Path | str,
    lease: TaskLease,
    *,
    preserve_checked_if_same_lease: bool = True,
) -> dict[str, Any]:
    """Ensure `host_state.json` records `lease` as the active attempt for `lease.task_id`."""
    resolved_root = Path(run_root).resolve()
    with _serial_lock(resolved_root):
        lease.verify_integrity()
        state, _ = _load_or_migrate_host_state_unlocked(resolved_root)
        attempts = state["attempts"]
        existing = attempts.get(lease.task_id)
        if (
            preserve_checked_if_same_lease
            and isinstance(existing, dict)
            and existing.get("lease_id") == lease.lease_id
            and existing.get("status") == "CHECKED"
        ):
            try:
                verify_checked_attempt_binding(resolved_root, lease, existing)
                _save_host_state_unlocked(resolved_root, state)
                return dict(existing)
            except (ValueError, OSError, LeaseViolationError):
                pass

        staged_hash = canonical_sha256(file_map(lease.staging_dir))
        same_prev = isinstance(existing, dict) and existing.get("lease_id") == lease.lease_id
        prev_check = existing.get("last_check") if same_prev else None
        prev_review = existing.get("last_review") if same_prev else None
        prev_edits = list(existing.get("recent_edits") or []) if same_prev else []
        record = {
            "task_id": lease.task_id,
            "lease_id": lease.lease_id,
            "staging_dir": str(lease.staging_dir),
            "base_tree_hash": lease.base_tree_hash,
            "contract_hash": lease.contract_hash,
            "status": "DRAFT",
            "staged_tree_hash": staged_hash,
            "last_check": prev_check,
            "last_review": prev_review,
            "recent_edits": prev_edits,
            "updated_at": _utc_now_iso(),
        }
        attempts[lease.task_id] = record
        _save_host_state_unlocked(resolved_root, state)
        return dict(record)


def normalize_review_outcome(result: Mapping[str, Any]) -> dict[str, Any]:
    """Extract unified, non-empty review status, issues list, summary, and bound hashes."""
    raw_issues = result.get("issues")
    issues: list[str] = []
    if isinstance(raw_issues, Sequence) and not isinstance(raw_issues, (str, bytes)):
        for item in raw_issues:
            text = (
                json.dumps(item, ensure_ascii=False)
                if isinstance(item, (dict, list))
                else str(item).strip()
            )
            if text:
                issues.append(text)
    elif isinstance(raw_issues, str) and raw_issues.strip():
        issues.append(raw_issues.strip())

    raw_summary = (
        result.get("summary")
        or result.get("failure_summary")
        or result.get("detail")
        or ("; ".join(issues) if issues else "")
    )
    summary = str(raw_summary or "").strip()[:2400]
    if not issues and summary:
        if "REVISE:" in summary:
            tail = summary.split("REVISE:", 1)[1].strip()
            if tail:
                issues.append(tail)
    out: dict[str, Any] = {
        "ok": bool(result.get("ok")),
        "status": result.get("status"),
        "error_code": result.get("error_code"),
        "summary": summary,
        "issues": issues,
    }
    if isinstance(result.get("bound_hashes"), Mapping):
        out["bound_hashes"] = dict(result["bound_hashes"])
    return out


def demote_attempt_to_draft_unlocked(
    run_root: Path | str,
    lease: TaskLease,
    *,
    last_check: Mapping[str, Any] | None = None,
    last_review: Mapping[str, Any] | None = None,
    recent_edit: Mapping[str, Any] | None = None,
    clear_check_binding: bool = True,
    only_if_same_lease: bool = True,
) -> dict[str, Any] | None:
    """Demote an active attempt to `DRAFT` (caller MUST already hold `_serial_lock`)."""
    resolved_root = Path(run_root).resolve()
    lease.verify_integrity()
    state, _ = _load_or_migrate_host_state_unlocked(resolved_root)
    attempts = state["attempts"]
    existing = attempts.get(lease.task_id)
    if not isinstance(existing, dict) or existing.get("lease_id") != lease.lease_id:
        if only_if_same_lease:
            return None
        staged_hash = canonical_sha256(file_map(lease.staging_dir))
        existing = {
            "task_id": lease.task_id,
            "lease_id": lease.lease_id,
            "staging_dir": str(lease.staging_dir),
            "base_tree_hash": lease.base_tree_hash,
            "contract_hash": lease.contract_hash,
        }
    else:
        existing = dict(existing)
        staged_hash = canonical_sha256(file_map(lease.staging_dir))

    existing["status"] = "DRAFT"
    existing["staged_tree_hash"] = staged_hash
    existing["updated_at"] = _utc_now_iso()
    if clear_check_binding:
        for key in (
            "checked_tree_hash",
            "checked_diff_sha256",
            "checked_report_sha256",
            "checked_report_artifact",
            "checked_out_dir",
        ):
            existing.pop(key, None)
    if last_check is not None:
        existing["last_check"] = dict(last_check)
    if last_review is not None:
        existing["last_review"] = dict(last_review)
    if isinstance(recent_edit, Mapping) and recent_edit.get("file"):
        edits = [
            e for e in (existing.get("recent_edits") or [])
            if isinstance(e, Mapping) and e.get("file") != recent_edit.get("file")
        ]
        edits.append({
            "file": str(recent_edit.get("file")),
            "file_sha256": str(recent_edit.get("file_sha256") or ""),
            "line_ranges": list(recent_edit.get("line_ranges") or [])[:6],
            "symbols": list(recent_edit.get("symbols") or [])[:10],
        })
        existing["recent_edits"] = edits[-6:]
    attempts[lease.task_id] = existing
    _save_host_state_unlocked(resolved_root, state)
    return dict(existing)


def demote_attempt_to_draft(
    run_root: Path | str,
    lease: TaskLease,
    *,
    last_check: Mapping[str, Any] | None = None,
    last_review: Mapping[str, Any] | None = None,
    recent_edit: Mapping[str, Any] | None = None,
    clear_check_binding: bool = True,
    only_if_same_lease: bool = True,
) -> dict[str, Any] | None:
    """Demote an active attempt to `DRAFT` under `_serial_lock` (e.g. on check fail or review reject)."""
    resolved_root = Path(run_root).resolve()
    with _serial_lock(resolved_root):
        return demote_attempt_to_draft_unlocked(
            resolved_root,
            lease,
            last_check=last_check,
            last_review=last_review,
            recent_edit=recent_edit,
            clear_check_binding=clear_check_binding,
            only_if_same_lease=only_if_same_lease,
        )


def record_attempt_checked_unlocked(
    run_root: Path | str,
    lease: TaskLease,
    check_result: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Bind a `CHECKED` attempt strictly to `check_report` + hashes (caller MUST hold `_serial_lock`).

    If `attempts[lease.task_id]` is missing or already belongs to a different `lease_id`,
    ignores the stale check result and returns `None` without modifying `host_state.json`.
    """
    resolved_root = Path(run_root).resolve()
    lease.verify_integrity()
    state, _ = _load_or_migrate_host_state_unlocked(resolved_root)
    attempts = state["attempts"]
    prev = attempts.get(lease.task_id)
    if not isinstance(prev, dict) or prev.get("lease_id") != lease.lease_id:
        return None
    prev_review = prev.get("last_review")
    prev_edits = list(prev.get("recent_edits") or [])

    candidate_att = {
        "task_id": lease.task_id,
        "lease_id": lease.lease_id,
        "staging_dir": str(lease.staging_dir),
        "base_tree_hash": lease.base_tree_hash,
        "contract_hash": lease.contract_hash,
        "status": "CHECKED",
        "staged_tree_hash": str(check_result.get("staged_tree_hash") or ""),
        "checked_tree_hash": str(check_result.get("staged_tree_hash") or ""),
        "checked_diff_sha256": str(check_result.get("diff_sha256") or ""),
        "checked_report_sha256": str(check_result.get("check_report_sha256") or ""),
        "checked_report_artifact": str(
            check_result.get("check_report_artifact") or f"{lease.lease_id}.check_report.json"
        ),
        "checked_out_dir": str(check_result.get("out_dir") or ""),
        "last_check": {
            "stage_status": check_result.get("stage_status"),
            "out_artifacts": check_result.get("out_artifacts"),
            "ready_for_full": check_result.get("ready_for_full"),
            "tail": str(check_result.get("tail") or "")[-600:],
        },
        "last_review": prev_review,
        "recent_edits": prev_edits,
        "updated_at": _utc_now_iso(),
    }
    verify_checked_attempt_binding(resolved_root, lease, candidate_att)
    attempts[lease.task_id] = candidate_att
    _save_host_state_unlocked(resolved_root, state)
    return dict(candidate_att)


def record_attempt_checked(
    run_root: Path | str,
    lease: TaskLease,
    check_result: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Bind a `CHECKED` attempt strictly to `check_report` + `staged_tree_hash` + `diff_sha256`."""
    resolved_root = Path(run_root).resolve()
    with _serial_lock(resolved_root):
        return record_attempt_checked_unlocked(resolved_root, lease, check_result)


def find_superseding_lease_unlocked(
    run_root: Path | str,
    task_id: str,
    lease_id: str,
) -> str | None:
    """Return active attempt lease_id if `host_state.json` exists and points to a different lease (caller holds `_serial_lock`)."""
    resolved_root = Path(run_root).resolve()
    if not _host_state_path(resolved_root).is_file():
        return None
    state, _ = _load_or_migrate_host_state_unlocked(resolved_root)
    active = (state.get("attempts") or {}).get(task_id)
    if isinstance(active, dict):
        active_lid = str(active.get("lease_id") or "").strip()
        if active_lid and active_lid != lease_id:
            return active_lid
    return None


def clear_task_attempts(
    run_root: Path | str,
    task_ids: Sequence[str],
    *,
    mark_leases_stale: bool = False,
    stale_reason: str = "attempt_cleared",
    expected_lease_id: str | None = None,
) -> bool:
    """Remove persisted attempts for `task_ids` (optionally gated on `expected_lease_id`)."""
    resolved_root = Path(run_root).resolve()
    tids = [str(t).strip() for t in task_ids if str(t).strip()]
    if not tids:
        return False
    expected = str(expected_lease_id).strip() if expected_lease_id is not None else None
    with _serial_lock(resolved_root):
        state, _ = _load_or_migrate_host_state_unlocked(resolved_root)
        attempts = state["attempts"]
        leases_dir = resolved_root / "execution" / "leases"
        now_iso = _utc_now_iso()
        changed = False
        for tid in tids:
            existing = attempts.get(tid)
            if existing is None:
                continue
            if expected is not None and (
                not isinstance(existing, dict) or existing.get("lease_id") != expected
            ):
                continue
            att = attempts.pop(tid)
            changed = True
            if mark_leases_stale:
                lid = str(att.get("lease_id") or "").strip()
                lpath = leases_dir / f"{lid}.json" if lid else None
                if lpath is not None and lpath.is_file() and not lpath.is_symlink():
                    doc = read_json(lpath)
                    if isinstance(doc, dict) and not doc.get("stale"):
                        doc["stale"] = True
                        doc["stale_reason"] = stale_reason
                        doc["stale_at"] = now_iso
                        atomic_json(lpath, doc)
        if changed:
            _save_host_state_unlocked(resolved_root, state)
        return changed


def _python_symbol_outline(raw_text: str, *, max_symbols: int = 24) -> list[str]:
    """Extract bounded top-level Python class/function definitions with 1-based line spans."""
    try:
        tree = ast.parse(raw_text)
    except SyntaxError:
        return []
    outline: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s_ln = int(getattr(node, "lineno", 1))
            e_ln = int(getattr(node, "end_lineno", s_ln) or s_ln)
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            outline.append(f"{kind} {node.name} L{s_ln}-{e_ln}")
            if len(outline) >= max_symbols:
                break
    return outline


def build_attempt_resume_context(lease: TaskLease, attempt: Mapping[str, Any]) -> str:
    """Summarize existing staged files, hash-bound symbol outlines, recent edits, and check/review feedback."""
    staged_map = file_map(lease.staging_dir)
    base_map = dict(lease.base_file_map)
    added = sorted(p for p in staged_map if p not in base_map)
    modified = sorted(p for p in staged_map if p in base_map and staged_map[p] != base_map[p])

    file_notes: list[str] = []
    for rel in added + modified:
        fpath = lease.staging_dir / rel
        tag = "added" if rel in added else "modified"
        fhash = staged_map.get(rel, "")[:12]
        try:
            raw = fpath.read_text(encoding="utf-8", errors="replace")
            n_lines = len(raw.splitlines())
            n_bytes = len(raw.encode("utf-8"))
            line_desc = f"- {rel} ({tag}, {n_lines} lines, {n_bytes} bytes, sha256={fhash})"
            if rel.endswith(".py"):
                symbols = _python_symbol_outline(raw)
                if symbols:
                    line_desc += "\n  symbols: " + ", ".join(symbols)
            file_notes.append(line_desc)
        except OSError:
            file_notes.append(f"- {rel} ({tag}, sha256={fhash})")

    lines = [
        f"RESUMING EXISTING STAGING DRAFT (lease_id={lease.lease_id}, status={attempt.get('status', 'DRAFT')}).",
        "Your previous staged files are ALREADY on disk in staging. Do NOT re-read large files sequentially "
        "from line 1; use the symbol line ranges below for targeted `read_file(path, start_line, end_line)` "
        "and `stage_edit_blocks` instead of restarting from scratch.",
    ]
    if file_notes:
        lines.append("Modified/added files currently in staging:")
        lines.extend(file_notes)
    else:
        lines.append("No modified/added files are currently in staging yet.")

    raw_edits = attempt.get("recent_edits")
    valid_edits: list[str] = []
    if isinstance(raw_edits, list):
        for entry in raw_edits:
            if not isinstance(entry, Mapping):
                continue
            rel = str(entry.get("file") or "")
            ehash = str(entry.get("file_sha256") or "")
            if not rel or not ehash or staged_map.get(rel) != ehash:
                continue
            ranges = ",".join(f"L{r[0]}-{r[1]}" for r in (entry.get("line_ranges") or []) if isinstance(r, list) and len(r) == 2)
            syms = ", ".join(str(s) for s in (entry.get("symbols") or [])[:5])
            valid_edits.append(f"- {rel} [{ehash[:12]}] {ranges}" + (f" ({syms})" if syms else ""))
    if valid_edits:
        lines.append("Recent edits matching current file hashes:")
        lines.extend(valid_edits[-4:])

    last_check = attempt.get("last_check")
    if isinstance(last_check, Mapping) and last_check:
        locs = last_check.get("error_locations") or []
        loc_note = (
            "Error locations: " + "; ".join(
                f"{it.get('file')}:L{it.get('line')}" + (f" ({it.get('func')})" if it.get("func") else "")
                for it in locs[:6] if isinstance(it, Mapping)
            )
            if isinstance(locs, list) and locs
            else ""
        )
        compact_check = {
            "stage_status": last_check.get("stage_status"),
            "error_code": last_check.get("error_code"),
            "failure_summary": str(last_check.get("failure_summary") or "")[:900],
            "out_artifacts": last_check.get("out_artifacts"),
        }
        lines.append("Last check result: " + json.dumps(compact_check, ensure_ascii=False)[:1100])
        if loc_note:
            lines.append(loc_note)
        tail = str(last_check.get("tail") or "").strip()
        if tail and compact_check["stage_status"] != "CHECK_PASSED":
            lines.append("Last check tail: " + tail[-500:])

    last_review = attempt.get("last_review")
    if isinstance(last_review, Mapping) and last_review:
        lines.append(
            f"Pending review feedback (status={last_review.get('status')}, error_code={last_review.get('error_code')}):"
        )
        issues = last_review.get("issues")
        if isinstance(issues, list) and issues:
            budget = 2400
            for idx, item in enumerate(issues, start=1):
                entry_line = f"  {idx}. {str(item).strip()}"
                if budget - len(entry_line) < 0 and idx > 1:
                    lines.append("  ... [remaining review issues truncated]")
                    break
                lines.append(entry_line[:max(200, budget)])
                budget -= len(entry_line)
        else:
            summary = str(last_review.get("summary") or "").strip()
            if summary:
                lines.append("  Summary: " + summary[:2400])
    mem_block = render_task_memory_for_worker(lease.run_root, lease.task_id, lease=lease)
    if mem_block:
        lines.append(mem_block)
    return "\n".join(lines)


def _default_contract_slices(run_root: Path, plan: Mapping[str, Any]) -> list[dict[str, str]]:
    """Derive compact `repo_contract` table schema slices for declared asset tables when available."""
    rc_path = Path(run_root) / "repo_contract.locked.json"
    if not rc_path.is_file() or rc_path.is_symlink():
        return []
    try:
        rc_doc = read_json(rc_path)
    except (ValueError, OSError):
        return []
    assets_obj = rc_doc.get("assets")
    if not isinstance(assets_obj, Mapping):
        return []
    data_access = plan.get("data_access") if isinstance(plan.get("data_access"), Mapping) else {}
    slices: list[dict[str, str]] = []
    added_analysis_unit = False
    for asset_name in sorted(assets_obj):
        if data_access and not data_access.get(asset_name):
            continue
        asset_data = assets_obj.get(asset_name)
        if not isinstance(asset_data, Mapping):
            continue
        tables = asset_data.get("tables")
        if not isinstance(tables, Mapping):
            continue
        for rel_path in sorted(tables):
            low = rel_path.lower()
            include = False
            if "noise_ceiling_summary" in low or "task-images_metadata" in low or "metadata" in low:
                include = True
            elif "analysis_units/" in low and not added_analysis_unit:
                include = True
                added_analysis_unit = True
            if not include:
                continue
            payload = tables[rel_path]
            try:
                if len(json.dumps(payload, ensure_ascii=False)) > 12_000:
                    continue
            except (TypeError, ValueError):
                continue
            slices.append({"source": "repo_contract", "selector": f"table:{asset_name}/{rel_path}"})
    return slices


def _normalize_single_stage_task(raw: dict, plan: dict, *, run_root: Path) -> dict:
    from beads_host import TASK_ID_RE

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
    if "produces" in raw and raw.get("produces") is not None:
        from beads_host import _produces_ids

        task["produces"] = _produces_ids(raw.get("produces"), f"Task {tid!r} produces")

    if kind == "fit_artifacts":
        if raw.get("claims") or raw.get("checks"):
            raise ValueError(f"Intermediate stage {tid!r} must have empty claims=[] and checks=[]")
        stage_dir = "fit"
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
    elif kind == "artifact_stage":
        if raw.get("claims"):
            raise ValueError(f"Intermediate stage {tid!r} must have empty claims=[]")
        raw_dir = raw.get("stage_dir")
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
        raw_stage_checks = raw.get("checks") or []
        if not isinstance(raw_stage_checks, list) or not all(
            isinstance(c, str) and c.strip() for c in raw_stage_checks
        ):
            raise ValueError(f"Intermediate stage {tid!r} checks must be a list of check ID strings")
        stage_checks = [c.strip() for c in raw_stage_checks]
        if len(set(stage_checks)) != len(stage_checks):
            raise ValueError(f"Intermediate stage {tid!r} contains duplicate checks: {stage_checks}")
        task["stage_dir"] = stage_dir
        task["claims"] = []
        task["checks"] = stage_checks
    else:
        if "reproduce.sh" not in owned:
            raise ValueError(f"final_pipeline task {tid!r} owned_files must include 'reproduce.sh'")
        bad_paths = [p for p in owned if p.startswith(("stages/", "fit/")) or p.startswith("/") or ".." in p.split("/")]
        if bad_paths:
            raise ValueError(f"final_pipeline task {tid!r} cannot own intermediate stage paths: {bad_paths}")
        claims = list(raw["claims"]) if "claims" in raw and raw["claims"] is not None else list(all_claims)
        checks_omitted = "checks" not in raw or raw["checks"] is None
        checks = list(raw["checks"]) if not checks_omitted else list(all_checks)
        task["claims"] = claims
        task["checks"] = checks
        if checks_omitted:
            task["_checks_omitted"] = True

    slices = [{"source": "plan", "selector": "claim:" + c["id"]} for c in plan["claims"]]
    seen_slices = {(s["source"], s["selector"]) for s in slices}
    for default_slice in _default_contract_slices(run_root, plan):
        key = (default_slice["source"], default_slice["selector"])
        if key not in seen_slices:
            seen_slices.add(key)
            slices.append(default_slice)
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


def _finalize_omitted_final_checks(tasks: list[dict[str, Any]], plan: Mapping[str, Any]) -> None:
    """Assign uncovered `plan.checks` to a `final_pipeline` task only when `checks` was omitted."""
    assigned_explicit: set[str] = set()
    for t in tasks:
        if not t.get("_checks_omitted"):
            assigned_explicit.update(t.get("checks") or [])
    all_checks = [str(c) for c in (plan.get("checks") or [])]
    for t in tasks:
        if t.pop("_checks_omitted", False):
            t["checks"] = [c for c in all_checks if c not in assigned_explicit]


def validate_pipeline_dag_topology(plan: dict, tasks: Sequence[dict]) -> dict:
    """Validate pure multi-stage artifact pipeline invariants on the complete active DAG."""
    from beads_host import validate_plan_coverage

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

    produced_owners: dict[str, str] = {}
    for t in tasks:
        for art_id in t.get("produces") or []:
            prev = produced_owners.get(art_id)
            if prev is not None and prev != t["id"]:
                raise ValueError(
                    f"Tasks {prev!r} and {t['id']!r} both claim produces artifact_id {art_id!r}"
                )
            produced_owners[art_id] = t["id"]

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


class HostExecutionEngine:
    """Single authoritative host controller backing `kimi_coordinator.py` via `snapshot()` and `apply()`."""

    def __init__(
        self,
        run,
        store: HostBeadsStore,
        plan: dict,
        ledger: dict,
        *,
        active_repair_note: str = "",
        implement_task_fn: Callable[..., dict] | None = None,
        verify_final_invariants_fn: Callable[..., None] | None = None,
        append_milestone_fn: Callable[[dict, str, dict], None] | None = None,
        save_ledger_fn: Callable[[dict], None] | None = None,
    ) -> None:
        self.run = run
        self.store = store
        self.plan = plan
        self.ledger = ledger
        self.active_repair_note = str(active_repair_note or "").strip()
        self.done_path = run.root / "execution.done.json"

        self._implement_task_fn = implement_task_fn
        self._verify_final_invariants_fn = verify_final_invariants_fn
        self._append_milestone_fn = append_milestone_fn
        self._save_ledger_fn = save_ledger_fn

    def _emit_milestone(self, kind: str, detail: dict) -> None:
        if self._append_milestone_fn is not None:
            self._append_milestone_fn(self.ledger, kind, detail)
            return
        self.ledger["milestones"].append({"time": _utc_now_iso(), "kind": kind, **detail})
        atomic_json(self.run.work / "coordinator_ledger.json", self.ledger)

    def _save_ledger(self) -> None:
        if self._save_ledger_fn is not None:
            self._save_ledger_fn(self.ledger)
            return
        atomic_json(self.run.work / "coordinator_ledger.json", self.ledger)

    def _frozen_inventory(self, issues: Sequence[dict]) -> dict[str, dict]:
        from staged_execution import preview_stage_artifacts

        manifest = resolve_frozen_stage_manifest(self.run.root)
        inv: dict[str, dict] = {}
        for issue in issues:
            if issue.get("status") != "frozen":
                continue
            tid = issue["id"]
            entry = manifest.get(tid)
            if not entry:
                continue
            previews = preview_stage_artifacts(
                entry["out_dir"], entry["out_artifacts"], max_previews=3
            )
            for item in previews.values():
                if "preview" in item and len(item["preview"]) > 240:
                    item["preview"] = item["preview"][:240] + "..."
            inv[tid] = {
                "mount_path": entry["mount_path"],
                "out_artifacts": sorted(entry["out_artifacts"].keys()),
                "previews": previews,
            }
        return inv

    def _compute_snapshot(self, *, coord_turns_used: int, coord_turns_max: int) -> tuple[dict[str, Any], dict[str, Any]]:
        with _serial_lock(self.run.root):
            rec = reconcile_host_state_unlocked(self.run.root, self.store)
        host_state = rec["state"]
        attempts = dict(host_state.get("attempts") or {})

        view = self.store.read_only_view()
        issues = view.list_tasks()
        ready_ids = sorted(t["id"] for t in view.ready_tasks())
        ready_set = set(ready_ids)
        status_by_id = {t["id"]: t["status"] for t in issues}
        dispatchable_ids = sorted(
            t["id"]
            for t in issues
            if t["status"] in {"open", "stale", "blocked"}
            and all(status_by_id.get(dep) in COMPLETED_STATUSES for dep in (t.get("depends_on") or []))
        )
        active_draft_ids = sorted(
            tid
            for tid in dispatchable_ids
            if isinstance(attempts.get(tid), dict)
            and attempts[tid].get("status") == "DRAFT"
            and status_by_id.get(tid) != "blocked"
        )
        frozen_inv = self._frozen_inventory(issues)

        worker_used = int(host_state.get("worker_turns_used") or 0)
        worker_total = max(0, int(self.run.args.turns))
        worker_remaining = max(0, worker_total - worker_used)
        configured_per_dispatch = max(1, int(getattr(self.run, "worker_turns", 12)))
        worker_per_dispatch = min(configured_per_dispatch, worker_remaining)

        manifest_path = self.run.work / "freeze_manifest.json"
        manifest_files = read_json(manifest_path).get("files", {}) if manifest_path.is_file() else {}
        code = file_map(self.run.code)
        candidate_matches = bool(manifest_files) and code == {p: m["sha256"] for p, m in manifest_files.items()}
        done_current = bool(
            self.done_path.is_file()
            and candidate_matches
            and read_json(self.done_path).get("code") == code
        )
        all_frozen = bool(issues) and all(i["status"] == "frozen" for i in issues)

        dag_view: list[dict[str, Any]] = []
        submittable_ids: list[str] = []
        complexity_alerts: list[dict[str, Any]] = []
        for issue in issues:
            tid = issue["id"]
            meta = issue.get("metadata") or {}
            att = attempts.get(tid)
            att_view = None
            att_status = None
            if isinstance(att, dict):
                att_status = att.get("status")
                if tid in ready_set and att_status == "CHECKED":
                    submittable_ids.append(tid)
                att_view = {
                    "lease_id": att.get("lease_id"),
                    "status": att_status,
                    "last_check": att.get("last_check"),
                    "last_review": att.get("last_review"),
                }
            mem_file = _task_memory_path(self.run.root, tid)
            mem_doc = load_task_memory(self.run.root, tid) if (mem_file.is_file() or mem_file.is_symlink()) else {}
            mem_summary = summarize_task_memory_for_coordinator(self.run.root, tid) if mem_doc else None
            complexity = evaluate_task_complexity(
                mem_doc,
                task_status=issue["status"],
                attempt_status=att_status,
                global_worker_turns_total=worker_total,
            )
            if complexity["reevaluation_required"]:
                complexity_alerts.append({
                    "task_id": tid,
                    "status": issue["status"],
                    "attempt_status": att_status,
                    "triggers": complexity["triggers"],
                    "recommended_actions": complexity["recommended_actions"],
                    "advisory_message": complexity["advisory_message"],
                })
            dag_view.append({
                "id": tid,
                "kind": meta.get("kind") or ("final_pipeline" if meta.get("claims") else "artifact_stage"),
                "stage_dir": meta.get("stage_dir"),
                "title": issue["title"],
                "status": issue["status"],
                "ready": tid in ready_set,
                "depends_on": list(issue.get("depends_on") or []),
                "owned_files": list(meta.get("owned_files") or []),
                "produces": list(meta.get("produces") or []),
                "attempt": att_view,
                "frozen_artifacts": frozen_inv.get(tid),
                "memory_summary": mem_summary,
                "complexity": complexity,
            })

        allowed_actions: list[str] = []
        if not issues:
            if worker_remaining > 0:
                allowed_actions.append("propose_task_graph")
        else:
            if submittable_ids:
                allowed_actions.append("submit_checked_attempt")
            if dispatchable_ids and worker_remaining > 0:
                allowed_actions.append("dispatch_coder")
            if any(i["status"] != "frozen" for i in issues) and worker_remaining > 0:
                allowed_actions.append("split_task")
            if any(i["status"] == "frozen" for i in issues) and worker_remaining > 0:
                allowed_actions.append("invalidate_task")
            if all_frozen and not self.active_repair_note and not done_current:
                allowed_actions.append("run_full_pipeline")
            if all_frozen and done_current and not self.active_repair_note:
                allowed_actions.append("finish_execution")

        progress_actions = [a for a in allowed_actions if a in _PROGRESS_ACTIONS]
        terminal = (worker_remaining == 0) and (not progress_actions)
        terminal_reason = (
            f"Worker turn budget exhausted ({worker_used}/{worker_total}) with no submittable CHECKED "
            "attempt or remaining host closing action."
            if terminal
            else ""
        )
        if not terminal:
            if frozen_inv or any(i["status"] == "frozen" for i in issues) or bool(attempts):
                allowed_actions.append("inspect_stage_artifact")
            allowed_actions.append("compact_history")

        from experiment_plan import effective_response_source, get_plan_version

        ds_cap = describe_dataset(self.run.root, assets=getattr(self.run, "assets", None), plan=self.plan)
        decl_specs = validate_declarative_checks_spec(self.plan) if self.plan.get("declarative_checks") else []
        dataset_capabilities = {
            "modalities": ds_cap["modalities"],
            "datasets": {
                k: {
                    "adapter": v.get("adapter"),
                    "adapters": v.get("adapters") or ([v.get("adapter")] if v.get("adapter") else []),
                    "modality": v.get("modality"),
                    "modalities": v.get("modalities") or ([v.get("modality")] if v.get("modality") else []),
                    "tables": sorted((v.get("tables") or {}).keys())[:12],
                    "arrays": sorted((v.get("arrays") or {}).keys())[:12],
                    "units": v.get("units"),
                }
                for k, v in (ds_cap.get("datasets") or {}).items()
            },
            "resources": [
                {
                    rk: r[rk]
                    for rk in ("id", "asset", "path", "kind", "format", "modality", "columns", "shape", "axes", "unit", "reader_status")
                    if rk in r
                }
                for r in (ds_cap.get("resources") or [])[:20]
            ],
            "relations": (ds_cap.get("relations") or [])[:12],
            "unsupported_resources": ds_cap.get("unsupported_resources") or [],
            "declarative_checks": [
                {"id": s["id"], "rule": s["rule"], "stage": s["stage"], "artifact_id": s.get("artifact_id")}
                for s in decl_specs
            ],
        }

        perf_path = self.run.root / "execution" / PERFORMANCE_PROFILE_FILENAME
        perf_summary = (
            evaluate_performance_bottlenecks(self.run.root)
            if perf_path.is_file()
            else {
                "total_wall_seconds": 0.0,
                "task_count": 0,
                "bottleneck_count": 0,
                "bottlenecks": [],
                "tasks": {},
            }
        )

        plan_ver = get_plan_version(self.plan)
        snap = {
            "locked_plan_summary": {
                "plan_version": plan_ver,
                "response_source": effective_response_source(self.plan),
                "protocol": self.plan.get("protocol"),
                "rois": self.plan.get("rois", []),
                **({"experimental_units": self.plan.get("experimental_units")} if plan_ver == 2 else {}),
                **({"design": self.plan.get("design")} if plan_ver == 2 else {}),
                **({"execution_policy": self.plan.get("execution_policy")} if self.plan.get("execution_policy") else {}),
                **({"result_specs": self.plan.get("result_specs")} if self.plan.get("result_specs") else {}),
                "claims": [
                    {
                        "id": c["id"],
                        "primary_metric": c.get("primary_metric"),
                        "control_metrics": c.get("control_metrics", []),
                        **({"requires": c.get("requires", [])} if c.get("requires") else {}),
                        "prediction": str(c.get("prediction") or "")[:240],
                    }
                    for c in self.plan["claims"]
                ],
                "checks": self.plan.get("checks", []),
                "statistics": self.plan.get("statistics", []),
                "require_figures": self.plan.get("require_figures", False),
                "data_access": self.plan.get("data_access", {}),
                "declarative_checks_count": len(decl_specs),
            },
            "dataset_capabilities": dataset_capabilities,
            "performance_summary": perf_summary,
            "performance_bottlenecks": perf_summary.get("bottlenecks", []),
            "environment": self.run.environment_note(self.plan),
            "beads_dag": dag_view,
            "complexity_alerts": complexity_alerts,
            "ready_task_ids": ready_ids,
            "submittable_task_ids": sorted(submittable_ids),
            "active_draft_task_ids": active_draft_ids,
            "preferred_dispatch_task_ids": active_draft_ids if active_draft_ids else dispatchable_ids,
            "all_tasks_frozen": all_frozen,
            "candidate_matches_freeze_manifest": candidate_matches,
            "execution_done_current": done_current,
            "active_repair_note": self.active_repair_note,
            "allowed_actions": allowed_actions,
            "terminal": terminal,
            "terminal_reason": terminal_reason,
            "budgets": {
                "coordinator_turns_used": coord_turns_used,
                "coordinator_turns_max": coord_turns_max,
                "worker_turns_used": worker_used,
                "worker_turns_total": worker_total,
                "worker_turns_remaining": worker_remaining,
                "worker_turns_per_dispatch": worker_per_dispatch,
                "default_worker_max_turns": configured_per_dispatch,
            },
            "coordinator_ledger": {
                "milestones": self.ledger.get("milestones", [])[-20:],
                "notes": self.ledger.get("notes", [])[-10:],
            },
        }
        return snap, host_state

    def snapshot(self, *, coord_turns_used: int = 0, coord_turns_max: int = 24) -> dict[str, Any]:
        """Return the authoritative host state anchor + allowed_actions + attempt summaries."""
        snap, _ = self._compute_snapshot(coord_turns_used=coord_turns_used, coord_turns_max=coord_turns_max)
        return snap

    def apply(self, command: str, args: dict | None = None) -> dict[str, Any]:
        """Validate and execute one host command cleanly."""
        if args is None:
            args = {}
        elif not isinstance(args, dict):
            raise ValueError(f"Tool {command} arguments must be a JSON object")

        snap, host_state = self._compute_snapshot(coord_turns_used=0, coord_turns_max=24)
        allowed = set(snap["allowed_actions"])
        if snap["terminal"] and command in _PROGRESS_ACTIONS:
            raise PermissionError(snap["terminal_reason"] or "Host execution is in terminal state")

        if command == "propose_task_graph":
            if command not in allowed:
                raise ValueError("propose_task_graph is not allowed in current host state")
            raw_tasks = args.get("tasks")
            if not isinstance(raw_tasks, list) or not raw_tasks:
                raise ValueError("tasks must be a non-empty list")
            normalized = [_normalize_single_stage_task(t, self.plan, run_root=self.run.root) for t in raw_tasks]
            _finalize_omitted_final_checks(normalized, self.plan)
            if self.plan.get("declarative_checks"):
                validate_declarative_checks_spec(self.plan)
            coverage = validate_pipeline_dag_topology(self.plan, normalized)
            self.store.import_initial_code_plan(self.plan, {"tasks": normalized})
            self._emit_milestone(
                "task_graph_locked",
                {
                    "task_order": coverage["task_order"],
                    "rationale": str(args.get("rationale") or "")[:300],
                },
            )
            return {"ok": True, "status": "task_graph_locked", "task_order": coverage["task_order"]}

        if command == "dispatch_coder":
            if command not in allowed:
                raise ValueError(
                    f"dispatch_coder is not allowed now (worker_turns_remaining="
                    f"{snap['budgets']['worker_turns_remaining']}, allowed={snap['allowed_actions']})"
                )
            tid = str(args.get("task_id") or "").strip()
            brief = str(args.get("brief") or "").strip()
            if not tid or not brief:
                raise ValueError("dispatch_coder requires non-empty task_id and brief")
            cur_issue = self.store.read_only_view().get_task(tid)
            if cur_issue["status"] == "frozen":
                raise ValueError(f"Task {tid!r} is already frozen; call invalidate_task first to modify it")
            if cur_issue["status"] in {"stale", "blocked"}:
                self.store.transition_task(tid, "open", note="Reopened by HostExecutionEngine", actor="host")
            ready_ids = {t["id"] for t in self.store.read_only_view().ready_tasks()}
            if tid not in ready_ids:
                raise ValueError(
                    f"Task {tid!r} is not ready (status={cur_issue['status']!r}, ready={sorted(ready_ids)})"
                )
            active_draft_ids = list(snap.get("active_draft_task_ids") or [])
            if active_draft_ids and tid not in active_draft_ids:
                raise ValueError(
                    f"Resume active unblocked DRAFT task(s) {active_draft_ids} before dispatching {tid!r} "
                    "(completing an active draft prevents freezing/invalidating candidate/ base_tree_hash)"
                )
            worker_limit = int(snap["budgets"]["worker_turns_per_dispatch"])
            if worker_limit <= 0:
                raise ValueError("Global worker turn budget exhausted")

            resume_lease: TaskLease | None = None
            resume_context = ""
            att = (host_state.get("attempts") or {}).get(tid)
            if not (isinstance(att, dict) and att.get("lease_id")) and has_pending_inherited_draft(self.run.root, tid):
                mat_lease = materialize_inherited_draft_for_task(
                    self.run.root,
                    self.store,
                    tid,
                    plan=self.plan,
                    match_window_lines=STAGED_MATCH_WINDOW_LINES,
                )
                if mat_lease is not None:
                    with _serial_lock(self.run.root):
                        host_state = reconcile_host_state_unlocked(self.run.root, self.store)["state"]
                    att = (host_state.get("attempts") or {}).get(tid)
            if isinstance(att, dict) and att.get("lease_id"):
                try:
                    resume_lease = load_task_lease(self.run.root, str(att["lease_id"]), actor="host")
                    resume_context = build_attempt_resume_context(resume_lease, att)
                except (LeaseViolationError, FileNotFoundError, ValueError, OSError):
                    clear_task_attempts(self.run.root, [tid], mark_leases_stale=True, stale_reason="invalid_resume")
                    resume_lease = None
                    resume_context = ""
            if resume_lease is None:
                resume_context = render_task_memory_for_worker(self.run.root, tid)

            impl_fn = self._implement_task_fn
            if impl_fn is None:
                from staged_execution import implement_task as impl_fn

            extra_slices = args.get("extra_slices")
            dispatch_res = impl_fn(
                self.run,
                self.store,
                self.plan,
                cur_issue,
                brief,
                extra_slices=extra_slices,
                max_turns=worker_limit,
                allow_report_blocker=True,
                raise_on_failure=False,
                resume_lease=resume_lease,
                resume_context=resume_context,
                match_window_lines=STAGED_MATCH_WINDOW_LINES,
            )
            if dispatch_res.get("status") == "promoted_frozen":
                dispatch_lid = str(dispatch_res.get("lease_id") or "").strip() or None
                clear_task_attempts(self.run.root, [tid], expected_lease_id=dispatch_lid)
                self._emit_milestone(
                    "task_frozen",
                    {
                        "task_id": tid,
                        "turns_used": dispatch_res.get("turns_used"),
                        "frozen_files": dispatch_res.get("frozen_files"),
                        "out_artifacts": dispatch_res.get("out_artifacts"),
                    },
                )
            else:
                self._emit_milestone(
                    "dispatch_unfrozen",
                    {
                        "task_id": tid,
                        "status": dispatch_res.get("status"),
                        "turns_used": dispatch_res.get("turns_used"),
                        "attempt_status": dispatch_res.get("attempt_status"),
                        "blocker": dispatch_res.get("blocker"),
                    },
                )
            return {"ok": dispatch_res.get("status") == "promoted_frozen", **dispatch_res}

        if command == "submit_checked_attempt":
            if command not in allowed:
                raise ValueError("No verified CHECKED attempt is currently submittable")
            tid = str(args.get("task_id") or "").strip()
            if not tid:
                raise ValueError("submit_checked_attempt requires task_id")
            if tid not in set(snap["submittable_task_ids"]):
                raise ValueError(
                    f"Task {tid!r} has no ready CHECKED attempt; submittable={snap['submittable_task_ids']}"
                )
            att = (host_state.get("attempts") or {}).get(tid) or {}
            lease = load_task_lease(self.run.root, str(att["lease_id"]), actor="host")
            verify_checked_attempt_binding(self.run.root, lease, att)

            cur_issue = self.store.read_only_view().get_task(tid)
            deps = list(cur_issue.get("depends_on") or [])
            frozen_manifest = resolve_frozen_stage_manifest(self.run.root, deps)

            from staged_execution import _make_stage_runner, preview_stage_artifacts, promote

            gateway = ExecutorToolGateway(
                lease,
                assets=self.run.assets,
                beads_view=self.store.read_only_view(),
                container_runner=_make_stage_runner(self.run, self.plan, cur_issue),
                frozen_stage_manifest=frozen_manifest,
            )
            with _serial_lock(self.run.root):
                pre_state, _ = _load_or_migrate_host_state_unlocked(self.run.root)
                pre_att = (pre_state.get("attempts") or {}).get(tid)
                if not isinstance(pre_att, dict) or pre_att.get("lease_id") != lease.lease_id:
                    return {
                        "ok": False,
                        "task_id": tid,
                        "lease_id": lease.lease_id,
                        "stage_status": "REJECTED",
                        "error_code": "ATTEMPT_LEASE_SUPERSEDED",
                        "failure_summary": f"Active host_state attempt for {tid!r} no longer matches lease {lease.lease_id!r}",
                    }
                if pre_att.get("status") != "CHECKED":
                    return {
                        "ok": False,
                        "task_id": tid,
                        "lease_id": lease.lease_id,
                        "stage_status": "REJECTED",
                        "error_code": "ATTEMPT_NOT_CHECKED",
                        "failure_summary": f"Attempt for {tid!r} is {pre_att.get('status')!r}, not CHECKED",
                    }
                if self.store.read_only_view().get_task(tid)["status"] == "open":
                    self.store.transition_task(tid, "in_progress", note="Host submitting CHECKED attempt", actor="host")

            sub_res = gateway.submit_verified_checked_attempt(
                expected_staged_tree_hash=str(att["checked_tree_hash"]),
                expected_check_report_sha256=str(att["checked_report_sha256"]),
                expected_diff_sha256=str(att["checked_diff_sha256"]),
                actor="host",
            )
            if sub_res.get("stage_status") != "VALIDATED_AWAITING_REVIEW":
                with _serial_lock(self.run.root):
                    post_state, _ = _load_or_migrate_host_state_unlocked(self.run.root)
                    post_att = (post_state.get("attempts") or {}).get(tid)
                    same_lease = isinstance(post_att, dict) and post_att.get("lease_id") == lease.lease_id
                    if same_lease:
                        if self.store.read_only_view().get_task(tid)["status"] == "in_progress":
                            self.store.transition_task(
                                tid, "open", note="Checked submission failed verification", actor="host"
                            )
                        if sub_res.get("error_code") != "STALE_LEASE":
                            demote_attempt_to_draft_unlocked(
                                self.run.root,
                                lease,
                                last_check=sub_res,
                                clear_check_binding=True,
                                only_if_same_lease=True,
                            )
                return {"ok": False, "task_id": tid, "lease_id": lease.lease_id, **sub_res}

            promo_res = promote(self.run, self.store, lease.lease_id)
            review_summary = normalize_review_outcome(promo_res)
            record_review_outcome(self.run.root, tid, review_summary)
            if promo_res.get("status") == "promoted_frozen":
                clear_task_attempts(self.run.root, [tid], expected_lease_id=lease.lease_id)
                report_path = self.run.work / "leases" / f"{lease.lease_id}.test_report.json"
                out_artifacts: dict[str, str] = {}
                previews: dict[str, dict] = {}
                if report_path.is_file():
                    execution = read_json(report_path).get("execution") or {}
                    out_artifacts = dict(execution.get("out_artifacts") or {})
                    out_rel = execution.get("out_dir")
                    if out_rel:
                        previews = preview_stage_artifacts(self.run.root / out_rel, out_artifacts)
                self._emit_milestone(
                    "task_frozen",
                    {
                        "task_id": tid,
                        "turns_used": 0,
                        "frozen_files": sorted((cur_issue.get("metadata") or {}).get("owned_files") or []),
                        "out_artifacts": sorted(out_artifacts.keys()),
                    },
                )
                return {
                    "ok": True,
                    "status": "promoted_frozen",
                    "task_id": tid,
                    "lease_id": lease.lease_id,
                    "turns_used": 0,
                    "frozen_files": sorted((cur_issue.get("metadata") or {}).get("owned_files") or []),
                    "out_artifacts": sorted(out_artifacts.keys()),
                    "artifact_previews": previews,
                }

            review_summary_already = review_summary  # normalized above
            with _serial_lock(self.run.root):
                post_state, _ = _load_or_migrate_host_state_unlocked(self.run.root)
                post_att = (post_state.get("attempts") or {}).get(tid)
                same_lease = isinstance(post_att, dict) and post_att.get("lease_id") == lease.lease_id
                if same_lease:
                    if self.store.read_only_view().get_task(tid)["status"] == "in_progress":
                        self.store.transition_task(
                            tid, "open", note="Review rejected checked submission", actor="host"
                        )
                    demote_attempt_to_draft_unlocked(
                        self.run.root,
                        lease,
                        last_review=review_summary_already,
                        clear_check_binding=True,
                        only_if_same_lease=True,
                    )
            self._emit_milestone(
                "dispatch_unfrozen",
                {
                    "task_id": tid,
                    "status": promo_res.get("status") or "review_rejected",
                    "turns_used": 0,
                    "blocker": None,
                },
            )
            return {"ok": False, "task_id": tid, "lease_id": lease.lease_id, **promo_res}

        if command == "split_task":
            if command not in allowed:
                raise ValueError("split_task is not allowed when worker budget is exhausted")
            parent_id = str(args.get("parent_task_id") or "").strip()
            reason = str(args.get("reason") or "").strip()
            raw_subs = args.get("subtasks")
            handoff = args.get("handoff_task_ids")
            if not isinstance(raw_subs, list) or not (2 <= len(raw_subs) <= 6):
                raise ValueError("split_task requires 2..6 subtasks")
            cur_issues = self.store.read_only_view().list_tasks()
            by_id = {t["id"]: t for t in cur_issues}
            if parent_id not in by_id:
                raise KeyError(f"Unknown task {parent_id!r}")
            parent_owned = list((by_id[parent_id].get("metadata") or {}).get("owned_files") or [])
            normalized_subs = [_normalize_single_stage_task(t, self.plan, run_root=self.run.root) for t in raw_subs]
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
                    "produces": list(meta.get("produces") or []),
                    "depends_on": deps,
                })
            candidate_active.extend(normalized_subs)
            _finalize_omitted_final_checks(candidate_active, self.plan)
            validate_pipeline_dag_topology(self.plan, candidate_active)

            parent_lease: TaskLease | None = None
            parent_att = (host_state.get("attempts") or {}).get(parent_id)
            if isinstance(parent_att, dict) and parent_att.get("lease_id"):
                try:
                    loaded_pl = load_task_lease(self.run.root, str(parent_att["lease_id"]), actor="host")
                    if loaded_pl.task_id == parent_id:
                        parent_lease = loaded_pl
                except (LeaseViolationError, FileNotFoundError, ValueError, OSError):
                    parent_lease = None
            inheritance_plan = prepare_split_inheritance_plan(
                self.run.root,
                parent_task_id=parent_id,
                parent_owned_files=parent_owned,
                parent_lease=parent_lease,
                subtasks=normalized_subs,
                raw_subtasks=raw_subs,
            )

            split_res = self.store.split_task(
                self.plan,
                parent_id,
                normalized_subs,
                handoff_task_ids=eff_handoff,
                reason=reason,
                actor="host",
            )
            clear_task_attempts(
                self.run.root,
                [parent_id],
                mark_leases_stale=True,
                stale_reason=f"split_task:{parent_id}",
            )
            remaining_owned = {
                p
                for issue in self.store.read_only_view().list_tasks()
                for p in (issue.get("metadata") or {}).get("owned_files") or []
            }
            fallback_cleaned = _cleanup_unfrozen_parent_files(self.run, parent_owned, remaining_owned)
            cleaned_files = sorted(set(split_res.get("cleaned_unfrozen_files") or []) | set(fallback_cleaned))
            inh_result = apply_split_inheritance_to_children(
                self.run.root,
                self.store,
                inheritance_plan=inheritance_plan,
                subtasks=normalized_subs,
                plan=self.plan,
                match_window_lines=STAGED_MATCH_WINDOW_LINES,
            )
            self.done_path.unlink(missing_ok=True)
            self._emit_milestone(
                "task_split",
                {
                    "parent_task_id": parent_id,
                    "subtask_ids": split_res["subtask_ids"],
                    "handoff_task_ids": split_res["handoff_task_ids"],
                    "reason": reason[:300],
                    "cleaned_files": cleaned_files,
                    "inherited_drafts": inh_result,
                },
            )
            return {**split_res, "cleaned_unfrozen_files": cleaned_files, "inherited_drafts": inh_result}

        if command == "invalidate_task":
            if command not in allowed:
                raise ValueError("invalidate_task is not allowed when worker budget is exhausted")
            tid = str(args.get("task_id") or "").strip()
            reason = str(args.get("reason") or "").strip()
            baseline_info: dict[str, Any] | None = None
            if bool(args.get("capture_baseline")):
                try:
                    cur_manifest = resolve_frozen_stage_manifest(self.run.root, [tid])
                    out_dir = (cur_manifest.get(tid) or {}).get("out_dir")
                    if isinstance(out_dir, Path) and out_dir.is_dir():
                        baseline_info = capture_optimization_baseline(
                            self.run.root,
                            tid,
                            out_dir,
                            mode="check",
                        )
                except Exception:  # noqa: BLE001
                    baseline_info = None
            inv_res = invalidate_task_and_propagate_stale(
                self.run.root, tid, beads_store=self.store, reason=reason, actor="host"
            )
            clear_task_attempts(
                self.run.root,
                [tid, *(inv_res.get("downstream_task_ids") or [])],
                mark_leases_stale=True,
                stale_reason=f"invalidate_task:{tid}",
            )
            self.done_path.unlink(missing_ok=True)
            self.active_repair_note = ""
            self._emit_milestone(
                "task_invalidated",
                {
                    "root_task_id": tid,
                    "downstream_task_ids": inv_res.get("downstream_task_ids", []),
                    "reason": reason[:300],
                    **({"baseline_id": baseline_info["baseline_id"]} if isinstance(baseline_info, dict) else {}),
                },
            )
            return {**inv_res, **({"optimization_baseline": baseline_info} if baseline_info is not None else {})}

        if command == "inspect_stage_artifact":
            return inspect_stage_artifact(self.run, args)

        if command == "run_full_pipeline":
            if self.active_repair_note:
                raise ValueError(
                    "active_repair_note is unresolved; call invalidate_task on the culprit stage "
                    "and fix it before re-running the full pipeline"
                )
            cur_issues = self.store.read_only_view().list_tasks()
            if not cur_issues or not all(i["status"] == "frozen" for i in cur_issues):
                unfrozen = [f"{i['id']}:{i['status']}" for i in cur_issues if i["status"] != "frozen"]
                raise ValueError(f"Cannot run_full_pipeline until all tasks are frozen: {unfrozen}")
            code = file_map(self.run.code)
            manifest = read_json(self.run.work / "freeze_manifest.json")["files"]
            if code != {path: entry["sha256"] for path, entry in manifest.items()}:
                raise ValueError("Candidate contains code outside the reviewed freeze manifest")
            if self.done_path.exists() and read_json(self.done_path).get("code") == code:
                self.active_repair_note = ""
                return {"ok": True, "cached": True, "path": read_json(self.done_path).get("path")}

            from reproduce_agent import FitStageFailure, StageExecutionFailure

            self.run.known_code = code
            try:
                exp_res = self.run.dispatch("run_experiment", {}, self.plan)
                if exp_res.get("exit_code"):
                    final_ids = [
                        i["id"] for i in cur_issues
                        if get_intermediate_stage_info(self.run.root, i["id"]) is None
                    ]
                    return {
                        "ok": False,
                        "failed_task_id": final_ids[0] if final_ids else "final_pipeline",
                        "error": str(exp_res.get("tail") or "Full run exited non-zero")[-1200:],
                    }
                self.active_repair_note = ""
                out_dir = Path(read_json(self.done_path)["path"])
                figs = (
                    sorted(p.name for p in (out_dir / "figures").glob("*.png"))
                    if (out_dir / "figures").is_dir()
                    else []
                )
                res_preview = (
                    (out_dir / "results.csv").read_text(encoding="utf-8", errors="replace")[:1000]
                    if (out_dir / "results.csv").is_file()
                    else ""
                )
                self._emit_milestone(
                    "full_pipeline_passed",
                    {"out_dir": out_dir.name, "figures": figs},
                )
                return {
                    "ok": True,
                    "out_dir": out_dir.name,
                    "figures": figs,
                    "results_preview": res_preview,
                }
            except StageExecutionFailure as exc:
                return {"ok": False, "failed_task_id": exc.task_id, "error": str(exc)[-1200:]}
            except FitStageFailure as exc:
                return {"ok": False, "failed_task_id": "fit", "error": str(exc)[-1200:]}
            except ValueError as exc:
                final_ids = [
                    i["id"] for i in cur_issues
                    if get_intermediate_stage_info(self.run.root, i["id"]) is None
                ]
                return {
                    "ok": False,
                    "failed_task_id": final_ids[0] if final_ids else "final_pipeline",
                    "error": str(exc)[-1200:],
                }

        if command == "compact_history":
            summary = str(args.get("summary") or "").strip()
            if not summary:
                raise ValueError("compact_history requires a non-empty summary")
            self.ledger["notes"].append({"time": _utc_now_iso(), "summary": summary[:600]})
            self._save_ledger()
            return {"ok": True, "status": "history_compacted", "ledger_notes": len(self.ledger["notes"])}

        if command == "finish_execution":
            self.verify_final_invariants()
            self._emit_milestone(
                "execution_finished",
                {"summary": str(args.get("summary") or "")[:400]},
            )
            return {"ok": True, "status": "execution_finished"}

        raise ValueError(f"Unknown coordinator tool: {command!r}")

    def verify_optimization_equivalence(
        self,
        task_id: str,
        candidate_out_dir: Path,
        *,
        baseline_id: str | None = None,
        rtol: float = DEFAULT_EQUIV_RTOL,
        atol: float = DEFAULT_EQUIV_ATOL,
    ) -> dict[str, Any]:
        """Compare candidate outputs against a previously captured stage optimization baseline."""
        return verify_stage_optimization_equivalence(
            self.run.root,
            task_id,
            candidate_out_dir,
            baseline_id=baseline_id,
            rtol=rtol,
            atol=atol,
        )

    def verify_final_invariants(self) -> None:
        """Verify all tasks are frozen, candidate matches freeze manifest, and full run succeeded."""
        if self._verify_final_invariants_fn is not None:
            self._verify_final_invariants_fn(self.run, self.store, self.done_path, self.active_repair_note)
            return
        cur_issues = self.store.read_only_view().list_tasks()
        if not cur_issues or not all(i["status"] == "frozen" for i in cur_issues):
            raise ValueError("Cannot finish_execution: not all active tasks are frozen")
        manifest_path = self.run.work / "freeze_manifest.json"
        if not manifest_path.is_file():
            raise ValueError("Cannot finish_execution: freeze_manifest.json is missing")
        code = file_map(self.run.code)
        manifest = (read_json(manifest_path) or {}).get("files") or {}
        if code != {path: entry["sha256"] for path, entry in manifest.items()}:
            raise ValueError("Candidate does not match freeze_manifest.json")
        if not self.done_path.is_file() or read_json(self.done_path).get("code") != code:
            raise ValueError("Cannot finish_execution: run_full_pipeline has not succeeded on current frozen code")
        if self.active_repair_note:
            raise ValueError("Cannot finish_execution while active_repair_note is unresolved")


def _reconcile_state_for_inspect(run_root: Path) -> dict[str, Any]:
    """Load reconciled `host_state` under `_serial_lock` for read-only staging inspection."""
    resolved = Path(run_root).resolve()
    with _serial_lock(resolved):
        db_path = resolved / BEADS_DIRNAME / BEADS_DB_FILENAME
        if db_path.is_file():
            store = open_host_beads(resolved, actor="host", backend="sqlite")
            return reconcile_host_state_unlocked(resolved, store)["state"]
        state, _ = _load_or_migrate_host_state_unlocked(resolved)
        return state


def _load_validated_staging_target(
    run_root: Path,
    attempt: Mapping[str, Any],
    task_id: str,
    rel: str,
) -> tuple[TaskLease, Path]:
    """Validate active lease ownership, write_set scope, and safe file target for `rel`."""
    lease_id = str(attempt.get("lease_id") or "").strip()
    if not lease_id:
        raise FileNotFoundError(f"No valid active staging lease for task {task_id!r}")
    try:
        lease = load_task_lease(run_root, lease_id, actor="host")
    except (LeaseViolationError, FileNotFoundError, ValueError, OSError) as exc:
        raise FileNotFoundError(f"No valid active staging lease for task {task_id!r}: {exc}") from exc
    if lease.task_id != task_id:
        raise FileNotFoundError(f"Active lease {lease_id!r} does not belong to task {task_id!r}")
    if rel not in set(lease.write_set):
        raise PermissionError(
            f"Staging inspection is restricted to active write_set for task {task_id!r}: "
            f"{rel!r} not in {sorted(lease.write_set)}"
        )
    if _has_binary_extension(rel):
        raise PermissionError(f"Refusing binary staging read for {rel!r}")
    base = lease.staging_dir.resolve()
    target = (base / rel).resolve()
    _assert_no_symlink_chain(base, target)
    if not target.is_relative_to(base) or target.is_symlink() or not target.is_file():
        raise FileNotFoundError(f"Artifact not found: staging:{task_id}:{rel}")
    return lease, target


def _find_staging_draft_hint(
    run_root: Path,
    host_state: Mapping[str, Any],
    rel: str,
    *,
    preferred_task_id: str | None = None,
) -> tuple[str, str] | None:
    """Return `(task_id, attempt_status)` if an active non-stale staging draft holds `rel`."""
    attempts = host_state.get("attempts") or {}
    ordered_ids: list[str] = []
    if preferred_task_id and preferred_task_id in attempts:
        ordered_ids.append(preferred_task_id)
    for tid in sorted(attempts):
        if tid not in ordered_ids:
            ordered_ids.append(tid)
    for tid in ordered_ids:
        att = attempts.get(tid)
        if not isinstance(att, dict):
            continue
        try:
            _load_validated_staging_target(run_root, att, tid, rel)
        except (FileNotFoundError, PermissionError, ValueError, OSError, LeaseViolationError):
            continue
        return tid, str(att.get("status") or "DRAFT")
    return None


def inspect_stage_artifact(run, args: dict) -> dict[str, Any]:
    """Read a bounded slice of a candidate file, frozen stage output, or active staging draft."""
    scope = str(args.get("scope") or "").strip()
    rel = str(args.get("path") or "").strip().lstrip("/")
    if not rel or ".." in rel.split("/") or "\\" in rel:
        raise ValueError(f"Invalid relative path: {rel!r}")
    start_line = max(1, int(args.get("start_line") or 1))
    max_lines = min(200, max(1, int(args.get("max_lines") or 120)))

    extra_meta: dict[str, Any] = {}
    if scope == "candidate":
        base = run.code.resolve()
        target = (base / rel).resolve()
        if not target.is_relative_to(base) or target.is_symlink() or not target.is_file():
            if Path(rel).name != "guards.json":
                host_state = _reconcile_state_for_inspect(run.root)
                pref_tid = str(args.get("task_id") or "").strip() or None
                hint = _find_staging_draft_hint(run.root, host_state, rel, preferred_task_id=pref_tid)
                if hint is not None:
                    hint_tid, hint_status = hint
                    raise FileNotFoundError(
                        f"Artifact not found: candidate:{rel}. Active {hint_status} staging draft exists "
                        f"for task {hint_tid!r}; retry with "
                        f"inspect_stage_artifact(scope='staging', task_id={hint_tid!r}, path={rel!r})."
                    )
            raise FileNotFoundError(f"Artifact not found: {scope}:{rel}")
    elif scope == "stage_output":
        tid = str(args.get("task_id") or "").strip()
        if not tid:
            raise ValueError("scope='stage_output' requires task_id")
        manifest = resolve_frozen_stage_manifest(run.root, [tid])
        _, target, _ = resolve_frozen_stage_file(manifest, dep_id=tid, rel_path=rel, view="coordinator")
    elif scope == "staging":
        tid = str(args.get("task_id") or "").strip()
        if not tid:
            raise ValueError("scope='staging' requires task_id")
        if Path(rel).name == "guards.json":
            raise PermissionError("guards.json is protected and cannot be inspected")
        host_state = _reconcile_state_for_inspect(run.root)
        active = (host_state.get("attempts") or {}).get(tid)
        if not isinstance(active, dict):
            raise FileNotFoundError(f"No active staging attempt for task {tid!r}")
        lease, target = _load_validated_staging_target(run.root, active, tid, rel)
        extra_meta = {
            "task_id": tid,
            "lease_id": lease.lease_id,
            "attempt_status": str(active.get("status") or "DRAFT"),
            "file_sha256": sha256_file(target),
        }
    else:
        raise ValueError(f"Unsupported inspect scope: {scope!r}")

    raw = target.read_text(encoding="utf-8", errors="replace").splitlines()
    slice_lines = raw[start_line - 1 : start_line - 1 + max_lines]
    text = "\n".join(slice_lines)
    return {
        "ok": True,
        "scope": scope,
        **extra_meta,
        "path": rel,
        "start_line": start_line,
        "end_line": start_line + len(slice_lines) - 1,
        "total_lines": len(raw),
        "text": text[:8000],
        "truncated": len(text) > 8000,
    }


__all__ = [
    "HOST_STATE_FILENAME",
    "STAGED_MATCH_WINDOW_LINES",
    "HostExecutionEngine",
    "build_attempt_resume_context",
    "clear_task_attempts",
    "demote_attempt_to_draft",
    "demote_attempt_to_draft_unlocked",
    "find_superseding_lease_unlocked",
    "get_worker_turns_used",
    "inspect_stage_artifact",
    "is_stage_output_path",
    "normalize_stage_output_path",
    "reconcile_host_state_unlocked",
    "record_attempt_checked",
    "record_attempt_checked_unlocked",
    "register_active_attempt",
    "reserve_worker_turn",
    "resolve_frozen_stage_file",
    "resolve_frozen_stage_manifest",
    "validate_pipeline_dag_topology",
    "verify_checked_attempt_binding",
]
