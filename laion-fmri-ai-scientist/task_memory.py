"""T05-B Dual-Tier Persistent Task Memory & T05-C Complexity Diagnostics / Split Draft Inheritance.

Design invariants:
1. Trust separation (`task_memory/<task_id>.json`):
   - `authoritative`: Host-only task objective, contract slices/checks/claims/owned_files,
     AST symbol outline + hashes of staged/candidate files, bounded check failures, and review issues.
   - `verified_facts`: Host-only schema/interface facts emitted by `probe_input_schema` (or host probes),
     bound to `file_sha256` and automatically invalidated if the underlying file hash changes.
   - `advisory`: Worker-writable scratchpad (`completed`, `pending`, `next_action`, `notes`) updated
     strictly through `update_task_memory`; rejected if trying to touch `authoritative` or
     `verified_facts`, and never promoted to verified facts.
2. Complexity diagnostics (T05-C):
   - Advisory signals (`reevaluation_required`, `triggers`, `recommended_actions`), NEVER hard-blocks
     `dispatch_coder` and NEVER fires mechanical split alerts for `CHECKED` or `frozen` tasks.
3. Split draft & memory inheritance (T05-C):
   - Captures valid non-symlink, non-binary, non-`guards.json` files from the parent's active staging
     draft (or fallback candidate) BEFORE `split_task` mutates Beads/cleans unfrozen files.
   - Ready child tasks materialize a brand-new `TaskLease` strictly in `DRAFT` (never `CHECKED`/`frozen`);
     downstream child tasks defer materialization until their first `dispatch_coder` so their `TaskLease`
     binds to post-upstream `candidate/`.
"""
from __future__ import annotations

import ast
import datetime
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from repo_contract import atomic_json, read_json, sha256_file
from stage_review import _serial_lock
from task_staging import (
    DEFAULT_MAX_WRITE_BYTES,
    LeaseViolationError,
    TaskLease,
    _assert_no_symlink_chain,
    _has_binary_extension,
    create_task_lease,
)

TASK_MEMORY_DIRNAME = "task_memory"
SPLIT_SNAPSHOTS_DIRNAME = "split_snapshots"
DEFAULT_MATCH_WINDOW_LINES = 20

COMPLEXITY_THRESHOLDS = {
    "task_turns_gt": 30,
    "consecutive_readonly_gt": 5,
    "readonly_ratio_gt": 0.50,
    "readonly_ratio_min_turns": 6,
    "repeated_error_gte": 3,
    "max_file_bytes_gt": 40_000,
    "dispatch_count_gt": 3,
    "global_budget_share_gt": 0.30,
    "global_budget_share_min_turns": 6,
}

_MAX_FAILED_ATTEMPTS = 8
_MAX_REVIEW_ISSUES = 5
_MAX_VERIFIED_FACTS = 16
_MAX_ADVISORY_ITEMS = 10
_MAX_ADVISORY_TEXT = 240
_MAX_NEXT_ACTION = 300
_MAX_RENDER_CHARS = 3200
_ALLOWED_ADVISORY_KEYS = frozenset({"completed", "pending", "next_action", "notes"})


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _task_memory_dir(run_root: Path) -> Path:
    return Path(run_root).resolve() / "execution" / TASK_MEMORY_DIRNAME


def _task_memory_path(run_root: Path, task_id: str) -> Path:
    safe_tid = str(task_id or "").strip()
    if not safe_tid or "/" in safe_tid or "\\" in safe_tid or ".." in safe_tid:
        raise ValueError(f"Invalid task_id for task memory: {task_id!r}")
    return _task_memory_dir(run_root) / f"{safe_tid}.json"


def _split_snapshots_dir(run_root: Path) -> Path:
    return Path(run_root).resolve() / "execution" / SPLIT_SNAPSHOTS_DIRNAME


def _empty_task_memory(task_id: str) -> dict[str, Any]:
    return {
        "version": 1,
        "task_id": task_id,
        "updated_at": _utc_now_iso(),
        "authoritative": {
            "objective": "",
            "kind": "",
            "claims": [],
            "checks": [],
            "owned_files": [],
            "depends_on": [],
            "implementation": {},
            "failed_attempts": [],
            "review_issues": [],
        },
        "verified_facts": [],
        "advisory": {
            "completed": [],
            "pending": [],
            "next_action": "",
            "notes": [],
            "updated_at": None,
        },
        "inherited": None,
        "telemetry": {
            "dispatch_count": 0,
            "worker_turns_used": 0,
            "readonly_turns": 0,
            "consecutive_readonly_turns": 0,
            "repeated_error_signature": "",
            "repeated_error_streak": 0,
            "max_owned_file_bytes": 0,
            "last_dispatch_outcome": None,
        },
    }


def _python_symbol_outline(raw_text: str, *, max_symbols: int = 24) -> list[str]:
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


def _normalize_error_signature(error_code: Any, *texts: Any) -> str:
    code = str(error_code or "ERROR").strip().upper() or "ERROR"
    first_line = ""
    for item in texts:
        txt = str(item or "").strip()
        if not txt:
            continue
        for raw_ln in txt.splitlines():
            ln = raw_ln.strip()
            if ln:
                first_line = ln
                break
        if first_line:
            break
    if not first_line:
        return code
    cleaned = re.sub(r"lease-[a-zA-Z0-9_-]+", "<lease>", first_line.lower())
    cleaned = re.sub(r"/[a-zA-Z0-9._/-]+", "<path>", cleaned)
    cleaned = re.sub(r"\b[0-9a-f]{12,64}\b", "<hex>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return f"{code}:{cleaned[:120]}"


def _extract_implementation_index(
    root: Path,
    owned_files: Sequence[str],
    *,
    lease: TaskLease | None = None,
    code_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Scan owned files in active staging (or fallback candidate) to extract hashes, sizes, and Python symbols."""
    resolved_root = Path(root).resolve()
    cand_dir = Path(code_dir).resolve() if code_dir is not None else (resolved_root / "candidate")
    staging_dir = lease.staging_dir.resolve() if lease is not None else None

    index: dict[str, dict[str, Any]] = {}
    max_bytes = 0
    for rel in owned_files:
        norm = Path(str(rel)).as_posix()
        src: Path | None = None
        if staging_dir is not None and (staging_dir / norm).is_file() and not (staging_dir / norm).is_symlink():
            src = staging_dir / norm
        elif cand_dir.is_dir() and (cand_dir / norm).is_file() and not (cand_dir / norm).is_symlink():
            src = cand_dir / norm
        if src is None:
            continue
        try:
            raw_bytes = src.read_bytes()
            n_bytes = len(raw_bytes)
            max_bytes = max(max_bytes, n_bytes)
            digest = sha256_file(src)
            entry: dict[str, Any] = {"sha256": digest, "bytes": n_bytes}
            if not _has_binary_extension(norm):
                text = raw_bytes.decode("utf-8", errors="replace")
                entry["lines"] = len(text.splitlines())
                if norm.endswith(".py"):
                    entry["symbols"] = _python_symbol_outline(text)
            index[norm] = entry
        except OSError:
            continue
    return index, max_bytes


def _is_verified_fact_current(run_root: Path, fact: Mapping[str, Any]) -> bool:
    """Re-verify SHA-256 of any local host file backing `fact`; return False if drifted/missing."""
    expected_sha = str(fact.get("file_sha256") or "").strip()
    if not expected_sha:
        return False
    resolved_root = Path(run_root).resolve()
    rel = fact.get("host_rel_path")
    candidate_path: Path | None = None
    if isinstance(rel, str) and rel.strip():
        p = (resolved_root / rel).resolve()
        candidate_path = p if p.is_relative_to(resolved_root) else None
    elif isinstance(fact.get("host_abs_path"), str) and fact["host_abs_path"].strip():
        candidate_path = Path(fact["host_abs_path"])
    if candidate_path is None:
        return True
    if candidate_path.is_symlink() or not candidate_path.is_file():
        return False
    try:
        return sha256_file(candidate_path) == expected_sha
    except OSError:
        return False


def _prune_verified_facts(run_root: Path, facts: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    kept: list[dict[str, Any]] = []
    changed = False
    for item in facts:
        if not isinstance(item, dict):
            changed = True
            continue
        if _is_verified_fact_current(run_root, item):
            kept.append(item)
        else:
            changed = True
    return kept[-_MAX_VERIFIED_FACTS:], changed


def load_task_memory_unlocked(run_root: Path, task_id: str) -> dict[str, Any]:
    """Load persisted task memory without acquiring `_serial_lock` (caller holds lock)."""
    path = _task_memory_path(run_root, task_id)
    if path.is_symlink():
        raise ValueError(f"Task memory file is an unexpected symlink: {path}")
    if not path.is_file():
        return _empty_task_memory(task_id)
    doc = read_json(path)
    if not isinstance(doc, dict):
        return _empty_task_memory(task_id)
    base = _empty_task_memory(task_id)
    for top_key in ("authoritative", "advisory", "telemetry"):
        if isinstance(doc.get(top_key), dict):
            base[top_key].update(doc[top_key])
    if isinstance(doc.get("verified_facts"), list):
        kept, _ = _prune_verified_facts(run_root, list(doc["verified_facts"]))
        base["verified_facts"] = kept
    if isinstance(doc.get("inherited"), dict):
        base["inherited"] = copy_dict(doc["inherited"])
    base["updated_at"] = doc.get("updated_at") or base["updated_at"]
    return base


def copy_dict(src: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(dict(src), ensure_ascii=False))


def _save_task_memory_unlocked(run_root: Path, task_id: str, mem: dict[str, Any]) -> None:
    path = _task_memory_path(run_root, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Task memory path cannot be a symlink: {path}")
    mem["updated_at"] = _utc_now_iso()
    atomic_json(path, mem)


def load_task_memory(run_root: Path, task_id: str) -> dict[str, Any]:
    """Load and hash-prune persisted task memory under `_serial_lock`."""
    resolved = Path(run_root).resolve()
    with _serial_lock(resolved):
        return load_task_memory_unlocked(resolved, task_id)


def sync_task_memory_authoritative_unlocked(
    run_root: Path,
    task: Mapping[str, Any],
    *,
    lease: TaskLease | None = None,
    code_dir: Path | None = None,
) -> dict[str, Any]:
    """Update host-authoritative fields and implementation AST index without acquiring `_serial_lock`."""
    tid = str(task.get("id") or "").strip()
    meta = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else task
    owned = [str(p) for p in ((meta or {}).get("owned_files") or []) if isinstance(p, str)]
    mem = load_task_memory_unlocked(run_root, tid)
    auth = mem["authoritative"]
    auth["objective"] = str(task.get("title") or auth.get("objective") or "")
    auth["kind"] = str((meta or {}).get("kind") or auth.get("kind") or "")
    auth["claims"] = [str(c) for c in ((meta or {}).get("claims") or []) if isinstance(c, str)]
    auth["checks"] = [str(c) for c in ((meta or {}).get("checks") or []) if isinstance(c, str)]
    auth["owned_files"] = owned
    auth["depends_on"] = [str(d) for d in (task.get("depends_on") or []) if isinstance(d, str)]
    impl, max_bytes = _extract_implementation_index(run_root, owned, lease=lease, code_dir=code_dir)
    auth["implementation"] = impl
    mem["telemetry"]["max_owned_file_bytes"] = max(int(mem["telemetry"].get("max_owned_file_bytes") or 0), max_bytes)
    _save_task_memory_unlocked(run_root, tid, mem)
    return mem


def record_dispatch_start(run_root: Path, task: Mapping[str, Any], lease: TaskLease) -> dict[str, Any]:
    """Increment `dispatch_count` and refresh authoritative task/file metadata at worker dispatch start."""
    resolved = Path(run_root).resolve()
    tid = str(task.get("id") or "").strip()
    with _serial_lock(resolved):
        mem = sync_task_memory_authoritative_unlocked(resolved, task, lease=lease)
        mem["telemetry"]["dispatch_count"] = int(mem["telemetry"].get("dispatch_count") or 0) + 1
        _save_task_memory_unlocked(resolved, tid, mem)
        return mem


def record_worker_turn_telemetry(
    run_root: Path,
    task_id: str,
    *,
    is_readonly: bool,
    lease: TaskLease | None = None,
) -> dict[str, Any]:
    """Update turn count, readonly streak/ratio, and current owned file sizes."""
    resolved = Path(run_root).resolve()
    with _serial_lock(resolved):
        mem = load_task_memory_unlocked(resolved, task_id)
        tel = mem["telemetry"]
        tel["worker_turns_used"] = int(tel.get("worker_turns_used") or 0) + 1
        if is_readonly:
            tel["readonly_turns"] = int(tel.get("readonly_turns") or 0) + 1
            tel["consecutive_readonly_turns"] = int(tel.get("consecutive_readonly_turns") or 0) + 1
        else:
            tel["consecutive_readonly_turns"] = 0
        if lease is not None:
            owned = mem["authoritative"].get("owned_files") or list(lease.write_set)
            impl, max_bytes = _extract_implementation_index(resolved, owned, lease=lease)
            if impl:
                mem["authoritative"]["implementation"] = impl
            tel["max_owned_file_bytes"] = max(int(tel.get("max_owned_file_bytes") or 0), max_bytes)
        _save_task_memory_unlocked(resolved, task_id, mem)
        return mem


def record_check_outcome_unlocked(
    run_root: Path,
    task_id: str,
    check_res: Mapping[str, Any],
) -> dict[str, Any]:
    """Record check outcome and update repeated error streak without acquiring `_serial_lock`."""
    mem = load_task_memory_unlocked(run_root, task_id)
    tel = mem["telemetry"]
    auth = mem["authoritative"]
    status = str(check_res.get("stage_status") or "")
    passed = status in {"CHECK_PASSED", "VALIDATED_AWAITING_REVIEW", "promoted_frozen"}
    if passed:
        tel["repeated_error_signature"] = ""
        tel["repeated_error_streak"] = 0
        tel["last_dispatch_outcome"] = status
    else:
        err_code = check_res.get("error_code") or status or "CHECK_FAILED"
        sig = _normalize_error_signature(
            err_code,
            check_res.get("failure_summary"),
            check_res.get("detail"),
            check_res.get("tail"),
        )
        prev_sig = str(tel.get("repeated_error_signature") or "")
        tel["repeated_error_signature"] = sig
        tel["repeated_error_streak"] = int(tel.get("repeated_error_streak") or 0) + 1 if sig == prev_sig else 1
        tel["last_dispatch_outcome"] = str(err_code)
        attempts = list(auth.get("failed_attempts") or [])
        attempts.append({
            "kind": "check",
            "error_code": str(err_code),
            "signature": sig,
            "summary": str(check_res.get("failure_summary") or check_res.get("detail") or "")[:400],
            "locations": list(check_res.get("error_locations") or [])[:5],
            "at": _utc_now_iso(),
        })
        auth["failed_attempts"] = attempts[-_MAX_FAILED_ATTEMPTS:]
    _save_task_memory_unlocked(run_root, task_id, mem)
    return mem


def record_check_outcome(run_root: Path, task_id: str, check_res: Mapping[str, Any]) -> dict[str, Any]:
    resolved = Path(run_root).resolve()
    with _serial_lock(resolved):
        return record_check_outcome_unlocked(resolved, task_id, check_res)


def record_review_outcome_unlocked(
    run_root: Path,
    task_id: str,
    review_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Record independent review outcome and adjust repeated error streak without `_serial_lock`."""
    mem = load_task_memory_unlocked(run_root, task_id)
    tel = mem["telemetry"]
    auth = mem["authoritative"]
    status = str(review_summary.get("status") or "")
    if status == "promoted_frozen":
        tel["repeated_error_signature"] = ""
        tel["repeated_error_streak"] = 0
        tel["last_dispatch_outcome"] = "promoted_frozen"
    else:
        err_code = review_summary.get("error_code") or status or "REVIEW_REJECTED"
        issues = [str(x)[:300] for x in (review_summary.get("issues") or []) if str(x).strip()][:8]
        summary = str(review_summary.get("summary") or "")[:400]
        sig = _normalize_error_signature(err_code, issues[0] if issues else summary)
        prev_sig = str(tel.get("repeated_error_signature") or "")
        tel["repeated_error_signature"] = sig
        tel["repeated_error_streak"] = int(tel.get("repeated_error_streak") or 0) + 1 if sig == prev_sig else 1
        tel["last_dispatch_outcome"] = str(err_code)
        rev_list = list(auth.get("review_issues") or [])
        rev_list.append({
            "status": status,
            "error_code": str(err_code),
            "issues": issues,
            "summary": summary,
            "at": _utc_now_iso(),
        })
        auth["review_issues"] = rev_list[-_MAX_REVIEW_ISSUES:]
    _save_task_memory_unlocked(run_root, task_id, mem)
    return mem


def record_review_outcome(run_root: Path, task_id: str, review_summary: Mapping[str, Any]) -> dict[str, Any]:
    resolved = Path(run_root).resolve()
    with _serial_lock(resolved):
        return record_review_outcome_unlocked(resolved, task_id, review_summary)


def _summarize_probe_result(probe_result: Mapping[str, Any]) -> str:
    kind = str(probe_result.get("kind") or "file")
    if kind in {"csv", "tsv"}:
        cols = list(probe_result.get("columns") or [])[:16]
        rows = probe_result.get("rows_scanned")
        return f"{kind.upper()} rows={rows} columns={cols}"
    if kind == "npz":
        arrays = probe_result.get("arrays") or {}
        parts = [f"{k}:{v.get('shape')}/{v.get('dtype')}" for k, v in list(arrays.items())[:8] if isinstance(v, Mapping)]
        return f"NPZ keys={probe_result.get('total_keys', len(arrays))} [{'; '.join(parts)}]"
    if kind == "json":
        schema = probe_result.get("schema")
        if isinstance(schema, Mapping):
            keys = list(schema.keys())[:12]
            return f"JSON dict keys({probe_result.get('keys_count', len(schema))})={keys}"
        return f"JSON top={probe_result.get('top_type')} len={probe_result.get('len')}"
    return f"file bytes={probe_result.get('bytes')}"


def record_verified_probe_fact(
    run_root: Path,
    task_id: str,
    *,
    probe_path: str,
    file_sha256: str,
    probe_result: Mapping[str, Any],
    host_file_path: Path | None = None,
) -> dict[str, Any]:
    """Host-only callback upgrading a verified `probe_input_schema` inspection into `verified_facts`."""
    resolved = Path(run_root).resolve()
    norm_label = str(probe_path or "").strip()
    digest = str(file_sha256 or "").strip()
    if not norm_label or not digest:
        raise ValueError("Verified probe fact requires probe_path and file_sha256")
    host_rel: str | None = None
    host_abs: str | None = None
    if host_file_path is not None:
        rp = Path(host_file_path).resolve()
        if rp.is_relative_to(resolved):
            host_rel = rp.relative_to(resolved).as_posix()
        else:
            host_abs = str(rp)

    fact = {
        "fact_id": f"probe_input_schema:{norm_label}:{digest[:12]}",
        "source": "probe_input_schema",
        "path": norm_label,
        "file_sha256": digest,
        "host_rel_path": host_rel,
        "host_abs_path": host_abs,
        "summary": _summarize_probe_result(probe_result)[:320],
        "verified_at": _utc_now_iso(),
    }
    with _serial_lock(resolved):
        mem = load_task_memory_unlocked(resolved, task_id)
        facts = [
            f
            for f in (mem.get("verified_facts") or [])
            if isinstance(f, dict) and not (f.get("source") == "probe_input_schema" and f.get("path") == norm_label)
        ]
        facts.append(fact)
        mem["verified_facts"], _ = _prune_verified_facts(resolved, facts)
        _save_task_memory_unlocked(resolved, task_id, mem)
        return fact


def update_task_memory_advisory(run_root: Path, task_id: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate and persist worker-authored `advisory` fields only."""
    if not isinstance(args, Mapping):
        raise ValueError("update_task_memory requires a JSON object")
    forbidden = set(args.keys()) - _ALLOWED_ADVISORY_KEYS
    if forbidden:
        raise ValueError(
            f"update_task_memory only accepts advisory fields {sorted(_ALLOWED_ADVISORY_KEYS)}; "
            f"rejected keys={sorted(forbidden)}"
        )

    def _norm_list(val: Any, field_name: str) -> list[str]:
        if not isinstance(val, list):
            raise ValueError(f"{field_name} must be a list of strings")
        out: list[str] = []
        for item in val[:_MAX_ADVISORY_ITEMS]:
            txt = str(item or "").strip()
            if txt:
                out.append(txt[:_MAX_ADVISORY_TEXT])
        return out

    resolved = Path(run_root).resolve()
    with _serial_lock(resolved):
        mem = load_task_memory_unlocked(resolved, task_id)
        adv = mem["advisory"]
        if "completed" in args:
            adv["completed"] = _norm_list(args["completed"], "completed")
        if "pending" in args:
            adv["pending"] = _norm_list(args["pending"], "pending")
        if "notes" in args:
            adv["notes"] = _norm_list(args["notes"], "notes")
        if "next_action" in args:
            if not isinstance(args["next_action"], str):
                raise ValueError("next_action must be a string")
            adv["next_action"] = args["next_action"].strip()[:_MAX_NEXT_ACTION]
        adv["updated_at"] = _utc_now_iso()
        _save_task_memory_unlocked(resolved, task_id, mem)
        return {
            "ok": True,
            "tier": "advisory",
            "advisory": copy_dict(adv),
        }


def render_task_memory_for_worker(
    run_root: Path,
    task_id: str,
    *,
    lease: TaskLease | None = None,
) -> str:
    """Render hash-validated verified facts, inherited parent context, and bounded advisory notes."""
    del lease  # verified_facts re-validates on disk hashes directly under _serial_lock
    mem = load_task_memory(run_root, task_id)
    sections: list[str] = []

    facts = mem.get("verified_facts") or []
    if facts:
        lines = ["[HOST-VERIFIED PROBE FACTS | sha256-checked]"]
        for f in facts[-8:]:
            lines.append(f"- {f['path']} [sha256={f['file_sha256'][:12]}]: {f['summary']}")
        sections.append("\n".join(lines))

    inh = mem.get("inherited")
    if isinstance(inh, Mapping) and inh:
        lines = [f"[INHERITED CONTEXT FROM {inh.get('from_parent_task_id')} | split_id={inh.get('split_id')}]"]
        inf = inh.get("inherited_files") or {}
        if isinstance(inf, Mapping) and inf:
            file_items = [
                f"{dst} (from {meta.get('source_rel')}, sha256={str(meta.get('sha256') or '')[:12]})"
                for dst, meta in sorted(inf.items())
                if isinstance(meta, Mapping)
            ]
            if file_items:
                lines.append("Inherited files (all forced to DRAFT; re-check & re-review required): " + "; ".join(file_items[:8]))
        pf = inh.get("parent_failed_attempts") or []
        if isinstance(pf, list) and pf:
            last_pf = pf[-1]
            if isinstance(last_pf, Mapping):
                lines.append(
                    f"Parent recent failure ({last_pf.get('error_code')}): {str(last_pf.get('summary') or '')[:240]}"
                )
        pr = inh.get("parent_review_issues") or []
        if isinstance(pr, list) and pr:
            last_pr = pr[-1]
            if isinstance(last_pr, Mapping) and last_pr.get("issues"):
                lines.append("Parent review issues: " + "; ".join(str(x) for x in last_pr["issues"][:4]))
        pa = inh.get("parent_advisory_notes") or []
        if isinstance(pa, list) and pa:
            lines.append("Parent advisory notes (unverified): " + "; ".join(str(x) for x in pa[:4]))
        sections.append("\n".join(lines))

    adv = mem.get("advisory") or {}
    adv_lines: list[str] = []
    if adv.get("completed"):
        adv_lines.append("Completed (advisory): " + "; ".join(adv["completed"][:6]))
    if adv.get("pending"):
        adv_lines.append("Pending (advisory): " + "; ".join(adv["pending"][:6]))
    if adv.get("next_action"):
        adv_lines.append("Next action (advisory): " + str(adv["next_action"]))
    if adv.get("notes"):
        adv_lines.append("Notes (advisory, NOT verified facts): " + "; ".join(adv["notes"][:6]))
    if adv_lines:
        sections.append("[ADVISORY WORKER NOTES | self-reported, treat as hints]\n" + "\n".join(adv_lines))

    if not sections:
        return ""
    rendered = "\n\n".join(sections)
    if len(rendered) > _MAX_RENDER_CHARS:
        return rendered[: _MAX_RENDER_CHARS - 20] + "\n... [truncated]"
    return rendered


def summarize_task_memory_for_coordinator(run_root: Path, task_id: str) -> dict[str, Any] | None:
    """Return a compact, bounded coordinator summary of persistent task memory."""
    path = _task_memory_path(run_root, task_id)
    if not path.is_file() and not path.is_symlink():
        return None
    mem = load_task_memory(run_root, task_id)
    auth = mem["authoritative"]
    adv = mem["advisory"]
    tel = mem["telemetry"]
    inh = mem.get("inherited")
    return {
        "verified_fact_count": len(mem.get("verified_facts") or []),
        "failed_attempts_count": len(auth.get("failed_attempts") or []),
        "review_issues_count": len(auth.get("review_issues") or []),
        "advisory_next_action": str(adv.get("next_action") or "")[:160] or None,
        "advisory_pending_count": len(adv.get("pending") or []),
        "inherited_from": inh.get("from_parent_task_id") if isinstance(inh, Mapping) else None,
        "telemetry": dict(tel),
    }


def evaluate_task_complexity(
    mem: Mapping[str, Any],
    *,
    task_status: str,
    attempt_status: str | None,
    global_worker_turns_total: int,
) -> dict[str, Any]:
    """Evaluate T05-C diagnostic triggers as a re-evaluation signal (never mechanical split or hard block)."""
    tel = mem.get("telemetry") if isinstance(mem.get("telemetry"), Mapping) else {}
    turns = int(tel.get("worker_turns_used") or 0)
    readonly_turns = int(tel.get("readonly_turns") or 0)
    consec_ro = int(tel.get("consecutive_readonly_turns") or 0)
    err_streak = int(tel.get("repeated_error_streak") or 0)
    max_bytes = int(tel.get("max_owned_file_bytes") or 0)
    dispatches = int(tel.get("dispatch_count") or 0)

    readonly_ratio = round(readonly_turns / turns, 3) if turns > 0 else 0.0
    global_share = round(turns / global_worker_turns_total, 3) if global_worker_turns_total > 0 else 0.0

    metrics = {
        "worker_turns_used": turns,
        "consecutive_readonly_turns": consec_ro,
        "readonly_ratio": readonly_ratio,
        "repeated_error_streak": err_streak,
        "max_owned_file_bytes": max_bytes,
        "dispatch_count": dispatches,
        "global_budget_share": global_share,
    }

    near_completion = (task_status == "frozen") or (attempt_status == "CHECKED")
    if near_completion:
        rec_actions = ["submit_checked_attempt"] if attempt_status == "CHECKED" else []
        return {
            "reevaluation_required": False,
            "near_completion": True,
            "triggers": [],
            "metrics": metrics,
            "recommended_actions": rec_actions,
            "advisory_message": (
                "Task has an active CHECKED attempt; prefer `submit_checked_attempt` over splitting."
                if attempt_status == "CHECKED"
                else "Task is frozen."
            ),
        }

    triggers: list[dict[str, Any]] = []
    if turns > COMPLEXITY_THRESHOLDS["task_turns_gt"]:
        triggers.append({"signal": "task_turns_gt", "value": turns, "threshold": COMPLEXITY_THRESHOLDS["task_turns_gt"]})
    if consec_ro > COMPLEXITY_THRESHOLDS["consecutive_readonly_gt"]:
        triggers.append({
            "signal": "consecutive_readonly_gt",
            "value": consec_ro,
            "threshold": COMPLEXITY_THRESHOLDS["consecutive_readonly_gt"],
        })
    if turns >= COMPLEXITY_THRESHOLDS["readonly_ratio_min_turns"] and readonly_ratio > COMPLEXITY_THRESHOLDS["readonly_ratio_gt"]:
        triggers.append({"signal": "readonly_ratio_gt", "value": readonly_ratio, "threshold": COMPLEXITY_THRESHOLDS["readonly_ratio_gt"]})
    if err_streak >= COMPLEXITY_THRESHOLDS["repeated_error_gte"]:
        triggers.append({"signal": "repeated_error_gte", "value": err_streak, "threshold": COMPLEXITY_THRESHOLDS["repeated_error_gte"]})
    if max_bytes > COMPLEXITY_THRESHOLDS["max_file_bytes_gt"]:
        triggers.append({"signal": "max_file_bytes_gt", "value": max_bytes, "threshold": COMPLEXITY_THRESHOLDS["max_file_bytes_gt"]})
    if dispatches > COMPLEXITY_THRESHOLDS["dispatch_count_gt"]:
        triggers.append({"signal": "dispatch_count_gt", "value": dispatches, "threshold": COMPLEXITY_THRESHOLDS["dispatch_count_gt"]})
    if (
        global_worker_turns_total > 0
        and turns >= COMPLEXITY_THRESHOLDS["global_budget_share_min_turns"]
        and global_share > COMPLEXITY_THRESHOLDS["global_budget_share_gt"]
    ):
        triggers.append({
            "signal": "global_budget_share_gt",
            "value": global_share,
            "threshold": COMPLEXITY_THRESHOLDS["global_budget_share_gt"],
        })

    if not triggers:
        return {
            "reevaluation_required": False,
            "near_completion": False,
            "triggers": [],
            "metrics": metrics,
            "recommended_actions": [],
            "advisory_message": "",
        }

    return {
        "reevaluation_required": True,
        "near_completion": False,
        "triggers": triggers,
        "metrics": metrics,
        "recommended_actions": ["split_task", "inspect_stage_artifact", "invalidate_task", "refine_brief", "continue"],
        "advisory_message": (
            "Complexity/diagnostic threshold triggered ("
            + ", ".join(t["signal"] for t in triggers)
            + "). Re-evaluate whether to split_task, inspect staging draft, repair upstream, refine brief, or continue."
        ),
    }


def _safe_rel_path(raw: Any, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    norm = raw.strip()
    if norm.startswith("/") or "\\" in norm or ".." in norm.split("/"):
        raise ValueError(f"{label} must be a safe relative path without '..' or leading '/': {raw!r}")
    pos = Path(norm).as_posix()
    if pos in {"", "."} or pos.startswith(".beads"):
        raise ValueError(f"{label} is forbidden: {raw!r}")
    if Path(pos).name == "guards.json" or _has_binary_extension(pos):
        raise ValueError(f"{label} cannot inherit binary or guards.json files: {raw!r}")
    return pos


def prepare_split_inheritance_plan(
    run_root: Path,
    *,
    parent_task_id: str,
    parent_owned_files: Sequence[str],
    parent_lease: TaskLease | None,
    subtasks: Sequence[Mapping[str, Any]],
    raw_subtasks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Capture inheritable parent files in memory and validate every subtask's `inherit_files` BEFORE mutating Beads."""
    resolved_root = Path(run_root).resolve()
    cand_dir = resolved_root / "candidate"
    staging_dir = parent_lease.staging_dir.resolve() if parent_lease is not None else None

    captured_bytes: dict[str, bytes] = {}
    captured_hashes: dict[str, str] = {}
    captured_sources: dict[str, str] = {}
    max_file_bytes = DEFAULT_MAX_WRITE_BYTES

    for rel in parent_owned_files:
        norm = Path(str(rel)).as_posix()
        if Path(norm).name == "guards.json" or _has_binary_extension(norm):
            continue
        chosen: Path | None = None
        source_kind = ""
        if staging_dir is not None:
            cand_st = (staging_dir / norm).resolve()
            if (staging_dir / norm).is_symlink():
                raise LeaseViolationError(f"Refusing to inherit symlink in staging: {norm}")
            if cand_st.is_file():
                _assert_no_symlink_chain(staging_dir, cand_st)
                if not cand_st.is_relative_to(staging_dir):
                    raise LeaseViolationError(f"Staging path escapes root: {norm}")
                chosen = cand_st
                source_kind = "staging"
        if chosen is None and cand_dir.is_dir():
            cand_ca = (cand_dir / norm).resolve()
            if (cand_dir / norm).is_symlink():
                raise LeaseViolationError(f"Refusing to inherit symlink in candidate: {norm}")
            if cand_ca.is_file():
                _assert_no_symlink_chain(cand_dir, cand_ca)
                if not cand_ca.is_relative_to(cand_dir):
                    raise LeaseViolationError(f"Candidate path escapes root: {norm}")
                chosen = cand_ca
                source_kind = "candidate"
        if chosen is None:
            continue
        raw = chosen.read_bytes()
        if len(raw) > max_file_bytes:
            raise LeaseViolationError(f"Parent file {norm!r} exceeds {max_file_bytes} byte cap for inheritance")
        if b"\x00" in raw:
            raise LeaseViolationError(f"Parent file {norm!r} contains NUL bytes and cannot be inherited")
        captured_bytes[norm] = raw
        captured_hashes[norm] = sha256_file(chosen)
        captured_sources[norm] = source_kind

    file_mapping_by_sub: dict[str, dict[str, str]] = {}
    for sub, raw_sub in zip(subtasks, raw_subtasks):
        sid = str(sub["id"])
        sub_owned = {Path(str(p)).as_posix() for p in (sub.get("owned_files") or [])}
        if "inherit_files" in raw_sub and raw_sub.get("inherit_files") is not None:
            spec = raw_sub.get("inherit_files")
            if not isinstance(spec, Mapping):
                raise ValueError(f"subtask[{sid}].inherit_files must be a JSON object mapping dst_rel -> src_rel")
            mapping: dict[str, str] = {}
            for dst_raw, src_raw in spec.items():
                dst = _safe_rel_path(dst_raw, f"subtask[{sid}].inherit_files key")
                src = _safe_rel_path(src_raw, f"subtask[{sid}].inherit_files[{dst!r}]")
                if dst not in sub_owned:
                    raise ValueError(
                        f"subtask[{sid}].inherit_files destination {dst!r} must belong to subtask.owned_files {sorted(sub_owned)}"
                    )
                if src not in captured_bytes:
                    raise ValueError(
                        f"subtask[{sid}].inherit_files source {src!r} is not present in captured parent files {sorted(captured_bytes)}"
                    )
                mapping[dst] = src
            file_mapping_by_sub[sid] = mapping
        else:
            file_mapping_by_sub[sid] = {
                dst: dst for dst in sorted(sub_owned) if dst in captured_bytes
            }

    parent_mem = load_task_memory(resolved_root, parent_task_id)
    split_id = f"split-{parent_task_id}-{uuid.uuid4().hex[:10]}"
    return {
        "split_id": split_id,
        "parent_task_id": parent_task_id,
        "parent_lease_id": parent_lease.lease_id if parent_lease is not None else None,
        "captured_bytes": captured_bytes,
        "captured_hashes": captured_hashes,
        "captured_sources": captured_sources,
        "file_mapping_by_sub": file_mapping_by_sub,
        "parent_memory": parent_mem,
    }


def apply_split_inheritance_to_children(
    run_root: Path,
    store,
    *,
    inheritance_plan: Mapping[str, Any],
    subtasks: Sequence[Mapping[str, Any]],
    plan: Mapping[str, Any] | None = None,
    match_window_lines: int = DEFAULT_MATCH_WINDOW_LINES,
) -> dict[str, Any]:
    """Persist immutable split snapshot, seed child task memory, and materialize DRAFT leases for ready children."""
    resolved_root = Path(run_root).resolve()
    split_id = str(inheritance_plan["split_id"])
    parent_id = str(inheritance_plan["parent_task_id"])
    captured_bytes: Mapping[str, bytes] = inheritance_plan["captured_bytes"]
    captured_hashes: Mapping[str, str] = inheritance_plan["captured_hashes"]
    captured_sources: Mapping[str, str] = inheritance_plan["captured_sources"]
    file_mapping_by_sub: Mapping[str, Mapping[str, str]] = inheritance_plan["file_mapping_by_sub"]
    parent_mem: Mapping[str, Any] = inheritance_plan["parent_memory"]

    snap_dir = _split_snapshots_dir(resolved_root) / split_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_manifest_subs: dict[str, dict[str, Any]] = {}

    for sub in subtasks:
        sid = str(sub["id"])
        mapping = dict(file_mapping_by_sub.get(sid) or {})
        sub_files_meta: dict[str, dict[str, str]] = {}
        for dst_rel, src_rel in sorted(mapping.items()):
            raw = captured_bytes[src_rel]
            sha = captured_hashes[src_rel]
            snap_file = (snap_dir / sid / dst_rel).resolve()
            if not snap_file.is_relative_to(snap_dir.resolve()):
                raise ValueError(f"Snapshot destination escapes snapshot dir: {dst_rel!r}")
            snap_file.parent.mkdir(parents=True, exist_ok=True)
            snap_file.write_bytes(raw)
            sub_files_meta[dst_rel] = {
                "source_rel": src_rel,
                "source_origin": str(captured_sources.get(src_rel) or "unknown"),
                "sha256": sha,
                "snapshot_rel": snap_file.relative_to(snap_dir.resolve()).as_posix(),
            }
        snap_manifest_subs[sid] = {"files": sub_files_meta}

    manifest_doc = {
        "version": 1,
        "split_id": split_id,
        "parent_task_id": parent_id,
        "parent_lease_id": inheritance_plan.get("parent_lease_id"),
        "created_at": _utc_now_iso(),
        "subtasks": snap_manifest_subs,
    }
    atomic_json(snap_dir / "manifest.json", manifest_doc)

    parent_auth = parent_mem.get("authoritative") if isinstance(parent_mem.get("authoritative"), Mapping) else {}
    parent_adv = parent_mem.get("advisory") if isinstance(parent_mem.get("advisory"), Mapping) else {}
    raw_facts = list(parent_mem.get("verified_facts") or []) if isinstance(parent_mem.get("verified_facts"), list) else []
    valid_facts, _ = _prune_verified_facts(resolved_root, raw_facts)

    with _serial_lock(resolved_root):
        for sub in subtasks:
            sid = str(sub["id"])
            files_meta = snap_manifest_subs[sid]["files"]
            child_mem = _empty_task_memory(sid)
            child_mem["authoritative"]["objective"] = str(sub.get("title") or "")
            child_mem["authoritative"]["kind"] = str(sub.get("kind") or "")
            child_mem["authoritative"]["claims"] = list(sub.get("claims") or [])
            child_mem["authoritative"]["checks"] = list(sub.get("checks") or [])
            child_mem["authoritative"]["owned_files"] = list(sub.get("owned_files") or [])
            child_mem["authoritative"]["depends_on"] = list(sub.get("depends_on") or [])
            child_mem["verified_facts"] = copy_dict({"v": valid_facts})["v"]
            child_mem["inherited"] = {
                "from_parent_task_id": parent_id,
                "split_id": split_id,
                "inherited_files": {
                    dst: {"source_rel": meta["source_rel"], "sha256": meta["sha256"]}
                    for dst, meta in files_meta.items()
                },
                "materialized_lease_id": None,
                "parent_failed_attempts": list(parent_auth.get("failed_attempts") or [])[-3:],
                "parent_review_issues": list(parent_auth.get("review_issues") or [])[-2:],
                "parent_advisory_notes": list(parent_adv.get("notes") or [])[-4:],
            }
            _save_task_memory_unlocked(resolved_root, sid, child_mem)

    ready_ids = {t["id"] for t in store.read_only_view().ready_tasks()}
    materialized: dict[str, dict[str, Any]] = {}
    deferred: dict[str, list[str]] = {}
    for sub in subtasks:
        sid = str(sub["id"])
        files_meta = snap_manifest_subs[sid]["files"]
        if not files_meta:
            continue
        if sid in ready_ids:
            lease = materialize_inherited_draft_for_task(
                resolved_root,
                store,
                sid,
                plan=plan,
                match_window_lines=match_window_lines,
            )
            if lease is not None:
                materialized[sid] = {
                    "lease_id": lease.lease_id,
                    "attempt_status": "DRAFT",
                    "files": sorted(files_meta.keys()),
                }
        else:
            deferred[sid] = sorted(files_meta.keys())

    return {
        "split_id": split_id,
        "materialized": materialized,
        "deferred": deferred,
    }


def has_pending_inherited_draft(run_root: Path, task_id: str) -> bool:
    """True when `task_id` has captured inherited files that have not yet been materialized into a TaskLease."""
    mem = load_task_memory(run_root, task_id)
    inh = mem.get("inherited")
    if not isinstance(inh, Mapping):
        return False
    files = inh.get("inherited_files")
    return bool(isinstance(files, Mapping) and files and not inh.get("materialized_lease_id"))


def materialize_inherited_draft_for_task(
    run_root: Path,
    store,
    task_id: str,
    *,
    plan: Mapping[str, Any] | None = None,
    match_window_lines: int = DEFAULT_MATCH_WINDOW_LINES,
) -> TaskLease | None:
    """Verify snapshot SHA-256 hashes, mint a fresh DRAFT TaskLease, copy inherited files, and register attempt."""
    from host_execution import register_active_attempt
    from stage_validation import get_intermediate_stage_info

    resolved_root = Path(run_root).resolve()
    mem = load_task_memory(resolved_root, task_id)
    inh = mem.get("inherited")
    if not isinstance(inh, Mapping):
        return None
    files_spec = inh.get("inherited_files")
    if not isinstance(files_spec, Mapping) or not files_spec:
        return None
    if inh.get("materialized_lease_id"):
        return None

    split_id = str(inh.get("split_id") or "").strip()
    if not split_id or "/" in split_id or ".." in split_id:
        raise ValueError(f"Invalid inherited split_id for task {task_id!r}: {split_id!r}")
    snap_dir = (_split_snapshots_dir(resolved_root) / split_id).resolve()
    manifest_path = snap_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing split snapshot manifest for {task_id!r}: {manifest_path}")
    manifest = read_json(manifest_path)
    sub_entry = ((manifest.get("subtasks") or {}).get(task_id) or {}).get("files") or {}

    task = store.read_only_view().get_task(task_id)
    meta = task.get("metadata") or {}
    owned = [str(p) for p in (meta.get("owned_files") or []) if isinstance(p, str)]
    owned_set = set(owned)
    eff_plan: Mapping[str, Any] = plan or {}
    if not eff_plan and (resolved_root / "plan.locked.json").is_file():
        eff_plan = read_json(resolved_root / "plan.locked.json") or {}
    reads = [f"inputs/{asset}" for asset, paths in (eff_plan.get("data_access") or {}).items() if paths]
    for dep_id in (task.get("depends_on") or []):
        dep_info = get_intermediate_stage_info(resolved_root, str(dep_id))
        if dep_info is not None:
            dep_read = dep_info["stage_dir"].rstrip("/") + "/"
            if dep_read not in reads:
                reads.append(dep_read)

    verified_sources: list[tuple[str, Path, str]] = []
    for dst_rel, meta_mem in sorted(files_spec.items()):
        norm_dst = _safe_rel_path(dst_rel, f"inherited[{task_id}]")
        if norm_dst not in owned_set:
            raise ValueError(f"Inherited file {norm_dst!r} is not in task {task_id!r} owned_files {owned}")
        m_entry = sub_entry.get(norm_dst)
        if not isinstance(m_entry, Mapping):
            raise ValueError(f"Split snapshot manifest missing {task_id!r}:{norm_dst}")
        expected_sha = str(m_entry.get("sha256") or "")
        if not expected_sha or expected_sha != str((meta_mem or {}).get("sha256") or ""):
            raise ValueError(f"Inherited hash metadata mismatch for {task_id!r}:{norm_dst}")
        snap_rel = str(m_entry.get("snapshot_rel") or "")
        src_file = (snap_dir / snap_rel).resolve()
        _assert_no_symlink_chain(snap_dir, src_file)
        if not src_file.is_relative_to(snap_dir) or src_file.is_symlink() or not src_file.is_file():
            raise FileNotFoundError(f"Inherited snapshot file missing: {snap_rel}")
        if sha256_file(src_file) != expected_sha:
            raise ValueError(f"Inherited snapshot file hash drifted on disk for {task_id!r}:{norm_dst}")
        verified_sources.append((norm_dst, src_file, expected_sha))

    lease = create_task_lease(
        resolved_root,
        task_id=task_id,
        write_set=owned,
        read_set=reads,
        allow_overwrite=owned,
        match_window_lines=max(1, int(match_window_lines)),
    )
    for norm_dst, src_file, expected_sha in verified_sources:
        dst_file = (lease.staging_dir / norm_dst).resolve()
        if not dst_file.is_relative_to(lease.staging_dir.resolve()):
            raise LeaseViolationError(f"Staging destination escapes staging_dir: {norm_dst!r}")
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        if sha256_file(dst_file) != expected_sha:
            raise ValueError(f"Copied inherited file hash mismatch in staging for {norm_dst!r}")

    # Strictly force status="DRAFT" (never inherit parent CHECKED/frozen!).
    register_active_attempt(resolved_root, lease, preserve_checked_if_same_lease=False)

    with _serial_lock(resolved_root):
        mem2 = sync_task_memory_authoritative_unlocked(resolved_root, task, lease=lease)
        if isinstance(mem2.get("inherited"), dict):
            mem2["inherited"]["materialized_lease_id"] = lease.lease_id
        _save_task_memory_unlocked(resolved_root, task_id, mem2)
    return lease
