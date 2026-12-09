"""T05-F Performance Profiling, Bottleneck Detection, and Numerical Equivalence Gate.

Records host-side per-stage execution metrics (wall time, CPU time, peak RSS, GPU flag,
I/O bytes, and cache hit/miss ratios) into `execution/performance_profile.json`, surfaces
advisory bottleneck signals to the coordinator snapshot, and provides a fail-closed
numerical equivalence gate for verifying optimization proposals without compromising
`clean_verify` independence.
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import os
import resource
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from repo_contract import atomic_json, canonical_sha256, read_json, sha256_file
from stage_review import _serial_lock
from task_staging import _assert_no_symlink_chain

PERFORMANCE_PROFILE_FILENAME = "performance_profile.json"
PERF_BASELINES_DIRNAME = "perf_baselines"
DEFAULT_EQUIV_RTOL = 1e-5
DEFAULT_EQUIV_ATOL = 1e-6

PERF_THRESHOLDS: dict[str, float] = {
    "full_stage_wall_gt": 300.0,
    "check_stage_wall_gt": 60.0,
    "stage_wall_share_gt": 0.50,
    "min_total_wall_for_share": 30.0,
    "repeat_recompute_gte": 3.0,
    "max_rss_mb_gt": 16384.0,
}

_MAX_HISTORY_PER_TASK = 10
_VALID_MODES = frozenset({"check", "full", "clean_verify"})


class NumericalEquivalenceError(RuntimeError):
    """Raised when baseline vs candidate output fails numerical equivalence or safety checks."""

    def __init__(self, error_code: str, message: str, *, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.report = report or {}


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _safe_id(raw: str, label: str = "task_id") -> str:
    val = str(raw or "").strip()
    if not val or "/" in val or "\\" in val or ".." in val or "\x00" in val:
        raise ValueError(f"Invalid {label}: {raw!r}")
    return val


def _profile_path(run_root: Path) -> Path:
    return Path(run_root).resolve() / "execution" / PERFORMANCE_PROFILE_FILENAME


def _baselines_root(run_root: Path) -> Path:
    return Path(run_root).resolve() / "execution" / PERF_BASELINES_DIRNAME


def _empty_profile() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": _utc_now_iso(),
        "tasks": {},
        "baselines": {},
    }


def _empty_task_record(task_id: str, stage_dir: str | None = None) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "stage_dir": stage_dir,
        "execution_count": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "cache_hit_ratio": 0.0,
        "wall_seconds_total": 0.0,
        "check_wall_seconds": 0.0,
        "full_wall_seconds": 0.0,
        "clean_verify_wall_seconds": 0.0,
        "last_wall_seconds": 0.0,
        "cpu_user_seconds_total": 0.0,
        "cpu_system_seconds_total": 0.0,
        "max_rss_mb": 0.0,
        "gpu_used": False,
        "last_input_bytes": 0,
        "last_output_bytes": 0,
        "last_output_file_count": 0,
        "last_mode": None,
        "last_exit_code": 0,
        "history": [],
        "last_equivalence_check": None,
    }


def measure_dir_stats(path: Path | None) -> tuple[int, int]:
    """Recursively return `(total_bytes, file_count)` for regular files, skipping symlinks."""
    if path is None:
        return 0, 0
    root = Path(path)
    if root.is_symlink() or not root.exists():
        return 0, 0
    if root.is_file():
        return int(root.stat().st_size), 1
    if not root.is_dir():
        return 0, 0

    total_bytes = 0
    file_count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        dirnames[:] = [d for d in sorted(dirnames) if not (dp / d).is_symlink()]
        for fname in sorted(filenames):
            fp = dp / fname
            if fp.is_symlink():
                continue
            try:
                st = fp.lstat()
            except OSError:
                continue
            total_bytes += int(st.st_size)
            file_count += 1
    return total_bytes, file_count


def capture_rusage_snapshot() -> tuple[float, float, float]:
    """Return `(ru_utime, ru_stime, max_rss_mb)` from `resource.getrusage(RUSAGE_CHILDREN)`."""
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    max_rss_mb = float(ru.ru_maxrss) / divisor if ru.ru_maxrss else 0.0
    return float(ru.ru_utime), float(ru.ru_stime), max_rss_mb


def diff_rusage_snapshot(
    before: tuple[float, float, float],
    after: tuple[float, float, float],
) -> dict[str, float]:
    """Compute bounded child CPU deltas and peak RSS in MB between two `rusage` snapshots."""
    return {
        "cpu_user_seconds": round(max(0.0, float(after[0]) - float(before[0])), 6),
        "cpu_system_seconds": round(max(0.0, float(after[1]) - float(before[1])), 6),
        "max_rss_mb": round(max(0.0, float(after[2])), 3),
    }


def load_performance_profile(run_root: Path) -> dict[str, Any]:
    """Load `execution/performance_profile.json` if present, otherwise return empty v1 schema."""
    path = _profile_path(run_root)
    if not path.is_file() or path.is_symlink():
        return _empty_profile()
    data = read_json(path)
    if not isinstance(data, dict):
        return _empty_profile()
    base = _empty_profile()
    base["updated_at"] = data.get("updated_at") or base["updated_at"]
    if isinstance(data.get("tasks"), dict):
        base["tasks"] = dict(data["tasks"])
    if isinstance(data.get("baselines"), dict):
        base["baselines"] = dict(data["baselines"])
    return base


def record_stage_performance_unlocked(
    run_root: Path,
    task_id: str,
    *,
    mode: str,
    wall_seconds: float,
    cpu_user_seconds: float = 0.0,
    cpu_system_seconds: float = 0.0,
    max_rss_mb: float = 0.0,
    gpu_used: bool = False,
    input_bytes: int = 0,
    output_bytes: int = 0,
    output_file_count: int = 0,
    cache_hit: bool = False,
    exit_code: int = 0,
    stage_dir: str | None = None,
) -> dict[str, Any]:
    """Append one stage execution sample into `performance_profile.json` (caller holds lock)."""
    tid = _safe_id(task_id)
    norm_mode = str(mode or "").strip()
    if norm_mode not in _VALID_MODES:
        raise ValueError(f"Unsupported performance recording mode: {mode!r}")

    profile = load_performance_profile(run_root)
    tasks = profile.setdefault("tasks", {})
    rec = dict(_empty_task_record(tid, stage_dir=stage_dir))
    existing = tasks.get(tid)
    if isinstance(existing, dict):
        rec.update(existing)
    if stage_dir and not rec.get("stage_dir"):
        rec["stage_dir"] = stage_dir

    w_sec = max(0.0, float(wall_seconds))
    u_sec = max(0.0, float(cpu_user_seconds))
    s_sec = max(0.0, float(cpu_system_seconds))
    rss_mb = max(0.0, float(max_rss_mb))

    rec["execution_count"] = int(rec.get("execution_count") or 0) + 1
    if cache_hit:
        rec["cache_hits"] = int(rec.get("cache_hits") or 0) + 1
    else:
        rec["cache_misses"] = int(rec.get("cache_misses") or 0) + 1
    total_execs = max(1, int(rec["execution_count"]))
    rec["cache_hit_ratio"] = round(float(rec["cache_hits"]) / float(total_execs), 4)

    rec["wall_seconds_total"] = round(float(rec.get("wall_seconds_total") or 0.0) + w_sec, 6)
    mode_key = {
        "check": "check_wall_seconds",
        "full": "full_wall_seconds",
        "clean_verify": "clean_verify_wall_seconds",
    }[norm_mode]
    rec[mode_key] = round(float(rec.get(mode_key) or 0.0) + w_sec, 6)
    rec["last_wall_seconds"] = round(w_sec, 6)

    rec["cpu_user_seconds_total"] = round(float(rec.get("cpu_user_seconds_total") or 0.0) + u_sec, 6)
    rec["cpu_system_seconds_total"] = round(float(rec.get("cpu_system_seconds_total") or 0.0) + s_sec, 6)
    rec["max_rss_mb"] = round(max(float(rec.get("max_rss_mb") or 0.0), rss_mb), 3)
    rec["gpu_used"] = bool(rec.get("gpu_used")) or bool(gpu_used)

    rec["last_input_bytes"] = max(0, int(input_bytes))
    rec["last_output_bytes"] = max(0, int(output_bytes))
    rec["last_output_file_count"] = max(0, int(output_file_count))
    rec["last_mode"] = norm_mode
    rec["last_exit_code"] = int(exit_code)

    hist = list(rec.get("history") or [])
    hist.append({
        "time": _utc_now_iso(),
        "mode": norm_mode,
        "wall_seconds": round(w_sec, 6),
        "cpu_user_seconds": round(u_sec, 6),
        "cpu_system_seconds": round(s_sec, 6),
        "max_rss_mb": round(rss_mb, 3),
        "gpu_used": bool(gpu_used),
        "input_bytes": max(0, int(input_bytes)),
        "output_bytes": max(0, int(output_bytes)),
        "output_file_count": max(0, int(output_file_count)),
        "cache_hit": bool(cache_hit),
        "exit_code": int(exit_code),
    })
    rec["history"] = hist[-_MAX_HISTORY_PER_TASK:]

    tasks[tid] = rec
    profile["updated_at"] = _utc_now_iso()
    out_path = _profile_path(run_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out_path, profile)
    return rec


def record_stage_performance(run_root: Path, task_id: str, **kwargs: Any) -> dict[str, Any]:
    """Acquire `_serial_lock(run_root)` and record one stage performance sample."""
    with _serial_lock(Path(run_root)):
        return record_stage_performance_unlocked(Path(run_root), task_id, **kwargs)


def evaluate_performance_bottlenecks(
    run_root_or_profile: Path | Mapping[str, Any],
    *,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Summarize tracked compute metrics and emit advisory bottleneck signals."""
    if isinstance(run_root_or_profile, Path):
        profile = load_performance_profile(run_root_or_profile)
    else:
        profile = dict(run_root_or_profile)
    cfg = {**PERF_THRESHOLDS, **(dict(thresholds) if thresholds else {})}
    raw_tasks = profile.get("tasks") or {}
    tasks: dict[str, Any] = dict(raw_tasks) if isinstance(raw_tasks, Mapping) else {}

    total_wall = round(sum(float((t or {}).get("wall_seconds_total") or 0.0) for t in tasks.values()), 6)
    task_count = len(tasks)
    compact_tasks: dict[str, dict[str, Any]] = {}
    bottlenecks: list[dict[str, Any]] = []

    for tid in sorted(tasks):
        rec = tasks[tid]
        if not isinstance(rec, Mapping):
            continue
        w_total = float(rec.get("wall_seconds_total") or 0.0)
        w_check = float(rec.get("check_wall_seconds") or 0.0)
        w_full = float(rec.get("full_wall_seconds") or 0.0)
        w_clean = float(rec.get("clean_verify_wall_seconds") or 0.0)
        share = round((w_total / total_wall) if total_wall > 0.0 else 0.0, 4)
        exec_cnt = int(rec.get("execution_count") or 0)
        hit_ratio = float(rec.get("cache_hit_ratio") or 0.0)
        max_rss = float(rec.get("max_rss_mb") or 0.0)

        compact_tasks[tid] = {
            "wall_seconds_total": round(w_total, 4),
            "check_wall_seconds": round(w_check, 4),
            "full_wall_seconds": round(w_full, 4),
            "clean_verify_wall_seconds": round(w_clean, 4),
            "wall_share": share,
            "execution_count": exec_cnt,
            "cache_hits": int(rec.get("cache_hits") or 0),
            "cache_misses": int(rec.get("cache_misses") or 0),
            "cache_hit_ratio": hit_ratio,
            "max_rss_mb": round(max_rss, 3),
            "gpu_used": bool(rec.get("gpu_used")),
            "last_input_bytes": int(rec.get("last_input_bytes") or 0),
            "last_output_bytes": int(rec.get("last_output_bytes") or 0),
        }

        triggers: list[str] = []
        if w_full > cfg["full_stage_wall_gt"]:
            triggers.append(f"full_stage_wall={w_full:.1f}s>{cfg['full_stage_wall_gt']:.0f}s")
        if w_check > cfg["check_stage_wall_gt"]:
            triggers.append(f"check_stage_wall={w_check:.1f}s>{cfg['check_stage_wall_gt']:.0f}s")
        if (
            task_count >= 2
            and total_wall >= cfg["min_total_wall_for_share"]
            and share > cfg["stage_wall_share_gt"]
        ):
            triggers.append(f"stage_wall_share={share:.0%}>{cfg['stage_wall_share_gt']:.0%}")
        if exec_cnt >= int(cfg["repeat_recompute_gte"]) and hit_ratio < 0.25:
            triggers.append(f"repeat_recompute={exec_cnt}(cache_hit_ratio={hit_ratio:.0%})")
        if max_rss > cfg["max_rss_mb_gt"]:
            triggers.append(f"max_rss_mb={max_rss:.1f}>{cfg['max_rss_mb_gt']:.0f}")

        if triggers:
            bottlenecks.append({
                "task_id": tid,
                "triggers": triggers,
                "wall_seconds": round(w_total, 4),
                "wall_share": share,
                "recommended_actions": [
                    "Vectorize inner loops / hoist invariant decompositions across ROIs or folds",
                    "Invalidate via invalidate_task(..., capture_baseline=True) before optimizing",
                    "Verify numerical equivalence against captured baseline while keeping clean_verify independent",
                ],
                "advisory_message": (
                    f"Advisory bottleneck for {tid!r} ({', '.join(triggers)}): consider algorithmic optimization "
                    "followed by numerical equivalence verification against a captured baseline."
                ),
            })

    return {
        "total_wall_seconds": round(total_wall, 4),
        "task_count": task_count,
        "bottleneck_count": len(bottlenecks),
        "bottlenecks": bottlenecks,
        "tasks": compact_tasks,
    }


def _scan_safe_files(
    root: Path,
    *,
    ignore_files: tuple[str, ...] = ("guards.json",),
) -> dict[str, Path]:
    """Enumerate relative regular files under `root`, failing closed on any symlink."""
    target = Path(root)
    if target.is_symlink():
        raise NumericalEquivalenceError("EQUIVALENCE_SECURITY_ERROR", f"Root path is a symlink: {target}")
    try:
        _assert_no_symlink_chain(target.parent, target)
    except Exception as exc:  # noqa: BLE001
        raise NumericalEquivalenceError("EQUIVALENCE_SECURITY_ERROR", f"Symlink in comparison root: {exc}") from exc
    if not target.is_dir():
        raise NumericalEquivalenceError("EQUIVALENCE_SECURITY_ERROR", f"Directory does not exist: {target}")

    ignored = set(ignore_files)
    files: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        dp = Path(dirpath)
        for d in sorted(dirnames):
            if (dp / d).is_symlink():
                raise NumericalEquivalenceError(
                    "EQUIVALENCE_SECURITY_ERROR",
                    f"Refusing symlink directory inside comparison tree: {(dp / d).name}",
                )
        dirnames.sort()
        for fname in sorted(filenames):
            fp = dp / fname
            if fp.is_symlink():
                raise NumericalEquivalenceError(
                    "EQUIVALENCE_SECURITY_ERROR",
                    f"Refusing symlink file inside comparison tree: {fp.relative_to(target).as_posix()}",
                )
            rel = fp.relative_to(target).as_posix()
            if rel in ignored or Path(rel).name in ignored:
                continue
            files[rel] = fp
    return files


def capture_optimization_baseline(
    run_root: Path,
    task_id: str,
    out_dir: Path,
    *,
    mode: str = "full",
    ignore_files: tuple[str, ...] = ("guards.json",),
) -> dict[str, Any]:
    """Snapshot stage outputs under `execution/perf_baselines/` prior to optimization."""
    tid = _safe_id(task_id)
    src_files = _scan_safe_files(Path(out_dir), ignore_files=ignore_files)
    if not src_files:
        raise NumericalEquivalenceError(
            "EQUIVALENCE_SECURITY_ERROR",
            f"Cannot capture optimization baseline from empty directory: {out_dir}",
        )

    baseline_id = f"{tid}-{uuid.uuid4().hex[:10]}"
    base_dir = _baselines_root(run_root) / baseline_id
    files_dir = base_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=False)

    file_hashes: dict[str, str] = {}
    for rel, src in src_files.items():
        dst = files_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        file_hashes[rel] = sha256_file(dst)

    manifest = {
        "version": 1,
        "baseline_id": baseline_id,
        "task_id": tid,
        "mode": str(mode or "full"),
        "created_at": _utc_now_iso(),
        "files_dir": files_dir.resolve().relative_to(Path(run_root).resolve()).as_posix(),
        "files": file_hashes,
        "tree_hash": canonical_sha256(file_hashes),
    }
    manifest_path = base_dir / "manifest.json"
    atomic_json(manifest_path, manifest)

    with _serial_lock(Path(run_root)):
        profile = load_performance_profile(run_root)
        baselines = profile.setdefault("baselines", {})
        baselines[tid] = {
            "baseline_id": baseline_id,
            "mode": manifest["mode"],
            "created_at": manifest["created_at"],
            "manifest_path": manifest_path.resolve().relative_to(Path(run_root).resolve()).as_posix(),
            "files_dir": manifest["files_dir"],
            "tree_hash": manifest["tree_hash"],
            "file_count": len(file_hashes),
        }
        profile["updated_at"] = _utc_now_iso()
        prof_path = _profile_path(run_root)
        prof_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(prof_path, profile)

    return manifest


def _try_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _compare_numeric_scalars(
    a: float,
    b: float,
    *,
    rtol: float,
    atol: float,
    stats: dict[str, float],
) -> tuple[bool, str | None]:
    if not math.isfinite(a) or not math.isfinite(b):
        return False, f"non-finite value ({a!r} vs {b!r})"
    abs_diff = abs(a - b)
    rel_diff = abs_diff / max(abs(b), abs(a), 1e-30) if abs_diff > 0.0 else 0.0
    stats["max_abs_diff"] = max(stats["max_abs_diff"], abs_diff)
    stats["max_rel_diff"] = max(stats["max_rel_diff"], rel_diff)
    if not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
        return False, f"float drift abs={abs_diff:.3e} rel={rel_diff:.3e} ({a!r} vs {b!r})"
    return True, None


def _compare_delimited_file(
    rel: str,
    b_path: Path,
    c_path: Path,
    *,
    delimiter: str,
    rtol: float,
    atol: float,
    stats: dict[str, float],
    mismatches: list[dict[str, Any]],
) -> None:
    with b_path.open("r", encoding="utf-8", newline="") as fb:
        rows_b = list(csv.reader(fb, delimiter=delimiter))
    with c_path.open("r", encoding="utf-8", newline="") as fc:
        rows_c = list(csv.reader(fc, delimiter=delimiter))
    if not rows_b and not rows_c:
        return
    if not rows_b or not rows_c:
        mismatches.append({"file": rel, "reason": "empty vs non-empty table"})
        return
    if rows_b[0] != rows_c[0]:
        mismatches.append({
            "file": rel,
            "reason": f"header mismatch: baseline={rows_b[0]} candidate={rows_c[0]}",
        })
        return
    if len(rows_b) != len(rows_c):
        mismatches.append({
            "file": rel,
            "reason": f"row_count mismatch: baseline={len(rows_b) - 1} candidate={len(rows_c) - 1}",
        })
        return
    header = rows_b[0]
    for r_idx, (rb, rc) in enumerate(zip(rows_b[1:], rows_c[1:]), start=1):
        if len(rb) != len(rc):
            mismatches.append({"file": rel, "row": r_idx, "reason": "column count mismatch"})
            return
        for c_idx, (sb, sc) in enumerate(zip(rb, rc)):
            col = header[c_idx] if c_idx < len(header) else str(c_idx)
            fa = _try_float(sb)
            fb = _try_float(sc)
            if fa is not None and fb is not None:
                ok, err = _compare_numeric_scalars(fa, fb, rtol=rtol, atol=atol, stats=stats)
                if not ok:
                    mismatches.append({"file": rel, "row": r_idx, "column": col, "reason": err})
                    return
            elif sb != sc:
                mismatches.append({
                    "file": rel,
                    "row": r_idx,
                    "column": col,
                    "reason": f"string/value mismatch: {sb!r} vs {sc!r}",
                })
                return


def _compare_npz_file(
    rel: str,
    b_path: Path,
    c_path: Path,
    *,
    rtol: float,
    atol: float,
    stats: dict[str, float],
    mismatches: list[dict[str, Any]],
) -> None:
    try:
        with np.load(b_path, allow_pickle=False) as zb, np.load(c_path, allow_pickle=False) as zc:
            keys_b = set(zb.files)
            keys_c = set(zc.files)
            if keys_b != keys_c:
                mismatches.append({
                    "file": rel,
                    "reason": (
                        f"npz key mismatch: missing={sorted(keys_b - keys_c)}, "
                        f"extra={sorted(keys_c - keys_b)}"
                    ),
                })
                return
            for key in sorted(keys_b):
                ab = zb[key]
                ac = zc[key]
                if ab.shape != ac.shape:
                    mismatches.append({
                        "file": rel,
                        "key": key,
                        "reason": f"shape mismatch: baseline={ab.shape} candidate={ac.shape}",
                    })
                    return
                if ab.dtype.kind in ("f", "c") or ac.dtype.kind in ("f", "c"):
                    if ab.dtype.kind == "b" or ac.dtype.kind == "b":
                        mismatches.append({"file": rel, "key": key, "reason": "dtype bool vs float mismatch"})
                        return
                    if not np.all(np.isfinite(ab)) or not np.all(np.isfinite(ac)):
                        mismatches.append({"file": rel, "key": key, "reason": "non-finite value (NaN/Inf)"})
                        return
                    diff = np.abs(ab.astype(np.float64) - ac.astype(np.float64)) if ab.dtype.kind == "f" and ac.dtype.kind == "f" else np.abs(ab - ac)
                    if diff.size > 0:
                        abs_diff = float(np.max(diff))
                        denom = np.maximum(np.maximum(np.abs(ab), np.abs(ac)), 1e-30)
                        rel_diff = float(np.max(diff / denom)) if abs_diff > 0.0 else 0.0
                        stats["max_abs_diff"] = max(stats["max_abs_diff"], abs_diff)
                        stats["max_rel_diff"] = max(stats["max_rel_diff"], rel_diff)
                    if not np.allclose(ab, ac, rtol=rtol, atol=atol, equal_nan=False):
                        mismatches.append({
                            "file": rel,
                            "key": key,
                            "reason": f"array values exceed rtol={rtol}, atol={atol}",
                        })
                        return
                else:
                    if (ab.dtype.kind == "b") != (ac.dtype.kind == "b"):
                        mismatches.append({"file": rel, "key": key, "reason": "dtype bool mismatch"})
                        return
                    if not np.array_equal(ab, ac):
                        mismatches.append({"file": rel, "key": key, "reason": "exact array equality failed"})
                        return
    except ValueError as exc:
        mismatches.append({"file": rel, "reason": f"failed to load npz safely: {exc}"})


def _compare_json_values(
    rel: str,
    vb: Any,
    vc: Any,
    jpath: str,
    *,
    rtol: float,
    atol: float,
    stats: dict[str, float],
    mismatches: list[dict[str, Any]],
) -> bool:
    if isinstance(vb, dict) and isinstance(vc, dict):
        kb, kc = set(vb.keys()), set(vc.keys())
        if kb != kc:
            mismatches.append({
                "file": rel,
                "json_path": jpath,
                "reason": f"dict keys mismatch: missing={sorted(kb - kc)}, extra={sorted(kc - kb)}",
            })
            return False
        for k in sorted(kb):
            if not _compare_json_values(
                rel, vb[k], vc[k], f"{jpath}.{k}", rtol=rtol, atol=atol, stats=stats, mismatches=mismatches
            ):
                return False
        return True
    if isinstance(vb, list) and isinstance(vc, list):
        if len(vb) != len(vc):
            mismatches.append({
                "file": rel,
                "json_path": jpath,
                "reason": f"list length mismatch: baseline={len(vb)} candidate={len(vc)}",
            })
            return False
        for idx, (eb, ec) in enumerate(zip(vb, vc)):
            if not _compare_json_values(
                rel, eb, ec, f"{jpath}[{idx}]", rtol=rtol, atol=atol, stats=stats, mismatches=mismatches
            ):
                return False
        return True
    # Check bool strictly before int/float because bool subclasses int in Python.
    if isinstance(vb, bool) or isinstance(vc, bool):
        if not (isinstance(vb, bool) and isinstance(vc, bool) and vb is vc):
            mismatches.append({
                "file": rel,
                "json_path": jpath,
                "reason": f"bool/type mismatch: {vb!r} vs {vc!r}",
            })
            return False
        return True
    if isinstance(vb, (int, float)) and isinstance(vc, (int, float)):
        if isinstance(vb, int) and isinstance(vc, int):
            if vb != vc:
                mismatches.append({
                    "file": rel,
                    "json_path": jpath,
                    "reason": f"int mismatch: {vb!r} vs {vc!r}",
                })
                return False
            return True
        ok, err = _compare_numeric_scalars(float(vb), float(vc), rtol=rtol, atol=atol, stats=stats)
        if not ok:
            mismatches.append({"file": rel, "json_path": jpath, "reason": err})
            return False
        return True
    if type(vb) is not type(vc) or vb != vc:
        mismatches.append({
            "file": rel,
            "json_path": jpath,
            "reason": f"value mismatch: {vb!r} vs {vc!r}",
        })
        return False
    return True


def _compare_json_file(
    rel: str,
    b_path: Path,
    c_path: Path,
    *,
    rtol: float,
    atol: float,
    stats: dict[str, float],
    mismatches: list[dict[str, Any]],
) -> None:
    try:
        vb = json.loads(b_path.read_text(encoding="utf-8"))
        vc = json.loads(c_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        mismatches.append({"file": rel, "reason": f"invalid JSON: {exc}"})
        return
    _compare_json_values(rel, vb, vc, "$", rtol=rtol, atol=atol, stats=stats, mismatches=mismatches)


def verify_numerical_equivalence(
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    rtol: float = DEFAULT_EQUIV_RTOL,
    atol: float = DEFAULT_EQUIV_ATOL,
    ignore_files: tuple[str, ...] = ("guards.json",),
) -> dict[str, Any]:
    """Compare baseline vs candidate stage output directories deterministically and fail-closed."""
    base_files = _scan_safe_files(Path(baseline_dir), ignore_files=ignore_files)
    cand_files = _scan_safe_files(Path(candidate_dir), ignore_files=ignore_files)

    base_hashes = {rel: sha256_file(fp) for rel, fp in base_files.items()}
    cand_hashes = {rel: sha256_file(fp) for rel, fp in cand_files.items()}
    baseline_tree_hash = canonical_sha256(base_hashes)
    candidate_tree_hash = canonical_sha256(cand_hashes)

    mismatches: list[dict[str, Any]] = []
    missing = sorted(set(base_files) - set(cand_files))
    extra = sorted(set(cand_files) - set(base_files))
    for rel in missing:
        mismatches.append({"file": rel, "reason": "missing in candidate outputs"})
    for rel in extra:
        mismatches.append({"file": rel, "reason": "unexpected extra file in candidate outputs"})

    stats = {"max_abs_diff": 0.0, "max_rel_diff": 0.0}
    common = sorted(set(base_files) & set(cand_files))
    for rel in common:
        bp = base_files[rel]
        cp = cand_files[rel]
        suffix = bp.suffix.lower()
        if suffix in {".csv", ".tsv"}:
            _compare_delimited_file(
                rel, bp, cp, delimiter="\t" if suffix == ".tsv" else ",",
                rtol=rtol, atol=atol, stats=stats, mismatches=mismatches,
            )
        elif suffix == ".npz":
            _compare_npz_file(rel, bp, cp, rtol=rtol, atol=atol, stats=stats, mismatches=mismatches)
        elif suffix == ".json":
            _compare_json_file(rel, bp, cp, rtol=rtol, atol=atol, stats=stats, mismatches=mismatches)
        elif base_hashes[rel] != cand_hashes[rel]:
            mismatches.append({
                "file": rel,
                "reason": f"byte sha256 mismatch: {base_hashes[rel][:12]} vs {cand_hashes[rel][:12]}",
            })

    report_body = {
        "equivalent": len(mismatches) == 0 and len(common) > 0,
        "rtol": float(rtol),
        "atol": float(atol),
        "files_compared": len(common),
        "max_abs_diff": round(float(stats["max_abs_diff"]), 12),
        "max_rel_diff": round(float(stats["max_rel_diff"]), 12),
        "mismatches": mismatches,
        "baseline_tree_hash": baseline_tree_hash,
        "candidate_tree_hash": candidate_tree_hash,
    }
    if not common and not mismatches:
        report_body["mismatches"].append({"file": "", "reason": "no comparable output files found"})
        report_body["equivalent"] = False
    report_body["report_sha256"] = canonical_sha256(report_body)
    return report_body


def assert_numerical_equivalence(
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    rtol: float = DEFAULT_EQUIV_RTOL,
    atol: float = DEFAULT_EQUIV_ATOL,
    ignore_files: tuple[str, ...] = ("guards.json",),
) -> dict[str, Any]:
    """Verify numerical equivalence and raise `NumericalEquivalenceError` if not equivalent."""
    report = verify_numerical_equivalence(
        baseline_dir,
        candidate_dir,
        rtol=rtol,
        atol=atol,
        ignore_files=ignore_files,
    )
    if not report["equivalent"]:
        first = report["mismatches"][0] if report["mismatches"] else {}
        raise NumericalEquivalenceError(
            "NUMERICAL_EQUIVALENCE_FAILED",
            f"Optimization numerical equivalence failed ({len(report['mismatches'])} mismatch(es), "
            f"first={first})",
            report=report,
        )
    return report


def verify_stage_optimization_equivalence(
    run_root: Path,
    task_id: str,
    candidate_out_dir: Path,
    *,
    baseline_id: str | None = None,
    rtol: float = DEFAULT_EQUIV_RTOL,
    atol: float = DEFAULT_EQUIV_ATOL,
    ignore_files: tuple[str, ...] = ("guards.json",),
) -> dict[str, Any]:
    """Verify candidate outputs against a previously captured stage optimization baseline."""
    tid = _safe_id(task_id)
    run_path = Path(run_root).resolve()
    profile = load_performance_profile(run_path)
    if baseline_id:
        bid = _safe_id(baseline_id, label="baseline_id")
        manifest_path = _baselines_root(run_path) / bid / "manifest.json"
    else:
        entry = (profile.get("baselines") or {}).get(tid)
        if not isinstance(entry, dict) or not entry.get("manifest_path"):
            raise NumericalEquivalenceError(
                "EQUIVALENCE_SECURITY_ERROR",
                f"No captured optimization baseline found for task {tid!r}",
            )
        manifest_path = (run_path / str(entry["manifest_path"])).resolve()
        bid = str(entry.get("baseline_id") or "")

    if not manifest_path.is_relative_to(run_path) or manifest_path.is_symlink() or not manifest_path.is_file():
        raise NumericalEquivalenceError(
            "EQUIVALENCE_SECURITY_ERROR",
            f"Invalid optimization baseline manifest path: {manifest_path}",
        )
    manifest = read_json(manifest_path)
    if manifest.get("task_id") != tid:
        raise NumericalEquivalenceError(
            "EQUIVALENCE_SECURITY_ERROR",
            f"Baseline {bid!r} belongs to task {manifest.get('task_id')!r}, not {tid!r}",
        )
    files_dir = (run_path / str(manifest["files_dir"])).resolve()
    if not files_dir.is_relative_to(run_path):
        raise NumericalEquivalenceError("EQUIVALENCE_SECURITY_ERROR", "Baseline files directory escapes run_root")

    # Verify baseline snapshot wasn't tampered with after capture.
    snap_files = _scan_safe_files(files_dir, ignore_files=ignore_files)
    snap_hashes = {rel: sha256_file(fp) for rel, fp in snap_files.items()}
    if canonical_sha256(snap_hashes) != manifest.get("tree_hash"):
        raise NumericalEquivalenceError(
            "EQUIVALENCE_SECURITY_ERROR",
            f"Captured optimization baseline {bid!r} hash mismatch; refusing tampered baseline",
        )

    report = verify_numerical_equivalence(
        files_dir,
        Path(candidate_out_dir),
        rtol=rtol,
        atol=atol,
        ignore_files=ignore_files,
    )
    report_out = {
        **report,
        "task_id": tid,
        "baseline_id": bid,
        "verified_at": _utc_now_iso(),
    }
    eq_path = _baselines_root(run_path) / bid / f"equivalence-{uuid.uuid4().hex[:8]}.json"
    atomic_json(eq_path, report_out)
    eq_rel = eq_path.resolve().relative_to(run_path).as_posix()

    with _serial_lock(run_path):
        prof = load_performance_profile(run_path)
        tasks = prof.setdefault("tasks", {})
        t_rec = dict(_empty_task_record(tid))
        if isinstance(tasks.get(tid), dict):
            t_rec.update(tasks[tid])
        t_rec["last_equivalence_check"] = {
            "baseline_id": bid,
            "equivalent": report_out["equivalent"],
            "max_abs_diff": report_out["max_abs_diff"],
            "max_rel_diff": report_out["max_rel_diff"],
            "report_path": eq_rel,
            "report_sha256": report_out["report_sha256"],
            "verified_at": report_out["verified_at"],
        }
        tasks[tid] = t_rec
        prof["updated_at"] = _utc_now_iso()
        atomic_json(_profile_path(run_path), prof)

    return {**report_out, "report_path": eq_rel}


__all__ = [
    "DEFAULT_EQUIV_ATOL",
    "DEFAULT_EQUIV_RTOL",
    "NumericalEquivalenceError",
    "PERFORMANCE_PROFILE_FILENAME",
    "PERF_BASELINES_DIRNAME",
    "PERF_THRESHOLDS",
    "assert_numerical_equivalence",
    "capture_optimization_baseline",
    "capture_rusage_snapshot",
    "diff_rusage_snapshot",
    "evaluate_performance_bottlenecks",
    "load_performance_profile",
    "measure_dir_stats",
    "record_stage_performance",
    "record_stage_performance_unlocked",
    "verify_numerical_equivalence",
    "verify_stage_optimization_equivalence",
]
