"""T05-E Domain-Agnostic Declarative Host Verification & Evidence Contracts.

Evaluates deterministic structural, ID, coverage, grouping, numerical bounds, and array
invariants declared under `plan["declarative_checks"]` on stage outputs (CSV/TSV, JSON, NPZ)
without coupling the host core to any specific cognitive neuroscience modality.
"""
from __future__ import annotations

import collections
import csv
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from repo_contract import canonical_sha256, sha256_file
from task_staging import _assert_no_symlink_chain

DECLARATIVE_RULE_TYPES = frozenset({
    "schema_columns",
    "no_duplicate_keys",
    "set_disjoint",
    "group_completeness",
    "sample_coverage",
    "value_bounds",
    "array_contract",
})
_VALID_MODES = frozenset({"check", "full", "clean_verify"})
_CROSS_STAGE_PREFIX = "@stages/"
_ARTIFACT_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,80}")


class DeclarativeCheckError(ValueError):
    """Raised when declarative_checks specification or evaluation fails closed."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


def _validate_artifact_ref(raw_ref: Any, label: str) -> str:
    if not isinstance(raw_ref, str) or not raw_ref.strip():
        raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"{label} must be a non-empty artifact reference")
    ref = raw_ref.strip()
    if ref.startswith("/") or "\\" in ref or "\x00" in ref or ".." in ref.split("/"):
        raise DeclarativeCheckError("UNSAFE_ARTIFACT_REF", f"{label} contains forbidden path components: {raw_ref!r}")
    if ref.startswith(_CROSS_STAGE_PREFIX):
        rest = ref[len(_CROSS_STAGE_PREFIX):]
        parts = rest.split("/", 1)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise DeclarativeCheckError(
                "INVALID_DECLARATIVE_SPEC",
                f"{label} cross-stage ref must follow '@stages/<dep_id>/<rel_path>': {raw_ref!r}",
            )
        rel_part = parts[1].strip()
    else:
        rel_part = ref
    if Path(rel_part).name == "guards.json":
        raise DeclarativeCheckError("FORBIDDEN_ARTIFACT_REF", f"{label} cannot reference protected guards.json")
    return ref


def validate_declarative_checks_spec(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate and normalize `plan.get('declarative_checks')` (no-op empty list when absent)."""
    raw = plan.get("declarative_checks")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", "plan.declarative_checks must be a list")

    seen_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"declarative_checks[{idx}] must be an object")
        cid = str(item.get("id") or "").strip()
        if not cid or cid in seen_ids:
            raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"Duplicate or empty declarative check id: {cid!r}")
        seen_ids.add(cid)
        rule = str(item.get("rule") or "").strip()
        if rule not in DECLARATIVE_RULE_TYPES:
            raise DeclarativeCheckError(
                "INVALID_DECLARATIVE_SPEC",
                f"declarative_checks[{cid!r}] unsupported rule {rule!r}; expected one of {sorted(DECLARATIVE_RULE_TYPES)}",
            )
        stage = item.get("stage")
        if stage is not None and (not isinstance(stage, str) or not stage.strip()):
            raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"declarative_checks[{cid!r}].stage must be a non-empty string")
        raw_modes = item.get("modes")
        if raw_modes is None:
            modes = sorted(_VALID_MODES)
        else:
            if not isinstance(raw_modes, list) or not raw_modes:
                raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"declarative_checks[{cid!r}].modes must be a non-empty list")
            bad_modes = sorted(str(m) for m in raw_modes if str(m) not in _VALID_MODES)
            if bad_modes:
                raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"declarative_checks[{cid!r}] invalid modes: {bad_modes}")
            modes = sorted({str(m) for m in raw_modes})

        if "artifact_id" in item:
            raw_artifact_id = item.get("artifact_id")
            if not isinstance(raw_artifact_id, str) or not _ARTIFACT_ID_RE.fullmatch(raw_artifact_id):
                raise DeclarativeCheckError(
                    "INVALID_DECLARATIVE_SPEC",
                    f"declarative_checks[{cid!r}].artifact_id must match [A-Za-z0-9_.-]{{1,80}}",
                )

        params = dict(item)
        if rule in {"schema_columns", "no_duplicate_keys", "group_completeness", "value_bounds", "array_contract"}:
            _validate_artifact_ref(params.get("artifact"), f"declarative_checks[{cid!r}].artifact")
        elif rule == "set_disjoint":
            for side in ("left", "right"):
                sub = params.get(side)
                if not isinstance(sub, Mapping):
                    raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"declarative_checks[{cid!r}].{side} must be an object")
                _validate_artifact_ref(sub.get("artifact"), f"declarative_checks[{cid!r}].{side}.artifact")
        elif rule == "sample_coverage":
            for side in ("target", "reference"):
                sub = params.get(side)
                if not isinstance(sub, Mapping):
                    raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"declarative_checks[{cid!r}].{side} must be an object")
                _validate_artifact_ref(sub.get("artifact"), f"declarative_checks[{cid!r}].{side}.artifact")

        params["id"] = cid
        params["rule"] = rule
        params["stage"] = stage.strip() if isinstance(stage, str) else None
        params["modes"] = modes
        normalized.append(params)
    return normalized


def _resolve_artifact_path(
    ref: str,
    *,
    out_dir: Path,
    upstream_out_dirs: Mapping[str, Path] | None,
) -> Path:
    clean_ref = _validate_artifact_ref(ref, "artifact")
    if clean_ref.startswith(_CROSS_STAGE_PREFIX):
        rest = clean_ref[len(_CROSS_STAGE_PREFIX):]
        dep_id, rel_path = rest.split("/", 1)
        up_map = upstream_out_dirs or {}
        if dep_id not in up_map:
            raise DeclarativeCheckError(
                "DECLARATIVE_UPSTREAM_MISSING",
                f"Upstream stage output directory for {dep_id!r} is unavailable (needed for {clean_ref!r})",
            )
        base = Path(up_map[dep_id]).resolve()
        target = (base / rel_path).resolve()
        _assert_no_symlink_chain(base, target)
        if not target.is_relative_to(base) or target.is_symlink() or not target.is_file():
            raise DeclarativeCheckError("DECLARATIVE_ARTIFACT_MISSING", f"Missing upstream artifact {clean_ref!r}")
        return target

    base = Path(out_dir).resolve()
    target = (base / clean_ref).resolve()
    _assert_no_symlink_chain(base, target)
    if not target.is_relative_to(base) or target.is_symlink() or not target.is_file():
        raise DeclarativeCheckError("DECLARATIVE_ARTIFACT_MISSING", f"Missing stage output artifact {clean_ref!r}")
    return target


def _load_tabular(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delim)
        cols = [str(c) for c in (reader.fieldnames or [])]
        rows = [{str(k): str(v or "") for k, v in row.items()} for row in reader]
    return cols, rows


def _is_null_str(raw: str) -> bool:
    return raw.strip() == "" or raw.strip().lower() in {"na", "nan", "null", "none"}


def _check_scalar_type(raw: str, expected_type: str) -> bool:
    txt = raw.strip()
    if _is_null_str(txt):
        return False
    if expected_type == "str":
        return True
    if expected_type == "int":
        try:
            int(txt)
            return True
        except ValueError:
            return False
    if expected_type == "float":
        try:
            v = float(txt)
            return math.isfinite(v)
        except ValueError:
            return False
    if expected_type == "bool":
        return txt.lower() in {"true", "false", "0", "1", "yes", "no"}
    raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"Unsupported column_type: {expected_type!r}")


def _extract_id_set(
    selector: Mapping[str, Any],
    *,
    out_dir: Path,
    upstream_out_dirs: Mapping[str, Path] | None,
    artifact_hashes: dict[str, str],
) -> set[str]:
    ref = str(selector.get("artifact") or "")
    path = _resolve_artifact_path(ref, out_dir=out_dir, upstream_out_dirs=upstream_out_dirs)
    artifact_hashes[ref] = sha256_file(path)
    suf = path.suffix.lower()

    if suf in {".csv", ".tsv"}:
        col = str(selector.get("column") or "").strip()
        if not col:
            raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"Tabular ID selector on {ref!r} requires 'column'")
        cols, rows = _load_tabular(path)
        if col not in cols:
            raise DeclarativeCheckError("DECLARATIVE_COLUMN_MISSING", f"Column {col!r} missing in {ref!r} (found {cols})")
        filt = selector.get("filter")
        out: set[str] = set()
        for row in rows:
            if isinstance(filt, Mapping):
                fcol = str(filt.get("column") or "").strip()
                if fcol not in cols:
                    raise DeclarativeCheckError("DECLARATIVE_COLUMN_MISSING", f"Filter column {fcol!r} missing in {ref!r}")
                fval = row.get(fcol, "").strip()
                if "equals" in filt and fval != str(filt["equals"]):
                    continue
                if "in" in filt and fval not in {str(x) for x in (filt["in"] or [])}:
                    continue
            val = row.get(col, "").strip()
            if not _is_null_str(val):
                out.add(val)
        return out

    if suf == ".npz":
        key = str(selector.get("array_key") or "").strip()
        if not key:
            raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"NPZ ID selector on {ref!r} requires 'array_key'")
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive.files:
                raise DeclarativeCheckError("DECLARATIVE_KEY_MISSING", f"NPZ key {key!r} missing in {ref!r}")
            arr = archive[key].reshape(-1)
            return {str(x).strip() for x in arr.tolist() if str(x).strip()}

    if suf == ".json":
        jpath = str(selector.get("json_path") or "").strip()
        doc = json.loads(path.read_text(encoding="utf-8"))
        cur: Any = doc
        if jpath:
            for seg in jpath.split("."):
                if not isinstance(cur, Mapping) or seg not in cur:
                    raise DeclarativeCheckError("DECLARATIVE_KEY_MISSING", f"JSON key path {jpath!r} missing in {ref!r}")
                cur = cur[seg]
        if not isinstance(cur, list):
            raise DeclarativeCheckError("DECLARATIVE_TYPE_ERROR", f"JSON ID selector {ref!r}:{jpath!r} must resolve to a list")
        return {str(x).strip() for x in cur if str(x).strip()}

    raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"Unsupported artifact type for ID selector: {ref!r}")


def _eval_single_rule(
    spec: Mapping[str, Any],
    *,
    out_dir: Path,
    upstream_out_dirs: Mapping[str, Path] | None,
) -> tuple[bool, str, dict[str, str]]:
    rule = str(spec["rule"])
    artifact_hashes: dict[str, str] = {}

    if rule == "schema_columns":
        ref = str(spec["artifact"])
        path = _resolve_artifact_path(ref, out_dir=out_dir, upstream_out_dirs=upstream_out_dirs)
        artifact_hashes[ref] = sha256_file(path)
        cols, rows = _load_tabular(path)
        req = [str(c) for c in (spec.get("required_columns") or [])]
        missing_cols = sorted(set(req) - set(cols))
        if missing_cols:
            return False, f"Missing required columns {missing_cols} in {ref}", artifact_hashes
        min_rows = spec.get("min_rows")
        if min_rows is not None and len(rows) < int(min_rows):
            return False, f"{ref} has {len(rows)} rows < min_rows={int(min_rows)}", artifact_hashes
        max_rows = spec.get("max_rows")
        if max_rows is not None and len(rows) > int(max_rows):
            return False, f"{ref} has {len(rows)} rows > max_rows={int(max_rows)}", artifact_hashes
        non_null = [str(c) for c in (spec.get("non_null_columns") or [])]
        for col in non_null:
            if col not in cols:
                return False, f"non_null column {col!r} missing in {ref}", artifact_hashes
            bad_rows = sum(1 for r in rows if _is_null_str(r.get(col, "")))
            if bad_rows:
                return False, f"Column {col!r} in {ref} has {bad_rows} null/empty values", artifact_hashes
        col_types = spec.get("column_types") or {}
        if isinstance(col_types, Mapping):
            for col, expected_t in col_types.items():
                if col not in cols:
                    return False, f"Typed column {col!r} missing in {ref}", artifact_hashes
                bad = sum(1 for r in rows if not _check_scalar_type(r.get(col, ""), str(expected_t)))
                if bad:
                    return False, f"Column {col!r} in {ref} has {bad} values failing type {expected_t!r}", artifact_hashes
        return True, f"Verified schema_columns on {ref} ({len(rows)} rows)", artifact_hashes

    if rule == "no_duplicate_keys":
        ref = str(spec["artifact"])
        key_cols = [str(c) for c in (spec.get("key_columns") or [])]
        if not key_cols:
            raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", "no_duplicate_keys requires key_columns")
        path = _resolve_artifact_path(ref, out_dir=out_dir, upstream_out_dirs=upstream_out_dirs)
        artifact_hashes[ref] = sha256_file(path)
        cols, rows = _load_tabular(path)
        missing_cols = sorted(set(key_cols) - set(cols))
        if missing_cols:
            return False, f"Key columns {missing_cols} missing in {ref}", artifact_hashes
        counts = collections.Counter(tuple(r.get(c, "").strip() for c in key_cols) for r in rows)
        dups = [k for k, v in counts.items() if v > 1]
        if dups:
            return False, f"Found {len(dups)} duplicate key tuples on {key_cols} in {ref} (sample={dups[:3]})", artifact_hashes
        return True, f"Verified 0 duplicate keys on {key_cols} across {len(rows)} rows", artifact_hashes

    if rule == "set_disjoint":
        left_set = _extract_id_set(spec["left"], out_dir=out_dir, upstream_out_dirs=upstream_out_dirs, artifact_hashes=artifact_hashes)
        right_set = _extract_id_set(spec["right"], out_dir=out_dir, upstream_out_dirs=upstream_out_dirs, artifact_hashes=artifact_hashes)
        overlap = sorted(left_set & right_set)
        if overlap:
            return False, f"Non-empty overlap ({len(overlap)} items, sample={overlap[:5]}) between left and right sets", artifact_hashes
        return True, f"Verified disjoint sets (|left|={len(left_set)}, |right|={len(right_set)})", artifact_hashes

    if rule == "group_completeness":
        ref = str(spec["artifact"])
        group_cols = [str(c) for c in (spec.get("group_columns") or [])]
        if not group_cols:
            raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", "group_completeness requires group_columns")
        path = _resolve_artifact_path(ref, out_dir=out_dir, upstream_out_dirs=upstream_out_dirs)
        artifact_hashes[ref] = sha256_file(path)
        cols, rows = _load_tabular(path)
        missing_cols = sorted(set(group_cols) - set(cols))
        if missing_cols:
            return False, f"Group columns {missing_cols} missing in {ref}", artifact_hashes
        group_counts = collections.Counter(tuple(r.get(c, "").strip() for c in group_cols) for r in rows)
        expected_vals = spec.get("expected_values") or {}
        if isinstance(expected_vals, Mapping):
            for col, vals in expected_vals.items():
                observed_vals = {r.get(col, "").strip() for r in rows}
                missing_v = sorted({str(v) for v in (vals or [])} - observed_vals)
                if missing_v:
                    return False, f"Column {col!r} in {ref} missing expected levels {missing_v}", artifact_hashes
        if spec.get("require_full_cartesian"):
            domains = []
            for col in group_cols:
                if isinstance(expected_vals, Mapping) and col in expected_vals:
                    domains.append(sorted({str(v) for v in expected_vals[col]}))
                else:
                    domains.append(sorted({r.get(col, "").strip() for r in rows if not _is_null_str(r.get(col, ""))}))
            missing_cells = [cell for cell in itertools.product(*domains) if group_counts.get(cell, 0) == 0]
            if missing_cells:
                return False, f"Missing {len(missing_cells)} Cartesian group cells in {ref} (sample={missing_cells[:4]})", artifact_hashes
        min_c = spec.get("min_count_per_group")
        if min_c is not None:
            under = [k for k, v in group_counts.items() if v < int(min_c)]
            if under:
                return False, f"Groups below min_count_per_group={int(min_c)} in {ref}: {under[:4]}", artifact_hashes
        exact_c = spec.get("exact_count_per_group")
        if exact_c is not None:
            mism = [k for k, v in group_counts.items() if v != int(exact_c)]
            if mism:
                return False, f"Groups != exact_count_per_group={int(exact_c)} in {ref}: {mism[:4]}", artifact_hashes
        return True, f"Verified group_completeness ({len(group_counts)} groups) in {ref}", artifact_hashes

    if rule == "sample_coverage":
        target_set = _extract_id_set(spec["target"], out_dir=out_dir, upstream_out_dirs=upstream_out_dirs, artifact_hashes=artifact_hashes)
        ref_set = _extract_id_set(spec["reference"], out_dir=out_dir, upstream_out_dirs=upstream_out_dirs, artifact_hashes=artifact_hashes)
        mode_cov = str(spec.get("mode") or "superset")
        if not ref_set:
            return False, "Reference ID set is empty in sample_coverage", artifact_hashes
        covered = len(target_set & ref_set)
        ratio = covered / len(ref_set)
        min_ratio = float(spec.get("min_coverage_ratio", 1.0))
        if mode_cov == "exact":
            if target_set != ref_set:
                missing = sorted(ref_set - target_set)[:5]
                extra = sorted(target_set - ref_set)[:5]
                return False, f"Target != reference (missing={missing}, extra={extra})", artifact_hashes
        elif mode_cov == "superset":
            if ratio + 1e-12 < min_ratio:
                missing = sorted(ref_set - target_set)[:5]
                return False, f"Coverage {covered}/{len(ref_set)} ({ratio:.3f}) < {min_ratio}; missing={missing}", artifact_hashes
        elif mode_cov == "subset":
            extra = sorted(target_set - ref_set)[:5]
            if extra:
                return False, f"Target contains out-of-reference IDs: {extra}", artifact_hashes
        else:
            raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"Unsupported sample_coverage mode: {mode_cov!r}")
        return True, f"Verified sample_coverage ({covered}/{len(ref_set)})", artifact_hashes

    if rule == "value_bounds":
        ref = str(spec["artifact"])
        path = _resolve_artifact_path(ref, out_dir=out_dir, upstream_out_dirs=upstream_out_dirs)
        artifact_hashes[ref] = sha256_file(path)
        allow_nan = bool(spec.get("allow_nan", False))
        allow_inf = bool(spec.get("allow_inf", False))
        min_val = spec.get("min_value")
        max_val = spec.get("max_value")
        strict_min = spec.get("strict_min")
        strict_max = spec.get("strict_max")
        suf = path.suffix.lower()

        def _check_vals(name: str, values: Sequence[float]) -> str | None:
            for v in values:
                if math.isnan(v) and not allow_nan:
                    return f"NaN encountered in {ref}:{name}"
                if math.isinf(v) and not allow_inf:
                    return f"Inf encountered in {ref}:{name}"
                if not math.isnan(v):
                    if min_val is not None and v < float(min_val):
                        return f"{ref}:{name} value {v} < min_value={float(min_val)}"
                    if max_val is not None and v > float(max_val):
                        return f"{ref}:{name} value {v} > max_value={float(max_val)}"
                    if strict_min is not None and v <= float(strict_min):
                        return f"{ref}:{name} value {v} <= strict_min={float(strict_min)}"
                    if strict_max is not None and v >= float(strict_max):
                        return f"{ref}:{name} value {v} >= strict_max={float(strict_max)}"
            return None

        if suf in {".csv", ".tsv"}:
            cols, rows = _load_tabular(path)
            target_cols = [str(c) for c in (spec.get("columns") or [])]
            for col in target_cols:
                if col not in cols:
                    return False, f"Column {col!r} missing in {ref}", artifact_hashes
                parsed: list[float] = []
                for r in rows:
                    raw_s = r.get(col, "").strip()
                    if _is_null_str(raw_s):
                        if not allow_nan:
                            return False, f"Null/NaN string {raw_s!r} encountered in {ref}:{col}", artifact_hashes
                        continue
                    try:
                        parsed.append(float(raw_s))
                    except ValueError:
                        return False, f"Non-numeric value {raw_s!r} in {ref}:{col}", artifact_hashes
                err = _check_vals(col, parsed)
                if err:
                    return False, err, artifact_hashes
            return True, f"Verified value_bounds on {ref}:{target_cols}", artifact_hashes

        if suf == ".npz":
            keys = [str(k) for k in (spec.get("array_keys") or [])]
            with np.load(path, allow_pickle=False) as archive:
                for key in keys:
                    if key not in archive.files:
                        return False, f"NPZ key {key!r} missing in {ref}", artifact_hashes
                    arr = np.asarray(archive[key], dtype=np.float64).reshape(-1)
                    err = _check_vals(key, arr.tolist())
                    if err:
                        return False, err, artifact_hashes
            return True, f"Verified value_bounds on {ref}:{keys}", artifact_hashes

        raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"Unsupported artifact type for value_bounds: {ref!r}")

    if rule == "array_contract":
        ref = str(spec["artifact"])
        path = _resolve_artifact_path(ref, out_dir=out_dir, upstream_out_dirs=upstream_out_dirs)
        artifact_hashes[ref] = sha256_file(path)
        with np.load(path, allow_pickle=False) as archive:
            available = set(archive.files)
            req_keys = [str(k) for k in (spec.get("required_keys") or [])]
            missing = sorted(set(req_keys) - available)
            if missing:
                return False, f"NPZ {ref} missing required keys {missing}", artifact_hashes
            ndim_map = spec.get("ndim") or {}
            if isinstance(ndim_map, Mapping):
                for key, exp_ndim in ndim_map.items():
                    if key not in available:
                        return False, f"NPZ {ref} missing key {key!r} for ndim check", artifact_hashes
                    if archive[key].ndim != int(exp_ndim):
                        return False, f"NPZ {ref}:{key} ndim={archive[key].ndim} != {int(exp_ndim)}", artifact_hashes
            dtype_map = spec.get("dtype_kind") or {}
            kind_char_map = {"float": "f", "int": "iu", "str": "SUO", "bool": "b"}
            if isinstance(dtype_map, Mapping):
                for key, exp_kind in dtype_map.items():
                    if key not in available:
                        return False, f"NPZ {ref} missing key {key!r} for dtype check", artifact_hashes
                    allowed_kinds = kind_char_map.get(str(exp_kind), str(exp_kind))
                    if archive[key].dtype.kind not in allowed_kinds:
                        return False, f"NPZ {ref}:{key} dtype={archive[key].dtype} mismatch expected {exp_kind!r}", artifact_hashes
            axis_eq = spec.get("axis_equal") or {}
            if isinstance(axis_eq, Mapping):
                for key, axes in axis_eq.items():
                    if key not in available:
                        return False, f"NPZ {ref} missing key {key!r} for axis_equal", artifact_hashes
                    shape = archive[key].shape
                    ax_list = [int(a) for a in axes]
                    dims = [shape[a] for a in ax_list]
                    if len(set(dims)) > 1:
                        return False, f"NPZ {ref}:{key} axes {ax_list} sizes {dims} are not equal", artifact_hashes
            for pair in (spec.get("same_axis_len") or []):
                k1, a1, k2, a2 = str(pair[0]), int(pair[1]), str(pair[2]), int(pair[3])
                if k1 not in available or k2 not in available:
                    return False, f"NPZ {ref} missing keys for same_axis_len: {k1!r}/{k2!r}", artifact_hashes
                if archive[k1].shape[a1] != archive[k2].shape[a2]:
                    return False, (
                        f"NPZ {ref} axis mismatch: {k1}.shape[{a1}]={archive[k1].shape[a1]} != "
                        f"{k2}.shape[{a2}]={archive[k2].shape[a2]}"
                    ), artifact_hashes
            if spec.get("finite"):
                for key in req_keys or sorted(available):
                    arr = archive[key]
                    if arr.dtype.kind in {"f", "c"} and not np.all(np.isfinite(arr)):
                        return False, f"NPZ {ref}:{key} contains non-finite values", artifact_hashes
        return True, f"Verified array_contract on {ref}", artifact_hashes

    raise DeclarativeCheckError("INVALID_DECLARATIVE_SPEC", f"Unknown rule: {rule!r}")


def _logical_artifact_id(spec: Mapping[str, Any]) -> str:
    """Stable product id. Explicit `artifact_id` wins; otherwise the file refs, never the task name."""
    explicit = spec.get("artifact_id")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    refs: list[str] = []
    if spec.get("artifact"):
        refs.append(str(spec["artifact"]))
    for side in ("left", "right", "target", "reference"):
        sub = spec.get(side)
        if isinstance(sub, Mapping) and sub.get("artifact"):
            refs.append(f"{side}:{sub['artifact']}")
    return "files:" + "|".join(refs) if refs else f"check:{spec['id']}"


def _evidence_id(*, check_id: str, mode: str, artifact_id: str, hashes: Mapping[str, str], passed: bool) -> str:
    return canonical_sha256({
        "check_id": check_id,
        "mode": mode,
        "artifact_version": {"artifact_id": artifact_id, "sha256": dict(hashes)},
        "passed": bool(passed),
    })


def _checks_for_task(
    specs: Sequence[Mapping[str, Any]],
    *,
    task_id: str,
    mode: str,
    is_final: bool,
    produced_artifact_ids: Sequence[str] | None,
    claimed_artifact_ids: Sequence[str] | None,
    bind_all_in_mode: bool,
) -> list[Mapping[str, Any]]:
    """Select checks for one task.

    An explicit ``artifact_id`` that some task produces belongs only to that
    producer. A stage name still assigns a check when no current task claims
    its artifact id. ``bind_all_in_mode`` is the single-output run.
    """
    produced = None if produced_artifact_ids is None else {str(item) for item in produced_artifact_ids}
    claimed = None if claimed_artifact_ids is None else {str(item) for item in claimed_artifact_ids}
    chosen: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for spec in specs:
        if mode not in spec["modes"]:
            continue
        explicit = spec.get("artifact_id") if isinstance(spec.get("artifact_id"), str) else ""
        owned_elsewhere = bool(
            explicit
            and claimed is not None
            and explicit in claimed
            and (produced is None or explicit not in produced)
        )
        take = False
        if bind_all_in_mode:
            take = True
        elif explicit and produced is not None and explicit in produced:
            take = True
        elif owned_elsewhere:
            take = False
        elif spec["stage"] == task_id or (spec["stage"] is None and is_final):
            take = True
        if take and spec["id"] not in seen:
            seen.add(spec["id"])
            chosen.append(spec)
    return chosen


def evaluate_declarative_checks(
    plan: Mapping[str, Any],
    *,
    task_id: str,
    out_dir: Path | str,
    mode: str,
    upstream_out_dirs: Mapping[str, Path] | None = None,
    is_final: bool = False,
    produced_artifact_ids: Sequence[str] | None = None,
    claimed_artifact_ids: Sequence[str] | None = None,
    bind_all_in_mode: bool = False,
) -> dict[str, Any]:
    """Evaluate declarative checks for one task.

    A task-name miss still returns ``passed=true`` and ``checked_count=0``.
    That local result is not coverage. Call `close_check_coverage` on the
    mode's reports before treating the run as passed.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported declarative check mode: {mode!r}")
    specs = validate_declarative_checks_spec(plan)
    applicable = _checks_for_task(
        specs,
        task_id=task_id,
        mode=mode,
        is_final=is_final,
        produced_artifact_ids=produced_artifact_ids,
        claimed_artifact_ids=claimed_artifact_ids,
        bind_all_in_mode=bind_all_in_mode,
    )
    resolved_out = Path(out_dir).resolve()
    if resolved_out.is_symlink():
        raise DeclarativeCheckError("UNSAFE_ARTIFACT_REF", f"Output directory cannot be a symlink: {out_dir}")

    results: list[dict[str, Any]] = []
    failed_ids: list[str] = []
    for spec in applicable:
        passed, message, hashes = _eval_single_rule(
            spec,
            out_dir=resolved_out,
            upstream_out_dirs=upstream_out_dirs,
        )
        logical_id = _logical_artifact_id(spec)
        version = {"artifact_id": logical_id, "sha256": dict(hashes)}
        results.append({
            "id": spec["id"],
            "rule": spec["rule"],
            "passed": bool(passed),
            "message": message,
            "artifact_id": logical_id,
            "artifact_hashes": dict(hashes),
            "artifact_version": version,
            "evidence_id": _evidence_id(
                check_id=spec["id"],
                mode=mode,
                artifact_id=logical_id,
                hashes=hashes,
                passed=bool(passed),
            ),
        })
        if not passed:
            failed_ids.append(spec["id"])

    binding = "all_in_mode" if bind_all_in_mode else ("artifact_id" if produced_artifact_ids is not None else "stage_name")
    return {
        "version": 1,
        "mode": mode,
        "task_id": task_id,
        "binding": binding,
        "out_dir": str(resolved_out),
        "upstream_out_dirs": {str(k): str(Path(v).resolve()) for k, v in (upstream_out_dirs or {}).items()},
        "passed": len(failed_ids) == 0,
        "checked_count": len(results),
        "failed_count": len(failed_ids),
        "failed_ids": failed_ids,
        "results": results,
        "report_sha256": canonical_sha256(results),
    }


def assert_declarative_checks_pass(
    plan: Mapping[str, Any],
    *,
    task_id: str,
    out_dir: Path | str,
    mode: str,
    upstream_out_dirs: Mapping[str, Path] | None = None,
    is_final: bool = False,
    produced_artifact_ids: Sequence[str] | None = None,
    claimed_artifact_ids: Sequence[str] | None = None,
    bind_all_in_mode: bool = False,
) -> dict[str, Any]:
    """Run `evaluate_declarative_checks` and fail closed if any applicable contract fails."""
    report = evaluate_declarative_checks(
        plan,
        task_id=task_id,
        out_dir=out_dir,
        mode=mode,
        upstream_out_dirs=upstream_out_dirs,
        is_final=is_final,
        produced_artifact_ids=produced_artifact_ids,
        claimed_artifact_ids=claimed_artifact_ids,
        bind_all_in_mode=bind_all_in_mode,
    )
    if not report["passed"]:
        failures = [f"{r['id']} ({r['rule']}): {r['message']}" for r in report["results"] if not r["passed"]]
        raise DeclarativeCheckError(
            "DECLARATIVE_CHECK_FAILED",
            f"Declarative verification failed for task {task_id!r} (mode={mode}): " + "; ".join(failures),
        )
    return report


def close_check_coverage(
    plan: Mapping[str, Any],
    *,
    mode: str,
    reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Require expected checks == executed checks, each with one current artifact version.

    A local report with ``checked_count == 0`` and ``passed == true`` does not
    satisfy a check whose ``stage`` still names a task that was renamed or split.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported declarative check mode: {mode!r}")
    specs = [spec for spec in validate_declarative_checks_spec(plan) if mode in spec["modes"]]
    expected = [spec["id"] for spec in specs]
    executed: list[str] = []
    evidence_ids: list[str] = []
    for report in reports:
        if not isinstance(report, Mapping):
            raise DeclarativeCheckError("CHECK_EVIDENCE_INVALID", "coverage report must be an object")
        if report.get("mode") != mode:
            raise DeclarativeCheckError(
                "CHECK_COVERAGE_GAP",
                f"Report mode {report.get('mode')!r} does not match run mode {mode!r}",
            )
        results = list(report.get("results") or [])
        if results and not report.get("out_dir"):
            raise DeclarativeCheckError("CHECK_EVIDENCE_INVALID", "executed checks lack out_dir")
        out_dir = Path(str(report["out_dir"])) if report.get("out_dir") else None
        upstream = {str(key): Path(str(value)) for key, value in (report.get("upstream_out_dirs") or {}).items()}
        for result in results:
            if not isinstance(result, Mapping):
                raise DeclarativeCheckError("CHECK_EVIDENCE_INVALID", "check result must be an object")
            check_id = str(result.get("id") or "")
            if result.get("passed") is not True:
                raise DeclarativeCheckError(
                    "CHECK_EVIDENCE_INVALID",
                    f"Check {check_id!r} has no valid passing evidence",
                )
            hashes = result.get("artifact_hashes")
            version = result.get("artifact_version")
            artifact_id = result.get("artifact_id")
            if not isinstance(hashes, Mapping) or not hashes or not isinstance(artifact_id, str) or not artifact_id:
                raise DeclarativeCheckError(
                    "CHECK_EVIDENCE_INVALID",
                    f"Check {check_id!r} is missing a logical artifact id or content hash",
                )
            if not isinstance(version, Mapping) or version.get("sha256") != dict(hashes) or version.get("artifact_id") != artifact_id:
                raise DeclarativeCheckError(
                    "CHECK_EVIDENCE_INVALID",
                    f"Check {check_id!r} artifact_version is not bound to the current artifact",
                )
            expected_eid = _evidence_id(
                check_id=check_id,
                mode=mode,
                artifact_id=artifact_id,
                hashes=hashes,
                passed=True,
            )
            if result.get("evidence_id") != expected_eid:
                raise DeclarativeCheckError(
                    "CHECK_EVIDENCE_INVALID",
                    f"Check {check_id!r} evidence_id does not match its artifact version",
                )
            if out_dir is None:
                raise DeclarativeCheckError("CHECK_EVIDENCE_INVALID", f"Check {check_id!r} has no out_dir")
            for ref, expected_hash in hashes.items():
                path = _resolve_artifact_path(str(ref), out_dir=out_dir, upstream_out_dirs=upstream)
                actual = sha256_file(path)
                if actual != expected_hash:
                    raise DeclarativeCheckError(
                        "CHECK_EVIDENCE_STALE",
                        f"Check {check_id!r} evidence hash for {ref!r} does not match the current artifact",
                    )
            executed.append(check_id)
            evidence_ids.append(str(result["evidence_id"]))
    duplicates = sorted({item for item in executed if executed.count(item) > 1})
    if duplicates or len(evidence_ids) != len(set(evidence_ids)):
        raise DeclarativeCheckError(
            "CHECK_EVIDENCE_DUPLICATE",
            f"mode={mode}: each required check needs one evidence record; duplicate checks={duplicates}",
        )
    if set(executed) != set(expected) or len(executed) != len(expected):
        missing = sorted(set(expected) - set(executed))
        extra = sorted(set(executed) - set(expected))
        raise DeclarativeCheckError(
            "CHECK_COVERAGE_GAP",
            f"mode={mode}: expected checks {sorted(expected)} but executed {executed}; "
            f"missing={missing} extra={extra}. A renamed or split task that leaves "
            "declarative_checks.stage on the old task name is not a pass.",
        )
    return {
        "closed": True,
        "mode": mode,
        "expected": sorted(expected),
        "executed": list(executed),
        "evidence_ids": list(evidence_ids),
    }
