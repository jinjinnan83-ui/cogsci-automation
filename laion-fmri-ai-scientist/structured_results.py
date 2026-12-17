"""T06-E Structured High-Dimensional Results Verification and Clean-Replay Numerical Equivalence.

Validates `/out/results/result_manifest.json` and referenced structured artifacts (`.npz`, `.npy`,
`.csv`, `.tsv`, `.json` — e.g. RSA matrices, functional connectivity tensors, ERP waveforms,
decoding curves, computational model parameter tables) against locked `plan.result_specs`, and
verifies numerical equivalence between `full` and independent `clean_verify` replays.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from experiment_plan import VALID_EQUIVALENCE_METHODS, VALID_RESULT_FORMATS, VALID_RESULT_KINDS
from primitives import canonical_sha256, sha256_file
from task_staging import LeaseViolationError, _assert_no_symlink_chain

RESULT_MANIFEST_REL = "results/result_manifest.json"
REPLAY_EQUIVALENCE_FILENAME = "replay_equivalence.json"


def _read_strict_json(path: Path) -> Any:
    """Parse JSON while strictly rejecting non-finite constants (NaN/Infinity)."""
    def _reject_nonfinite(tok: str) -> Any:
        raise StructuredResultError("NON_FINITE_RESULT", f"{path.name} contains non-finite JSON constant {tok!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)


class StructuredResultError(ValueError):
    """Fail-closed error for structured result manifest or replay numerical equivalence violations."""

    def __init__(self, error_code: str, message: str):
        super().__init__(f"{error_code}: {message}")
        self.error_code = error_code


def _safe_result_path(out_dir: Path, rel_path: str) -> Path:
    clean = str(rel_path or "").strip().lstrip("/")
    if (
        not clean
        or ".." in clean.split("/")
        or not clean.startswith("results/")
        or clean == RESULT_MANIFEST_REL
        or Path(clean).name == "guards.json"
    ):
        raise StructuredResultError(
            "UNSAFE_ARTIFACT_REF",
            f"Structured result artifact must be a safe path under 'results/': {rel_path!r}",
        )
    raw_base = Path(out_dir)
    if raw_base.is_symlink():
        raise StructuredResultError("UNSAFE_ARTIFACT_REF", f"Output root cannot be a symlink: {out_dir}")
    base = raw_base.resolve()
    raw_results_dir = base / "results"
    if raw_results_dir.is_symlink():
        raise StructuredResultError("UNSAFE_ARTIFACT_REF", "results/ directory cannot be a symlink")
    raw_target = base / clean
    try:
        _assert_no_symlink_chain(base, raw_target)
    except (ValueError, LeaseViolationError) as exc:
        raise StructuredResultError("UNSAFE_ARTIFACT_REF", str(exc)) from exc
    results_root = raw_results_dir.resolve()
    target = raw_target.resolve()
    if not target.is_relative_to(results_root):
        raise StructuredResultError("UNSAFE_ARTIFACT_REF", f"Structured result escapes results/: {clean!r}")
    if not target.is_file():
        raise StructuredResultError("ARTIFACT_MISSING", f"Structured result artifact missing: {clean!r}")
    return target


def _is_structured_spec(spec: Mapping[str, Any]) -> bool:
    art = str(spec.get("artifact") or "")
    return (
        art.startswith("results/")
        or spec.get("equivalence_rule") is not None
        or spec.get("axes") is not None
        or spec.get("kind") is not None
    )


def _spec_required_in_mode(spec: Mapping[str, Any], mode: str) -> bool:
    modes = spec.get("required_in_modes")
    if isinstance(modes, list) and modes:
        return mode in modes
    return mode in {"full", "clean_verify"}


def _verify_single_artifact_content(target: Path, entry: Mapping[str, Any]) -> dict[str, Any]:
    fmt = str(entry.get("format") or "").lower()
    expected_shape = list(entry.get("shape") or [])
    axes = list(entry.get("axes") or [])
    suffix = target.suffix.lower().lstrip(".")
    if fmt and suffix != fmt:
        raise StructuredResultError(
            "ARTIFACT_SCHEMA_MISMATCH",
            f"Result {entry['id']!r} declares format={fmt!r} but file suffix is {suffix!r}",
        )

    if suffix == "npz":
        with np.load(target, allow_pickle=False) as archive:
            keys = sorted(archive.files)
            if not keys:
                raise StructuredResultError("ARTIFACT_SCHEMA_MISMATCH", f"NPZ result {entry['id']!r} has no arrays")
            for k in keys:
                arr = np.asarray(archive[k])
                if arr.dtype.kind in {"f", "c"} and not np.all(np.isfinite(arr)):
                    raise StructuredResultError(
                        "NON_FINITE_RESULT",
                        f"NPZ result {entry['id']!r} array {k!r} contains non-finite values",
                    )
            primary_key = str(entry.get("primary_key") or (entry.get("array_keys") or keys)[0])
            if primary_key not in archive.files:
                primary_key = keys[0]
            actual_shape = [int(x) for x in archive[primary_key].shape]
            if expected_shape and actual_shape != expected_shape:
                raise StructuredResultError(
                    "ARTIFACT_SCHEMA_MISMATCH",
                    f"Result {entry['id']!r} declared shape={expected_shape} != actual {actual_shape}",
                )
            if len(axes) != len(actual_shape):
                raise StructuredResultError(
                    "ARTIFACT_SCHEMA_MISMATCH",
                    f"Result {entry['id']!r} axes {axes} length != ndim {len(actual_shape)}",
                )
            return {"actual_shape": actual_shape, "keys": keys, "primary_key": primary_key}

    if suffix == "npy":
        arr = np.asarray(np.load(target, allow_pickle=False))
        if arr.dtype.kind in {"f", "c"} and not np.all(np.isfinite(arr)):
            raise StructuredResultError("NON_FINITE_RESULT", f"NPY result {entry['id']!r} contains non-finite values")
        actual_shape = [int(x) for x in arr.shape]
        if expected_shape and actual_shape != expected_shape:
            raise StructuredResultError(
                "ARTIFACT_SCHEMA_MISMATCH",
                f"Result {entry['id']!r} declared shape={expected_shape} != actual {actual_shape}",
            )
        if len(axes) != len(actual_shape):
            raise StructuredResultError(
                "ARTIFACT_SCHEMA_MISMATCH",
                f"Result {entry['id']!r} axes {axes} length != ndim {len(actual_shape)}",
            )
        return {"actual_shape": actual_shape, "dtype": str(arr.dtype)}

    if suffix in {"csv", "tsv"}:
        delim = "\t" if suffix == "tsv" else ","
        with target.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delim)
            cols = list(reader.fieldnames or [])
            rows = list(reader)
        if not cols or not rows:
            raise StructuredResultError("ARTIFACT_SCHEMA_MISMATCH", f"Tabular result {entry['id']!r} is empty")
        actual_shape = [len(rows), len(cols)]
        if expected_shape and actual_shape != expected_shape:
            raise StructuredResultError(
                "ARTIFACT_SCHEMA_MISMATCH",
                f"Result {entry['id']!r} declared shape={expected_shape} != actual {actual_shape}",
            )
        for row in rows:
            for col in cols:
                raw_v = str(row.get(col) or "").strip()
                if raw_v.lower() in {"nan", "inf", "-inf", "+inf"}:
                    raise StructuredResultError(
                        "NON_FINITE_RESULT",
                        f"Tabular result {entry['id']!r} column {col!r} contains non-finite value {raw_v!r}",
                    )
        return {"actual_shape": actual_shape, "columns": cols, "n_rows": len(rows)}

    if suffix == "json":
        doc = _read_strict_json(target)
        return {"json_type": type(doc).__name__}

    raise StructuredResultError("ARTIFACT_SCHEMA_MISMATCH", f"Unsupported structured result suffix: {suffix!r}")


def load_and_verify_result_manifest(
    out_dir: Path | str,
    plan: Mapping[str, Any],
    *,
    mode: str = "full",
) -> dict[str, Any] | None:
    """Validate `results/result_manifest.json` and referenced artifacts against `plan.result_specs`.

    Returns None when no structured manifest specs are required and no manifest file exists.
    Fails closed via `StructuredResultError` on missing required artifacts, hash tampering,
    non-finite values, or schema mismatches.
    """
    raw_out = Path(out_dir)
    if raw_out.is_symlink():
        raise StructuredResultError("UNSAFE_ARTIFACT_REF", f"Output directory cannot be a symlink: {out_dir}")
    base_out = raw_out.resolve()
    manifest_path = base_out / RESULT_MANIFEST_REL
    raw_specs = [s for s in (plan.get("result_specs") or []) if isinstance(s, Mapping) and _is_structured_spec(s)]
    required_specs = [s for s in raw_specs if _spec_required_in_mode(s, mode)]
    spec_by_id = {str(s["id"]): s for s in raw_specs if s.get("id")}

    if not manifest_path.exists() and not manifest_path.is_symlink():
        if required_specs:
            missing_ids = sorted(str(s["id"]) for s in required_specs)
            raise StructuredResultError(
                "SPEC_COVERAGE_GAP",
                f"mode={mode}: plan.result_specs requires structured results {missing_ids}, "
                f"but {RESULT_MANIFEST_REL} was not produced in {base_out}",
            )
        return None

    try:
        _assert_no_symlink_chain(base_out, manifest_path)
    except (ValueError, LeaseViolationError) as exc:
        raise StructuredResultError("UNSAFE_ARTIFACT_REF", str(exc)) from exc
    if not manifest_path.is_file():
        raise StructuredResultError("UNSAFE_ARTIFACT_REF", f"{RESULT_MANIFEST_REL} must be a regular file")

    try:
        doc = _read_strict_json(manifest_path)
    except StructuredResultError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise StructuredResultError("MANIFEST_INVALID", f"Invalid JSON in {RESULT_MANIFEST_REL}: {exc}") from exc

    if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("results"), list):
        raise StructuredResultError(
            "MANIFEST_INVALID",
            f"{RESULT_MANIFEST_REL} must be an object with version=1 and a 'results' list",
        )
    entries = doc["results"]
    if doc.get("manifest_sha256") is not None and doc.get("manifest_sha256") != canonical_sha256(entries):
        raise StructuredResultError("ARTIFACT_HASH_MISMATCH", f"{RESULT_MANIFEST_REL} manifest_sha256 mismatch")

    valid_claim_ids = {str(c["id"]) for c in (plan.get("claims") or []) if isinstance(c, Mapping) and c.get("id")}
    seen_ids: set[str] = set()
    verified_entries: list[dict[str, Any]] = []

    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise StructuredResultError("MANIFEST_INVALID", f"results[{idx}] must be an object")
        rid = str(entry.get("id") or "").strip()
        if not rid or rid in seen_ids:
            raise StructuredResultError("MANIFEST_INVALID", f"results[{idx}] missing or duplicate id {rid!r}")
        seen_ids.add(rid)

        claim_id = str(entry.get("claim_id") or "").strip()
        if not claim_id or (valid_claim_ids and claim_id not in valid_claim_ids):
            raise StructuredResultError(
                "MANIFEST_INVALID",
                f"Result {rid!r} claim_id={claim_id!r} does not match locked plan claims",
            )
        kind = str(entry.get("kind") or "").strip()
        if kind not in VALID_RESULT_KINDS:
            raise StructuredResultError(
                "MANIFEST_INVALID",
                f"Result {rid!r} kind={kind!r} not in {list(VALID_RESULT_KINDS)}",
            )
        fmt = str(entry.get("format") or "").strip().lower()
        if fmt not in VALID_RESULT_FORMATS:
            raise StructuredResultError(
                "MANIFEST_INVALID",
                f"Result {rid!r} format={fmt!r} not in {list(VALID_RESULT_FORMATS)}",
            )
        axes = entry.get("axes")
        if not isinstance(axes, list) or not axes or not all(isinstance(a, str) and a.strip() for a in axes):
            raise StructuredResultError("MANIFEST_INVALID", f"Result {rid!r} requires nonempty string 'axes'")
        unit = entry.get("unit")
        if not isinstance(unit, str) or not unit.strip():
            raise StructuredResultError("MANIFEST_INVALID", f"Result {rid!r} requires nonempty string 'unit'")
        if not isinstance(entry.get("uncertainty"), Mapping):
            raise StructuredResultError("MANIFEST_INVALID", f"Result {rid!r} requires object 'uncertainty'")
        if not isinstance(entry.get("source_task"), str) or not entry["source_task"].strip():
            raise StructuredResultError("MANIFEST_INVALID", f"Result {rid!r} requires nonempty 'source_task'")

        eq = entry.get("equivalence_rule")
        if not isinstance(eq, Mapping) or eq.get("method") not in VALID_EQUIVALENCE_METHODS:
            raise StructuredResultError(
                "MANIFEST_INVALID",
                f"Result {rid!r} equivalence_rule.method must be in {list(VALID_EQUIVALENCE_METHODS)}",
            )

        target = _safe_result_path(base_out, str(entry.get("artifact") or ""))
        actual_sha = sha256_file(target)
        declared_sha = str(entry.get("file_sha256") or "")
        if not declared_sha or actual_sha != declared_sha:
            raise StructuredResultError(
                "ARTIFACT_HASH_MISMATCH",
                f"Result {rid!r} file_sha256={declared_sha!r} != actual {actual_sha!r}",
            )
        content_meta = _verify_single_artifact_content(target, entry)

        # Cross-check against locked plan.result_specs entry when declared.
        spec = spec_by_id.get(rid)
        if spec is not None:
            if spec.get("claim_id") and spec["claim_id"] != claim_id:
                raise StructuredResultError(
                    "ARTIFACT_SCHEMA_MISMATCH",
                    f"Result {rid!r} claim_id={claim_id!r} != planned {spec['claim_id']!r}",
                )
            if spec.get("kind") and spec["kind"] != kind:
                raise StructuredResultError(
                    "ARTIFACT_SCHEMA_MISMATCH",
                    f"Result {rid!r} kind={kind!r} != planned {spec['kind']!r}",
                )
            if spec.get("unit") and spec["unit"] != unit:
                raise StructuredResultError(
                    "ARTIFACT_SCHEMA_MISMATCH",
                    f"Result {rid!r} unit={unit!r} != planned {spec['unit']!r}",
                )
            if spec.get("axes") and list(spec["axes"]) != list(axes):
                raise StructuredResultError(
                    "ARTIFACT_SCHEMA_MISMATCH",
                    f"Result {rid!r} axes={axes} != planned {spec['axes']}",
                )
            if spec.get("artifact") and str(spec["artifact"]).lstrip("/") != str(entry["artifact"]).lstrip("/"):
                raise StructuredResultError(
                    "ARTIFACT_SCHEMA_MISMATCH",
                    f"Result {rid!r} artifact={entry['artifact']!r} != planned {spec['artifact']!r}",
                )

        verified_entries.append({**dict(entry), "verified_content": content_meta})

    missing_required = sorted(
        str(s["id"]) for s in required_specs if str(s["id"]) not in seen_ids
    )
    if missing_required:
        raise StructuredResultError(
            "SPEC_COVERAGE_GAP",
            f"mode={mode}: {RESULT_MANIFEST_REL} is missing required planned results: {missing_required}",
        )

    return {
        "version": 1,
        "mode": mode,
        "manifest_rel": RESULT_MANIFEST_REL,
        "manifest_file_sha256": sha256_file(manifest_path),
        "manifest_sha256": canonical_sha256(entries),
        "result_count": len(verified_entries),
        "results": verified_entries,
    }


def _compare_numeric_arrays(
    arr_ref: np.ndarray,
    arr_clean: np.ndarray,
    rule: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    if arr_ref.shape != arr_clean.shape:
        raise StructuredResultError(
            "EQUIVALENCE_MISMATCH",
            f"{label}: shape mismatch ref={list(arr_ref.shape)} vs clean={list(arr_clean.shape)}",
        )
    if arr_ref.dtype.kind not in {"f", "i", "u", "b"} or arr_clean.dtype.kind not in {"f", "i", "u", "b"}:
        if not np.array_equal(arr_ref, arr_clean):
            raise StructuredResultError("EQUIVALENCE_MISMATCH", f"{label}: non-numeric array mismatch")
        return {"passed": True, "max_abs_diff": 0.0, "correlation": 1.0}

    a = np.asarray(arr_ref, dtype=np.float64).reshape(-1)
    b = np.asarray(arr_clean, dtype=np.float64).reshape(-1)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise StructuredResultError("NON_FINITE_RESULT", f"{label}: non-finite values during equivalence check")

    max_abs_diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    if a.size >= 2:
        std_a = float(np.std(a))
        std_b = float(np.std(b))
        if std_a == 0.0 and std_b == 0.0:
            corr = 1.0 if max_abs_diff == 0.0 else 0.0
        elif std_a == 0.0 or std_b == 0.0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(a, b)[0, 1])
    else:
        corr = 1.0 if max_abs_diff == 0.0 else 0.0

    method = str(rule.get("method") or "allclose")
    atol = float(rule.get("atol", 1e-6))
    rtol = float(rule.get("rtol", 1e-5))
    min_corr = float(rule.get("min_corr", 0.999))

    if method == "exact":
        passed = bool(np.array_equal(arr_ref, arr_clean))
    elif method == "allclose":
        passed = bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=False))
    elif method == "max_abs_diff":
        passed = bool(max_abs_diff <= atol)
    elif method == "correlation_min":
        passed = bool(math.isfinite(corr) and corr >= min_corr)
        if "atol" in rule and rule["atol"] is not None:
            passed = passed and (max_abs_diff <= atol)
    else:
        raise StructuredResultError("MANIFEST_INVALID", f"{label}: unsupported equivalence method {method!r}")

    if not passed:
        raise StructuredResultError(
            "EQUIVALENCE_MISMATCH",
            f"{label}: failed {method} equivalence (max_abs_diff={max_abs_diff:.6g}, "
            f"corr={corr:.6f}, rule={dict(rule)})",
        )
    return {"passed": True, "max_abs_diff": max_abs_diff, "correlation": corr}


def _compare_tabular_files(
    ref_path: Path,
    clean_path: Path,
    rule: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    delim = "\t" if ref_path.suffix.lower() == ".tsv" else ","
    with ref_path.open("r", encoding="utf-8", newline="") as fh_a:
        ra = csv.DictReader(fh_a, delimiter=delim)
        cols_a = list(ra.fieldnames or [])
        rows_a = list(ra)
    with clean_path.open("r", encoding="utf-8", newline="") as fh_b:
        rb = csv.DictReader(fh_b, delimiter=delim)
        cols_b = list(rb.fieldnames or [])
        rows_b = list(rb)

    if cols_a != cols_b or len(rows_a) != len(rows_b):
        raise StructuredResultError(
            "EQUIVALENCE_MISMATCH",
            f"{label}: table shape mismatch ref=({len(rows_a)}, {cols_a}) vs clean=({len(rows_b)}, {cols_b})",
        )

    worst_diff = 0.0
    min_corr_seen = 1.0
    for col in cols_a:
        vals_a = [str(r.get(col) or "").strip() for r in rows_a]
        vals_b = [str(r.get(col) or "").strip() for r in rows_b]
        numeric = True
        floats_a: list[float] = []
        floats_b: list[float] = []
        for va, vb in zip(vals_a, vals_b):
            try:
                floats_a.append(float(va))
                floats_b.append(float(vb))
            except ValueError:
                numeric = False
                break
        if numeric and floats_a:
            cmp_res = _compare_numeric_arrays(
                np.asarray(floats_a, dtype=np.float64),
                np.asarray(floats_b, dtype=np.float64),
                rule,
                f"{label}:{col}",
            )
            worst_diff = max(worst_diff, cmp_res["max_abs_diff"])
            min_corr_seen = min(min_corr_seen, cmp_res["correlation"])
        elif vals_a != vals_b:
            raise StructuredResultError(
                "EQUIVALENCE_MISMATCH",
                f"{label}:{col}: categorical/string column values differ between full and clean_verify",
            )
    return {"passed": True, "max_abs_diff": worst_diff, "correlation": min_corr_seen}


def verify_replay_numerical_equivalence(
    ref_out_dir: Path | str,
    clean_out_dir: Path | str,
    plan: Mapping[str, Any],
    *,
    ref_manifest: Mapping[str, Any] | None = None,
    clean_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Verify numerical equivalence of every structured result between `full` and independent `clean_verify`."""
    ref_root = Path(ref_out_dir).resolve()
    clean_root = Path(clean_out_dir).resolve()

    eff_ref = ref_manifest if ref_manifest is not None else load_and_verify_result_manifest(ref_root, plan, mode="full")
    eff_clean = clean_manifest if clean_manifest is not None else load_and_verify_result_manifest(clean_root, plan, mode="clean_verify")

    if eff_ref is None and eff_clean is None:
        return None
    if eff_ref is None or eff_clean is None:
        raise StructuredResultError(
            "EQUIVALENCE_MISMATCH",
            "Structured result manifest present in only one of full vs clean_verify runs",
        )

    ref_by_id = {str(e["id"]): e for e in (eff_ref.get("results") or [])}
    clean_by_id = {str(e["id"]): e for e in (eff_clean.get("results") or [])}
    if set(ref_by_id.keys()) != set(clean_by_id.keys()):
        raise StructuredResultError(
            "EQUIVALENCE_MISMATCH",
            f"Structured result IDs differ between full {sorted(ref_by_id)} and clean_verify {sorted(clean_by_id)}",
        )

    spec_by_id = {
        str(s["id"]): s for s in (plan.get("result_specs") or []) if isinstance(s, Mapping) and s.get("id")
    }
    comparisons: list[dict[str, Any]] = []

    for rid in sorted(ref_by_id.keys()):
        er = ref_by_id[rid]
        ec = clean_by_id[rid]
        rule = (
            spec_by_id.get(rid, {}).get("equivalence_rule")
            or er.get("equivalence_rule")
            or {"method": "allclose", "atol": 1e-6, "rtol": 1e-5}
        )
        ref_path = _safe_result_path(ref_root, str(er["artifact"]))
        clean_path = _safe_result_path(clean_root, str(ec["artifact"]))
        fmt = str(er.get("format") or "").lower()
        clean_fmt = str(ec.get("format") or "").lower()
        if fmt != clean_fmt:
            raise StructuredResultError(
                "EQUIVALENCE_MISMATCH",
                f"Result {rid!r} format differs between full ({fmt!r}) and clean_verify ({clean_fmt!r})",
            )

        if fmt == "npz":
            with np.load(ref_path, allow_pickle=False) as fa, np.load(clean_path, allow_pickle=False) as fb:
                if sorted(fa.files) != sorted(fb.files):
                    raise StructuredResultError(
                        "EQUIVALENCE_MISMATCH",
                        f"NPZ result {rid!r} keys differ: full={sorted(fa.files)} vs clean={sorted(fb.files)}",
                    )
                worst_diff = 0.0
                min_corr = 1.0
                for key in sorted(fa.files):
                    c = _compare_numeric_arrays(np.asarray(fa[key]), np.asarray(fb[key]), rule, f"{rid}:{key}")
                    worst_diff = max(worst_diff, c["max_abs_diff"])
                    min_corr = min(min_corr, c["correlation"])
                metric_res = {"passed": True, "max_abs_diff": worst_diff, "correlation": min_corr}
        elif fmt == "npy":
            metric_res = _compare_numeric_arrays(
                np.asarray(np.load(ref_path, allow_pickle=False)),
                np.asarray(np.load(clean_path, allow_pickle=False)),
                rule,
                rid,
            )
        elif fmt in {"csv", "tsv"}:
            metric_res = _compare_tabular_files(ref_path, clean_path, rule, rid)
        elif fmt == "json":
            ja = _read_strict_json(ref_path)
            jb = _read_strict_json(clean_path)
            if ja != jb:
                raise StructuredResultError("EQUIVALENCE_MISMATCH", f"JSON result {rid!r} differs in clean_verify")
            metric_res = {"passed": True, "max_abs_diff": 0.0, "correlation": 1.0}
        else:
            raise StructuredResultError("MANIFEST_INVALID", f"Unsupported format {fmt!r} for result {rid!r}")

        comparisons.append({
            "id": rid,
            "claim_id": er.get("claim_id"),
            "artifact": er.get("artifact"),
            "format": fmt,
            "method": rule.get("method"),
            "passed": True,
            "max_abs_diff": metric_res["max_abs_diff"],
            "correlation": metric_res["correlation"],
            "full_sha256": er.get("file_sha256"),
            "clean_sha256": ec.get("file_sha256"),
        })

    report = {
        "version": 1,
        "passed": True,
        "checked_count": len(comparisons),
        "full_manifest_sha256": eff_ref.get("manifest_sha256"),
        "clean_manifest_sha256": eff_clean.get("manifest_sha256"),
        "comparisons": comparisons,
    }
    report["report_sha256"] = canonical_sha256(comparisons)
    return report
