"""Deterministic data, statistics, and artifact checks for the LAION runner."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, norm, t


def sha256_file(path: Path | str) -> str:
    with Path(path).open("rb") as handle:
        return _stream_sha256(handle)


def _stream_sha256(handle) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path: Path | str, value) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def atomic_text(path: Path | str, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                         dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


_SANDBOX_SUPPORT_DIR = Path("/support")


def _is_sandbox_support_mount() -> bool:
    return Path(__file__).resolve().parent == _SANDBOX_SUPPORT_DIR


def _reject_inputs_path(path: Path, label: str) -> None:
    raw_abs = Path(os.path.abspath(os.fspath(path)))
    resolved = path.resolve()
    for candidate in (raw_abs, resolved):
        for root in (Path("/inputs"), Path("/inputs").resolve()):
            if candidate == root or candidate.is_relative_to(root):
                raise ValueError(f"{label} cannot point inside /inputs")


def _resolve_trusted_dir(env_name: str, fixed_path: str, *, label: str) -> Path:
    if _is_sandbox_support_mount():
        return Path(fixed_path).resolve()
    raw = Path(os.environ.get(env_name, fixed_path))
    _reject_inputs_path(raw, label)
    return raw.resolve()


def record_guard(name: str, **detail) -> None:
    """Record deterministic primitive/guard execution when LAION_GUARDS_PATH is active."""
    if _is_sandbox_support_mount():
        path = Path("/out/guards.json")
    else:
        path = Path(os.environ.get("LAION_GUARDS_PATH", "/out/guards.json"))
        _reject_inputs_path(path, "LAION_GUARDS_PATH")
    if not path.parent.is_dir() or not os.access(path.parent, os.W_OK):
        return
    state = read_json(path) if path.is_file() else {"called": [], "checks": {}, "protocols_used": []}
    if name not in state["called"]:
        state["called"].append(name)
    if "protocol" in detail:
        used = state.setdefault("protocols_used", [])
        if detail["protocol"] not in used:
            used.append(detail["protocol"])
    if name in SUPPORTED_TESTS or name in {
        "predict_roi", "holm_adjust", "analysis_check", "deferred_statistic", "save_structured_result",
    }:
        events = state.setdefault("events", {}).setdefault(name, [])
        if detail not in events:
            events.append(detail)
    if detail:
        state["checks"][name] = detail
    if str(name).startswith("load_input_") and detail:
        state.setdefault("input_reads", []).append({"reader": name, **detail})
    atomic_json(path, state)


def _shard_path(name: str) -> Path:
    base = _resolve_trusted_dir("LAION_SHARDS_DIR", "/shards", label="LAION_SHARDS_DIR")
    filename = name if name.endswith(".npz") else f"{name}.npz"
    target = (base / filename).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError("Shard file must stay inside LAION_SHARDS_DIR")
    _reject_inputs_path(target, "Shard path")
    return target


def save_shard(name: str, **arrays) -> Path:
    """Persist intermediate numpy arrays in /shards without invoking bare np.save/load in /code."""
    target = _shard_path(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **arrays)
    return target


def load_shard(name: str) -> dict[str, np.ndarray]:
    """Load intermediate numpy arrays previously written via save_shard."""
    target = _shard_path(name)
    with np.load(target, allow_pickle=False) as raw:
        return {k: np.asarray(raw[k]) for k in raw.files}


def save_stage_artifact(name: str, **arrays) -> Path:
    """Persist intermediate numpy arrays to /out/<name>.npz for downstream artifact stages."""
    base = _resolve_trusted_dir("LAION_OUT_DIR", "/out", label="LAION_OUT_DIR")
    filename = name if name.endswith(".npz") else f"{name}.npz"
    target = (base / filename).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError("Stage artifact must stay inside LAION_OUT_DIR (/out)")
    _reject_inputs_path(target, "Stage artifact")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **arrays)
    record_guard("save_stage_artifact", artifact=target.relative_to(base).as_posix())
    return target


def load_stage_artifact(stage_id: str, name: str) -> dict[str, np.ndarray]:
    """Load read-only intermediate numpy arrays from /stages/<stage_id>/<name>.npz (or /fit)."""
    if not isinstance(stage_id, str):
        raise ValueError(f"Invalid stage_id: {stage_id!r}")
    sid = stage_id.strip()
    if sid in {".", ".."} or ".." in sid or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", sid):
        raise ValueError(f"Invalid stage_id: {stage_id!r}")
    stages_root = _resolve_trusted_dir("LAION_STAGES_DIR", "/stages", label="LAION_STAGES_DIR")
    base = (stages_root / sid).resolve()
    if not base.is_relative_to(stages_root) or base == stages_root:
        raise ValueError("Stage directory path must stay inside mounted stages root")
    if sid == "fit" and not base.is_dir():
        base = _resolve_trusted_dir("LAION_FIT_DIR", "/fit", label="LAION_FIT_DIR")
    if not base.is_dir():
        raise FileNotFoundError(f"Stage output directory not mounted for stage {sid!r}")
    filename = name if name.endswith(".npz") else f"{name}.npz"
    target = (base / filename).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError("Stage artifact path must stay inside mounted stage directory")
    _reject_inputs_path(target, "Stage artifact")
    with np.load(target, allow_pickle=False) as raw:
        data = {k: np.asarray(raw[k]) for k in raw.files}
    record_guard("load_stage_artifact", stage=sid, artifact=target.relative_to(base).as_posix())
    return data


_GENERIC_FORBIDDEN_INPUT_SEGMENTS = frozenset({
    "paper_source",
    "laion复现参考",
    "上下文备份.md",
    "laion生成实验自动复现规范.md",
})


def _resolve_input_asset_file(
    asset: str,
    rel_path: str,
    *,
    inputs_root: Path | str | None = None,
    plan_path: Path | str | None = None,
) -> tuple[Path, str, str]:
    """Resolve and data_access-verify a read-only file inside `/inputs/<asset>/`."""
    asset_name = str(asset or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", asset_name):
        raise ValueError(f"Invalid asset name: {asset!r}")
    if not isinstance(rel_path, str):
        raise ValueError(f"rel_path must be a string, got {type(rel_path).__name__}")
    raw_rel = rel_path.strip()
    if "\\" in raw_rel or "\x00" in raw_rel or raw_rel.startswith("/"):
        raise ValueError(f"Forbidden relative input path: {rel_path!r}")
    parts = [p for p in raw_rel.split("/") if p]
    if any(p in {".", ".."} for p in parts):
        raise ValueError(f"Path traversal is forbidden in input path: {rel_path!r}")
    if any(p.lower() in _GENERIC_FORBIDDEN_INPUT_SEGMENTS for p in parts):
        raise PermissionError(f"Forbidden answer/spec segment in input path: {rel_path!r}")
    rel_norm = "/".join(parts)

    in_sandbox = _is_sandbox_support_mount()
    if in_sandbox:
        base_inputs = Path("/inputs").resolve()
    elif inputs_root is not None:
        base_inputs = Path(inputs_root).resolve()
    else:
        base_inputs = Path(os.environ.get("LAION_INPUTS_DIR", "/inputs")).resolve()

    if not base_inputs.is_dir():
        raise FileNotFoundError(f"Inputs root directory not mounted: {base_inputs}")

    asset_entry = base_inputs / asset_name
    if asset_entry.is_symlink() or not asset_entry.exists():
        raise FileNotFoundError(f"Asset {asset_name!r} is not mounted under {base_inputs}")
    resolved_asset = asset_entry.resolve()
    if not resolved_asset.is_relative_to(base_inputs) or resolved_asset == base_inputs:
        raise PermissionError(f"Asset path escapes inputs root: {asset_name!r}")

    single_file_name = ""
    if asset_entry.is_file():
        if rel_norm and rel_norm != asset_entry.name:
            raise FileNotFoundError(f"Single-file asset {asset_name!r} has no child path {rel_norm!r}")
        target = resolved_asset
        single_file_name = asset_entry.name
        effective_rel = ""
    else:
        if not rel_norm:
            raise ValueError(f"rel_path must identify a file inside directory asset {asset_name!r}")
        cur = asset_entry
        for seg in parts:
            cur = cur / seg
            if cur.is_symlink():
                raise PermissionError(f"Symlink component forbidden inside /inputs: {seg!r}")
        target = cur.resolve()
        if not target.is_relative_to(resolved_asset) or target == resolved_asset or not target.is_file():
            raise FileNotFoundError(f"Input file not found: /inputs/{asset_name}/{rel_norm}")
        effective_rel = rel_norm

    plan_candidate: Path | None = None
    if in_sandbox:
        plan_candidate = Path("/plan.json")
    elif plan_path is not None:
        plan_candidate = Path(plan_path)
    elif os.environ.get("LAION_PLAN_PATH", "").strip():
        plan_candidate = Path(os.environ["LAION_PLAN_PATH"].strip())

    if plan_candidate is not None and plan_candidate.is_file() and not plan_candidate.is_symlink():
        plan_doc = read_json(plan_candidate)
        access = plan_doc.get("data_access") if isinstance(plan_doc, dict) else None
        if isinstance(access, dict):
            subpaths = access.get(asset_name)
            if not isinstance(subpaths, list) or not subpaths:
                raise PermissionError(f"Input access denied: asset {asset_name!r} has empty/absent data_access")
            allowed = False
            for sub in subpaths:
                clean_sub = str(sub or "").strip().strip("/")
                if clean_sub == "":
                    allowed = True
                    break
                if single_file_name and clean_sub == single_file_name and effective_rel == "":
                    allowed = True
                    break
                if effective_rel == clean_sub or effective_rel.startswith(clean_sub + "/"):
                    allowed = True
                    break
            if not allowed:
                raise PermissionError(
                    f"Input access denied for /inputs/{asset_name}/{effective_rel}: "
                    f"not declared in plan.data_access[{asset_name!r}]"
                )

    return target, asset_name, effective_rel or rel_norm


# Batch 1 reads each authorized file in full and records its sha256.
# T06-A extension point: chunked or on-demand reads for large arrays are not
# implemented here. Do not add EEG, fMRI, or behavioral branches to these loaders.
_INPUT_READ_MODE = "full"


def _input_read_evidence(target: Path, schema: dict[str, Any]) -> dict[str, Any]:
    return {"sha256": sha256_file(target), "read_mode": _INPUT_READ_MODE, "schema": schema}


def load_input_npz(
    asset: str,
    rel_path: str,
    *,
    keys: Sequence[str] | None = None,
    inputs_root: Path | str | None = None,
    plan_path: Path | str | None = None,
) -> dict[str, np.ndarray]:
    """Load read-only `.npz` arrays from an authorized `/inputs/<asset>/<rel_path>` file."""
    target, asset_name, rel_norm = _resolve_input_asset_file(
        asset, rel_path, inputs_root=inputs_root, plan_path=plan_path
    )
    want = list(dict.fromkeys(str(k) for k in keys)) if keys is not None else None
    with np.load(target, allow_pickle=False) as raw:
        available = list(raw.files)
        chosen = available if want is None else want
        missing = [k for k in chosen if k not in available]
        if missing:
            raise KeyError(f"Missing keys {missing} in /inputs/{asset_name}/{rel_norm}; available={available}")
        data = {k: np.asarray(raw[k]) for k in chosen}
    schema = {
        "keys": sorted(data.keys()),
        "shapes": {k: [int(x) for x in np.asarray(v).shape] for k, v in data.items()},
        "dtypes": {k: str(np.asarray(v).dtype) for k, v in data.items()},
    }
    record_guard(
        "load_input_npz",
        asset=asset_name,
        path=rel_norm,
        keys=sorted(data.keys()),
        **_input_read_evidence(target, schema),
    )
    return data


def load_input_npy(
    asset: str,
    rel_path: str,
    *,
    inputs_root: Path | str | None = None,
    plan_path: Path | str | None = None,
) -> np.ndarray:
    """Load a read-only `.npy` array from an authorized `/inputs/<asset>/<rel_path>` file."""
    target, asset_name, rel_norm = _resolve_input_asset_file(
        asset, rel_path, inputs_root=inputs_root, plan_path=plan_path
    )
    arr = np.asarray(np.load(target, allow_pickle=False))
    shape = [int(x) for x in arr.shape]
    record_guard(
        "load_input_npy",
        asset=asset_name,
        path=rel_norm,
        shape=shape,
        **_input_read_evidence(target, {"shape": shape, "dtype": str(arr.dtype)}),
    )
    return arr


def load_input_h5(
    asset: str,
    rel_path: str,
    key: str | None = None,
    *,
    inputs_root: Path | str | None = None,
    plan_path: Path | str | None = None,
) -> dict[str, Any] | np.ndarray:
    """Inspect keys or load a dataset from an authorized HDF5 file under `/inputs/<asset>/`."""
    target, asset_name, rel_norm = _resolve_input_asset_file(
        asset, rel_path, inputs_root=inputs_root, plan_path=plan_path
    )
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(f"h5py is required to read /inputs/{asset_name}/{rel_norm}") from exc

    with h5py.File(target, "r") as handle:
        if key is None:
            datasets: dict[str, dict[str, Any]] = {}

            def _visitor(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    datasets[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}

            handle.visititems(_visitor)
            record_guard(
                "load_input_h5",
                asset=asset_name,
                path=rel_norm,
                mode="inspect",
                **_input_read_evidence(target, {"datasets": datasets}),
            )
            return {"keys": sorted(datasets.keys()), "datasets": datasets}

        ds_key = str(key).strip().lstrip("/")
        if ds_key not in handle or not isinstance(handle[ds_key], h5py.Dataset):
            raise KeyError(f"Dataset key {key!r} not found in /inputs/{asset_name}/{rel_norm}")
        arr = np.asarray(handle[ds_key][:])
    shape = [int(x) for x in arr.shape]
    record_guard(
        "load_input_h5",
        asset=asset_name,
        path=rel_norm,
        key=ds_key,
        shape=shape,
        **_input_read_evidence(target, {"key": ds_key, "shape": shape, "dtype": str(arr.dtype)}),
    )
    return arr


def load_input_table(
    asset: str,
    rel_path: str,
    *,
    required_columns: Sequence[str] | None = None,
    inputs_root: Path | str | None = None,
    plan_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load an authorized CSV/TSV input table cleanly via `csv.DictReader`."""
    target, asset_name, rel_norm = _resolve_input_asset_file(
        asset, rel_path, inputs_root=inputs_root, plan_path=plan_path
    )
    delim = "\t" if target.suffix.lower() == ".tsv" else ","
    with target.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delim)
        columns = [str(c) for c in (reader.fieldnames or [])]
        rows = [dict(r) for r in reader]
    if required_columns is not None:
        missing_cols = [str(c) for c in required_columns if str(c) not in columns]
        if missing_cols:
            raise ValueError(
                f"Missing columns {missing_cols} in /inputs/{asset_name}/{rel_norm}; columns={columns}"
            )
    record_guard(
        "load_input_table",
        asset=asset_name,
        path=rel_norm,
        n_rows=len(rows),
        columns=columns,
        **_input_read_evidence(target, {"columns": columns, "n_rows": len(rows)}),
    )
    return {"columns": columns, "rows": rows, "n_rows": len(rows)}


def load_input_json(
    asset: str,
    rel_path: str,
    *,
    inputs_root: Path | str | None = None,
    plan_path: Path | str | None = None,
) -> Any:
    """Load an authorized JSON document under `/inputs/<asset>/<rel_path>`."""
    target, asset_name, rel_norm = _resolve_input_asset_file(
        asset, rel_path, inputs_root=inputs_root, plan_path=plan_path
    )
    data = read_json(target)
    record_guard(
        "load_input_json",
        asset=asset_name,
        path=rel_norm,
        **_input_read_evidence(target, {"json_type": type(data).__name__}),
    )
    return data


def load_input_array(
    asset: str,
    rel_path: str,
    key: str | None = None,
    *,
    inputs_root: Path | str | None = None,
    plan_path: Path | str | None = None,
) -> np.ndarray | dict[str, np.ndarray]:
    """Load one authorized array by file suffix.

    This is a format dispatcher only. It does not interpret EEG, fMRI, or
    behavioral meaning. `.npy` ignores `key`; `.npz` returns one array when
    `key` is set and the selected mapping otherwise; HDF5 requires `key`.
    """
    suffix = Path(str(rel_path)).suffix.lower()
    if suffix == ".npy":
        if key is not None:
            raise ValueError("load_input_array key is only valid for .npz or HDF5 files")
        return load_input_npy(asset, rel_path, inputs_root=inputs_root, plan_path=plan_path)
    if suffix == ".npz":
        data = load_input_npz(
            asset,
            rel_path,
            keys=[key] if key else None,
            inputs_root=inputs_root,
            plan_path=plan_path,
        )
        return data if key is None else data[key]
    if suffix in {".h5", ".hdf5"}:
        if key is None:
            raise ValueError("load_input_array requires key for HDF5 files")
        loaded = load_input_h5(asset, rel_path, key=key, inputs_root=inputs_root, plan_path=plan_path)
        if not isinstance(loaded, np.ndarray):
            raise TypeError(f"HDF5 key {key!r} did not load as an array")
        return loaded
    raise ValueError(
        f"load_input_array does not read suffix {suffix!r}; use load_input_table or load_input_json"
    )


def assert_aligned(ids_a, ids_b) -> None:
    if not np.array_equal(ids_a, ids_b):
        raise ValueError("Paired arrays must use identical, identically ordered image IDs")
    record_guard("assert_aligned", n=int(len(ids_a)))


class TrainOnlyScaler:
    def fit(self, train):
        train = np.asarray(train, dtype=float)
        if train.ndim == 0 or not train.size or not np.isfinite(train).all():
            raise ValueError("Training values must form a nonempty finite array")
        self.mean_ = train.mean(axis=0)
        sd = train.std(axis=0)
        self.scale_ = np.where(sd == 0, 1.0, sd)
        record_guard("TrainOnlyScaler.fit", n_samples=int(train.shape[0]))
        return self

    def transform(self, values):
        if not hasattr(self, "mean_"):
            raise ValueError("Fit the scaler using training data first")
        values = np.asarray(values, dtype=float)
        if values.ndim == 0 or values.shape[1:] != self.mean_.shape:
            raise ValueError("Transform dimensions do not match training features")
        return (values - self.mean_) / self.scale_


SUPPORTED_TESTS = (
    "estimate", "custom", "paired_t", "paired_tost", "exact_sign_flip", "subject_permutation",
    "within_subject_roi_permutation", "mantel",
)
MAX_EXACT_PERMUTATIONS = 100_000
TEST_TAILS = {"less", "greater", "two-sided"}


def check_stat_reachability(plan) -> dict:
    """Check exact-test + Holm family floors and parametric MDE/TOST resolution."""
    specs = plan.get("statistics", [])
    specs = [specs] if isinstance(specs, dict) else specs
    if not isinstance(specs, list):
        return {"tests": [], "blocking_issues": ["statistics must be a list"]}
    records, issues = [], []
    for i, spec in enumerate(specs):
        if isinstance(spec, dict) and spec.get("test") in ("custom", "estimate"):
            if spec["test"] == "custom" and (not isinstance(spec.get("method"), str) or not spec["method"].strip()):
                issues.append(f"statistics[{i}]: declare the custom method and its analysis unit")
            elif spec["test"] == "estimate" and spec.get("decision", "estimate") != "estimate":
                issues.append(f"statistics[{i}]: descriptive estimates cannot require a significance decision")
            continue
        try:
            records.append(_stat_resolution(spec))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            issues.append(f"statistics[{i}]: {exc}")
            continue
        record = records[-1]
        if record["decision"] == "significance":
            if not record["decision_reachable"]:
                issues.append(
                    f"statistics[{i}] ({record['test']}): minimum attainable p="
                    f"{record['minimum_decision_p']:.4f} >= alpha={record['alpha']} "
                    f"for n={record['n']}, family_size={record['family_size']}; "
                    "use an estimate or revise the method with justification"
                )
    return {"tests": records, "blocking_issues": issues}


def _stat_resolution(spec):
    if not isinstance(spec, dict):
        raise ValueError("Expected a statistics object")
    test = spec["test"]
    n = spec["n"]
    alpha = float(spec.get("alpha", .05))
    family_size = spec.get("family_size", 1)
    tail = spec.get("alternative", "two-sided")
    # A fully specified built-in test (n, alternative, alpha) is a confirmatory decision
    # unless the plan explicitly opts out with decision="estimate". The old default of
    # "estimate" let a plan skip the minimum-attainable-p guard by simply omitting the
    # field: measured in wang2023_nmi_run2, whose only built-in test declared
    # test/n/alternative/alpha plus a prose decision_rule and was still classified
    # descriptive, so the n=5 floor was never checked.
    decision = spec.get("decision", "significance")
    if type(n) is not int or n < 2 or not 0 < alpha < 1:
        raise ValueError("Set n >= 2 and 0 < alpha < 1")
    if test not in SUPPORTED_TESTS:
        raise ValueError(f"Unsupported test {test!r}; choose from {', '.join(SUPPORTED_TESTS)}")
    if test in {"paired_t", "paired_tost", "exact_sign_flip"} and (n > 20 or alpha >= .5):
        raise ValueError("Paired inference requires 2–20 units and alpha < .5")
    if test == "paired_tost" and tail != "two-sided":
        raise ValueError("Paired TOST requires alternative='two-sided'")
    if test == "mantel" and not 3 <= n <= 8:
        raise ValueError("Exact Mantel requires 3–8 units")
    if test == "within_subject_roi_permutation":
        n_roi = spec.get("n_roi")
        if type(n_roi) is not int or not 2 <= n_roi <= 8:
            raise ValueError("Set n_roi between 2 and 8")
        if n > 16 or math.factorial(n_roi) ** n > MAX_EXACT_PERMUTATIONS:
            raise ValueError("Exact structured permutation exceeds the V1 evaluation size")
    if test == "subject_permutation" and n > 8:
        raise ValueError("Exact subject permutation exceeds the V1 evaluation size")
    if type(family_size) is not int or family_size < 1:
        raise ValueError("Set family_size to a positive integer")
    if tail not in TEST_TAILS or decision not in {"estimate", "significance"}:
        raise ValueError("Unknown alternative or decision")
    extra = {}
    if test == "exact_sign_flip":
        p_floor = math.ldexp(2.0 if tail == "two-sided" else 1.0, -n)
    elif test in {"subject_permutation", "mantel"}:
        p_floor = 1 / math.factorial(n)
    elif test == "within_subject_roi_permutation":
        p_floor = 1 / math.factorial(spec["n_roi"]) ** n
    else:
        p_floor = 0.0
    if test == "paired_t":
        df = n - 1
        crit = t.ppf(1 - alpha / (2 if tail == "two-sided" else 1), df)

        def power(d):
            nc = d * math.sqrt(n)
            upper = quad(
                lambda u: norm.cdf(nc - crit * math.sqrt(u / df)) * chi2.pdf(u, df),
                0, chi2.ppf(1 - 1e-12, df),
            )[0]
            if tail != "two-sided":
                return upper
            lower = quad(
                lambda u: norm.cdf(-nc - crit * math.sqrt(u / df)) * chi2.pdf(u, df),
                0, chi2.ppf(1 - 1e-12, df),
            )[0]
            return upper + lower

        hi = 2.0
        while power(hi) < 0.8:
            hi *= 2.0
        extra["mde_standardized_80pct_power"] = float(brentq(lambda d: power(d) - .8, 0.0, hi))
    elif test == "paired_tost":
        margin = float(spec["margin"])
        if not math.isfinite(margin) or margin <= 0 or alpha >= .5:
            raise ValueError("Paired TOST needs a positive finite margin and alpha < .5")
        if "difference_sd" in spec:
            sd = float(spec["difference_sd"])
            if not math.isfinite(sd) or sd <= 0:
                raise ValueError("difference_sd must be finite and positive")
            df = n - 1
            z = margin * math.sqrt(n) / sd
            crit = t.ppf(1 - alpha, df)
            extra["tost_power_at_zero_difference"] = float(quad(
                lambda u: (2 * norm.cdf(z - crit * math.sqrt(u / df)) - 1) * chi2.pdf(u, df),
                0, min(df * (z / crit) ** 2, chi2.ppf(1 - 1e-10, df)),
            )[0])
    correction = spec.get("correction")
    if correction not in (None, "holm"):
        raise ValueError("Use a custom method for other multiple-comparison corrections")
    factor = family_size if correction == "holm" else 1
    min_decision_p = min(1.0, p_floor * factor)
    return {"test": test, "n": n, "alpha": alpha, "family_size": family_size,
            "alternative": tail, "decision": decision, "minimum_raw_p": p_floor,
            "minimum_decision_p": min_decision_p,
            "correction": correction, "decision_reachable": min_decision_p < alpha, **extra}


def _tail_probability(null, observed, tail):
    if tail == "two-sided":
        null, observed = np.abs(null), abs(observed)
    elif tail == "less":
        null, observed = -null, -observed
    elif tail != "greater":
        raise ValueError("Unknown alternative")
    return float(np.mean((null >= observed) | np.isclose(null, observed, atol=1e-12, rtol=1e-12)))


def paired_inference(a, b, *, alpha=.05, margin=None, fisher_z=False, alternative="two-sided"):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not 2 <= len(a) <= 20:
        raise ValueError("Supply 2–20 aligned independent paired units")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not 0 < alpha < .5:
        raise ValueError("Paired values must be finite and alpha must be in (0, .5)")
    if alternative not in TEST_TAILS or (margin is not None and alternative != "two-sided"):
        raise ValueError("Invalid alternative for paired inference")
    if margin is not None and (not math.isfinite(margin) or margin <= 0):
        raise ValueError("Equivalence margin must be positive and finite")
    if fisher_z:
        if np.any(np.abs(a) >= 1) or np.any(np.abs(b) >= 1):
            raise ValueError("Fisher z requires correlation coefficients strictly inside (-1, 1)")
        a, b = np.arctanh(a), np.arctanh(b)
    diff = a - b
    n = len(diff)
    mean, se = float(diff.mean()), float(diff.std(ddof=1) / math.sqrt(n))
    sums = np.array([0.0])
    for d in diff:
        sums = np.r_[sums + d, sums - d]
    interval = t.ppf(1 - alpha / 2, n - 1) * se
    p_t = None
    if se:
        stat = mean / se
        p_t = {"less": t.cdf(stat, n - 1), "greater": t.sf(stat, n - 1),
               "two-sided": 2 * t.sf(abs(stat), n - 1)}[alternative]
    result = {"n": n, "positive": int((diff > 0).sum()), "negative": int((diff < 0).sum()),
              "effect": mean, "scale": "fisher_z" if fisher_z else "raw",
              "p_exact_floor": math.ldexp(2.0 if alternative == "two-sided" else 1.0, -n),
              "ci": [float(mean - interval), float(mean + interval)] if se else None,
              "p_exact": _tail_probability(sums, diff.sum(), alternative),
              "p_t": float(p_t) if p_t is not None else None}
    if margin is not None:
        p_tost = float(max(t.sf((mean + margin) / se, n - 1),
                           t.cdf((mean - margin) / se, n - 1))) if se else None
        band = t.ppf(1 - alpha, n - 1) * se
        result.update(p_tost=p_tost, equivalent=p_tost is not None and p_tost < alpha,
                      equivalence_ci=[float(mean - band), float(mean + band)] if se else None)
    record_guard("paired_t", n=n, alternative=alternative, alpha=alpha)
    record_guard("exact_sign_flip", n=n, alternative=alternative)
    if margin is not None:
        record_guard("paired_tost", n=n, alternative=alternative, alpha=alpha, margin=float(margin))
    return result


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Provide a predeclared family of finite p-values in [0, 1]")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    record_guard("holm_adjust", family_size=int(len(p)))
    return adjusted


def _correlation(a, b):
    a, b = a.ravel(), b.ravel()
    a, b = a - a.mean(), b - b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if scale == 0:
        raise ValueError("Correlation is undefined for a constant input")
    return float(np.clip(a @ b / scale, -1, 1))


def _perm_eval(a, b, scheme, alternative):
    n, r = a.shape
    if scheme == "subject_permutation":
        count = math.factorial(n)
        vectors = (b[list(order)] for order in itertools.permutations(range(n)))
    elif scheme == "within_subject_roi_permutation":
        count = math.factorial(r) ** n
        vectors = (b[np.arange(n)[:, None], order] for order in
                   itertools.product(itertools.permutations(range(r)), repeat=n))
    else:
        raise ValueError("Unknown exact permutation scheme")
    if count > MAX_EXACT_PERMUTATIONS:
        raise ValueError("Exact structured permutation exceeds the V1 evaluation size")
    observed = _correlation(a, b)
    null = np.fromiter((_correlation(a, vector) for vector in vectors), dtype=float, count=count)
    return {"effect": observed, "p_exact": _tail_probability(null, observed, alternative),
            "n_permutations": count}


def structured_permutation(a, b, *, scheme, alternative="two-sided"):
    """Run an exact permutation on aligned subject × ROI matrices."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or min(a.shape) < 1 or a.shape[0] < 2:
        raise ValueError("Supply aligned matrices with shape subjects × ROIs")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Complete subject × ROI matrices are required")
    result = _perm_eval(a, b, scheme, alternative)
    record_guard(scheme, shape=list(a.shape), n=len(a), n_roi=a.shape[1], alternative=alternative)
    return result


def mantel_permutation(mat_a, mat_b, *, alternative="two-sided"):
    """Exact n! synchronous row/column Mantel test using strictly upper-triangular triu(k=1)."""
    mat_a, mat_b = np.asarray(mat_a, dtype=float), np.asarray(mat_b, dtype=float)
    if mat_a.shape != mat_b.shape or mat_a.ndim != 2 or mat_a.shape[0] != mat_a.shape[1]:
        raise ValueError("Mantel test requires aligned square matrices")
    n = mat_a.shape[0]
    if not 3 <= n <= 8 or not np.isfinite(mat_a).all() or not np.isfinite(mat_b).all():
        raise ValueError("Mantel exact permutation requires finite n×n matrices with 3 <= n <= 8")
    iu = np.triu_indices(n, k=1)
    vec_a = mat_a[iu]
    observed = _correlation(vec_a, mat_b[iu])
    count = math.factorial(n)
    null = np.fromiter(
        (_correlation(vec_a, mat_b[np.ix_(order, order)][iu])
         for order in itertools.permutations(range(n))),
        dtype=float, count=count,
    )
    record_guard("mantel", n=n, n_pairs=int(len(vec_a)), alternative=alternative)
    return {"effect": observed, "p_exact": _tail_probability(null, observed, alternative),
            "n_permutations": count, "n_pairs": int(len(vec_a))}


def record_analysis_check(check: str, passed: bool) -> None:
    """Record a plan-defined scientific check after running it."""
    if not isinstance(check, str) or not check.strip() or passed is not True:
        raise ValueError(f"Analysis check failed or was invalid: {check!r}")
    record_guard("analysis_check", check=check)


def record_deferred_statistic(
    test: str,
    *,
    planned_n: int,
    smoke_n: int | None = None,
    strategy: str | None = None,
    reason: str = "check_mode_subsampled",
    family_size: int | None = None,
    alternative: str | None = None,
    alpha: float | None = None,
    margin: float | None = None,
    n_roi: int | None = None,
) -> dict[str, Any]:
    """Record a confirmatory statistical test explicitly deferred during `check` mode.

    Host verification allows deferred statistics ONLY in `check` mode when locked
    `plan.execution_policy.check_sampling.defer_confirmatory_stats` is True; `full`
    and `clean_verify` strictly reject deferred statistics and require exact execution.
    """
    valid_names = set(SUPPORTED_TESTS) | {"holm_adjust"}
    if not isinstance(test, str) or test not in valid_names:
        raise ValueError(f"Unsupported deferred statistic test {test!r}; expected one of {sorted(valid_names)}")
    if type(planned_n) is not int or planned_n <= 0:
        raise ValueError(f"planned_n must be a positive int; got {planned_n!r}")
    if smoke_n is not None and (type(smoke_n) is not int or smoke_n <= 0):
        raise ValueError(f"smoke_n must be a positive int or None; got {smoke_n!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Deferred statistic requires a nonempty reason")
    detail: dict[str, Any] = {
        "test": test,
        "planned_n": planned_n,
        "reason": reason.strip()[:240],
    }
    if smoke_n is not None:
        detail["smoke_n"] = smoke_n
    if isinstance(strategy, str) and strategy.strip():
        detail["strategy"] = strategy.strip()
    if family_size is not None:
        detail["family_size"] = int(family_size)
    if alternative is not None:
        detail["alternative"] = str(alternative)
    if alpha is not None:
        detail["alpha"] = float(alpha)
    if margin is not None:
        detail["margin"] = float(margin)
    if n_roi is not None:
        detail["n_roi"] = int(n_roi)
    record_guard("deferred_statistic", **detail)
    return detail


def save_structured_result(
    result_id: str,
    data: Any,
    *,
    claim_id: str,
    kind: str,
    axes: Sequence[str],
    unit: str,
    artifact_rel: str | None = None,
    uncertainty: Mapping[str, Any] | None = None,
    equivalence_rule: Mapping[str, Any] | None = None,
    source_task: str = "final_pipeline",
    out_dir: Path | str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a structured high-dimensional result under `/out/results/` and update `results/result_manifest.json`.

    Supports `.npz` (dict of arrays), `.npy` (single array), `.csv`/`.tsv` (list of row dicts), and `.json`.
    """
    if not isinstance(result_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", result_id.strip()):
        raise ValueError(f"Invalid structured result_id: {result_id!r}")
    rid = result_id.strip()
    if not isinstance(claim_id, str) or not claim_id.strip():
        raise ValueError("claim_id must be a nonempty string")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("kind must be a nonempty string")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be a nonempty string")
    axes_list = [str(a).strip() for a in axes if isinstance(a, str) and a.strip()]
    if not axes_list:
        raise ValueError("axes must be a nonempty sequence of axis/column labels")

    if _is_sandbox_support_mount():
        base_out = Path("/out").resolve()
    elif out_dir is not None:
        raw_out = Path(out_dir)
        if raw_out.is_symlink():
            raise ValueError(f"Structured result out_dir cannot be a symlink: {out_dir}")
        _reject_inputs_path(raw_out, "out_dir")
        base_out = raw_out.resolve()
    else:
        base_out = _resolve_trusted_dir("LAION_OUT_DIR", "/out", label="LAION_OUT_DIR")

    results_dir = base_out / "results"
    if results_dir.is_symlink():
        raise ValueError("Structured results directory cannot be a symlink")
    results_dir.mkdir(parents=True, exist_ok=True)
    results_dir_resolved = results_dir.resolve()

    # Infer format & target path safely under results/
    if artifact_rel is None:
        if isinstance(data, Mapping) and all(isinstance(v, np.ndarray) for v in data.values()) and data:
            rel = f"results/{rid}.npz"
        elif isinstance(data, np.ndarray):
            rel = f"results/{rid}.npy"
        elif isinstance(data, list) and (not data or isinstance(data[0], Mapping)):
            rel = f"results/{rid}.csv"
        else:
            rel = f"results/{rid}.json"
    else:
        clean = str(artifact_rel).strip().lstrip("/")
        if not clean.startswith("results/"):
            clean = f"results/{clean}"
        if ".." in clean.split("/"):
            raise ValueError(f"Illegal artifact_rel path: {artifact_rel!r}")
        rel = clean

    if rel == "results/result_manifest.json" or Path(rel).name == "guards.json":
        raise ValueError(f"Protected manifest/guard path cannot be overwritten: {rel!r}")

    # Verify zero symlinks on every intermediate segment and leaf before resolving/writing.
    probe = base_out
    for part in Path(rel).parts:
        probe = probe / part
        if probe.is_symlink():
            raise ValueError(f"Structured result path traverses symlink segment: {rel!r}")
    raw_target = base_out / rel
    raw_target.parent.mkdir(parents=True, exist_ok=True)
    target = raw_target.resolve()
    if not target.is_relative_to(results_dir_resolved):
        raise ValueError(f"Structured result artifact must stay inside results/: {rel!r}")

    suffix = target.suffix.lower()
    fmt = suffix.lstrip(".")
    shape: list[int] = []
    dtype_str = "structured"
    array_keys: list[str] = []
    primary_key_name: str | None = None
    columns: list[str] = []

    if suffix == ".npz":
        if isinstance(data, np.ndarray):
            payload = {"values": np.asarray(data)}
        elif isinstance(data, Mapping) and data:
            payload = {str(k): np.asarray(v) for k, v in data.items()}
        else:
            raise ValueError("NPZ structured result requires a numpy array or nonempty dict of arrays")
        primary_key_name = next(iter(payload.keys()))
        primary_arr = payload[primary_key_name]
        for k_arr, v_arr in payload.items():
            if v_arr.dtype.kind in {"f", "c"} and not np.all(np.isfinite(v_arr)):
                raise ValueError(f"Structured result {rid!r} array {k_arr!r} contains non-finite values")
        shape = [int(x) for x in primary_arr.shape]
        dtype_str = str(primary_arr.dtype)
        array_keys = sorted(payload.keys())
        np.savez(target, **payload)
    elif suffix == ".npy":
        arr = np.asarray(data)
        if arr.dtype.kind in {"f", "c"} and not np.all(np.isfinite(arr)):
            raise ValueError(f"Structured result {rid!r} contains non-finite values")
        shape = [int(x) for x in arr.shape]
        dtype_str = str(arr.dtype)
        np.save(target, arr, allow_pickle=False)
    elif suffix in {".csv", ".tsv"}:
        if not isinstance(data, list) or not data or not all(isinstance(r, Mapping) for r in data):
            raise ValueError("CSV/TSV structured result requires a nonempty list of row dicts")
        delim = "\t" if suffix == ".tsv" else ","
        columns = list(data[0].keys())
        shape = [len(data), len(columns)]
        dtype_str = "tabular"
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, delimiter=delim)
            writer.writeheader()
            writer.writerows(data)
    elif suffix == ".json":
        atomic_json(target, data)
        shape = [len(data)] if isinstance(data, (list, dict)) else [1]
        dtype_str = type(data).__name__
    else:
        raise ValueError(f"Unsupported structured result suffix: {suffix!r}")

    eq_rule = dict(equivalence_rule or {"method": "allclose", "atol": 1e-6, "rtol": 1e-5})
    entry: dict[str, Any] = {
        "id": rid,
        "claim_id": claim_id.strip(),
        "artifact": rel,
        "kind": kind.strip(),
        "format": fmt,
        "shape": shape,
        "dtype": dtype_str,
        "axes": axes_list,
        "unit": unit.strip(),
        "uncertainty": dict(uncertainty) if isinstance(uncertainty, Mapping) else {"kind": "none"},
        "source_task": str(source_task or "final_pipeline").strip(),
        "file_sha256": sha256_file(target),
        "equivalence_rule": eq_rule,
    }
    if array_keys:
        entry["array_keys"] = array_keys
    if primary_key_name is not None:
        entry["primary_key"] = primary_key_name
    if columns:
        entry["columns"] = columns
    if isinstance(extra, Mapping) and extra:
        entry["extra"] = dict(extra)

    manifest_path = results_dir / "result_manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("results/result_manifest.json cannot be a symlink")
    manifest: dict[str, Any] = {"version": 1, "results": []}
    if manifest_path.is_file():
        try:
            loaded = read_json(manifest_path)
            if isinstance(loaded, dict) and isinstance(loaded.get("results"), list):
                manifest = loaded
        except (OSError, ValueError):
            manifest = {"version": 1, "results": []}
    existing = [r for r in manifest["results"] if isinstance(r, dict) and r.get("id") != rid]
    existing.append(entry)
    existing.sort(key=lambda r: str(r.get("id") or ""))
    manifest["results"] = existing
    manifest["manifest_sha256"] = canonical_sha256(existing)
    atomic_json(manifest_path, manifest)

    record_guard(
        "save_structured_result",
        result_id=rid,
        claim_id=claim_id.strip(),
        artifact=rel,
        kind=kind.strip(),
        shape=shape,
        unit=unit.strip(),
        file_sha256=entry["file_sha256"],
    )
    return entry


# ==================== LAION 数据层 ====================
# 同时兼容两种挂载布局：
#   服务器生产目录  <root>/laion_voxelz_v1/{main,face}/{all_nc20,support,scan,analysis_units}
#   打包投放目录    <root>/{run_manifest.json,analysis_units,all_nc20/{main,face}/roi_responses}
# 一律通过本层读取，禁止在实验代码里直接 np.load。

MAIN_ROIS = ("V1v", "FFA1", "EBA", "PPA")
FACE_ROIS = ("OFA", "FFA1", "FFA2")

# Digests from the validated Individual prediction sidecars for the LAION AdamW run.
INDIVIDUAL_SHA256 = {
    "ckpt_sub-01_EBA_imagenet.pt": "6a8c781ba4620dca07db505ddba66523e4811730d8f0d5092ea1cca8073e2463",
    "ckpt_sub-01_FFA1_imagenet.pt": "db0f995769a9cb907298d3bddc8e3f97fd96310ec37e78c7c00a71c8ba7ab34a",
    "ckpt_sub-01_PPA_imagenet.pt": "993d1b632dd88fd3c69fd0fe0a6799bb592e0478920161c7ab6e2559acd5b92a",
    "ckpt_sub-01_V1v_imagenet.pt": "12842e2fce5bc855c465d89f5594d3a24fb4157629a0ba37573dbebae1abb460",
    "ckpt_sub-03_EBA_imagenet.pt": "de3ca95ddbbd1d1427c8dcc80a137afdef2008828c0b71adb05b48a6aeafe21d",
    "ckpt_sub-03_FFA1_imagenet.pt": "8670b8268f57e10c1d8b60ab69afa68e44fbc532ef44c097eb8316de8a562fdb",
    "ckpt_sub-03_PPA_imagenet.pt": "4a7077468a83d417afcf949d794c85cb61ef89e6ed22155a91a8aeff2466025a",
    "ckpt_sub-03_V1v_imagenet.pt": "944a16c356b754fc831b1dd4d3eb93c1af19a3f5e6c6b245cfe5c86ef73847a0",
    "ckpt_sub-05_EBA_imagenet.pt": "dfede66a911ba0ec7c0258a28f60970c1a576e910e73d40ccc5be25214760ef9",
    "ckpt_sub-05_FFA1_imagenet.pt": "119d190dca26d6aee783f1ef28b2dfa29174fb62f75bf8a006a1597635a012ad",
    "ckpt_sub-05_PPA_imagenet.pt": "3a1dcca6fb380ecf8887df31141b0e0d3d8987a07e44fb0416b92356814eabd4",
    "ckpt_sub-05_V1v_imagenet.pt": "bf3a6f18092bffe86ff6bd31ffe529d083308715dcb3c7beed6f3df38460416a",
    "ckpt_sub-06_EBA_imagenet.pt": "8a5f3500771258ac86290796b24d04fa94d5567391b3e1ea9a5ad23f72cf93a3",
    "ckpt_sub-06_FFA1_imagenet.pt": "069058ae796bd64e5c609f6020be6f9282e9f8f97ba088c431e4093f1f686fdc",
    "ckpt_sub-06_PPA_imagenet.pt": "45840ce2d20f7872e728446b9192851664bb36fd49aebdf7a942bc7704aae316",
    "ckpt_sub-06_V1v_imagenet.pt": "fe3f52cee798bc47fe6ad4296de1b9c4cf704cb70562a38c9221675d9b26ae26",
    "ckpt_sub-07_EBA_imagenet.pt": "d1ee6e86b609772feb866e1cb9ce988baff11c2959e0aa804697d53a8aa82f64",
    "ckpt_sub-07_FFA1_imagenet.pt": "912218ea187e7c2f08f097c3b20d1358c7d2a67a77af612301409d966b4b5f11",
    "ckpt_sub-07_PPA_imagenet.pt": "3ef30dff761eb3aa078923d8999b4ec6059e504d15ede715ab4ce6fbd61d29ea",
    "ckpt_sub-07_V1v_imagenet.pt": "ad9306e08535415265d532ebc29aa43bcf04213e2c63d8c1ed21547197b0c9b2",
}
INDIVIDUAL_SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")


def brain_bundle_digest(root: Path, *, verify_contents: bool = True) -> str:
    """Identify the pinned Individual bundle and optionally verify checkpoint bytes."""
    if not root.is_dir() or {p.name for p in root.iterdir()} != set(INDIVIDUAL_SHA256):
        raise ValueError("brain asset must contain exactly the 20 LAION Individual checkpoint files")
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected LAION Individual checkpoint: {path.name}")
        if verify_contents and sha256_file(path) != INDIVIDUAL_SHA256[path.name]:
            raise ValueError(f"Unexpected LAION Individual checkpoint: {path.name}")
    return canonical_sha256(INDIVIDUAL_SHA256)


def predict_roi(images, roi: str, *, batch_size: int = 32, device=None):
    """Predict from RGB uint8 NHWC images at training resolution (227 × 227)."""
    images = np.asarray(images)
    if (roi not in MAIN_ROIS or images.ndim != 4 or images.shape[1:] != (227, 227, 3)
            or not len(images) or images.dtype != np.uint8 or type(batch_size) is not int or batch_size < 1):
        raise ValueError("Expected a main ROI, nonempty uint8 RGB (N,227,227,3), and positive batch size")
    import torch
    from torch import nn
    from torchvision.models import resnet50

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    backbone = resnet50(weights=None)
    # Same architecture and normalization as gen_individual_predictions.py.
    core = nn.Sequential(*list(backbone.children())[:-2])
    model = nn.Sequential(core, nn.AdaptiveMaxPool2d(1), nn.Flatten(1), nn.Linear(2048, 1)).to(device).eval()
    mean = torch.tensor([.485, .456, .406], device=device).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(3, 1, 1)
    subject_predictions = []
    with torch.inference_mode():
        for subject in INDIVIDUAL_SUBJECTS:
            path = Path("/inputs/brain") / f"ckpt_{subject}_{roi}_imagenet.pt"
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _stream_sha256(handle)
                if digest != INDIVIDUAL_SHA256[path.name]:
                    raise ValueError(f"Unexpected LAION Individual checkpoint: {path.name}")
                handle.seek(0)
                checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            del checkpoint
            outputs = []
            for start in range(0, len(images), batch_size):
                batch = torch.from_numpy(images[start:start + batch_size].copy()).permute(0, 3, 1, 2)
                batch = (batch.to(device=device, dtype=torch.float32).div_(255.0) - mean) / std
                outputs.append(model(batch).flatten().cpu().numpy())
            subject_predictions.append(np.concatenate(outputs))
    predictions = np.stack(subject_predictions)
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite LAION Individual model predictions")
    record_guard("predict_roi", roi=roi, subjects=list(INDIVIDUAL_SUBJECTS), n_images=len(images))
    return predictions.mean(axis=0)


_EXPECTED_POOL = {"main": "training trials", "face": "non-holdout trials"}
_META_CANDIDATES = ("stimuli/task-images_metadata.csv", "task-images_metadata.csv")
_STIMULI_CANDIDATES = ("laion/stimuli_227.npy", "stimuli_227.npy")
_ORDER_CANDIDATES = ("laion/stimuli_227_order.json", "stimuli_227_order.json")
_H5_CANDIDATES = ("laion/image_features/multimodal_features_227.h5",
                  "image_features/multimodal_features_227.h5")
_H5_FEATURES = ("resnet50", "clip", "dinov2")
_NPY_FEATURES = {
    "resnet50": ("laion/image_features/resnet50_227.npy", "image_features/resnet50_227.npy"),
    "resnet50_avg": ("laion/image_features/resnet50_227_avg.npy",
                     "image_features/resnet50_227_avg.npy"),
    "resnet50_native": ("laion/image_features/resnet50_native.npy",
                        "image_features/resnet50_native.npy"),
}
_ROLE_RULES = (
    ("audit", ("/audit/",)), ("analysis_units", ("/analysis_units/",)),
    ("manifest", ("/manifests/", "/_manifest/")), ("support", ("/support/",)),
    ("scan", ("/scan/",)), ("stimuli", ("stimuli_227", "/stimuli/", "task-images_metadata.csv")),
    ("features", ("/image_features/",)), ("noise_ceiling", ("/noise_ceiling/",)),
)
_ALLOWED_TOP_ENTRIES = {
    "laion", "laion_voxelz_v1", "laion_voxelz_pilot",
    "laion_session_z", "laion_session_z_all_trials_archive", "laion_session_z_train_only_20261026",
    "stimuli", "noise_ceiling", "analysis_units", "all_nc20", "main", "face",
    "task-images_metadata.csv", "run_manifest.json", "package_manifest.json", "bundle_manifest.json",
}
_CACHE: dict[str, dict] = {}


def _bucket() -> dict:
    return _CACHE.setdefault(os.environ.get("LAION_DATA_ROOT", "").strip(), {})


def _meta() -> dict:
    bucket = _bucket()
    if "meta" not in bucket:
        bucket["meta"] = load_metadata()
    return bucket["meta"]


def _first_existing(paths, what, *, unique: bool = False):
    tried, found = [], []
    for candidate in paths:
        candidate = Path(candidate)
        tried.append(str(candidate))
        if candidate.exists():
            resolved = candidate.resolve()
            if all(r != resolved for r in (p.resolve() for p in found)):
                found.append(candidate)
            if not unique:
                return candidate
    if not found:
        raise FileNotFoundError(f"{what} 未找到；已尝试 {len(tried)} 个位置：{tried}")
    if unique and len(found) > 1:
        raise ValueError(f"{what} 同时命中多个冲突布局候选，拒绝静默选一：{[str(p) for p in found]}")
    return found[0]


def _check_root_allowlist(root: Path) -> None:
    illegal = sorted(
        p.name for p in root.iterdir()
        if not p.name.startswith(".") and p.name not in _ALLOWED_TOP_ENTRIES
    )
    if illegal:
        raise ValueError(
            f"数据根目录 {root} 含非白名单顶层条目 {illegal}；"
            f"请挂载隔离后的纯 LAION 数据束以防跨数据集或参考答案泄露"
        )


def _require_sandbox_inputs_root(path: Path, label: str) -> Path:
    raw_abs = Path(os.path.abspath(os.fspath(path)))
    resolved = path.resolve()
    inputs_roots = (Path("/inputs"), Path("/inputs").resolve())
    for candidate in (raw_abs, resolved):
        if not any(candidate.is_relative_to(r) and candidate != r for r in inputs_roots):
            raise ValueError(f"{label} must reside inside /inputs in sandbox execution, got {path}")
    return resolved


def data_root() -> Path:
    """定位已挂载的 LAION 数据包根目录（LAION_DATA_ROOT 或 /inputs/*），执行顶层白名单校验。"""
    in_sandbox = _is_sandbox_support_mount()
    env = os.environ.get("LAION_DATA_ROOT", "").strip()
    if in_sandbox and env:
        _require_sandbox_inputs_root(Path(env), "LAION_DATA_ROOT")
    bucket = _bucket()
    if "root" in bucket:
        cached = bucket["root"]
        if in_sandbox:
            _require_sandbox_inputs_root(Path(cached), "LAION_DATA_ROOT")
        return cached
    if env:
        root = _require_sandbox_inputs_root(Path(env), "LAION_DATA_ROOT") if in_sandbox else Path(env)
        if not root.is_dir():
            raise FileNotFoundError(f"LAION_DATA_ROOT={root} 不是目录")
    else:
        inputs, candidates = Path("/inputs"), []
        if inputs.is_dir():
            candidates = [d for d in sorted(inputs.iterdir()) if d.is_dir() and any(
                (d / marker).exists() for marker in
                ("run_manifest.json", "bundle_manifest.json", "laion_voxelz_v1", "all_nc20", "laion"))]
        candidates += [Path("/inputs/laion_main")] if in_sandbox else [Path("/inputs/laion_main"), Path("/data")]
        root = _first_existing(candidates, "LAION 数据包根目录", unique=True)
    _check_root_allowlist(root)
    bucket["root"] = root
    record_guard("data_root", root=str(root))
    return root


def _role(path: Path) -> str:
    text = "/" + path.as_posix()
    if path.suffix.lower() == ".log":
        return "log"
    if "/all_nc20/" in text and "/roi_responses/" in text:
        return "responses"
    if "/roi_responses/" in text or "/face_roi_responses" in text:
        return "responses_legacy"
    for role, markers in _ROLE_RULES:
        if any(marker in text for marker in markers):
            return role
    if path.name in {"run_manifest.json", "manifest.json", "scope.json",
                     "package_manifest.json", "bundle_manifest.json"}:
        return "manifest"
    return "other"


def describe(role: str | None = None, *, full: bool = False, root=None):
    """运行时枚举数据包内容（永不与磁盘失同步）。默认按目录聚合以节省上下文。"""
    if root is not None:
        root = _require_sandbox_inputs_root(Path(root), "describe root") if _is_sandbox_support_mount() else Path(root)
    else:
        root = data_root()
    if not root.is_dir():
        raise FileNotFoundError(f"describe 的根目录不存在：{root}")
    _check_root_allowlist(root)
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if "paper_source" in rel.lower() or any(seg.lower().startswith("nsd") for seg in rel.split("/")):
            raise ValueError(f"数据包内检测到疑似参考答案或跨数据集文件，拒绝枚举：{rel}")
        files.append({"path": rel, "role": _role(Path(rel)), "bytes": p.stat().st_size})
    if role:
        files = [f for f in files if f["role"] == role]
    if full:
        return {"root": str(root), "n_files": len(files), "files": files}
    groups: dict = {}
    for item in files:
        key = (item["role"], item["path"].rsplit("/", 1)[0] if "/" in item["path"] else ".")
        agg = groups.setdefault(key, {"role": key[0], "dir": key[1],
                                      "n_files": 0, "bytes": 0})
        agg["n_files"] += 1
        agg["bytes"] += item["bytes"]
    return {"root": str(root), "n_files": len(files),
            "roles": sorted({f["role"] for f in files}),
            "groups": sorted(groups.values(), key=lambda g: (g["role"], g["dir"]))}


def _protocol_root(root: Path, protocol: str) -> Path:
    if protocol not in _EXPECTED_POOL:
        raise ValueError(f"protocol 只能是 {sorted(_EXPECTED_POOL)}，收到 {protocol!r}")
    candidates = [root / "laion_voxelz_v1" / protocol, root / protocol]
    if (root / "all_nc20").is_dir():
        candidates.append(root)
    return _first_existing(candidates, f"{protocol} 协议目录", unique=True)


def load_metadata(path=None) -> dict:
    """读取刺激元数据；断言 image_name 唯一非空（仅限包内或显式传入路径）。"""
    if path is None:
        path = _first_existing(
            [data_root() / c for c in _META_CANDIDATES], "刺激元数据 task-images_metadata.csv")
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    names = [row["image_name"] for row in rows]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("stimuli 元数据必须含唯一非空 image_name")
    shared = {row["unique_or_shared"] for row in rows}
    if not shared <= {"unique", "shared"}:
        raise ValueError(f"unique_or_shared 出现未知取值 {sorted(shared - {'unique', 'shared'})}")
    return {"path": str(path), "n": len(names),
            "image_name": np.asarray(names, dtype=str),
            "dataset": np.asarray([row["dataset"] for row in rows], dtype=str),
            "participant": np.asarray([row["participant"] for row in rows], dtype=str),
            "unique_or_shared": np.asarray([row["unique_or_shared"] for row in rows], dtype=str),
            "n_reps": np.asarray([row["n_reps"] for row in rows], dtype=str),
            "index": {name: i for i, name in enumerate(names)}}


def _image_index() -> dict:
    return _meta()["index"]


def _positions(image_ids) -> np.ndarray:
    index = _image_index()
    try:
        return np.asarray([index[str(name)] for name in image_ids], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"图片名不在刺激元数据中：{exc}") from None


def load_stimuli(image_ids=None, *, max_images=8192) -> np.ndarray:
    """返回 uint8 (N,227,227,3)；磁盘上是 (N,3,227,227) 的 CHW，此处已转 HWC。

    全量 25,052 张约 3.6 GB，一次性读取会打满内存；超过 max_images 请分批调用。
    """
    root = data_root()
    tensor = _first_existing([root / c for c in _STIMULI_CANDIDATES], "刺激张量 stimuli_227.npy")
    order = json.loads(_first_existing(
        [root / c for c in _ORDER_CANDIDATES], "刺激顺序 stimuli_227_order.json").read_text())
    meta = _meta()
    if [str(name) for name in order["image_names"]] != list(meta["image_name"]):
        raise ValueError("stimuli_227_order.json 与刺激元数据的行顺序不一致")
    if int(order["n"]) != meta["n"]:
        raise ValueError("stimuli_227_order.json 的 n 与元数据行数不一致")
    arr = np.load(tensor, mmap_mode="r")
    if arr.ndim != 4 or arr.shape[1] != 3 or arr.shape[0] != meta["n"]:
        raise ValueError(f"刺激张量应为 ({meta['n']},3,H,W)，实际 {arr.shape}")
    rows = np.arange(arr.shape[0]) if image_ids is None else _positions(image_ids)
    if len(rows) > max_images:
        raise ValueError(
            f"本次请求 {len(rows)} 张刺激约 {len(rows) * arr[0].nbytes / 1e9:.1f} GB，"
            f"超过 max_images={max_images}；请分批调用或显式提高上限")
    out = np.ascontiguousarray(arr[rows]).transpose(0, 2, 3, 1)
    if out.dtype != np.uint8:
        out = out.astype(np.uint8)
    record_guard("load_stimuli", n_images=int(out.shape[0]))
    return out


def load_features(kind: str, image_ids=None) -> np.ndarray:
    """视觉特征，统一 float32，全量校验图片行数与顺序对齐。"""
    root, rows = data_root(), (None if image_ids is None else _positions(image_ids))
    expected = list(_meta()["image_name"])
    h5_path = None
    if kind in _H5_FEATURES:
        try:
            h5_path = _first_existing([root / c for c in _H5_CANDIDATES], "多模态特征 HDF5", unique=True)
        except FileNotFoundError:
            if kind not in _NPY_FEATURES:
                raise
    if h5_path is not None:
        import h5py

        with h5py.File(h5_path, "r") as handle:
            matrix = handle.get(f"features/{kind}")
            if matrix is not None:
                names = handle["image_ids"][:].astype(str).tolist()
                if matrix.ndim != 2 or matrix.shape[0] != len(expected) or names != expected:
                    raise ValueError(f"{kind} 特征与刺激元数据不对齐（matrix={matrix.shape}, meta={len(expected)}）")
                if rows is None:
                    result = np.asarray(matrix[:], dtype=np.float32)
                else:
                    # HDF5 selection needs sorted unique indices. Restore the requested order and repeats.
                    unique, inverse = np.unique(rows, return_inverse=True)
                    result = np.asarray(matrix[unique], dtype=np.float32)[inverse]
                record_guard("load_features", kind=kind, n_images=int(len(result)))
                return result
        if kind not in _NPY_FEATURES:
            raise ValueError(f"多模态特征 HDF5 缺少 {kind}")
    if kind not in _NPY_FEATURES:
        raise ValueError(f"未知特征 {kind!r}；可选 {sorted(set(_NPY_FEATURES) | set(_H5_FEATURES))}")
    path = _first_existing([root / c for c in _NPY_FEATURES[kind]], f"{kind} 特征缓存", unique=True)
    matrix = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float32)
    names_path = path.with_name(path.stem + "_names.npy")
    if not names_path.is_file():
        raise ValueError(f"{kind} 缺少配套图片顺序文件：{names_path.name}")
    names = np.load(names_path, allow_pickle=True).astype(str).tolist()
    if matrix.ndim != 2 or matrix.shape[0] != len(expected) or names != expected:
        raise ValueError(f"{kind} 特征与刺激元数据不对齐（matrix={matrix.shape}, meta={len(expected)}）")
    result = matrix if rows is None else matrix[rows]
    record_guard("load_features", kind=kind, n_images=int(len(result)))
    return result


def load_responses(subject: str, roi: str, protocol: str = "main") -> dict:
    """ROI 均值响应。断言协议、ROI eligibility 与归一化池，防 main/face 混用。"""
    if protocol not in _EXPECTED_POOL:
        raise ValueError(f"protocol 只能是 {sorted(_EXPECTED_POOL)}，收到 {protocol!r}")
    root = data_root()
    directory = _first_existing([
        root / "laion_voxelz_v1" / protocol / "all_nc20" / protocol / "roi_responses",
        root / "all_nc20" / protocol / "roi_responses",
        root / protocol / "all_nc20" / protocol / "roi_responses",
    ], f"{protocol} 响应目录", unique=True)
    path = directory / f"{subject}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {subject} 的 {protocol} 响应文件：{path}")
    with np.load(path, allow_pickle=False) as raw:
        rois = [str(name) for name in raw["roi_names"]]
        if roi not in rois:
            raise ValueError(f"{subject}/{protocol} 无 ROI {roi}；可选 {rois}")
        column = rois.index(roi)
        status = str(raw["analysis_status"][column])
        if status != "eligible":
            raise ValueError(f"{subject}/{protocol}/{roi} 的 analysis_status={status}，不可进入主推断")
        pool = str(raw["normalization_pool"])
        if pool != _EXPECTED_POOL[protocol]:
            raise ValueError(
                f"{subject}/{protocol}/{roi} 的归一化池为 {pool!r}，"
                f"与 {protocol} 协议约定的 {_EXPECTED_POOL[protocol]!r} 不符")
        result = {
            "y": np.asarray(raw["responses"][:, column], dtype=np.float64),
            "image_id": raw["image_label"].astype(str),
            "session": raw["session"].astype(str),
            "run": raw["run"].astype(str),
            "beta_index": np.asarray(raw["beta_index"]),
            "meta": {"subject": subject, "roi": roi, "protocol": protocol,
                     "target_key": str(raw["target_keys"][column]),
                     "n_support": int(raw["n_support"][column]),
                     "n_trials": int(raw["responses"].shape[0]),
                     "normalization": str(raw["normalization"]),
                     "normalization_pool": pool},
        }
    record_guard("load_responses", protocol=protocol, roi=roi, n_trials=result["meta"]["n_trials"])
    return result


def load_session_responses(subject: str, session: str = "ses-01") -> dict:
    """逐会话响应（仅 legacy 树，pickle 对象数组）。与 v1 跨会话口径不可混用。"""
    root = data_root()
    path = _first_existing([
        root / "laion" / "roi_responses" / f"{subject}_{session}.npz",
        root / "roi_responses" / f"{subject}_{session}.npz",
    ], f"{subject} {session} 逐会话响应")
    with np.load(path, allow_pickle=True) as raw:
        rois = [str(name) for name in raw["roi_names"]]
        result = {
            "roi_names": rois,
            "y": np.asarray(raw["responses"], dtype=np.float64),
            "image_id": raw["image_label"].astype(str),
            "session": raw["session"].astype(str),
            "meta": {"subject": subject, "session": session, "protocol": "legacy_session",
                     "normalization_pool": "unknown",
                     "note": "逐会话原始口径，与 v1 跨会话平均不可混用"},
        }
    record_guard("load_session_responses", protocol="legacy_session",
                 session=session, n_trials=int(result["y"].shape[0]))
    return result


def load_nc_values(subject: str, roi: str, protocol: str = "main") -> dict:
    """逐体素噪声天花板，单位为百分比方差（NC*100，阈值 nc_threshold 默认 20）。

    仅用于支撑体素筛选，不是相关系数尺度的 ROI 上限；两者不可换算替代。
    """
    root = data_root()
    base = _first_existing([root / "laion_voxelz_v1" / protocol, root / protocol],
                           f"{protocol} 扫描目录", unique=True)
    scan = _first_existing([base / "scan" / subject / protocol / f"{roi}_inputs.npz"],
                           f"{subject}/{roi} 扫描输入")
    support = _first_existing([base / "support" / subject / protocol / roi / "all_nc20.npz"],
                              f"{subject}/{roi} 支撑体素")
    with np.load(scan, allow_pickle=True) as raw_scan:
        values = np.asarray(raw_scan["nc_values"], dtype=np.float64)
    with np.load(support, allow_pickle=False) as raw_support:
        index = np.asarray(raw_support["support_index_in_mask"], dtype=np.int64)
        threshold = float(raw_support["nc_threshold"])
        declared = int(raw_support["n_support"])
    if len(index) != declared:
        raise ValueError(f"{subject}/{roi} 支撑体素数不符：索引 {len(index)} vs 声明 {declared}")
    if len(set(index.tolist())) != len(index):
        raise ValueError(f"{subject}/{roi} 支撑体素索引存在重复")
    if len(index) and (index.min() < 0 or index.max() >= len(values)):
        raise ValueError(f"{subject}/{roi} 支撑体素索引越界")
    nc_support = values[index]
    if (nc_support < threshold).any():
        raise ValueError(
            f"{subject}/{roi} 支撑体素中存在低于阈值 {threshold} 的条目（min={nc_support.min():.3f}）"
        )
    record_guard("load_nc_values", roi=roi, n_support=int(len(index)))
    return {"nc_all": values, "support_index": index, "nc_support": nc_support,
            "n_support": int(len(index)), "n_mask": int(len(values)),
            "nc_threshold": threshold, "units": "percent_variance"}


def _coerce_csv_value(key: str, raw_val: str):
    if key == "roi" or raw_val == "":
        return raw_val
    try:
        return int(raw_val) if raw_val.isdigit() else float(raw_val)
    except ValueError:
        return raw_val


def load_noise_ceiling(roi: str | None = None) -> dict:
    """ROI 级噪声天花板（相关系数尺度，0–1，float），仅覆盖 main 协议 4 个 ROI。"""
    root = data_root()
    summary = _first_existing([
        root / "laion_voxelz_v1" / "noise_ceiling" / "noise_ceiling_summary.csv",
        root / "noise_ceiling" / "noise_ceiling_summary.csv",
    ], "ROI 噪声天花板汇总 noise_ceiling_summary.csv", unique=True)
    with summary.open(encoding="utf-8", newline="") as handle:
        rows = [
            {k: _coerce_csv_value(k, v) for k, v in row.items()}
            for row in csv.DictReader(handle)
        ]
    if roi is not None:
        rows = [row for row in rows if row.get("roi") == roi]
        if not rows:
            raise ValueError(f"噪声天花板汇总中没有 ROI {roi}")
    record_guard("load_noise_ceiling", n_rows=len(rows))
    return {"path": str(summary), "units": "correlation", "rows": rows}


def verify_alignment(*, root: Path | None = None) -> dict:
    """启动自检：全量校验元数据、刺激顺序、特征缓存的图片集合与顺序是否一致。"""
    if root is None:
        root = data_root()
        meta = _meta()
    else:
        _check_root_allowlist(root)
        meta = load_metadata(_first_existing([root / c for c in _META_CANDIDATES], "刺激元数据", unique=True))
    names = list(meta["image_name"])
    checks: dict = {}
    ok = True
    order_path = next((root / c for c in _ORDER_CANDIDATES if (root / c).is_file()), None)
    if order_path is None:
        checks["stimuli_order"] = False
        ok = False
    else:
        order = json.loads(order_path.read_text())
        aligned = [str(x) for x in order["image_names"]] == names and int(order["n"]) == meta["n"]
        checks["stimuli_order"] = aligned
        ok &= aligned
    tensor_path = next((root / c for c in _STIMULI_CANDIDATES if (root / c).is_file()), None)
    if tensor_path is None:
        checks["stimuli_rows"] = False
        ok = False
    else:
        tensor = np.load(tensor_path, mmap_mode="r", allow_pickle=False)
        checks["stimuli_shape"] = list(tensor.shape)
        checks["stimuli_rows"] = tensor.ndim > 0 and tensor.shape[0] == meta["n"]
        checks["stimuli_format"] = tensor.shape == (meta["n"], 3, 227, 227) and tensor.dtype == np.uint8
        if tensor.ndim > 0:
            checks["n_stimuli_rows"] = int(tensor.shape[0])
        ok &= checks["stimuli_format"]
    h5_path = next((root / c for c in _H5_CANDIDATES if (root / c).is_file()), None)
    if h5_path is not None:
        try:
            import h5py
        except ImportError:
            checks["features_h5"] = "不可用：缺少 h5py"
            ok = False
        else:
            with h5py.File(h5_path, "r") as handle:
                ids_ok = handle["image_ids"][:].astype(str).tolist() == names
                checks["h5_ids_aligned"] = ids_ok
                ok &= ids_ok
                for kind in _H5_FEATURES:
                    feature = handle.get(f"features/{kind}")
                    if feature is None:
                        if kind not in _NPY_FEATURES:
                            checks[f"features_{kind}"] = "absent"
                            ok = False
                        continue
                    shape = list(feature.shape)
                    aligned = len(shape) == 2 and shape[0] == meta["n"] and ids_ok
                    checks[f"features_{kind}"] = shape
                    checks[f"features_{kind}_aligned"] = aligned
                    ok &= aligned
    for kind, rel in _NPY_FEATURES.items():
        if f"features_{kind}" in checks:
            continue
        path = next((root / c for c in rel if (root / c).is_file()), None)
        if path is None:
            checks[f"features_{kind}"] = "absent"
            continue
        shape = list(np.load(path, mmap_mode="r").shape)
        names_path = path.with_name(path.stem + "_names.npy")
        try:
            feat_names = np.load(names_path, allow_pickle=False).astype(str).tolist() if names_path.is_file() else []
        except ValueError as exc:
            if "Object arrays cannot be loaded" not in str(exc):
                raise
            # Legacy name sidecars can be read in the execution sandbox. Host inspection skips pickle.
            checks[f"features_{kind}"] = "legacy_object_names"
            continue
        aligned = len(shape) == 2 and shape[0] == meta["n"] and feat_names == names
        checks[f"features_{kind}"] = shape
        checks[f"features_{kind}_aligned"] = aligned
        ok &= aligned
    return {"ok": bool(ok), "n_metadata": meta["n"], "checks": checks}


def vision_assets(root: Path) -> dict:
    """List verified pixel and feature arrays without reading their full payloads."""
    report = verify_alignment(root=root)
    checks = report["checks"]
    return {
        "n_metadata": report["n_metadata"],
        "stimuli": checks["stimuli_shape"] if checks["stimuli_order"] and checks.get("stimuli_format") else None,
        "features": {
            kind: checks[f"features_{kind}"]
            for kind in (*_NPY_FEATURES, "clip", "dinov2")
            if checks.get(f"features_{kind}_aligned")
        },
    }
