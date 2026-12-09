"""T05-D Generic Neuroscience Dataset Adapters, Capability Catalog, and Read-Only Discovery APIs.

Provides pluggable dataset adapters (`fmri_laion`, `eeg_meg`, `behavioral`, `connectivity`,
`generic`) and five read-only host discovery functions without assuming a single modality:
1. `describe_dataset(...)`
2. `inspect_schema(...)`
3. `inspect_artifact(...)`
4. `describe_capabilities(...)`
5. `inspect_interface(...)`
"""
from __future__ import annotations

import abc
import ast
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from repo_contract import (
    ROOT,
    _subpath_allowed,
    inspect_primitives_contract,
    read_json,
    sha256_file,
    value_pattern,
)
from task_staging import (
    _assert_no_symlink_chain,
    _has_binary_extension,
    is_inputs_path,
    is_stage_output_path,
    normalize_inputs_path,
    normalize_stage_output_path,
)

_MAX_DISCOVERY_FILES = 64
_MAX_DISCOVERY_BYTES = 8 * 1024 * 1024
_BEHAVIORAL_RT_COLS = frozenset({"rt", "reaction_time", "rt_ms", "rt_sec", "response_time"})
_BEHAVIORAL_ACC_COLS = frozenset({"accuracy", "acc", "correct", "is_correct", "choice", "response", "hit"})
_BEHAVIORAL_SUBJ_COLS = frozenset({"subject", "subject_id", "participant", "participant_id", "subj"})
_BEHAVIORAL_COND_COLS = frozenset({"condition", "cond", "block", "task", "stimulus_type", "trial_type"})
_GENERIC_UNIT_COLS = ("subject", "subject_id", "participant", "participant_id", "roi", "channel", "node", "condition")

_LAION_INTERFACE_SCHEMAS: dict[str, str] = {
    "load_metadata": (
        "`load_metadata(path=None)` -> `{'path': str, 'n': int, 'image_name': ndarray(str), "
        "'dataset': ndarray(str), 'participant': ndarray(str), 'unique_or_shared': ndarray(str), "
        "'n_reps': ndarray(str), 'index': dict}`"
    ),
    "load_responses": (
        "`load_responses(subject, roi, protocol='main')` -> `{'y': float64(N,), 'image_id': str(N,), "
        "'session': str(N,), 'run': str(N,), 'beta_index': ndarray, "
        "'meta': {'subject', 'roi', 'protocol', 'target_key', 'n_support', 'n_trials', 'normalization', 'normalization_pool'}}`"
    ),
    "load_noise_ceiling": (
        "`load_noise_ceiling(roi=None)` -> `{'path': str, 'units': 'correlation', "
        "'rows': [{'roi': str, 'across_subject_nc_mean': float, ...}]}`"
    ),
    "load_nc_values": (
        "`load_nc_values(subject, roi, protocol='main')` -> `{'nc_all': float64, 'support_index': int64, "
        "'nc_support': float64, 'n_support': int, 'n_mask': int, 'nc_threshold': float, 'units': 'percent_variance'}`"
    ),
}

_GENERIC_PRIMITIVES_HINT = (
    "Verified generic `primitives` helpers (`/support/primitives.py`):\n"
    "- Authorized input readers (prefer these over raw np.load/h5py): "
    "`primitives.load_input_array(asset, rel_path, key=None)`, "
    "`primitives.load_input_npz(asset, rel_path, keys=None)`, `primitives.load_input_npy(asset, rel_path)`, "
    "`primitives.load_input_h5(asset, rel_path, key=None)`, `primitives.load_input_table(asset, rel_path)`, "
    "`primitives.load_input_json(asset, rel_path)`.\n"
    "- Stage artifacts: `primitives.save_stage_artifact(name, **arrays)` and "
    "`primitives.load_stage_artifact('<dep_task_id>', '<name>')` (bounded `.npz` exchange under `/out` and `/stages/<dep_id>/`).\n"
    "- Inference & guards: `primitives.paired_inference(...)`, `primitives.holm_adjust(...)`, "
    "`primitives.structured_permutation(...)`, `primitives.mantel_permutation(...)`, and "
    "`primitives.record_analysis_check('<check_name>', passed)`."
)


def _iter_authorized_files(asset_root: Path, declared_subpaths: Sequence[str] | None) -> list[tuple[str, Path]]:
    """Enumerate safe regular files inside `asset_root` respecting `data_access` and rejecting symlinks."""
    resolved_root = asset_root.resolve()
    if resolved_root.is_symlink() or not resolved_root.exists():
        return []
    if resolved_root.is_file():
        if _subpath_allowed("", list(declared_subpaths) if declared_subpaths is not None else None, is_dir=False):
            return [(resolved_root.name, resolved_root)]
        return []

    items: list[tuple[str, Path]] = []
    declared_list = list(declared_subpaths) if declared_subpaths is not None else None
    for dirpath_str, dirnames, filenames in os_walk_sorted(resolved_root):
        dirpath = Path(dirpath_str)
        rel_dir = "" if dirpath == resolved_root else dirpath.relative_to(resolved_root).as_posix()
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            cand_dir = dirpath / d
            if cand_dir.is_symlink() or d.startswith("."):
                continue
            rel_d = f"{rel_dir}/{d}" if rel_dir else d
            if _subpath_allowed(rel_d, declared_list, is_dir=True):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            fpath = dirpath / fn
            if fpath.is_symlink() or not fpath.is_file():
                continue
            rel_f = f"{rel_dir}/{fn}" if rel_dir else fn
            if _subpath_allowed(rel_f, declared_list, is_dir=False):
                items.append((rel_f, fpath))
                if len(items) >= _MAX_DISCOVERY_FILES:
                    return items
    return items


def os_walk_sorted(root: Path):
    import os

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        yield dirpath, dirnames, filenames


def _read_tabular_summary(path: Path, *, max_rows: int = 10_000) -> dict[str, Any]:
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    columns: list[str] = []
    null_counts: dict[str, int] = {}
    unique_samples: dict[str, set[str]] = {}
    col_patterns: dict[str, set[str]] = {}
    n_rows = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delim)
        columns = [str(c) for c in (reader.fieldnames or [])]
        for c in columns[:32]:
            null_counts[c] = 0
            unique_samples[c] = set()
            col_patterns[c] = set()
        for row in reader:
            n_rows += 1
            for c in columns[:32]:
                val = str(row.get(c) or "").strip()
                if val == "" or val.lower() in {"na", "nan", "null", "none"}:
                    null_counts[c] += 1
                else:
                    if len(unique_samples[c]) < 24:
                        unique_samples[c].add(val[:64])
                    if len(col_patterns[c]) < 6:
                        col_patterns[c].add(value_pattern(val)[:48])
            if n_rows >= max_rows:
                break
    return {
        "kind": path.suffix.lower().lstrip(".") or "csv",
        "columns": columns[:32],
        "rows_scanned": n_rows,
        "null_counts": null_counts,
        "sample_values": {c: sorted(unique_samples[c])[:12] for c in columns[:32] if unique_samples[c]},
        "column_patterns": {c: sorted(col_patterns[c]) for c in columns[:32]},
    }


def _inspect_file_schema_common(norm_label: str, source_space: str, target: Path, *, max_text_bytes: int = 2_000_000) -> dict[str, Any]:
    """Read-only bounded schema extraction shared by `inspect_schema` and `inspect_artifact`."""
    if target.is_symlink() or not target.is_file():
        raise FileNotFoundError(f"Artifact not found: {norm_label}")
    suffix = target.suffix.lower()
    file_bytes = target.stat().st_size
    out: dict[str, Any] = {
        "path": norm_label,
        "source": source_space,
        "bytes": file_bytes,
        "file_sha256": sha256_file(target),
    }

    if suffix == ".npz":
        import numpy as np

        arrays_meta: dict[str, dict[str, Any]] = {}
        with np.load(target, allow_pickle=False) as archive:
            for key in sorted(archive.files)[:32]:
                arr = archive[key]
                arrays_meta[str(key)] = {
                    "shape": [int(x) for x in arr.shape],
                    "dtype": str(arr.dtype),
                }
            out["total_keys"] = len(archive.files)
        out["kind"] = "npz"
        out["arrays"] = arrays_meta
    elif suffix in {".csv", ".tsv"}:
        if file_bytes > _MAX_DISCOVERY_BYTES:
            raise ValueError(f"Tabular file too large to inspect ({file_bytes} bytes)")
        tab = _read_tabular_summary(target)
        out.update({
            "kind": tab["kind"],
            "columns": tab["columns"],
            "rows_scanned": tab["rows_scanned"],
            "null_counts": tab["null_counts"],
            "column_patterns": tab["column_patterns"],
        })
    elif suffix == ".json":
        if file_bytes > max_text_bytes:
            raise ValueError(f"JSON file too large to inspect ({file_bytes} bytes)")
        doc = json.loads(target.read_text(encoding="utf-8"))
        out["kind"] = "json"
        out["top_type"] = type(doc).__name__
        if isinstance(doc, dict):
            schema: dict[str, dict[str, Any]] = {}
            for k in list(doc.keys())[:32]:
                v = doc[k]
                entry: dict[str, Any] = {"type": type(v).__name__}
                if isinstance(v, (list, dict, str)):
                    entry["len"] = len(v)
                if isinstance(v, dict):
                    entry["keys"] = [str(sk) for sk in list(v.keys())[:12]]
                elif isinstance(v, list) and v and isinstance(v[0], dict):
                    entry["item_keys"] = [str(sk) for sk in list(v[0].keys())[:12]]
                schema[str(k)] = entry
            out["keys_count"] = len(doc)
            out["schema"] = schema
        elif isinstance(doc, list):
            out["len"] = len(doc)
            if doc:
                out["item_type"] = type(doc[0]).__name__
                if isinstance(doc[0], dict):
                    out["item_keys"] = [str(sk) for sk in list(doc[0].keys())[:24]]
    else:
        out["kind"] = "text" if not _has_binary_extension(norm_label) else "binary"
        if out["kind"] == "text" and file_bytes <= max_text_bytes:
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            out["total_lines"] = len(lines)
            out["head_preview"] = "\n".join(lines[:5])[:400]
    return out


class DatasetAdapter(abc.ABC):
    """Abstract dataset modality adapter for generic cognitive neuroscience discovery."""

    adapter_name: str = "base"
    modality: str = "generic"
    priority: int = 100

    @abc.abstractmethod
    def matches(self, asset_name: str, files: Sequence[tuple[str, Path]]) -> bool:
        """Return True when this adapter owns the layout/modality of `files`."""

    @abc.abstractmethod
    def describe(
        self,
        asset_name: str,
        asset_root: Path,
        files: Sequence[tuple[str, Path]],
    ) -> dict[str, Any]:
        """Return structured discovery metadata (units, tables, arrays, interfaces)."""

    def interface_schemas(self) -> dict[str, str]:
        """Return adapter-specific loader/interface contracts if applicable."""
        return {}


class LaionFmriAdapter(DatasetAdapter):
    adapter_name = "LaionFmriAdapter"
    modality = "fmri_laion"
    priority = 10

    def matches(self, asset_name: str, files: Sequence[tuple[str, Path]]) -> bool:
        rels = {r for r, _ in files}
        if asset_name.lower() in {"laion", "laion_main"} and not rels:
            return True
        if "bundle_manifest.json" in rels or any(
            r.startswith(("stimuli/", "noise_ceiling/", "protocols/"))
            or "task-images_metadata" in r
            or "noise_ceiling_summary" in r
            for r in rels
        ):
            return True
        return False

    def describe(self, asset_name: str, asset_root: Path, files: Sequence[tuple[str, Path]]) -> dict[str, Any]:
        tables: dict[str, Any] = {}
        arrays: dict[str, Any] = {}
        subjects: set[str] = set()
        rois: set[str] = set()
        protocols: set[str] = set()
        for rel, fpath in files:
            suf = fpath.suffix.lower()
            if suf in {".csv", ".tsv"} and fpath.stat().st_size <= _MAX_DISCOVERY_BYTES:
                tab = _read_tabular_summary(fpath, max_rows=2000)
                tables[rel] = {k: tab[k] for k in ("columns", "rows_scanned", "null_counts")}
                for k, vals in tab["sample_values"].items():
                    kl = k.lower()
                    if kl in {"participant", "subject", "subject_id"}:
                        subjects.update(vals)
                    elif kl == "roi":
                        rois.update(vals)
            elif suf == ".npz":
                info = _inspect_file_schema_common(f"inputs/{asset_name}/{rel}", "inputs", fpath)
                arrays[rel] = info.get("arrays") or {}
            if rel.startswith("protocols/"):
                parts = rel.split("/")
                if len(parts) >= 2:
                    protocols.add(parts[1])
        return {
            "asset": asset_name,
            "adapter": self.adapter_name,
            "modality": self.modality,
            "root_kind": "file" if asset_root.is_file() else "directory",
            "file_count": len(files),
            "tables": tables,
            "arrays": arrays,
            "units": {
                "subjects": sorted(subjects)[:24],
                "rois": sorted(rois)[:24],
                "protocols": sorted(protocols)[:12],
            },
            "interfaces": sorted(_LAION_INTERFACE_SCHEMAS.keys()),
        }

    def interface_schemas(self) -> dict[str, str]:
        return dict(_LAION_INTERFACE_SCHEMAS)


class EegMegAdapter(DatasetAdapter):
    adapter_name = "EegMegAdapter"
    modality = "eeg_meg"
    priority = 20

    def matches(self, asset_name: str, files: Sequence[tuple[str, Path]]) -> bool:
        rels = {r.lower() for r, _ in files}
        names = {Path(r).name.lower() for r in rels}
        if asset_name.lower() in {"eeg", "meg", "eeg_meg"} and files:
            return True
        if names & {"eeg_manifest.json", "meg_manifest.json", "channels.tsv", "channels.csv", "electrodes.tsv"}:
            return True
        if any("epochs" in r or r.endswith("_eeg.npz") or r.endswith("_meg.npz") for r in rels):
            return True
        for rel, fpath in files:
            if fpath.suffix.lower() in {".csv", ".tsv"} and fpath.stat().st_size <= _MAX_DISCOVERY_BYTES:
                tab = _read_tabular_summary(fpath, max_rows=50)
                cols_l = {c.lower() for c in tab["columns"]}
                if {"channel", "sfreq"} & cols_l or ("onset" in cols_l and "event_type" in cols_l):
                    return True
        return False

    def describe(self, asset_name: str, asset_root: Path, files: Sequence[tuple[str, Path]]) -> dict[str, Any]:
        tables: dict[str, Any] = {}
        arrays: dict[str, Any] = {}
        sampling_rate_hz: float | None = None
        channels: set[str] = set()
        subjects: set[str] = set()
        event_types: set[str] = set()

        for rel, fpath in files:
            suf = fpath.suffix.lower()
            if suf == ".json" and Path(rel).name.lower() in {"eeg_manifest.json", "meg_manifest.json"}:
                try:
                    doc = read_json(fpath)
                    if isinstance(doc, Mapping) and doc.get("sampling_rate_hz") is not None:
                        sampling_rate_hz = float(doc["sampling_rate_hz"])
                except (ValueError, TypeError, OSError):
                    pass
            elif suf in {".csv", ".tsv"} and fpath.stat().st_size <= _MAX_DISCOVERY_BYTES:
                tab = _read_tabular_summary(fpath, max_rows=5000)
                tables[rel] = {k: tab[k] for k in ("columns", "rows_scanned", "null_counts")}
                for c, vals in tab["sample_values"].items():
                    cl = c.lower()
                    if cl in {"channel", "channel_name", "name"} and "channel" in rel.lower():
                        channels.update(vals)
                    elif cl in {"subject", "subject_id", "participant_id"}:
                        subjects.update(vals)
                    elif cl in {"event_type", "trial_type", "condition"}:
                        event_types.update(vals)
                    elif cl in {"sfreq", "sampling_rate", "sampling_rate_hz"} and vals and sampling_rate_hz is None:
                        try:
                            sampling_rate_hz = float(vals[0])
                        except ValueError:
                            pass
            elif suf == ".npz":
                info = _inspect_file_schema_common(f"inputs/{asset_name}/{rel}", "inputs", fpath)
                arrays[rel] = info.get("arrays") or {}

        return {
            "asset": asset_name,
            "adapter": self.adapter_name,
            "modality": self.modality,
            "root_kind": "file" if asset_root.is_file() else "directory",
            "file_count": len(files),
            "tables": tables,
            "arrays": arrays,
            "units": {
                "subjects": sorted(subjects)[:32],
                "channels_sample": sorted(channels)[:32],
                "event_types": sorted(event_types)[:24],
                "sampling_rate_hz": sampling_rate_hz,
            },
            "interfaces": ["primitives.load_stage_artifact", "primitives.save_stage_artifact"],
        }


class BehavioralAdapter(DatasetAdapter):
    adapter_name = "BehavioralAdapter"
    modality = "behavioral"
    priority = 30

    def matches(self, asset_name: str, files: Sequence[tuple[str, Path]]) -> bool:
        if any(Path(r).name.lower() == "behavioral_manifest.json" for r, _ in files):
            return True
        for _, fpath in files:
            if fpath.suffix.lower() in {".csv", ".tsv"} and fpath.stat().st_size <= _MAX_DISCOVERY_BYTES:
                tab = _read_tabular_summary(fpath, max_rows=50)
                cols_l = {c.lower() for c in tab["columns"]}
                has_behav_measure = bool(cols_l & _BEHAVIORAL_RT_COLS) or bool(cols_l & _BEHAVIORAL_ACC_COLS)
                has_trial_or_subj = bool(cols_l & (_BEHAVIORAL_SUBJ_COLS | {"trial", "trial_id"}))
                if has_behav_measure and has_trial_or_subj:
                    return True
        if asset_name.lower() in {"behavior", "behavioral"} and files:
            return True
        return False

    def describe(self, asset_name: str, asset_root: Path, files: Sequence[tuple[str, Path]]) -> dict[str, Any]:
        tables: dict[str, Any] = {}
        arrays: dict[str, Any] = {}
        subjects: set[str] = set()
        conditions: set[str] = set()
        rt_cols: list[str] = []
        acc_cols: list[str] = []
        total_trials = 0

        for rel, fpath in files:
            suf = fpath.suffix.lower()
            if suf in {".csv", ".tsv"} and fpath.stat().st_size <= _MAX_DISCOVERY_BYTES:
                tab = _read_tabular_summary(fpath, max_rows=10_000)
                tables[rel] = {k: tab[k] for k in ("columns", "rows_scanned", "null_counts")}
                total_trials += int(tab["rows_scanned"])
                for c in tab["columns"]:
                    cl = c.lower()
                    if cl in _BEHAVIORAL_RT_COLS and c not in rt_cols:
                        rt_cols.append(c)
                    if cl in _BEHAVIORAL_ACC_COLS and c not in acc_cols:
                        acc_cols.append(c)
                for c, vals in tab["sample_values"].items():
                    cl = c.lower()
                    if cl in _BEHAVIORAL_SUBJ_COLS:
                        subjects.update(vals)
                    elif cl in _BEHAVIORAL_COND_COLS:
                        conditions.update(vals)
            elif suf == ".npz":
                info = _inspect_file_schema_common(f"inputs/{asset_name}/{rel}", "inputs", fpath)
                arrays[rel] = info.get("arrays") or {}

        return {
            "asset": asset_name,
            "adapter": self.adapter_name,
            "modality": self.modality,
            "root_kind": "file" if asset_root.is_file() else "directory",
            "file_count": len(files),
            "tables": tables,
            "arrays": arrays,
            "units": {
                "subjects": sorted(subjects)[:64],
                "conditions": sorted(conditions)[:32],
                "rt_columns": rt_cols,
                "accuracy_columns": acc_cols,
                "total_rows_scanned": total_trials,
            },
            "interfaces": ["primitives.paired_inference", "primitives.holm_adjust"],
        }


class ConnectivityAdapter(DatasetAdapter):
    adapter_name = "ConnectivityAdapter"
    modality = "connectivity"
    priority = 40

    def matches(self, asset_name: str, files: Sequence[tuple[str, Path]]) -> bool:
        names = {Path(r).name.lower() for r, _ in files}
        if names & {"connectivity_manifest.json", "nodes.csv", "nodes.tsv", "atlas.csv"}:
            return True
        if asset_name.lower() in {"connectivity", "fc", "connectome"} and files:
            return True
        for rel, fpath in files:
            if fpath.suffix.lower() in {".csv", ".tsv"} and fpath.stat().st_size <= _MAX_DISCOVERY_BYTES:
                cols_l = {c.lower() for c in _read_tabular_summary(fpath, max_rows=20)["columns"]}
                if {"source", "target", "weight"} <= cols_l or {"node_i", "node_j"} <= cols_l:
                    return True
            elif fpath.suffix.lower() == ".npz" and "fc" in rel.lower():
                return True
        return False

    def describe(self, asset_name: str, asset_root: Path, files: Sequence[tuple[str, Path]]) -> dict[str, Any]:
        tables: dict[str, Any] = {}
        arrays: dict[str, Any] = {}
        subjects: set[str] = set()
        nodes: set[str] = set()
        for rel, fpath in files:
            suf = fpath.suffix.lower()
            if suf in {".csv", ".tsv"} and fpath.stat().st_size <= _MAX_DISCOVERY_BYTES:
                tab = _read_tabular_summary(fpath, max_rows=5000)
                tables[rel] = {k: tab[k] for k in ("columns", "rows_scanned", "null_counts")}
                for c, vals in tab["sample_values"].items():
                    cl = c.lower()
                    if cl in {"subject", "subject_id", "participant_id"}:
                        subjects.update(vals)
                    elif cl in {"node", "node_id", "roi", "region"}:
                        nodes.update(vals)
            elif suf == ".npz":
                info = _inspect_file_schema_common(f"inputs/{asset_name}/{rel}", "inputs", fpath)
                arrays[rel] = info.get("arrays") or {}
        return {
            "asset": asset_name,
            "adapter": self.adapter_name,
            "modality": self.modality,
            "root_kind": "file" if asset_root.is_file() else "directory",
            "file_count": len(files),
            "tables": tables,
            "arrays": arrays,
            "units": {
                "subjects": sorted(subjects)[:64],
                "nodes_sample": sorted(nodes)[:32],
            },
            "interfaces": ["primitives.mantel_permutation", "primitives.paired_inference"],
        }


class GenericTabularArrayAdapter(DatasetAdapter):
    adapter_name = "GenericTabularArrayAdapter"
    modality = "generic"
    priority = 1000

    def matches(self, asset_name: str, files: Sequence[tuple[str, Path]]) -> bool:
        del asset_name, files
        return True

    def describe(self, asset_name: str, asset_root: Path, files: Sequence[tuple[str, Path]]) -> dict[str, Any]:
        tables: dict[str, Any] = {}
        arrays: dict[str, Any] = {}
        units: dict[str, list[str]] = {}
        for rel, fpath in files:
            suf = fpath.suffix.lower()
            if suf in {".csv", ".tsv"} and fpath.stat().st_size <= _MAX_DISCOVERY_BYTES:
                tab = _read_tabular_summary(fpath, max_rows=5000)
                tables[rel] = {k: tab[k] for k in ("columns", "rows_scanned", "null_counts")}
                for u in _GENERIC_UNIT_COLS:
                    for col, vals in tab["sample_values"].items():
                        if col.lower() == u:
                            units.setdefault(u, []).extend(vals)
            elif suf == ".npz":
                info = _inspect_file_schema_common(f"inputs/{asset_name}/{rel}", "inputs", fpath)
                arrays[rel] = info.get("arrays") or {}
        clean_units = {k: sorted(set(v))[:32] for k, v in units.items() if v}
        return {
            "asset": asset_name,
            "adapter": self.adapter_name,
            "modality": self.modality,
            "root_kind": "file" if asset_root.is_file() else "directory",
            "file_count": len(files),
            "tables": tables,
            "arrays": arrays,
            "units": clean_units,
            "interfaces": [],
        }


_BUILTIN_ADAPTERS: list[DatasetAdapter] = [
    LaionFmriAdapter(),
    EegMegAdapter(),
    BehavioralAdapter(),
    ConnectivityAdapter(),
    GenericTabularArrayAdapter(),
]
_CUSTOM_ADAPTERS: list[DatasetAdapter] = []


def register_adapter(adapter: DatasetAdapter) -> None:
    """Register a custom dataset adapter (checked before built-ins of higher priority number)."""
    if not isinstance(adapter, DatasetAdapter):
        raise TypeError("adapter must subclass DatasetAdapter")
    _CUSTOM_ADAPTERS.append(adapter)


def get_registered_adapters() -> list[DatasetAdapter]:
    return sorted([*_CUSTOM_ADAPTERS, *_BUILTIN_ADAPTERS], key=lambda a: (a.priority, a.adapter_name))


def select_adapter(asset_name: str, files: Sequence[tuple[str, Path]]) -> DatasetAdapter:
    for adapter in get_registered_adapters():
        if adapter.matches(asset_name, files):
            return adapter
    return GenericTabularArrayAdapter()


def describe_dataset(
    run_root: Path | str,
    *,
    assets: Mapping[str, Path | str] | None = None,
    plan: Mapping[str, Any] | None = None,
    asset_name: str | None = None,
) -> dict[str, Any]:
    """Discover modality, units, tables, and array contracts across authorized mounted datasets."""
    resolved_root = Path(run_root).resolve()
    eff_plan = dict(plan or {})
    if not eff_plan and (resolved_root / "plan.locked.json").is_file():
        eff_plan = read_json(resolved_root / "plan.locked.json") or {}
    data_access = eff_plan.get("data_access") if isinstance(eff_plan.get("data_access"), Mapping) else {}

    eff_assets = dict(assets or {})
    if not eff_assets and (resolved_root / "inputs.json").is_file():
        try:
            in_doc = read_json(resolved_root / "inputs.json") or {}
            raw_assets = in_doc.get("assets") if isinstance(in_doc.get("assets"), Mapping) else {}
            eff_assets = {str(k): Path(str(v)) for k, v in raw_assets.items() if isinstance(v, (str, Path))}
        except (OSError, ValueError):
            eff_assets = {}

    datasets: dict[str, dict[str, Any]] = {}
    modalities: list[str] = []
    target_names = [asset_name] if asset_name is not None else sorted(eff_assets.keys())

    for name in target_names:
        if name not in eff_assets:
            raise KeyError(f"Unknown dataset asset: {name!r}")
        raw_path = Path(eff_assets[name])
        if raw_path.is_symlink():
            raise ValueError(f"Dataset asset root cannot be a symlink: {raw_path}")
        resolved_asset = raw_path.resolve()
        declared = data_access.get(name) if isinstance(data_access.get(name), list) else None
        if declared == []:
            # Explicitly empty data_access -> no subpaths readable.
            files: list[tuple[str, Path]] = []
        else:
            files = _iter_authorized_files(resolved_asset, declared)
        adapter = select_adapter(name, files)
        desc = adapter.describe(name, resolved_asset, files)
        datasets[name] = desc
        if desc["modality"] not in modalities:
            modalities.append(desc["modality"])

    return {
        "modalities": modalities,
        "datasets": datasets,
    }


def inspect_schema(
    run_root: Path | str,
    path: str,
    *,
    assets: Mapping[str, Path | str] | None = None,
    plan: Mapping[str, Any] | None = None,
    frozen_stage_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read-only host schema inspection for `/inputs/<asset>/...` or `/stages/<dep_id>/...`."""
    resolved_root = Path(run_root).resolve()
    eff_plan = dict(plan or {})
    if not eff_plan and (resolved_root / "plan.locked.json").is_file():
        eff_plan = read_json(resolved_root / "plan.locked.json") or {}

    if is_inputs_path(path):
        norm_label, asset_name, rel, _ = normalize_inputs_path(path, allow_dir_prefix=False)
        eff_assets = dict(assets or {})
        if asset_name not in eff_assets:
            raise ValueError(f"Unknown or unmounted asset: {asset_name!r}")
        asset_root = Path(eff_assets[asset_name])
        if asset_root.is_symlink():
            raise ValueError(f"Asset root is symlink: {asset_root}")
        resolved_asset = asset_root.resolve()
        data_access = eff_plan.get("data_access") if isinstance(eff_plan.get("data_access"), Mapping) else {}
        declared = data_access.get(asset_name) if isinstance(data_access.get(asset_name), list) else None
        if declared is not None and not _subpath_allowed(rel, declared, is_dir=False):
            raise PermissionError(f"Path {norm_label!r} is outside plan.data_access[{asset_name!r}]")
        target = resolved_asset if not rel else (resolved_asset / rel)
        _assert_no_symlink_chain(resolved_asset, target)
        return _inspect_file_schema_common(norm_label, "inputs", target)

    if is_stage_output_path(path):
        from host_execution import resolve_frozen_stage_file, resolve_frozen_stage_manifest

        _, dep_id, rel_stage, _ = normalize_stage_output_path(path, allow_dir_prefix=False)
        if not rel_stage or Path(rel_stage).name == "guards.json":
            raise PermissionError("Protected guards.json cannot be inspected")
        manifest = frozen_stage_manifest or resolve_frozen_stage_manifest(resolved_root, [dep_id])
        view_mode = "sandbox" if Path(rel_stage).suffix.lower() == ".npz" else "worker"
        norm_label, target, _ = resolve_frozen_stage_file(manifest, dep_id=dep_id, rel_path=rel_stage, view=view_mode)
        return _inspect_file_schema_common(norm_label, "stage_output", target)

    raise ValueError(f"inspect_schema accepts /inputs/<asset>/... or /stages/<dep_id>/...; got {path!r}")


def inspect_artifact(
    run_root: Path | str,
    dep_id: str,
    rel_path: str,
    *,
    view: str = "worker",
) -> dict[str, Any]:
    """Inspect a verified frozen upstream stage artifact schema (tamper-checked via freeze manifest)."""
    from host_execution import resolve_frozen_stage_file, resolve_frozen_stage_manifest

    resolved_root = Path(run_root).resolve()
    clean_rel = str(rel_path or "").strip().lstrip("/")
    if Path(clean_rel).name == "guards.json":
        raise PermissionError("Protected guards.json cannot be inspected")
    manifest = resolve_frozen_stage_manifest(resolved_root, [dep_id])
    eff_view = "sandbox" if Path(clean_rel).suffix.lower() == ".npz" and view == "worker" else view
    norm_label, target, expected_sha = resolve_frozen_stage_file(
        manifest, dep_id=dep_id, rel_path=clean_rel, view=eff_view
    )
    info = _inspect_file_schema_common(norm_label, "stage_output", target)
    info["verified_freeze_sha256"] = expected_sha
    info["dep_task_id"] = dep_id
    return info


def describe_capabilities(
    run_root: Path | str,
    *,
    assets: Mapping[str, Path | str] | None = None,
    plan: Mapping[str, Any] | None = None,
    primitives_path: Path | str | None = None,
) -> dict[str, Any]:
    """Return discovered dataset adapters, available primitives symbols, and declarative check rules."""
    from declarative_checks import DECLARATIVE_RULE_TYPES

    ds = describe_dataset(run_root, assets=assets, plan=plan)
    prim_contract = inspect_primitives_contract(primitives_path or (ROOT / "primitives.py"))
    symbols = prim_contract.get("symbols") or {}

    adapter_interfaces: dict[str, dict[str, str]] = {}
    for adapter in get_registered_adapters():
        if adapter.modality in ds["modalities"]:
            ifaces = adapter.interface_schemas()
            if ifaces:
                adapter_interfaces[adapter.adapter_name] = ifaces

    return {
        "modalities": ds["modalities"],
        "datasets": ds["datasets"],
        "primitives": sorted(symbols.keys()),
        "adapter_interfaces": adapter_interfaces,
        "declarative_rules": sorted(DECLARATIVE_RULE_TYPES),
    }


def inspect_interface(
    symbol: str,
    *,
    primitives_path: Path | str | None = None,
    adapters: Sequence[DatasetAdapter] | None = None,
) -> dict[str, Any]:
    """Inspect signature, summary, and verified schema (if any) of a named primitive or interface symbol."""
    name = str(symbol or "").strip()
    if not name:
        raise ValueError("symbol must be a non-empty string")
    prim_path = Path(primitives_path or (ROOT / "primitives.py"))
    prim_contract = inspect_primitives_contract(prim_path)
    symbols = prim_contract.get("symbols") or {}
    if name not in symbols:
        raise KeyError(f"Unknown primitives interface symbol: {name!r}")

    entry = dict(symbols[name])
    doc_summary = ""
    try:
        tree = ast.parse(prim_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                doc = ast.get_docstring(node) or ""
                doc_summary = doc.strip().splitlines()[0][:240] if doc.strip() else ""
                break
    except OSError:
        doc_summary = ""

    schema_note: str | None = None
    for adapter in (adapters or get_registered_adapters()):
        ifaces = adapter.interface_schemas()
        if name in ifaces:
            schema_note = ifaces[name]
            break

    return {
        "symbol": name,
        "kind": entry.get("kind"),
        "signature": entry.get("signature"),
        "line_range": [entry.get("start_line"), entry.get("end_line")],
        "docstring": doc_summary,
        "verified_return_schema": schema_note,
    }


def render_capability_hint_for_worker(
    run_root: Path | str,
    plan: Mapping[str, Any],
    *,
    assets: Mapping[str, Path | str] | None = None,
) -> str:
    """Build modality-accurate schema & capability prompt hints for Turn 1 without assuming LAION fMRI."""
    resolved_root = Path(run_root).resolve()
    data_access = plan.get("data_access") if isinstance(plan.get("data_access"), Mapping) else {}
    rc_path = resolved_root / "repo_contract.locked.json"
    rc_assets: dict[str, Any] = {}
    if rc_path.is_file() and not rc_path.is_symlink():
        try:
            rc_assets = (read_json(rc_path) or {}).get("assets") or {}
        except (ValueError, OSError):
            rc_assets = {}

    ds = describe_dataset(resolved_root, assets=assets, plan=plan)
    modalities = list(ds["modalities"])

    laion_in_plan_or_rc = ("laion" in data_access or "laion_main" in data_access) or ("laion" in rc_assets or "laion_main" in rc_assets)
    is_laion = ("fmri_laion" in modalities) or (not modalities and laion_in_plan_or_rc)

    lines: list[str] = []
    if is_laion:
        lines.append("Verified `/support/primitives.py` return schemas (do NOT guess alternative field names):")
        lines.append(f"- {_LAION_INTERFACE_SCHEMAS['load_metadata'].replace('(path=None)', '()')}.")
        lines.append(f"- {_LAION_INTERFACE_SCHEMAS['load_responses']} (`meta['normalization_pool']` is a protocol-level string label; no per-trial mask).")
        lines.append(f"- {_LAION_INTERFACE_SCHEMAS['load_noise_ceiling']}.")
        lines.append(f"- {_LAION_INTERFACE_SCHEMAS['load_nc_values']}.")
        lines.append(
            "- Use `probe_input_schema(path)` on authorized `/inputs/<asset>/...` or `/stages/<dep_id>/...` JSON/CSV/NPZ artifacts whenever you need exact keys, columns, or array shapes/dtypes without reading full files."
        )
        laion_tables = ((rc_assets.get("laion") or {}).get("tables")) or {}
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
    else:
        lines.append(
            f"Discovered dataset capabilities (modalities={modalities or ['synthetic']}):"
        )
        for aname, info in sorted(ds["datasets"].items()):
            table_names = sorted((info.get("tables") or {}).keys())[:6]
            array_names = sorted((info.get("arrays") or {}).keys())[:6]
            lines.append(
                f"- Asset `{aname}` (adapter={info['adapter']}, modality={info['modality']}): "
                f"tables={table_names}, arrays={array_names}, units={json.dumps(info.get('units') or {}, ensure_ascii=False)}"
            )
        lines.append(_GENERIC_PRIMITIVES_HINT)
        lines.append(
            "- Use `probe_input_schema(path)` on authorized `/inputs/<asset>/...` or `/stages/<dep_id>/...` files for exact column/key/shape verification."
        )
    return "\n".join(lines)
