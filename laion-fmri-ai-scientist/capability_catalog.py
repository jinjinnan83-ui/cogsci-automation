"""T05-D / T06-B Composable Neuroscience Capability Catalog and Read-Only Discovery APIs.

Provides pluggable dataset adapters (`fmri_laion`, `eeg_meg`, `behavioral`, `connectivity`,
`generic`), composable resource/relation discovery (`discover -> bind -> verify`), and
read-only host discovery functions without assuming a single modality:
1. `discover(...)` -> `bind(...)` -> `verify(...)`
2. `describe_dataset(...)`
3. `inspect_schema(...)`
4. `inspect_artifact(...)`
5. `describe_capabilities(...)`
6. `inspect_interface(...)`
"""
from __future__ import annotations

import abc
import ast
import csv
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from repo_contract import (
    ROOT,
    _subpath_allowed,
    canonical_sha256,
    inspect_primitives_contract,
    read_json,
    sha256_file,
    value_pattern,
)
from task_staging import (
    LeaseViolationError,
    _assert_no_symlink_chain,
    _has_binary_extension,
    is_inputs_path,
    is_stage_output_path,
    normalize_inputs_path,
    normalize_stage_output_path,
)

_MAX_DISCOVERY_FILES = 64
_MAX_DISCOVERY_BYTES = 8 * 1024 * 1024
_MAX_JSON_DISCOVERY_BYTES = 2 * 1024 * 1024
_BEHAVIORAL_RT_COLS = frozenset({"rt", "reaction_time", "rt_ms", "rt_sec", "response_time"})
_BEHAVIORAL_ACC_COLS = frozenset({"accuracy", "acc", "correct", "is_correct", "choice", "response", "hit"})
_BEHAVIORAL_SUBJ_COLS = frozenset({"subject", "subject_id", "participant", "participant_id", "subj"})
_BEHAVIORAL_TRIAL_COLS = frozenset({"trial", "trial_id", "trial_index", "epoch", "epoch_id"})
_BEHAVIORAL_COND_COLS = frozenset(
    {"condition", "cond", "block", "task", "stimulus_type", "trial_type", "event_type", "category"}
)
_STIMULUS_COLS = frozenset({"image_name", "image_id", "stimulus", "stimulus_id", "stim_id", "item_id"})
_TIME_AXIS_KEYS = frozenset({"times", "time", "time_s", "time_ms", "t_sec", "t_ms"})
_CHANNEL_KEYS = frozenset({"channels", "channel", "channel_name", "ch_names", "channel_names", "electrode"})
_SFREQ_KEYS = frozenset({"sfreq", "sampling_rate", "sampling_rate_hz", "samplingfrequency"})
_JOIN_KEY_BASE_NAMES = frozenset({
    "subject", "subject_id", "participant", "participant_id", "subj",
    "trial", "trial_id", "trial_index", "epoch", "epoch_id",
    "session", "session_id", "run", "run_id",
    "stimulus", "stimulus_id", "stim_id", "image", "image_id", "image_name",
    "event", "event_id", "channel", "channel_id", "roi", "roi_id",
    "node", "node_id", "block", "block_id", "item", "item_id",
})
_MANIFEST_FILENAMES = frozenset({
    "manifest.json",
    "dataset_manifest.json",
    "eeg_manifest.json",
    "meg_manifest.json",
    "behavioral_manifest.json",
    "connectivity_manifest.json",
    "bundle_manifest.json",
})
_GENERIC_UNIT_COLS = ("subject", "subject_id", "participant", "participant_id", "roi", "channel", "node", "condition")

# Known scientific data formats that do NOT have a verified safe reader in primitives.py.
# Maps suffix -> (canonical_format, capability_hints_blocked_by_engineering_gap).
_UNSUPPORTED_SCIENTIFIC_FORMATS: dict[str, tuple[str, tuple[str, ...]]] = {
    ".mat": ("mat", ("trial_level_signal", "array_data", "tabular_data")),
    ".fif": ("fif", ("trial_level_signal", "time_axis", "channel_metadata", "sampling_rate", "array_data")),
    ".edf": ("edf", ("trial_level_signal", "time_axis", "channel_metadata", "sampling_rate", "array_data")),
    ".bdf": ("bdf", ("trial_level_signal", "time_axis", "channel_metadata", "sampling_rate", "array_data")),
    ".gdf": ("gdf", ("trial_level_signal", "time_axis", "channel_metadata", "sampling_rate", "array_data")),
    ".set": ("set", ("trial_level_signal", "time_axis", "channel_metadata", "sampling_rate", "array_data")),
    ".fdt": ("fdt", ("trial_level_signal", "array_data")),
    ".vhdr": ("vhdr", ("trial_level_signal", "time_axis", "channel_metadata", "sampling_rate", "array_data")),
    ".eeg": ("eeg", ("trial_level_signal", "array_data")),
    ".vmrk": ("vmrk", ("event_condition_mapping", "time_axis")),
    ".cnt": ("cnt", ("trial_level_signal", "time_axis", "channel_metadata", "sampling_rate", "array_data")),
    ".mff": ("mff", ("trial_level_signal", "time_axis", "channel_metadata", "sampling_rate", "array_data")),
    ".nii": ("nii", ("roi_responses", "trial_level_signal", "array_data")),
    ".nii.gz": ("nii.gz", ("roi_responses", "trial_level_signal", "array_data")),
    ".mgz": ("mgz", ("roi_responses", "array_data")),
    ".gii": ("gii", ("roi_responses", "array_data")),
    ".cifti": ("cifti", ("roi_responses", "connectivity_matrix", "array_data")),
    ".parquet": ("parquet", ("tabular_data",)),
    ".feather": ("feather", ("tabular_data",)),
    ".rds": ("rds", ("tabular_data", "array_data")),
    ".rdata": ("rdata", ("tabular_data", "array_data")),
    ".sav": ("sav", ("tabular_data",)),
    ".pkl": ("pkl", ("array_data", "tabular_data")),
    ".pickle": ("pickle", ("array_data", "tabular_data")),
    ".pt": ("pt", ("pretrained_brain_encoder", "array_data")),
    ".pth": ("pth", ("pretrained_brain_encoder", "array_data")),
    ".ckpt": ("ckpt", ("pretrained_brain_encoder", "array_data")),
    ".safetensors": ("safetensors", ("pretrained_brain_encoder", "array_data")),
    ".onnx": ("onnx", ("pretrained_brain_encoder",)),
}
SUPPORTED_READER_FORMATS = frozenset({"csv", "tsv", "npz", "npy", "json", "h5", "hdf5"})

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


def _file_format_suffix(path: Path) -> str:
    lower_name = path.name.lower()
    if lower_name.endswith(".nii.gz"):
        return ".nii.gz"
    return path.suffix.lower()


def _h5py_available() -> bool:
    return importlib.util.find_spec("h5py") is not None


def _is_join_key_column(col: str) -> bool:
    cl = str(col).strip().lower()
    if not cl:
        return False
    return cl in _JOIN_KEY_BASE_NAMES or cl.endswith("_id")


def _iter_authorized_files_with_truncation(
    asset_root: Path,
    declared_subpaths: Sequence[str] | None,
    *,
    max_files: int = _MAX_DISCOVERY_FILES,
) -> tuple[list[tuple[str, Path]], bool]:
    """Enumerate safe regular files inside `asset_root` respecting `data_access` and rejecting symlinks."""
    if asset_root.is_symlink():
        return [], False
    resolved_root = asset_root.resolve()
    if not resolved_root.exists():
        return [], False
    if resolved_root.is_file():
        if _subpath_allowed("", list(declared_subpaths) if declared_subpaths is not None else None, is_dir=False):
            return [(resolved_root.name, resolved_root)], False
        return [], False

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
                if len(items) >= max_files:
                    return items, True
                items.append((rel_f, fpath))
    return items, False


def _iter_authorized_files(asset_root: Path, declared_subpaths: Sequence[str] | None) -> list[tuple[str, Path]]:
    """Enumerate safe regular files inside `asset_root` respecting `data_access` and rejecting symlinks."""
    items, _ = _iter_authorized_files_with_truncation(asset_root, declared_subpaths)
    return items


def os_walk_sorted(root: Path):
    import os

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        yield dirpath, dirnames, filenames


def _read_tabular_summary(
    path: Path,
    *,
    max_rows: int = 10_000,
    max_unique_values: int = 24,
) -> dict[str, Any]:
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
                    if len(unique_samples[c]) < max_unique_values:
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
        "observed_value_sets": {c: unique_samples[c] for c in columns[:32] if unique_samples[c]},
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


def select_adapters(asset_name: str, files: Sequence[tuple[str, Path]]) -> list[DatasetAdapter]:
    """Return ALL matching specific adapters in priority order (never short-circuiting multimodal bundles)."""
    matched: list[DatasetAdapter] = []
    fallback: DatasetAdapter | None = None
    for adapter in get_registered_adapters():
        if adapter.modality == "generic":
            fallback = adapter
            continue
        if adapter.matches(asset_name, files):
            matched.append(adapter)
    if matched:
        return matched
    return [fallback or GenericTabularArrayAdapter()]


def select_adapter(asset_name: str, files: Sequence[tuple[str, Path]]) -> DatasetAdapter:
    return select_adapters(asset_name, files)[0]


def _sanitize_resource_stem(rel: str) -> str:
    p = Path(rel)
    stem = p.name[:-7] if p.name.lower().endswith(".nii.gz") else p.stem
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_.")
    return cleaned or "resource"


def _assign_unique_resource_ids(raw_resources: list[dict[str, Any]]) -> None:
    """Assign clean stable logical resource IDs (stem when unique, otherwise asset:rel_stem)."""
    stem_counts: dict[str, int] = {}
    for res in raw_resources:
        base = _sanitize_resource_stem(res["path"])
        stem_counts[base] = stem_counts.get(base, 0) + 1
    used: set[str] = set()
    for res in raw_resources:
        base = _sanitize_resource_stem(res["path"])
        if stem_counts.get(base, 0) == 1 and base not in used:
            cid = base
        else:
            rel_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", res["path"]).strip("_.")
            cid = f"{res['asset']}:{rel_slug}" if rel_slug else res["asset"]
            if cid in used:
                idx = 2
                while f"{cid}_{idx}" in used:
                    idx += 1
                cid = f"{cid}_{idx}"
        used.add(cid)
        res["id"] = cid


def _extract_sidecar_meta_for_file(
    rel: str,
    sidecars_by_stem: Mapping[str, Mapping[str, Any]],
    bundle_manifests: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    """Collect ONLY verified metadata explicitly declared in JSON sidecars/manifests (never guessed)."""
    merged: dict[str, Any] = {}
    sources: list[str] = []
    rel_path = Path(rel)
    stem_key = (
        f"{rel_path.parent.as_posix()}/{_sanitize_resource_stem(rel)}"
        if rel_path.parent.as_posix() not in {"", "."}
        else _sanitize_resource_stem(rel)
    )
    direct = sidecars_by_stem.get(stem_key) or sidecars_by_stem.get(_sanitize_resource_stem(rel))
    if isinstance(direct, Mapping):
        merged.update(direct)
        sources.append(str(direct.get("_source_rel") or f"{_sanitize_resource_stem(rel)}.json"))

    for doc in bundle_manifests:
        src_rel = str(doc.get("_source_rel") or "manifest.json")
        # Check explicit per-resource entries first (`resources` dict or list).
        res_section = doc.get("resources")
        matched_entry: Mapping[str, Any] | None = None
        if isinstance(res_section, Mapping):
            for candidate_key in (rel, rel_path.name, _sanitize_resource_stem(rel)):
                if isinstance(res_section.get(candidate_key), Mapping):
                    matched_entry = res_section[candidate_key]
                    break
        elif isinstance(res_section, list):
            for item in res_section:
                if not isinstance(item, Mapping):
                    continue
                if item.get("path") in {rel, rel_path.name} or item.get("id") == _sanitize_resource_stem(rel):
                    matched_entry = item
                    break
        if matched_entry is not None:
            for k, v in matched_entry.items():
                if k not in merged:
                    merged[k] = v
            if src_rel not in sources:
                sources.append(src_rel)
        # Bundle-level verified acquisition metadata only (never copy axes/unit onto unrelated files;
        # per-file axes/unit must come from direct <stem>.json sidecar or explicit `resources[file]` entry).
        for top_key in ("sampling_rate_hz", "SamplingFrequency", "sfreq", "channels"):
            if top_key in doc and top_key not in merged:
                merged[top_key] = doc[top_key]
                if src_rel not in sources:
                    sources.append(src_rel)
    merged.pop("_source_rel", None)
    return merged, sources


def _infer_table_modalities(columns: Sequence[str], rel: str, sidecar: Mapping[str, Any]) -> tuple[str, list[str]]:
    cols_l = {c.lower() for c in columns}
    tags: list[str] = []
    if isinstance(sidecar.get("modality"), str) and sidecar["modality"].strip():
        tags.append(sidecar["modality"].strip().lower())
    has_rt = bool(cols_l & _BEHAVIORAL_RT_COLS)
    has_acc = bool(cols_l & _BEHAVIORAL_ACC_COLS)
    has_cond = bool(cols_l & _BEHAVIORAL_COND_COLS)
    has_subj_or_trial = bool(cols_l & (_BEHAVIORAL_SUBJ_COLS | _BEHAVIORAL_TRIAL_COLS))
    if (has_rt or has_acc) and has_subj_or_trial:
        if "behavioral" not in tags:
            tags.append("behavioral")
    if {"channel", "sfreq"} & cols_l or ("onset" in cols_l and "event_type" in cols_l):
        if "eeg" not in tags:
            tags.append("eeg")
    if {"source", "target", "weight"} <= cols_l or {"node_i", "node_j"} <= cols_l or {"node_id", "region"} <= cols_l:
        if "connectivity" not in tags:
            tags.append("connectivity")
    if "roi" in cols_l or "across_subject_nc_mean" in cols_l or "task-images_metadata" in rel.lower():
        if "fmri" not in tags:
            tags.append("fmri")
    if has_cond and has_subj_or_trial and not tags:
        tags.append("behavioral")
    primary = tags[0] if tags else "tabular"
    return primary, tags or ["tabular"]


def _choose_primary_npz_key(arrays_meta: Mapping[str, Mapping[str, Any]]) -> str | None:
    if not arrays_meta:
        return None
    meta_only = _TIME_AXIS_KEYS | _CHANNEL_KEYS | _SFREQ_KEYS | _JOIN_KEY_BASE_NAMES | {"axes", "unit", "units", "labels"}
    numeric_candidates: list[tuple[int, int, str]] = []
    for k, info in arrays_meta.items():
        dtype_s = str(info.get("dtype") or "")
        shape = list(info.get("shape") or [])
        is_num = dtype_s.startswith(("float", "int", "uint", "complex"))
        if not is_num or k.lower() in meta_only:
            continue
        size = 1
        for dim in shape:
            size *= max(1, int(dim))
        numeric_candidates.append((len(shape), size, k))
    if numeric_candidates:
        numeric_candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
        return numeric_candidates[0][2]
    return sorted(arrays_meta.keys())[0]


def _extract_npz_scalar_str(arr: Any) -> str | None:
    import numpy as np

    a = np.asarray(arr)
    if a.ndim == 0 and a.dtype.kind in {"U", "S"}:
        val = str(a.item()).strip()
        return val or None
    if a.size == 1 and a.dtype.kind in {"U", "S"}:
        val = str(a.reshape(-1)[0]).strip()
        return val or None
    return None


def _extract_npz_scalar_float(arr: Any) -> float | None:
    import numpy as np

    a = np.asarray(arr)
    if a.size == 1 and a.dtype.kind in {"f", "i", "u"}:
        try:
            return float(a.reshape(-1)[0])
        except (TypeError, ValueError):
            return None
    return None


def _discover_asset_resources(
    asset_name: str,
    asset_root: Path,
    files: Sequence[tuple[str, Path]],
    *,
    truncated: bool = False,
    max_discovery_bytes: int = _MAX_DISCOVERY_BYTES,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, set[str]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect authorized files of one asset into logical resources with zero filename guessing."""
    resources: list[dict[str, Any]] = []
    # keyed temporarily by f"{asset_name}/{rel}" until unique IDs are assigned
    value_sets_by_key: dict[str, dict[str, set[str]]] = {}
    uninspected: list[dict[str, Any]] = []
    sidecar_relations_raw: list[dict[str, Any]] = []

    if truncated:
        uninspected.append({
            "asset": asset_name,
            "path": "",
            "reason": f"Asset file listing truncated at {_MAX_DISCOVERY_FILES} files; further probing may be needed",
            "bytes": 0,
        })

    # Pass 1: parse verified JSON sidecars / manifests so companion arrays/tables receive verified metadata.
    sidecars_by_stem: dict[str, dict[str, Any]] = {}
    bundle_manifests: list[dict[str, Any]] = []
    parsed_jsons: dict[str, Any] = {}
    for rel, fpath in files:
        if fpath.suffix.lower() != ".json":
            continue
        fsize = fpath.stat().st_size
        if fsize > _MAX_JSON_DISCOVERY_BYTES:
            uninspected.append({
                "asset": asset_name,
                "path": rel,
                "reason": f"JSON file exceeds discovery limit ({fsize} > {_MAX_JSON_DISCOVERY_BYTES} bytes)",
                "bytes": fsize,
            })
            continue
        try:
            doc = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        parsed_jsons[rel] = doc
        if isinstance(doc, Mapping):
            tagged = dict(doc)
            tagged["_source_rel"] = rel
            rel_p = Path(rel)
            if rel_p.name.lower() in _MANIFEST_FILENAMES:
                bundle_manifests.append(tagged)
            else:
                stem_key = (
                    f"{rel_p.parent.as_posix()}/{rel_p.stem}"
                    if rel_p.parent.as_posix() not in {"", "."}
                    else rel_p.stem
                )
                sidecars_by_stem[stem_key] = tagged
                sidecars_by_stem.setdefault(rel_p.stem, tagged)
            if isinstance(doc.get("relations"), list):
                for item in doc["relations"]:
                    if isinstance(item, Mapping):
                        sidecar_relations_raw.append({
                            "asset": asset_name,
                            "source_rel": rel,
                            **dict(item),
                        })

    is_brain_asset = asset_name == "brain"

    # Pass 2: inspect each authorized file into a typed logical resource.
    for rel, fpath in files:
        suffix = _file_format_suffix(fpath)
        fsize = fpath.stat().st_size
        temp_key = f"{asset_name}/{rel}"
        input_path = f"/inputs/{asset_name}/{rel}"
        file_sha = sha256_file(fpath)

        # Unsupported scientific formats (outside dedicated brain encoder bundle)
        if not is_brain_asset and suffix in _UNSUPPORTED_SCIENTIFIC_FORMATS:
            fmt, hints = _UNSUPPORTED_SCIENTIFIC_FORMATS[suffix]
            resources.append({
                "_temp_key": temp_key,
                "asset": asset_name,
                "path": rel,
                "input_path": input_path,
                "kind": "unsupported",
                "format": fmt,
                "modality": "unsupported",
                "modality_tags": [],
                "supported": False,
                "reader_status": "UNSUPPORTED",
                "unsupported_reason": f"No verified safe format reader in primitives.py for '.{fmt}'",
                "blocked_capability_hints": list(hints),
                "bytes": fsize,
                "file_sha256": file_sha,
                "evidence_source": "file_format_registry",
            })
            continue

        if suffix in {".csv", ".tsv"}:
            if fsize > max_discovery_bytes:
                uninspected.append({
                    "asset": asset_name,
                    "path": rel,
                    "reason": f"Tabular file exceeds discovery limit ({fsize} > {max_discovery_bytes} bytes)",
                    "bytes": fsize,
                })
                resources.append({
                    "_temp_key": temp_key,
                    "asset": asset_name,
                    "path": rel,
                    "input_path": input_path,
                    "kind": "table",
                    "format": suffix.lstrip("."),
                    "modality": "unknown",
                    "modality_tags": [],
                    "supported": True,
                    "reader_status": "UNKNOWN",
                    "inspection_status": "UNINSPECTED_TOO_LARGE",
                    "bytes": fsize,
                    "file_sha256": file_sha,
                    "evidence_source": "size_limit_skipped",
                })
                continue
            tab = _read_tabular_summary(fpath, max_rows=10_000, max_unique_values=256)
            sidecar, sidecar_srcs = _extract_sidecar_meta_for_file(rel, sidecars_by_stem, bundle_manifests)
            modality, mod_tags = _infer_table_modalities(tab["columns"], rel, sidecar)
            value_sets_by_key[temp_key] = dict(tab["observed_value_sets"])
            entry: dict[str, Any] = {
                "_temp_key": temp_key,
                "asset": asset_name,
                "path": rel,
                "input_path": input_path,
                "kind": "table",
                "format": tab["kind"],
                "modality": modality,
                "modality_tags": mod_tags,
                "supported": True,
                "reader_status": "AVAILABLE",
                "columns": tab["columns"],
                "rows_scanned": tab["rows_scanned"],
                "null_counts": tab["null_counts"],
                "sample_values": tab["sample_values"],
                "bytes": fsize,
                "file_sha256": file_sha,
                "evidence_source": (
                    "table_header_rows_and_sidecar" if sidecar_srcs else "table_header_and_rows"
                ),
            }
            if sidecar_srcs:
                entry["metadata_sources"] = sidecar_srcs
            resources.append(entry)
            continue

        if suffix == ".npz":
            import numpy as np

            arrays_meta: dict[str, dict[str, Any]] = {}
            embedded_axes: list[str] | None = None
            embedded_unit: str | None = None
            embedded_sfreq: float | None = None
            embedded_channels: list[str] = []
            embedded_key_cols: list[str] = []
            embedded_cond_cols: list[str] = []
            embedded_vals: dict[str, set[str]] = {}
            has_time_array = False
            try:
                with np.load(fpath, allow_pickle=False) as archive:
                    for key in sorted(archive.files)[:32]:
                        arr = archive[key]
                        arrays_meta[str(key)] = {
                            "shape": [int(x) for x in arr.shape],
                            "dtype": str(arr.dtype),
                        }
                    primary_key = _choose_primary_npz_key(arrays_meta)
                    primary_shape = arrays_meta[primary_key]["shape"] if primary_key else []
                    n_leading = primary_shape[0] if primary_shape else None
                    for key in sorted(archive.files)[:32]:
                        kl = str(key).lower()
                        arr = archive[key]
                        if kl in _TIME_AXIS_KEYS and arr.ndim == 1 and arr.dtype.kind in {"f", "i", "u"}:
                            has_time_array = True
                        elif kl == "axes" and arr.ndim == 1 and arr.dtype.kind in {"U", "S"}:
                            cand_axes = [str(x).strip() for x in arr.tolist() if str(x).strip()]
                            if primary_shape and len(cand_axes) == len(primary_shape):
                                embedded_axes = cand_axes
                        elif kl in {"unit", "units"}:
                            embedded_unit = _extract_npz_scalar_str(arr)
                        elif kl in _SFREQ_KEYS:
                            embedded_sfreq = _extract_npz_scalar_float(arr)
                        elif kl in _CHANNEL_KEYS and arr.ndim == 1 and arr.dtype.kind in {"U", "S"}:
                            embedded_channels = [str(x).strip() for x in arr.tolist()[:64] if str(x).strip()]
                        elif n_leading is not None and arr.ndim == 1 and int(arr.shape[0]) == n_leading:
                            if _is_join_key_column(key) or kl in _BEHAVIORAL_COND_COLS:
                                vals = {
                                    str(x).strip()[:64]
                                    for x in arr.tolist()[:1024]
                                    if str(x).strip() and str(x).strip().lower() not in {"na", "nan", "none", "null"}
                                }
                                if vals:
                                    embedded_vals[str(key)] = vals
                                    if _is_join_key_column(key):
                                        embedded_key_cols.append(str(key))
                                    if kl in _BEHAVIORAL_COND_COLS:
                                        embedded_cond_cols.append(str(key))
            except (OSError, ValueError):
                uninspected.append({
                    "asset": asset_name,
                    "path": rel,
                    "reason": "NPZ archive could not be safely inspected without pickle",
                    "bytes": fsize,
                })
                continue

            sidecar, sidecar_srcs = _extract_sidecar_meta_for_file(rel, sidecars_by_stem, bundle_manifests)
            primary_key = _choose_primary_npz_key(arrays_meta)
            primary_shape = arrays_meta[primary_key]["shape"] if primary_key else []

            # Verified axes / unit / sampling_rate_hz ONLY from verified sidecar or embedded archive metadata.
            verified_axes: list[str] | None = None
            raw_axes = sidecar.get("axes")
            if isinstance(raw_axes, list) and all(isinstance(x, str) and x.strip() for x in raw_axes):
                if not primary_shape or len(raw_axes) == len(primary_shape):
                    verified_axes = [x.strip() for x in raw_axes]
            if verified_axes is None and embedded_axes is not None:
                verified_axes = embedded_axes

            verified_unit: str | None = None
            for uk in ("unit", "units"):
                if isinstance(sidecar.get(uk), str) and sidecar[uk].strip():
                    verified_unit = sidecar[uk].strip()
                    break
            if verified_unit is None and embedded_unit is not None:
                verified_unit = embedded_unit

            verified_sfreq: float | None = embedded_sfreq
            for sk in ("sampling_rate_hz", "SamplingFrequency", "sfreq"):
                if verified_sfreq is None and sidecar.get(sk) is not None:
                    try:
                        verified_sfreq = float(sidecar[sk])
                    except (TypeError, ValueError):
                        pass

            verified_channels = list(embedded_channels)
            if not verified_channels and isinstance(sidecar.get("channels"), list):
                verified_channels = [str(x).strip() for x in sidecar["channels"][:64] if str(x).strip()]

            has_time = has_time_array or bool(verified_axes and "time" in [a.lower() for a in verified_axes])
            has_channel_axis = bool(verified_channels) or bool(
                verified_axes and any(a.lower() in {"channel", "channels", "sensor", "electrode"} for a in verified_axes)
            )
            mod_tags: list[str] = []
            if isinstance(sidecar.get("modality"), str) and sidecar["modality"].strip():
                mod_tags.append(sidecar["modality"].strip().lower())
            if (has_channel_axis and has_time) or (verified_sfreq is not None and len(primary_shape) >= 2):
                if "eeg" not in mod_tags:
                    mod_tags.append("eeg")
            if rel.startswith("protocols/") or asset_name in {"laion", "laion_main"}:
                if "fmri" not in mod_tags:
                    mod_tags.append("fmri")
            if (
                len(primary_shape) >= 2
                and primary_shape[-1] == primary_shape[-2]
                and primary_shape[-1] > 1
                and sidecar.get("modality") == "connectivity"
            ):
                if "connectivity" not in mod_tags:
                    mod_tags.append("connectivity")

            if embedded_vals:
                value_sets_by_key[temp_key] = embedded_vals

            # Sidecar-declared relation to a companion table
            aligned_with = sidecar.get("aligned_with") or sidecar.get("row_index_table")
            join_keys = sidecar.get("join_keys")
            if isinstance(aligned_with, str) and aligned_with.strip() and isinstance(join_keys, list):
                sidecar_relations_raw.append({
                    "asset": asset_name,
                    "source_rel": sidecar_srcs[0] if sidecar_srcs else rel,
                    "left": rel,
                    "right": aligned_with.strip(),
                    "keys": [str(k).strip() for k in join_keys if isinstance(k, str) and k.strip()],
                })

            entry = {
                "_temp_key": temp_key,
                "asset": asset_name,
                "path": rel,
                "input_path": input_path,
                "kind": "array",
                "format": "npz",
                "modality": mod_tags[0] if mod_tags else "array",
                "modality_tags": mod_tags or ["array"],
                "supported": True,
                "reader_status": "AVAILABLE",
                "arrays": arrays_meta,
                "primary_key": primary_key,
                "shape": primary_shape,
                "has_time_axis": has_time,
                "embedded_key_columns": sorted(embedded_key_cols),
                "embedded_condition_columns": sorted(embedded_cond_cols),
                "bytes": fsize,
                "file_sha256": file_sha,
                "evidence_source": (
                    "npz_archive_and_verified_sidecar" if sidecar_srcs else "npz_archive_headers"
                ),
            }
            if verified_axes is not None:
                entry["axes"] = verified_axes
            if verified_unit is not None:
                entry["unit"] = verified_unit
            if verified_sfreq is not None:
                entry["sampling_rate_hz"] = verified_sfreq
            if verified_channels:
                entry["channels"] = verified_channels
            if sidecar_srcs:
                entry["metadata_sources"] = sidecar_srcs
            resources.append(entry)
            continue

        if suffix == ".npy":
            import numpy as np

            try:
                arr = np.load(fpath, allow_pickle=False, mmap_mode="r")
                shape = [int(x) for x in arr.shape]
                dtype_s = str(arr.dtype)
            except (OSError, ValueError):
                uninspected.append({
                    "asset": asset_name,
                    "path": rel,
                    "reason": "NPY array could not be safely inspected without pickle",
                    "bytes": fsize,
                })
                continue
            sidecar, sidecar_srcs = _extract_sidecar_meta_for_file(rel, sidecars_by_stem, bundle_manifests)
            verified_axes = None
            if isinstance(sidecar.get("axes"), list) and len(sidecar["axes"]) == len(shape):
                if all(isinstance(x, str) and x.strip() for x in sidecar["axes"]):
                    verified_axes = [x.strip() for x in sidecar["axes"]]
            verified_unit = None
            for uk in ("unit", "units"):
                if isinstance(sidecar.get(uk), str) and sidecar[uk].strip():
                    verified_unit = sidecar[uk].strip()
                    break
            mod = str(sidecar.get("modality") or "array").strip().lower() or "array"
            entry = {
                "_temp_key": temp_key,
                "asset": asset_name,
                "path": rel,
                "input_path": input_path,
                "kind": "array",
                "format": "npy",
                "modality": mod,
                "modality_tags": [mod],
                "supported": True,
                "reader_status": "AVAILABLE",
                "shape": shape,
                "dtype": dtype_s,
                "has_time_axis": bool(verified_axes and "time" in [a.lower() for a in verified_axes]),
                "bytes": fsize,
                "file_sha256": file_sha,
                "evidence_source": "npy_header_and_verified_sidecar" if sidecar_srcs else "npy_header",
            }
            if verified_axes is not None:
                entry["axes"] = verified_axes
            if verified_unit is not None:
                entry["unit"] = verified_unit
            if sidecar_srcs:
                entry["metadata_sources"] = sidecar_srcs
            resources.append(entry)
            continue

        if suffix in {".h5", ".hdf5"}:
            if not _h5py_available():
                resources.append({
                    "_temp_key": temp_key,
                    "asset": asset_name,
                    "path": rel,
                    "input_path": input_path,
                    "kind": "unsupported",
                    "format": suffix.lstrip("."),
                    "modality": "unsupported",
                    "modality_tags": [],
                    "supported": False,
                    "reader_status": "UNSUPPORTED",
                    "unsupported_reason": "Python package 'h5py' is not installed for HDF5 reading",
                    "blocked_capability_hints": ["trial_level_signal", "array_data"],
                    "bytes": fsize,
                    "file_sha256": file_sha,
                    "evidence_source": "runtime_dependency_check",
                })
                continue
            import h5py

            datasets_meta: dict[str, dict[str, Any]] = {}
            try:
                with h5py.File(fpath, "r") as handle:
                    def _visit(ds_name: str, obj: Any) -> None:
                        if isinstance(obj, h5py.Dataset) and len(datasets_meta) < 32:
                            datasets_meta[ds_name] = {
                                "shape": [int(x) for x in obj.shape],
                                "dtype": str(obj.dtype),
                            }

                    handle.visititems(_visit)
            except OSError:
                uninspected.append({
                    "asset": asset_name,
                    "path": rel,
                    "reason": "HDF5 file could not be opened for schema inspection",
                    "bytes": fsize,
                })
                continue
            primary_key = _choose_primary_npz_key(datasets_meta)
            primary_shape = datasets_meta[primary_key]["shape"] if primary_key else []
            resources.append({
                "_temp_key": temp_key,
                "asset": asset_name,
                "path": rel,
                "input_path": input_path,
                "kind": "array",
                "format": suffix.lstrip("."),
                "modality": "array",
                "modality_tags": ["array"],
                "supported": True,
                "reader_status": "AVAILABLE",
                "arrays": datasets_meta,
                "primary_key": primary_key,
                "shape": primary_shape,
                "has_time_axis": any(k.lower() in _TIME_AXIS_KEYS for k in datasets_meta),
                "bytes": fsize,
                "file_sha256": file_sha,
                "evidence_source": "hdf5_schema_headers",
            })
            continue

        if suffix == ".json" and rel in parsed_jsons:
            doc = parsed_jsons[rel]
            entry = {
                "_temp_key": temp_key,
                "asset": asset_name,
                "path": rel,
                "input_path": input_path,
                "kind": "json",
                "format": "json",
                "modality": "metadata",
                "modality_tags": ["metadata"],
                "supported": True,
                "reader_status": "AVAILABLE",
                "top_type": type(doc).__name__,
                "keys": sorted(str(k) for k in doc.keys())[:32] if isinstance(doc, Mapping) else [],
                "bytes": fsize,
                "file_sha256": file_sha,
                "evidence_source": "json_parse",
            }
            if isinstance(doc, Mapping):
                for sk in ("sampling_rate_hz", "SamplingFrequency", "sfreq"):
                    if doc.get(sk) is not None:
                        try:
                            entry["sampling_rate_hz"] = float(doc[sk])
                        except (TypeError, ValueError):
                            pass
                        break
                if isinstance(doc.get("channels"), list):
                    entry["channels"] = [str(x).strip() for x in doc["channels"][:64] if str(x).strip()]
            resources.append(entry)
            continue

    return resources, value_sets_by_key, uninspected, sidecar_relations_raw


def _discover_relations(
    resources: Sequence[Mapping[str, Any]],
    value_sets_by_key: Mapping[str, Mapping[str, set[str]]],
    sidecar_relations_raw: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Discover resource relations STRICTLY from verified column/key/value/sidecar evidence (never filenames)."""
    relations: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, tuple[str, ...]]] = set()

    by_id: dict[str, Mapping[str, Any]] = {str(r["id"]): r for r in resources}
    by_asset_rel: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(r["asset"]), str(r["path"])): r for r in resources
    }
    by_asset_name: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(r["asset"]), Path(str(r["path"])).name): r for r in resources
    }

    def _resolve_ref(asset_name: str, ref: str) -> Mapping[str, Any] | None:
        return (
            by_asset_rel.get((asset_name, ref))
            or by_asset_name.get((asset_name, ref))
            or by_id.get(ref)
        )

    def _add_relation(entry: dict[str, Any]) -> None:
        left_id = str(entry["left"])
        right_id = str(entry["right"])
        keys_t = tuple(entry["keys"])
        pair_sig = (min(left_id, right_id), max(left_id, right_id), keys_t)
        if pair_sig in seen_pairs or left_id == right_id or not keys_t:
            return
        seen_pairs.add(pair_sig)
        relations.append(entry)

    # 1) Table <-> Table and Array (embedded keys) <-> Table via verified key columns & value overlap.
    n_res = len(resources)
    for i in range(n_res):
        ra = resources[i]
        if not ra.get("supported") or ra.get("reader_status") != "AVAILABLE":
            continue
        vals_a = value_sets_by_key.get(str(ra.get("_temp_key") or ""), {})
        if not vals_a:
            continue
        for j in range(i + 1, n_res):
            rb = resources[j]
            if not rb.get("supported") or rb.get("reader_status") != "AVAILABLE":
                continue
            vals_b = value_sets_by_key.get(str(rb.get("_temp_key") or ""), {})
            if not vals_b:
                continue
            # Require at least one join-key column (exact name match + non-empty actual value overlap).
            shared_keys: list[str] = []
            overlap_counts: dict[str, int] = {}
            for col in sorted(set(vals_a.keys()) & set(vals_b.keys())):
                if not _is_join_key_column(col):
                    continue
                overlap = vals_a[col] & vals_b[col]
                if overlap:
                    shared_keys.append(col)
                    overlap_counts[col] = len(overlap)
            if not shared_keys:
                continue
            if ra["kind"] == "table" and rb["kind"] == "table":
                _add_relation({
                    "left": ra["id"],
                    "right": rb["id"],
                    "keys": shared_keys,
                    "evidence": "verified_shared_columns_and_value_overlap",
                    "overlap_counts": overlap_counts,
                })
            elif {ra["kind"], rb["kind"]} == {"array", "table"}:
                arr_r = ra if ra["kind"] == "array" else rb
                tbl_r = rb if ra["kind"] == "array" else ra
                shape = arr_r.get("shape") or []
                aligned_len = int(shape[0]) if shape else None
                rel_entry: dict[str, Any] = {
                    "left": arr_r["id"],
                    "right": tbl_r["id"],
                    "keys": shared_keys,
                    "evidence": "verified_embedded_key_arrays_and_value_overlap",
                    "overlap_counts": overlap_counts,
                }
                if aligned_len is not None:
                    rel_entry["aligned_length"] = aligned_len
                _add_relation(rel_entry)

    # 2) Verified sidecar/manifest declared relations (verified against actual table columns and axis length).
    for raw in sidecar_relations_raw:
        asset_name = str(raw.get("asset") or "")
        left_r = _resolve_ref(asset_name, str(raw.get("left") or ""))
        right_r = _resolve_ref(asset_name, str(raw.get("right") or ""))
        keys = [str(k).strip() for k in (raw.get("keys") or []) if isinstance(k, str) and k.strip()]
        if not left_r or not right_r or not keys:
            continue
        if not left_r.get("supported") or not right_r.get("supported"):
            continue
        if {left_r["kind"], right_r["kind"]} == {"array", "table"}:
            arr_r = left_r if left_r["kind"] == "array" else right_r
            tbl_r = right_r if left_r["kind"] == "array" else left_r
            tbl_cols = set(tbl_r.get("columns") or [])
            arr_shape = arr_r.get("shape") or []
            if set(keys) <= tbl_cols and arr_shape and int(arr_shape[0]) == int(tbl_r.get("rows_scanned") or -1):
                _add_relation({
                    "left": left_r["id"],
                    "right": right_r["id"],
                    "keys": keys,
                    "evidence": "verified_sidecar_relation_and_axis_length",
                    "aligned_length": int(arr_shape[0]),
                    "source": str(raw.get("source_rel") or ""),
                })
        elif left_r["kind"] == "table" and right_r["kind"] == "table":
            if set(keys) <= set(left_r.get("columns") or []) and set(keys) <= set(right_r.get("columns") or []):
                vals_l = value_sets_by_key.get(str(left_r.get("_temp_key") or ""), {})
                vals_r = value_sets_by_key.get(str(right_r.get("_temp_key") or ""), {})
                overlaps = {k: len((vals_l.get(k) or set()) & (vals_r.get(k) or set())) for k in keys}
                if all(v > 0 for v in overlaps.values()):
                    _add_relation({
                        "left": left_r["id"],
                        "right": right_r["id"],
                        "keys": keys,
                        "evidence": "verified_sidecar_and_shared_columns",
                        "overlap_counts": overlaps,
                        "source": str(raw.get("source_rel") or ""),
                    })

    relations.sort(key=lambda r: (str(r["left"]), str(r["right"]), tuple(r["keys"])))
    return relations


def _derive_catalog_capabilities(
    resources: Sequence[Mapping[str, Any]],
    relations: Sequence[Mapping[str, Any]],
    mounted_assets: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Build verified capability inventory strictly from discovered resources and relations."""
    caps: dict[str, dict[str, Any]] = {}

    def _mark(cap_id: str, status: str, *, resource_id: str | None = None, evidence: str | None = None) -> None:
        entry = caps.get(cap_id)
        if entry is None:
            entry = {"status": status, "resources": [], "evidence": []}
            caps[cap_id] = entry
        elif entry["status"] != "AVAILABLE" and status == "AVAILABLE":
            # A verified supported resource supersedes an unsupported hint for the same capability.
            entry["status"] = "AVAILABLE"
        if resource_id and resource_id not in entry["resources"]:
            entry["resources"].append(resource_id)
        if evidence and evidence not in entry["evidence"]:
            entry["evidence"].append(evidence)

    if "brain" in mounted_assets:
        _mark("pretrained_brain_encoder", "AVAILABLE", evidence="mounted_asset:brain")

    for res in resources:
        rid = str(res["id"])
        fmt = str(res.get("format") or "")
        if not res.get("supported") and res.get("reader_status") == "UNSUPPORTED":
            reason = str(res.get("unsupported_reason") or f"unsupported_format:{fmt}")
            _mark(f"resource:{rid}", "UNSUPPORTED", resource_id=rid, evidence=reason)
            if fmt:
                _mark(f"format:{fmt}", "UNSUPPORTED", resource_id=rid, evidence=reason)
            for hint_cap in res.get("blocked_capability_hints") or []:
                if caps.get(str(hint_cap), {}).get("status") != "AVAILABLE":
                    _mark(str(hint_cap), "UNSUPPORTED", resource_id=rid, evidence=f"{reason} ({res['path']})")
            continue

        if res.get("reader_status") == "UNKNOWN":
            _mark(f"resource:{rid}", "UNKNOWN", resource_id=rid, evidence=str(res.get("evidence_source") or "uninspected"))
            continue

        # Supported & inspected resource
        _mark(f"resource:{rid}", "AVAILABLE", resource_id=rid, evidence=str(res.get("evidence_source") or "verified"))
        if fmt:
            _mark(f"format:{fmt}", "AVAILABLE", resource_id=rid, evidence=f"supported_reader:{fmt}")

        kind = res.get("kind")
        if kind == "table":
            _mark("tabular_data", "AVAILABLE", resource_id=rid, evidence=f"table:{res['path']}")
            cols = list(res.get("columns") or [])
            sample_vals = res.get("sample_values") or {}
            cols_l = {c.lower(): c for c in cols}
            for col in cols:
                _mark(f"column:{rid}:{col}", "AVAILABLE", resource_id=rid, evidence=f"table_column:{res['path']}:{col}")
                _mark(f"column:{col}", "AVAILABLE", resource_id=rid, evidence=f"table_column:{res['path']}:{col}")
            for c_l, orig in cols_l.items():
                has_non_null = bool(sample_vals.get(orig))
                if c_l in _BEHAVIORAL_SUBJ_COLS and has_non_null:
                    _mark("subject_identity", "AVAILABLE", resource_id=rid, evidence=f"column:{rid}:{orig}")
                if c_l in _BEHAVIORAL_TRIAL_COLS and has_non_null:
                    _mark("trial_identity", "AVAILABLE", resource_id=rid, evidence=f"column:{rid}:{orig}")
                if c_l in _BEHAVIORAL_COND_COLS and has_non_null:
                    _mark(
                        "event_condition_mapping",
                        "AVAILABLE",
                        resource_id=rid,
                        evidence=f"column:{rid}:{orig} (n_sample_levels={len(sample_vals.get(orig) or [])})",
                    )
                if c_l in _BEHAVIORAL_RT_COLS and has_non_null:
                    _mark("behavioral_rt", "AVAILABLE", resource_id=rid, evidence=f"column:{rid}:{orig}")
                if c_l in _BEHAVIORAL_ACC_COLS and has_non_null:
                    _mark("behavioral_accuracy", "AVAILABLE", resource_id=rid, evidence=f"column:{rid}:{orig}")
                if c_l in _STIMULUS_COLS and has_non_null:
                    _mark("stimulus_metadata", "AVAILABLE", resource_id=rid, evidence=f"column:{rid}:{orig}")
                if c_l in _CHANNEL_KEYS and has_non_null:
                    _mark("channel_metadata", "AVAILABLE", resource_id=rid, evidence=f"column:{rid}:{orig}")
                if c_l in _SFREQ_KEYS and has_non_null:
                    _mark("sampling_rate", "AVAILABLE", resource_id=rid, evidence=f"column:{rid}:{orig}")
                if c_l in {"time", "time_s", "time_ms", "onset"} and has_non_null:
                    _mark("time_axis", "AVAILABLE", resource_id=rid, evidence=f"column:{rid}:{orig}")
            if {"source", "target", "weight"} <= set(cols_l) or {"node_i", "node_j"} <= set(cols_l):
                _mark("connectivity_matrix", "AVAILABLE", resource_id=rid, evidence=f"edge_table:{res['path']}")
            if "roi" in cols_l and (res.get("asset") in {"laion", "laion_main"} or "across_subject_nc_mean" in cols_l):
                _mark("roi_metadata", "AVAILABLE", resource_id=rid, evidence=f"roi_table:{res['path']}")

        elif kind == "array":
            _mark("array_data", "AVAILABLE", resource_id=rid, evidence=f"array:{res['path']}")
            shape = list(res.get("shape") or [])
            if len(shape) >= 2:
                _mark(
                    "trial_level_signal",
                    "AVAILABLE",
                    resource_id=rid,
                    evidence=f"array:{rid}:{res.get('primary_key') or 'data'}{shape}",
                )
            for ak in sorted((res.get("arrays") or {}).keys()):
                _mark(f"array:{rid}:{ak}", "AVAILABLE", resource_id=rid, evidence=f"npz_key:{res['path']}:{ak}")
            if res.get("has_time_axis"):
                _mark("time_axis", "AVAILABLE", resource_id=rid, evidence=f"array_time_axis:{res['path']}")
            if res.get("channels"):
                _mark("channel_metadata", "AVAILABLE", resource_id=rid, evidence=f"channels:{res['path']}")
            if res.get("sampling_rate_hz") is not None:
                _mark(
                    "sampling_rate",
                    "AVAILABLE",
                    resource_id=rid,
                    evidence=f"sampling_rate_hz={res['sampling_rate_hz']} ({res['path']})",
                )
            if res.get("unit"):
                _mark("physical_unit", "AVAILABLE", resource_id=rid, evidence=f"unit={res['unit']} ({res['path']})")
            if res.get("axes"):
                _mark("labeled_axes", "AVAILABLE", resource_id=rid, evidence=f"axes={res['axes']} ({res['path']})")
            for ek in res.get("embedded_key_columns") or []:
                ekl = ek.lower()
                if ekl in _BEHAVIORAL_SUBJ_COLS:
                    _mark("subject_identity", "AVAILABLE", resource_id=rid, evidence=f"npz_key:{rid}:{ek}")
                if ekl in _BEHAVIORAL_TRIAL_COLS:
                    _mark("trial_identity", "AVAILABLE", resource_id=rid, evidence=f"npz_key:{rid}:{ek}")
                if ekl in _STIMULUS_COLS:
                    _mark("stimulus_metadata", "AVAILABLE", resource_id=rid, evidence=f"npz_key:{rid}:{ek}")
            for ec in res.get("embedded_condition_columns") or []:
                _mark("event_condition_mapping", "AVAILABLE", resource_id=rid, evidence=f"npz_key:{rid}:{ec}")
            if res.get("path", "").startswith("protocols/") or res.get("asset") in {"laion", "laion_main"}:
                _mark("roi_responses", "AVAILABLE", resource_id=rid, evidence=f"laion_array:{res['path']}")
            if res.get("modality") == "connectivity":
                _mark("connectivity_matrix", "AVAILABLE", resource_id=rid, evidence=f"connectivity_array:{res['path']}")

        elif kind == "json":
            _mark("json_metadata", "AVAILABLE", resource_id=rid, evidence=f"json:{res['path']}")
            if res.get("sampling_rate_hz") is not None:
                _mark(
                    "sampling_rate",
                    "AVAILABLE",
                    resource_id=rid,
                    evidence=f"sampling_rate_hz={res['sampling_rate_hz']} ({res['path']})",
                )
            if res.get("channels"):
                _mark("channel_metadata", "AVAILABLE", resource_id=rid, evidence=f"channels:{res['path']}")

    for rel_item in relations:
        left_id = str(rel_item["left"])
        right_id = str(rel_item["right"])
        keys_s = ",".join(rel_item["keys"])
        ev = f"{rel_item['evidence']}({left_id}<->{right_id} on [{keys_s}])"
        _mark("cross_modal_alignment", "AVAILABLE", resource_id=left_id, evidence=ev)
        _mark("cross_modal_alignment", "AVAILABLE", resource_id=right_id, evidence=ev)
        _mark(f"relation:{left_id}:{right_id}", "AVAILABLE", resource_id=left_id, evidence=ev)
        _mark(f"relation:{right_id}:{left_id}", "AVAILABLE", resource_id=right_id, evidence=ev)

    return caps


def discover(
    assets: Mapping[str, Path | str] | None = None,
    *,
    run_root: Path | str | None = None,
    plan: Mapping[str, Any] | None = None,
    asset_name: str | None = None,
    max_discovery_bytes: int = _MAX_DISCOVERY_BYTES,
) -> dict[str, Any]:
    """T06-B Composable Resource Discovery: discover logical resources, verified relations, and capabilities."""
    resolved_root = Path(run_root).resolve() if run_root is not None else None
    eff_plan = dict(plan or {})
    if not eff_plan and resolved_root is not None and (resolved_root / "plan.locked.json").is_file():
        eff_plan = read_json(resolved_root / "plan.locked.json") or {}
    data_access = eff_plan.get("data_access") if isinstance(eff_plan.get("data_access"), Mapping) else {}

    eff_assets: dict[str, Path] = {str(k): Path(v) for k, v in (assets or {}).items()}
    if not eff_assets and resolved_root is not None and (resolved_root / "inputs.json").is_file():
        try:
            in_doc = read_json(resolved_root / "inputs.json") or {}
            raw_assets = in_doc.get("assets") if isinstance(in_doc.get("assets"), Mapping) else {}
            eff_assets = {str(k): Path(str(v)) for k, v in raw_assets.items() if isinstance(v, (str, Path))}
        except (OSError, ValueError):
            eff_assets = {}

    datasets: dict[str, dict[str, Any]] = {}
    modalities: list[str] = []
    all_resources: list[dict[str, Any]] = []
    all_value_sets: dict[str, dict[str, set[str]]] = {}
    all_uninspected: list[dict[str, Any]] = []
    all_sidecar_rels: list[dict[str, Any]] = []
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
            files: list[tuple[str, Path]] = []
            truncated = False
        else:
            files, truncated = _iter_authorized_files_with_truncation(resolved_asset, declared)

        matched_adapters = select_adapters(name, files)
        primary_adapter = matched_adapters[0]
        desc = primary_adapter.describe(name, resolved_asset, files)
        desc["adapters"] = [a.adapter_name for a in matched_adapters]
        desc["modalities"] = [a.modality for a in matched_adapters]
        # Merge units / interfaces from secondary matched adapters without losing primary contract.
        if len(matched_adapters) > 1:
            merged_units = dict(desc.get("units") or {})
            merged_ifaces = list(desc.get("interfaces") or [])
            for extra in matched_adapters[1:]:
                extra_desc = extra.describe(name, resolved_asset, files)
                for uk, uv in (extra_desc.get("units") or {}).items():
                    if uk not in merged_units or not merged_units[uk]:
                        merged_units[uk] = uv
                for iface in extra_desc.get("interfaces") or []:
                    if iface not in merged_ifaces:
                        merged_ifaces.append(iface)
            desc["units"] = merged_units
            desc["interfaces"] = merged_ifaces
        datasets[name] = desc
        for mod in desc["modalities"]:
            if mod not in modalities:
                modalities.append(mod)

        res_list, val_sets, uninsp, sc_rels = _discover_asset_resources(
            name,
            resolved_asset,
            files,
            truncated=truncated,
            max_discovery_bytes=max_discovery_bytes,
        )
        all_resources.extend(res_list)
        all_value_sets.update(val_sets)
        all_uninspected.extend(uninsp)
        all_sidecar_rels.extend(sc_rels)

    _assign_unique_resource_ids(all_resources)
    relations = _discover_relations(all_resources, all_value_sets, all_sidecar_rels)
    capabilities = _derive_catalog_capabilities(all_resources, relations, target_names)

    # Strip internal temporary key before emitting public catalog JSON.
    public_resources: list[dict[str, Any]] = []
    unsupported_resources: list[dict[str, Any]] = []
    for res in all_resources:
        clean = {k: v for k, v in res.items() if k != "_temp_key"}
        public_resources.append(clean)
        if not clean.get("supported") and clean.get("reader_status") == "UNSUPPORTED":
            unsupported_resources.append({
                "id": clean["id"],
                "asset": clean["asset"],
                "path": clean["path"],
                "format": clean.get("format"),
                "reason": clean.get("unsupported_reason"),
                "blocked_capability_hints": list(clean.get("blocked_capability_hints") or []),
            })

    catalog_body = {
        "version": 2,
        "assets": sorted(target_names),
        "modalities": modalities,
        "resources": public_resources,
        "relations": relations,
        "capabilities": capabilities,
        "unsupported_resources": unsupported_resources,
        "uninspected_files": all_uninspected,
        "datasets": datasets,
    }
    catalog_body["catalog_sha256"] = canonical_sha256(catalog_body)
    return catalog_body


def bind(
    plan: Mapping[str, Any],
    catalog: Mapping[str, Any],
    *,
    run_root: Path | str | None = None,
) -> dict[str, Any]:
    """T06-B/D Unified Binding: bind an ExperimentPlan (v1 or v2) to a discovered catalog with 5-state feasibility."""
    from experiment_plan import bind_plan_to_catalog

    return bind_plan_to_catalog(plan, catalog, run_root=run_root)


def verify(
    contract: Mapping[str, Any],
    outputs: Path | str | Mapping[str, Any] | None = None,
    *,
    mode: str = "full",
    reports: Sequence[Mapping[str, Any]] | None = None,
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """T06-B Unified Verification: close declarative check coverage (artifact_id-bound) and output contracts."""
    from declarative_checks import (
        DeclarativeCheckError,
        close_check_coverage,
        evaluate_declarative_checks,
    )

    eff_plan: dict[str, Any] = dict(plan or {})
    if not eff_plan and isinstance(contract.get("declarative_checks"), list):
        eff_plan = {"declarative_checks": list(contract["declarative_checks"])}
    decl_specs = eff_plan.get("declarative_checks") or []

    out_dir: Path | None = None
    upstream_out_dirs: dict[str, Path] | None = None
    if isinstance(outputs, (str, Path)):
        out_dir = Path(outputs).resolve()
    elif isinstance(outputs, Mapping):
        raw_out = outputs.get("out_dir") or outputs.get("output")
        if raw_out is not None:
            out_dir = Path(str(raw_out)).resolve()
        raw_up = outputs.get("upstream_out_dirs")
        if isinstance(raw_up, Mapping):
            upstream_out_dirs = {str(k): Path(str(v)).resolve() for k, v in raw_up.items()}

    issues: list[dict[str, Any]] = []
    used_reports: list[dict[str, Any]] = [dict(r) for r in (reports or [])]
    coverage: dict[str, Any] | None = None

    if decl_specs:
        try:
            if not used_reports:
                if out_dir is None:
                    raise DeclarativeCheckError(
                        "CHECK_COVERAGE_GAP",
                        "outputs directory or precomputed reports required to verify declarative checks",
                    )
                local_rep = evaluate_declarative_checks(
                    eff_plan,
                    task_id="contract_verify",
                    out_dir=out_dir,
                    mode=mode,
                    upstream_out_dirs=upstream_out_dirs,
                    is_final=True,
                    bind_all_in_mode=True,
                )
                used_reports = [local_rep]
            coverage = close_check_coverage(eff_plan, mode=mode, reports=used_reports)
        except DeclarativeCheckError as exc:
            issues.append({"code": exc.error_code, "message": str(exc)})
            coverage = {"closed": False, "mode": mode, "error_code": exc.error_code}

    # Verify required output artifacts & structured result_manifest.json (T06-E) if out_dir is given.
    checked_outputs: dict[str, str] = {}
    structured_manifest: dict[str, Any] | None = None
    if out_dir is not None:
        from structured_results import StructuredResultError, load_and_verify_result_manifest

        spec_plan = dict(eff_plan)
        if not spec_plan.get("result_specs") and isinstance(contract.get("result_specs"), list):
            spec_plan["result_specs"] = list(contract["result_specs"])
        try:
            structured_manifest = load_and_verify_result_manifest(out_dir, spec_plan, mode=mode)
        except StructuredResultError as exc:
            issues.append({"code": exc.error_code, "message": str(exc)})
        if isinstance(contract.get("result_specs"), list):
            for spec in contract["result_specs"]:
                if not isinstance(spec, Mapping):
                    continue
                req_modes = spec.get("required_in_modes")
                if isinstance(req_modes, list) and req_modes:
                    if mode not in req_modes:
                        continue
                elif mode not in {"full", "clean_verify"}:
                    continue
                artifact_rel = spec.get("artifact")
                if isinstance(artifact_rel, str) and artifact_rel.strip():
                    clean_rel = artifact_rel.strip().lstrip("/")
                    if ".." in clean_rel.split("/") or Path(clean_rel).name == "guards.json":
                        issues.append({"code": "UNSAFE_ARTIFACT_REF", "message": f"Illegal result artifact ref: {artifact_rel!r}"})
                        continue
                    raw_target = out_dir / clean_rel
                    try:
                        _assert_no_symlink_chain(out_dir, raw_target)
                    except (ValueError, LeaseViolationError) as exc:
                        issues.append({"code": "UNSAFE_ARTIFACT_REF", "message": str(exc)})
                        continue
                    target = raw_target.resolve()
                    if not target.is_relative_to(out_dir.resolve()) or not target.is_file():
                        issues.append({
                            "code": "MISSING_RESULT_ARTIFACT",
                            "message": f"Declared result_spec artifact {clean_rel!r} not found in {out_dir}",
                        })
                    else:
                        checked_outputs[clean_rel] = sha256_file(target)

    return {
        "verified": len(issues) == 0,
        "mode": mode,
        "contract_sha256": contract.get("contract_sha256"),
        "coverage": coverage,
        "reports": used_reports,
        "checked_outputs": checked_outputs,
        "structured_results": structured_manifest,
        "issues": issues,
    }


def describe_dataset(
    run_root: Path | str,
    *,
    assets: Mapping[str, Path | str] | None = None,
    plan: Mapping[str, Any] | None = None,
    asset_name: str | None = None,
) -> dict[str, Any]:
    """Discover modality, units, tables, arrays, logical resources, and verified relations across datasets."""
    catalog = discover(assets, run_root=run_root, plan=plan, asset_name=asset_name)
    return {
        "modalities": catalog["modalities"],
        "datasets": catalog["datasets"],
        "resources": catalog["resources"],
        "relations": catalog["relations"],
        "capabilities": catalog["capabilities"],
        "unsupported_resources": catalog["unsupported_resources"],
        "uninspected_files": catalog["uninspected_files"],
        "catalog_sha256": catalog["catalog_sha256"],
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
        "resources": ds.get("resources") or [],
        "relations": ds.get("relations") or [],
        "capabilities": ds.get("capabilities") or {},
        "unsupported_resources": ds.get("unsupported_resources") or [],
        "catalog_sha256": ds.get("catalog_sha256"),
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
        lines.append(f"- {_LAION_INTERFACE_SCHEMAS['load_responses']}.")
        lines.append(f"- {_LAION_INTERFACE_SCHEMAS['load_noise_ceiling']}.")
        lines.append(f"- {_LAION_INTERFACE_SCHEMAS['load_nc_values']}.")
        lines.append(
            "- Use `probe_input_schema(path)` on authorized `/inputs/<asset>/...` or `/stages/<dep_id>/...` JSON/CSV/NPZ artifacts whenever you need exact keys, columns, or array shapes/dtypes without reading full files."
        )
        laion_tables = ((rc_assets.get("laion") or {}).get("tables")) or {}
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
            adapters_str = ",".join(info.get("adapters") or [info["adapter"]])
            lines.append(
                f"- Asset `{aname}` (adapters={adapters_str}, modalities={info.get('modalities') or [info['modality']]}): "
                f"tables={table_names}, arrays={array_names}, units={json.dumps(info.get('units') or {}, ensure_ascii=False)}"
            )
        resources = ds.get("resources") or []
        if resources:
            res_bits = []
            for r in resources[:10]:
                if r.get("kind") == "table":
                    res_bits.append(f"{r['id']}({r['format']}, cols={r.get('columns', [])[:8]}, rows={r.get('rows_scanned')})")
                elif r.get("kind") == "array":
                    extra = f", axes={r['axes']}" if r.get("axes") else ""
                    extra += f", unit={r['unit']}" if r.get("unit") else ""
                    res_bits.append(f"{r['id']}({r['format']}, shape={r.get('shape')}{extra})")
                elif r.get("reader_status") == "UNSUPPORTED":
                    res_bits.append(f"{r['id']}(UNSUPPORTED:{r.get('format')})")
            if res_bits:
                lines.append("- Verified logical resources: " + "; ".join(res_bits))
        relations = ds.get("relations") or []
        if relations:
            rel_bits = [f"{rel['left']} <-> {rel['right']} on {rel['keys']} ({rel['evidence']})" for rel in relations[:6]]
            lines.append("- Verified resource relations: " + "; ".join(rel_bits))
        lines.append(_GENERIC_PRIMITIVES_HINT)
        lines.append(
            "- Use `probe_input_schema(path)` on authorized `/inputs/<asset>/...` or `/stages/<dep_id>/...` files for exact column/key/shape verification."
        )
    return "\n".join(lines)
