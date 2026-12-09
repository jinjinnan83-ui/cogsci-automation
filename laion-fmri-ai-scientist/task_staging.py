"""T04-A Task Leases, Read/Write Set Gateway, Isolated Staging, and MVP 5 Tools.

Implements ONLY the T04-A gate:
1. Non-self-expanding host-minted `TaskLease` binding:
   - `write_set` (with explicit host-only `allow_overwrite` subset),
   - `read_set` (candidate relative paths/prefixes + `/inputs/<asset>/...` read-only text
     and JSON sidecar paths compatible with `plan.data_access`),
   - `base_tree_hash` (via `file_map` + `canonical_sha256`),
   - `contract_hash` (locked contract artifacts digest),
   - isolated per-lease `staging_dir` under `execution/staging/<task_id>/<lease_id>/`.
2. Exact MVP 5 execution tools (and zero direct `candidate/`, chunk, turn-plan, shell,
   `bd`/`sqlite3`, or `read_validation_report` tools):
   - `read_file`: reads authorized staged/candidate or `/inputs/` text & JSON sidecars
     and returns `file_hash`.
   - `search_code`: searches strictly within authorized Read Set text files.
   - `stage_write_file`: creates new files in `staging_dir`; allows repeated overwrites
     within the current lease ONLY for files absent from `base_tree` (unless host lease
     explicitly grants `allow_overwrite`). New-vs-existing is determined solely by the
     host against `base_tree`, never self-declared by the model.
   - `stage_edit_blocks`: validates full-file `base_file_hash` (no `expected_range_hash`),
     requires unique exact whole-line matching of `old_text` within a ±2 line window
     (zero or multiple matches rejected; no fuzzy matching or whitespace normalization),
     verifies non-overlapping edits on the same base snapshot, applies bottom-up in one
     atomic pass, and returns `staged_file_hash`.
   - `submit_stage_patch`: generates host `difflib` Unified Diff as audit evidence (never
     replayed), validates lease/Write Set/no-deletion/no-rename/plain text/64KB invariants,
     then runs T04-B validation. It still does not promote or freeze. Paths frozen by T04-C
     are rejected. Failure returns an inline `failure_summary` (<= 800 chars).
"""
from __future__ import annotations

import copy
import difflib
import itertools
import json
import os
import shutil
import types
import uuid
from pathlib import Path
from typing import Callable, Mapping, Sequence

from beads_host import (
    BEADS_DB_FILENAME,
    BEADS_DIRNAME,
     INITIAL_CODE_PLAN_FILENAME,
    TASK_ID_RE,
    BeadsPermissionError,
    BeadsReadOnlyView,
    HostBeadsStore,
    guard_model_tool_call,
)
from prompt_assembler import assemble_prompt
from repo_contract import (
    FORBIDDEN_NAMES,
    REPO_CONTRACT_FILENAME,
    atomic_json,
    canonical_sha256,
    read_json,
    sha256_file,
    sha256_text,
)
from stage_validation import (
    DEFAULT_TEST_TIMEOUT_SECONDS,
    GuardValidationError,
    compute_task_contract_slices_hash,
    validate_and_test_staged_tree,
    verify_submission_evidence_hashes,
)

DEFAULT_MAX_WRITE_BYTES = 64 * 1024  # 64 KB configurable starting cap
DEFAULT_MATCH_WINDOW_LINES = 2
DEFAULT_MAX_FAILURE_SUMMARY_CHARS = 800
DEFAULT_MAX_READ_LINES = 400
DEFAULT_MAX_READ_CHARS = 8_000
DEFAULT_MAX_INPUT_TEXT_BYTES = 2_000_000
DEFAULT_MAX_SEARCH_RESULTS = 50
MAX_SEARCH_RESULTS_CAP = 100

MVP_TOOL_NAMES = (
    "read_file",
    "search_code",
    "stage_write_file",
    "stage_edit_blocks",
    "stage_run_check",
    "submit_stage_patch",
)

BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".ico", ".pdf",
    ".npy", ".npz", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx",
    ".h5", ".hdf5", ".pkl", ".pickle", ".joblib", ".parquet", ".feather",
    ".nii", ".gz", ".bz2", ".xz", ".zip", ".tar", ".7z",
    ".so", ".dylib", ".dll", ".exe", ".bin", ".o", ".a", ".pyc", ".pyo",
    ".db", ".sqlite", ".sqlite3", ".duckdb",
})

_LEASE_MINT_SECRET = object()


class LeaseViolationError(PermissionError):
    """Raised on lease self-expansion, Read/Write Set violation, symlink, or deletion/rename."""


class StaleBaseHashError(ValueError):
    """Raised when `stage_edit_blocks` receives a `base_file_hash` that does not match."""


def _is_forbidden_segment(name: str) -> bool:
    low = name.lower()
    return name in FORBIDDEN_NAMES or low.startswith("paper_source")


def _reject_frozen_mutation(run_root: Path, rel_path: str) -> None:
    """Host freeze manifest from T04-C. Missing manifest means nothing is frozen yet."""
    from stage_review import assert_path_mutable

    assert_path_mutable(run_root, rel_path)


def _check_lease_not_stale(lease: TaskLease) -> None:
    """Reject staging mutations when the host has invalidated this lease via T04-D stale propagation."""
    from stage_review import _pending_stale_transaction

    pending = _pending_stale_transaction(lease.run_root)
    if pending and lease.task_id in pending["affected_ids"]:
        raise LeaseViolationError(f"Lease {lease.lease_id} is stale (host invalidation is pending)")
    path = lease.lease_record_path
    if path.is_symlink():
        raise LeaseViolationError(f"Lease record {path.name} is a symlink")
    if not path.is_file():
        return
    doc = read_json(path)
    if isinstance(doc, dict) and doc.get("stale"):
        root_task = doc.get("stale_root_task") or lease.task_id
        raise LeaseViolationError(
            f"Lease {lease.lease_id} is stale (upstream task {root_task} invalidated)"
        )


def _check_no_beads_component(raw_path: str) -> None:
    parts = [p for p in raw_path.replace("\\", "/").split("/") if p]
    low_parts = {p.lower() for p in parts}
    if BEADS_DIRNAME in low_parts or BEADS_DB_FILENAME in low_parts or ".beads" in raw_path.lower():
        raise BeadsPermissionError(f"Access to protected Beads storage is forbidden: {raw_path!r}")


def _assert_no_symlink_chain(root: Path, target: Path) -> None:
    """Reject symlinks on `root` and every path component from `root` down to `target`."""
    if root.is_symlink():
        raise LeaseViolationError(f"Symlink root is forbidden: {root}")
    resolved_root = root.resolve()
    try:
        rel_parts = target.relative_to(root).parts
    except ValueError:
        rel_parts = target.relative_to(resolved_root).parts
    cur = root
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise LeaseViolationError(f"Symlink is forbidden: {part!r}")
    resolved_target = cur.resolve()
    if resolved_target != resolved_root and not resolved_target.is_relative_to(resolved_root):
        raise LeaseViolationError(f"Path escapes designated directory: {target}")


def _has_binary_extension(rel_path: str) -> bool:
    low = rel_path.lower()
    if low.endswith(".nii.gz"):
        return True
    ext = Path(low).suffix
    return ext in BINARY_EXTENSIONS


def _validate_plain_text_content(content: str, *, label: str) -> bytes:
    """Validate UTF-8 plain text without NUL or binary control bytes; return UTF-8 bytes."""
    if not isinstance(content, str):
        raise ValueError(f"{label} must be a UTF-8 string")
    try:
        encoded = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8 text: {exc}") from exc
    if "\x00" in content:
        raise ValueError(f"{label} contains NUL bytes; binary content is forbidden in MVP")
    for ch in content:
        code = ord(ch)
        if (0 < code < 32 and ch not in ("\t", "\n", "\r")) or code == 127:
            raise ValueError(
                f"{label} contains binary control byte U+{code:04X}; only plain text is allowed"
            )
    return encoded


def _read_verified_plain_text_file(path: Path, *, max_bytes: int, label: str) -> str:
    if path.is_symlink():
        raise LeaseViolationError(f"Symlink is forbidden: {label}")
    if not path.is_file():
        raise FileNotFoundError(f"Regular file not found: {label}")
    if _has_binary_extension(path.name):
        raise ValueError(f"Binary file format is forbidden in text tool: {label}")
    st = path.stat()
    if st.st_size > max_bytes:
        raise ValueError(f"File {label!r} ({st.st_size} bytes) exceeds limit ({max_bytes} bytes)")
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise ValueError(f"Binary file (contains NUL bytes) is forbidden: {label}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Non-UTF-8 / binary file is forbidden: {label}") from exc
    _validate_plain_text_content(text, label=label)
    return text


def normalize_candidate_path(raw_path: str, *, allow_dir_prefix: bool = False) -> tuple[str, bool]:
    """Normalize a candidate-relative path; rejects `/`, `..`, backslashes, `.beads`, and forbidden names."""
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("Path must be a nonempty string")
    if raw_path != raw_path.strip() or "\x00" in raw_path or "\n" in raw_path or "\r" in raw_path:
        raise ValueError(f"Malformed path string: {raw_path!r}")
    _check_no_beads_component(raw_path)
    if "\\" in raw_path:
        raise ValueError(f"Backslashes are forbidden in paths: {raw_path!r}")
    if raw_path.startswith("/"):
        raise LeaseViolationError(f"Absolute path is forbidden in candidate space: {raw_path!r}")

    is_prefix = raw_path.endswith("/")
    if is_prefix and not allow_dir_prefix:
        raise ValueError(f"Expected a file path, got directory prefix: {raw_path!r}")

    trimmed = raw_path[:-1] if is_prefix else raw_path
    parts = trimmed.split("/")
    if not parts or any(not p or p in {".", ".."} for p in parts):
        raise LeaseViolationError(f"Illegal path traversal or empty segment in {raw_path!r}")
    for part in parts:
        if _is_forbidden_segment(part):
            raise LeaseViolationError(f"Path touches forbidden/isolated segment {part!r}: {raw_path!r}")
    norm = "/".join(parts)
    if norm == "inputs" or norm.startswith("inputs/"):
        raise LeaseViolationError(f"Read-only /inputs/ path is not part of candidate tree: {raw_path!r}")
    return (norm + "/" if is_prefix else norm), is_prefix


def is_inputs_path(raw_path: str) -> bool:
    return isinstance(raw_path, str) and (
        raw_path.startswith("inputs/")
        or raw_path.startswith("/inputs/")
        or raw_path in {"inputs", "/inputs"}
    )


def normalize_inputs_path(raw_path: str, *, allow_dir_prefix: bool = False) -> tuple[str, str, str, bool]:
    """Normalize `inputs/<asset>/<rel>` or `/inputs/<asset>/<rel>` -> `(canonical, asset, rel, is_prefix)`."""
    if not isinstance(raw_path, str) or not raw_path or raw_path != raw_path.strip():
        raise ValueError(f"Malformed inputs path: {raw_path!r}")
    if "\x00" in raw_path or "\\" in raw_path or "\n" in raw_path or "\r" in raw_path:
        raise ValueError(f"Malformed inputs path: {raw_path!r}")
    _check_no_beads_component(raw_path)

    stripped_lead = raw_path[1:] if raw_path.startswith("/") else raw_path
    if not stripped_lead.startswith("inputs/"):
        raise ValueError(f"Input path must be under inputs/<asset>/<path>: {raw_path!r}")

    is_prefix = stripped_lead.endswith("/")
    body = stripped_lead[:-1] if is_prefix else stripped_lead
    parts = body.split("/")
    if len(parts) < 2 or any(not p or p in {".", ".."} for p in parts):
        raise LeaseViolationError(f"Illegal inputs path: {raw_path!r}")
    for part in parts[1:]:
        if _is_forbidden_segment(part):
            raise LeaseViolationError(f"Input path touches forbidden segment {part!r}: {raw_path!r}")

    asset_name = parts[1]
    rel = "/".join(parts[2:])
    if is_prefix and not allow_dir_prefix:
        raise ValueError(f"Expected input file path, got directory prefix: {raw_path!r}")
    if not rel:
        canonical = f"inputs/{asset_name}/" if is_prefix else f"inputs/{asset_name}"
        return canonical, asset_name, "", is_prefix
    canonical = f"inputs/{asset_name}/{rel}" + ("/" if is_prefix else "")
    return canonical, asset_name, rel, is_prefix


def is_stage_output_path(raw_path: str) -> bool:
    """Return True only for frozen stage mount paths `/stages/<dep_id>/...` or `/fit/...`."""
    return isinstance(raw_path, str) and (
        raw_path.startswith("/stages/")
        or raw_path.startswith("/fit/")
        or raw_path in {"/stages", "/fit"}
    )


def normalize_stage_output_path(
    raw_path: str, *, allow_dir_prefix: bool = False
) -> tuple[str, str, str, bool]:
    """Normalize `/stages/<dep_id>/<rel>` or `/fit/<rel>` -> `(canonical, dep_id, rel, is_prefix)`."""
    if not isinstance(raw_path, str) or not raw_path or raw_path != raw_path.strip():
        raise ValueError(f"Malformed stage output path: {raw_path!r}")
    if "\x00" in raw_path or "\\" in raw_path or "\n" in raw_path or "\r" in raw_path:
        raise ValueError(f"Malformed stage output path: {raw_path!r}")
    _check_no_beads_component(raw_path)

    is_prefix = raw_path.endswith("/")
    if raw_path == "/fit" or raw_path.startswith("/fit/"):
        dep_id = "fit"
        trimmed = raw_path[5:-1] if (is_prefix and len(raw_path) > 5) else raw_path[5:] if raw_path.startswith("/fit/") else ""
        rel_parts = trimmed.split("/") if trimmed else []
    elif raw_path.startswith("/stages/"):
        body = raw_path[1:-1] if is_prefix else raw_path[1:]
        parts = body.split("/")
        if len(parts) < 2 or not parts[1]:
            raise ValueError(f"Stage output path must identify /stages/<dep_id>/...: {raw_path!r}")
        dep_id = parts[1]
        if dep_id in {".", ".."} or _is_forbidden_segment(dep_id) or not TASK_ID_RE.fullmatch(dep_id):
            raise LeaseViolationError(f"Illegal stage id {dep_id!r} in {raw_path!r}")
        rel_parts = parts[2:]
    else:
        raise ValueError(f"Stage output path must start with /stages/<dep_id>/ or /fit/: {raw_path!r}")

    for part in rel_parts:
        if not part or part in {".", ".."}:
            raise LeaseViolationError(f"Illegal path traversal in stage output path: {raw_path!r}")
        if _is_forbidden_segment(part):
            raise LeaseViolationError(f"Stage output path touches forbidden segment {part!r}: {raw_path!r}")

    rel = "/".join(rel_parts)
    if is_prefix and not allow_dir_prefix:
        raise ValueError(f"Expected stage output file path, got directory prefix: {raw_path!r}")
    if not rel and not allow_dir_prefix:
        raise ValueError(f"Expected stage output file path, got directory: {raw_path!r}")
    if not rel:
        canonical = f"/stages/{dep_id}/" if is_prefix else f"/stages/{dep_id}"
        return canonical, dep_id, "", is_prefix
    canonical = f"/stages/{dep_id}/{rel}" + ("/" if is_prefix else "")
    return canonical, dep_id, rel, is_prefix


def file_map(root: Path | str) -> dict[str, str]:
    """Build deterministic `{posix_rel_path: sha256}` map; rejects symlinks and special files.

    Byte-for-byte compatible with `reproduce_agent.file_map` and `canonical_sha256`.
    """
    base = Path(root)
    if base.is_symlink():
        raise LeaseViolationError(f"Unexpected symlink directory: {base}")
    if not base.exists():
        return {}
    files: dict[str, str] = {}
    for path in sorted(base.rglob("*")):
        if path.is_symlink():
            raise LeaseViolationError(f"Unexpected symlink in {base}: {path.name}")
        if path.is_file():
            rel = path.relative_to(base).as_posix()
            files[rel] = sha256_file(path)
        elif not path.is_dir():
            raise ValueError(f"Expected a regular file or directory: {path.name}")
    return files


def compute_locked_contract_hashes(run_root: Path | str) -> tuple[dict[str, str], str]:
    """Compute SHA256 map and canonical aggregate hash over locked contract artifacts in `run_root`."""
    root = Path(run_root)
    if root.is_symlink():
        raise LeaseViolationError(f"Refusing symlink run_root: {root}")
    resolved = root.resolve()

    plan_path = resolved / "plan.locked.json"
    contract_path = resolved / REPO_CONTRACT_FILENAME
    if not plan_path.is_file():
        raise FileNotFoundError(f"Missing locked scientific plan: {plan_path}")
    if not contract_path.is_file():
        raise FileNotFoundError(f"Missing locked engineering contract: {contract_path}")

    audit_path = resolved / "audit.json"
    if audit_path.is_file():
        audit = read_json(audit_path)
        plan_sha = sha256_file(plan_path)
        if audit.get("verdict") != "PASS" or audit.get("plan_sha256") != plan_sha:
            raise ValueError("audit.json does not PASS or disagrees with plan.locked.json")

    hashes: dict[str, str] = {
        "plan.locked.json": sha256_file(plan_path),
        REPO_CONTRACT_FILENAME: sha256_file(contract_path),
    }
    for optional_name in ("inputs.json", INITIAL_CODE_PLAN_FILENAME):
        opt_path = resolved / optional_name
        if opt_path.is_file():
            hashes[optional_name] = sha256_file(opt_path)
    return hashes, canonical_sha256(hashes)


def _check_plan_data_access_file(plan: Mapping[str, object], asset_name: str, rel: str) -> None:
    """Verify `inputs/<asset>/<rel>` is permitted by `plan.data_access` (compatible with `reproduce_agent`)."""
    if asset_name == "brain" and plan.get("response_source", "measured") not in {"model", "both"}:
        raise LeaseViolationError(
            "Asset 'brain' is only readable when plan.response_source is 'model' or 'both'"
        )
    data_access = plan.get("data_access")
    if not isinstance(data_access, Mapping):
        raise LeaseViolationError("Locked plan lacks a valid data_access mapping")
    declared = data_access.get(asset_name)
    if not isinstance(declared, list) or not declared:
        raise LeaseViolationError(
            f"Asset {asset_name!r} is not declared in plan.data_access; reading is refused"
        )
    if "" in declared:
        return
    clean_rel = rel.strip("/")
    for entry in declared:
        if not isinstance(entry, str):
            continue
        clean_entry = entry.strip("/")
        if not clean_entry or clean_rel == clean_entry or clean_rel.startswith(clean_entry + "/"):
            return
    raise LeaseViolationError(
        f"inputs/{asset_name}/{clean_rel} is outside plan.data_access[{asset_name!r}]={declared}"
    )


def _truncate_failure_summary(text: str, max_chars: int = DEFAULT_MAX_FAILURE_SUMMARY_CHARS) -> str:
    compact = text.strip()
    if len(compact) <= max_chars:
        return compact
    suffix = "...[truncated]"
    keep = max(0, max_chars - len(suffix))
    return compact[:keep] + suffix


class TaskLease:
    """Immutable, non-self-expanding host task lease.

    Attributes are locked via custom `__setattr__`/`__delattr__` AND re-verified on every
    tool call against the host-persisted `lease_sha256` manifest, defeating even
    `object.__setattr__` mutation attempts.
    """

    __slots__ = (
        "_lease_id",
        "_task_id",
        "_run_root",
        "_candidate_dir",
        "_staging_dir",
        "_lease_record_path",
        "_write_set",
        "_allow_overwrite",
        "_read_files",
        "_read_prefixes",
        "_input_read_files",
        "_input_read_prefixes",
        "_base_file_map",
        "_base_tree_hash",
        "_contract_hashes",
        "_contract_hash",
        "_max_write_bytes",
        "_match_window_lines",
        "_max_failure_summary_chars",
        "_lease_sha256",
    )

    def __init__(self, secret: object, payload: dict) -> None:
        if secret is not _LEASE_MINT_SECRET:
            raise LeaseViolationError("Only host `create_task_lease` may mint a TaskLease")
        for slot_name, key in (
            ("_lease_id", "lease_id"),
            ("_task_id", "task_id"),
            ("_run_root", "run_root"),
            ("_candidate_dir", "candidate_dir"),
            ("_staging_dir", "staging_dir"),
            ("_lease_record_path", "lease_record_path"),
            ("_write_set", "write_set"),
            ("_allow_overwrite", "allow_overwrite"),
            ("_read_files", "read_files"),
            ("_read_prefixes", "read_prefixes"),
            ("_input_read_files", "input_read_files"),
            ("_input_read_prefixes", "input_read_prefixes"),
            ("_base_file_map", "base_file_map"),
            ("_base_tree_hash", "base_tree_hash"),
            ("_contract_hashes", "contract_hashes"),
            ("_contract_hash", "contract_hash"),
            ("_max_write_bytes", "max_write_bytes"),
            ("_match_window_lines", "match_window_lines"),
            ("_max_failure_summary_chars", "max_failure_summary_chars"),
            ("_lease_sha256", "lease_sha256"),
        ):
            object.__setattr__(self, slot_name, payload[key])

    def __setattr__(self, name: str, value: object) -> None:
        raise LeaseViolationError("TaskLease is immutable and cannot self-expand permissions")

    def __delattr__(self, name: str) -> None:
        raise LeaseViolationError("TaskLease attributes cannot be deleted")

    @property
    def lease_id(self) -> str:
        return self._lease_id

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def run_root(self) -> Path:
        return self._run_root

    @property
    def candidate_dir(self) -> Path:
        return self._candidate_dir

    @property
    def staging_dir(self) -> Path:
        return self._staging_dir

    @property
    def lease_record_path(self) -> Path:
        return self._lease_record_path

    @property
    def write_set(self) -> frozenset[str]:
        return self._write_set

    @property
    def allow_overwrite(self) -> frozenset[str]:
        return self._allow_overwrite

    @property
    def read_files(self) -> frozenset[str]:
        return self._read_files

    @property
    def read_prefixes(self) -> tuple[str, ...]:
        return self._read_prefixes

    @property
    def input_read_files(self) -> frozenset[str]:
        return self._input_read_files

    @property
    def input_read_prefixes(self) -> tuple[str, ...]:
        return self._input_read_prefixes

    @property
    def base_file_map(self) -> Mapping[str, str]:
        return self._base_file_map

    @property
    def base_tree_hash(self) -> str:
        return self._base_tree_hash

    @property
    def contract_hashes(self) -> Mapping[str, str]:
        return self._contract_hashes

    @property
    def contract_hash(self) -> str:
        return self._contract_hash

    @property
    def max_write_bytes(self) -> int:
        return self._max_write_bytes

    @property
    def match_window_lines(self) -> int:
        return self._match_window_lines

    @property
    def max_failure_summary_chars(self) -> int:
        return self._max_failure_summary_chars

    @property
    def lease_sha256(self) -> str:
        return self._lease_sha256

    def to_spec_dict(self) -> dict:
        return {
            "lease_id": self._lease_id,
            "task_id": self._task_id,
            "run_root": str(self._run_root),
            "candidate_dir": str(self._candidate_dir),
            "staging_dir": str(self._staging_dir),
            "write_set": sorted(self._write_set),
            "allow_overwrite": sorted(self._allow_overwrite),
            "read_files": sorted(self._read_files),
            "read_prefixes": list(self._read_prefixes),
            "input_read_files": sorted(self._input_read_files),
            "input_read_prefixes": list(self._input_read_prefixes),
            "base_file_map": dict(self._base_file_map),
            "base_tree_hash": self._base_tree_hash,
            "contract_hashes": dict(self._contract_hashes),
            "contract_hash": self._contract_hash,
            "max_write_bytes": self._max_write_bytes,
            "match_window_lines": self._match_window_lines,
            "max_failure_summary_chars": self._max_failure_summary_chars,
        }

    def compute_digest(self) -> str:
        return canonical_sha256(self.to_spec_dict())

    def verify_integrity(self) -> None:
        """Verify in-memory lease matches host-persisted `lease_sha256` manifest."""
        if not self._lease_record_path.is_file():
            raise LeaseViolationError("Host lease manifest is missing")
        persisted = read_json(self._lease_record_path)
        actual = self.compute_digest()
        if actual != self._lease_sha256 or persisted.get("lease_sha256") != actual:
            raise LeaseViolationError(
                "TaskLease integrity check failed: lease tampering or self-expansion detected"
            )

    def is_candidate_readable(self, norm_candidate_path: str) -> bool:
        if norm_candidate_path in self._read_files:
            return True
        return any(norm_candidate_path.startswith(prefix) for prefix in self._read_prefixes)

    def is_input_readable(self, canonical_input_path: str) -> bool:
        if canonical_input_path in self._input_read_files:
            return True
        return any(canonical_input_path.startswith(prefix) for prefix in self._input_read_prefixes)


def _create_task_lease_unlocked(
    resolved_root: Path,
    *,
    clean_task_id: str,
    write_set: Sequence[str],
    read_set: Sequence[str],
    allow_overwrite: Sequence[str] = (),
    include_write_set_in_read_set: bool = True,
    candidate_dir: Path | str | None = None,
    max_write_bytes: int = DEFAULT_MAX_WRITE_BYTES,
    match_window_lines: int = DEFAULT_MATCH_WINDOW_LINES,
    max_failure_summary_chars: int = DEFAULT_MAX_FAILURE_SUMMARY_CHARS,
) -> TaskLease:
    from stage_review import _pending_stale_transaction

    if _pending_stale_transaction(resolved_root) is not None:
        raise LeaseViolationError("Cannot create a TaskLease while a host stale invalidation is pending")

    if type(max_write_bytes) is not int or max_write_bytes <= 0:
        raise ValueError("max_write_bytes must be a positive integer")
    if type(match_window_lines) is not int or match_window_lines < 0:
        raise ValueError("match_window_lines must be a non-negative integer")
    if type(max_failure_summary_chars) is not int or max_failure_summary_chars < 80:
        raise ValueError("max_failure_summary_chars must be an integer >= 80")

    cand = Path(candidate_dir) if candidate_dir is not None else (resolved_root / "candidate")
    if cand.is_symlink():
        raise LeaseViolationError(f"Refusing symlink candidate_dir: {cand}")
    cand.mkdir(parents=True, exist_ok=True)
    resolved_cand = cand.resolve()

    norm_writes: set[str] = set()
    for item in write_set:
        norm_p, _ = normalize_candidate_path(item, allow_dir_prefix=False)
        if _has_binary_extension(norm_p):
            raise ValueError(f"Binary target path {norm_p!r} is forbidden in Write Set")
        norm_writes.add(norm_p)

    norm_overwrites: set[str] = set()
    for item in allow_overwrite:
        norm_p, _ = normalize_candidate_path(item, allow_dir_prefix=False)
        norm_overwrites.add(norm_p)
    extra_overwrites = sorted(norm_overwrites - norm_writes)
    if extra_overwrites:
        raise ValueError(f"allow_overwrite paths must belong to write_set; extra={extra_overwrites}")

    cand_read_files: set[str] = set(norm_writes) if include_write_set_in_read_set else set()
    cand_read_prefixes: set[str] = set()
    inp_read_files: set[str] = set()
    inp_read_prefixes: set[str] = set()

    for item in read_set:
        if is_inputs_path(item):
            canonical_in, asset_name, rel_in, is_pref = normalize_inputs_path(item, allow_dir_prefix=True)
            if is_pref:
                inp_read_prefixes.add(canonical_in)
            elif not rel_in:
                # Bare `inputs/<asset>` authorizes a single-file asset or whole-asset directory prefix.
                inp_read_files.add(f"inputs/{asset_name}")
                inp_read_prefixes.add(f"inputs/{asset_name}/")
            else:
                if _has_binary_extension(canonical_in):
                    raise ValueError(f"Binary input path {canonical_in!r} cannot be added to text Read Set")
                inp_read_files.add(canonical_in)
        else:
            norm_r, is_pref = normalize_candidate_path(item, allow_dir_prefix=True)
            if is_pref:
                cand_read_prefixes.add(norm_r)
            else:
                if _has_binary_extension(norm_r):
                    raise ValueError(f"Binary path {norm_r!r} cannot be added to text Read Set")
                cand_read_files.add(norm_r)

    base_map = file_map(resolved_cand)
    base_tree_hash = canonical_sha256(base_map)
    contract_hashes, contract_hash = compute_locked_contract_hashes(resolved_root)

    lease_id = f"lease-{clean_task_id}-{uuid.uuid4().hex[:12]}"
    exec_dir = resolved_root / "execution"
    staging_dir = (exec_dir / "staging" / clean_task_id / lease_id).resolve()
    leases_dir = (exec_dir / "leases").resolve()
    staging_dir.mkdir(parents=True, exist_ok=False)
    leases_dir.mkdir(parents=True, exist_ok=True)

    # Materialize isolated baseline copy into staging_dir without touching candidate_dir.
    for rel_path in sorted(base_map):
        src = resolved_cand / rel_path
        dst = staging_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst, follow_symlinks=False)

    staged_init_map = file_map(staging_dir)
    if staged_init_map != base_map or canonical_sha256(staged_init_map) != base_tree_hash:
        raise RuntimeError("Staging initialization hash mismatch against candidate base_tree")

    lease_record_path = leases_dir / f"{lease_id}.json"
    spec_payload = {
        "lease_id": lease_id,
        "task_id": clean_task_id,
        "run_root": resolved_root,
        "candidate_dir": resolved_cand,
        "staging_dir": staging_dir,
        "lease_record_path": lease_record_path,
        "write_set": frozenset(norm_writes),
        "allow_overwrite": frozenset(norm_overwrites),
        "read_files": frozenset(cand_read_files),
        "read_prefixes": tuple(sorted(cand_read_prefixes)),
        "input_read_files": frozenset(inp_read_files),
        "input_read_prefixes": tuple(sorted(inp_read_prefixes)),
        "base_file_map": types.MappingProxyType(dict(base_map)),
        "base_tree_hash": base_tree_hash,
        "contract_hashes": types.MappingProxyType(dict(contract_hashes)),
        "contract_hash": contract_hash,
        "max_write_bytes": max_write_bytes,
        "match_window_lines": match_window_lines,
        "max_failure_summary_chars": max_failure_summary_chars,
        "lease_sha256": "",
    }
    provisional = TaskLease(_LEASE_MINT_SECRET, spec_payload)
    digest = provisional.compute_digest()
    spec_payload["lease_sha256"] = digest
    final_lease = TaskLease(_LEASE_MINT_SECRET, spec_payload)
    atomic_json(lease_record_path, {**final_lease.to_spec_dict(), "lease_sha256": digest})
    return final_lease


def create_task_lease(
    run_root: Path | str,
    *,
    task_id: str,
    write_set: Sequence[str],
    read_set: Sequence[str],
    allow_overwrite: Sequence[str] = (),
    include_write_set_in_read_set: bool = True,
    candidate_dir: Path | str | None = None,
    max_write_bytes: int = DEFAULT_MAX_WRITE_BYTES,
    match_window_lines: int = DEFAULT_MATCH_WINDOW_LINES,
    max_failure_summary_chars: int = DEFAULT_MAX_FAILURE_SUMMARY_CHARS,
    actor: str = "host",
) -> TaskLease:
    """Create a host-minted `TaskLease` and populate an isolated staging copy of `candidate/`."""
    if not isinstance(actor, str) or actor.strip().lower() != "host":
        raise LeaseViolationError(f"Actor {actor!r} cannot create or modify a TaskLease; host only")
    if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id.strip()):
        raise ValueError(f"Invalid task_id {task_id!r}")
    clean_task_id = task_id.strip()

    raw_root = Path(run_root)
    if raw_root.is_symlink():
        raise LeaseViolationError(f"Refusing symlink run_root: {raw_root}")
    resolved_root = raw_root.resolve()

    from stage_review import _serial_lock

    with _serial_lock(resolved_root):
        return _create_task_lease_unlocked(
            resolved_root,
            clean_task_id=clean_task_id,
            write_set=write_set,
            read_set=read_set,
            allow_overwrite=allow_overwrite,
            include_write_set_in_read_set=include_write_set_in_read_set,
            candidate_dir=candidate_dir,
            max_write_bytes=max_write_bytes,
            match_window_lines=match_window_lines,
            max_failure_summary_chars=max_failure_summary_chars,
        )


def load_task_lease(run_root: Path | str, lease_id: str, *, actor: str = "host") -> TaskLease:
    """Host-only entrypoint to reload and integrity-verify a persisted `TaskLease` from `<lease_id>.json`."""
    if not isinstance(actor, str) or actor.strip().lower() != "host":
        raise LeaseViolationError(f"Actor {actor!r} cannot load a TaskLease; host only")
    if (
        not isinstance(lease_id, str)
        or not lease_id.strip()
        or "/" in lease_id
        or "\\" in lease_id
        or ".." in lease_id
    ):
        raise ValueError(f"Invalid lease_id {lease_id!r}")
    clean_lease_id = lease_id.strip()

    raw_root = Path(run_root)
    if raw_root.is_symlink():
        raise LeaseViolationError(f"Refusing symlink run_root: {raw_root}")
    resolved_root = raw_root.resolve()
    leases_dir = resolved_root / "execution" / "leases"
    lease_path = leases_dir / f"{clean_lease_id}.json"
    _assert_no_symlink_chain(resolved_root, lease_path)
    if not lease_path.is_file():
        raise FileNotFoundError(f"Persisted TaskLease not found: {clean_lease_id}")

    doc = read_json(lease_path)
    if not isinstance(doc, dict) or doc.get("lease_id") != clean_lease_id:
        raise LeaseViolationError(f"Persisted lease {clean_lease_id!r} is malformed")
    if doc.get("stale"):
        reason = doc.get("stale_reason") or "marked stale by host"
        raise LeaseViolationError(f"Lease {clean_lease_id!r} is stale ({reason}); new lease required")

    doc_root = Path(str(doc.get("run_root") or ""))
    if doc_root.is_symlink() or doc_root.resolve() != resolved_root:
        raise LeaseViolationError(f"Lease {clean_lease_id!r} belongs to a different run_root")

    cand_dir = Path(str(doc.get("candidate_dir") or ""))
    if cand_dir.is_symlink() or cand_dir.resolve() != (resolved_root / "candidate").resolve():
        cand_resolved = cand_dir.resolve()
        if cand_resolved != resolved_root and not cand_resolved.is_relative_to(resolved_root):
            raise LeaseViolationError(f"Lease {clean_lease_id!r} candidate_dir escapes run_root")
    else:
        cand_resolved = cand_dir.resolve()

    staging_root = (resolved_root / "execution" / "staging").resolve()
    staging_dir = Path(str(doc.get("staging_dir") or ""))
    if staging_dir.is_symlink() or not staging_dir.is_dir():
        raise LeaseViolationError(f"Lease {clean_lease_id!r} staging_dir is missing or invalid")
    resolved_staging = staging_dir.resolve()
    if not resolved_staging.is_relative_to(staging_root):
        raise LeaseViolationError(f"Lease {clean_lease_id!r} staging_dir escapes execution/staging")
    _assert_no_symlink_chain(staging_root, resolved_staging)

    spec_payload = {
        "lease_id": clean_lease_id,
        "task_id": str(doc["task_id"]),
        "run_root": resolved_root,
        "candidate_dir": cand_resolved,
        "staging_dir": resolved_staging,
        "lease_record_path": lease_path.resolve(),
        "write_set": frozenset(doc["write_set"]),
        "allow_overwrite": frozenset(doc["allow_overwrite"]),
        "read_files": frozenset(doc["read_files"]),
        "read_prefixes": tuple(doc["read_prefixes"]),
        "input_read_files": frozenset(doc["input_read_files"]),
        "input_read_prefixes": tuple(doc["input_read_prefixes"]),
        "base_file_map": types.MappingProxyType(dict(doc["base_file_map"])),
        "base_tree_hash": str(doc["base_tree_hash"]),
        "contract_hashes": types.MappingProxyType(dict(doc["contract_hashes"])),
        "contract_hash": str(doc["contract_hash"]),
        "max_write_bytes": int(doc["max_write_bytes"]),
        "match_window_lines": int(doc["match_window_lines"]),
        "max_failure_summary_chars": int(doc["max_failure_summary_chars"]),
        "lease_sha256": str(doc["lease_sha256"]),
    }
    lease = TaskLease(_LEASE_MINT_SECRET, spec_payload)
    lease.verify_integrity()

    _, live_contract_hash = compute_locked_contract_hashes(resolved_root)
    if live_contract_hash != lease.contract_hash:
        raise LeaseViolationError(
            f"CONTRACT_DRIFT: Locked contract hash changed ({lease.contract_hash[:16]} -> {live_contract_hash[:16]})"
        )
    live_cand_map = file_map(lease.candidate_dir)
    if live_cand_map != dict(lease.base_file_map) or canonical_sha256(live_cand_map) != lease.base_tree_hash:
        raise LeaseViolationError("BASE_TREE_DRIFT: candidate/ changed since lease creation")
    file_map(lease.staging_dir)
    return lease


PROBE_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "probe_input_schema",
        "description": (
            "Read-only schema probe for an authorized /inputs/<asset>/<file> or frozen upstream "
            "/stages/<dep_id>/<file>. Returns only keys, types, column names, shapes, and bounded "
            "value patterns (<= 4 KB; never raw `.npz` arrays or protected `guards.json`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}


def mvp_tool_schemas(
    *,
    match_window_lines: int = DEFAULT_MATCH_WINDOW_LINES,
    include_probe_tool: bool = False,
) -> list[dict]:
    """Return the exact 5 MVP tool schemas (no direct candidate write, chunk, plan, or shell tools)."""
    win = int(match_window_lines)
    schemas = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": (
                    "Read an authorized UTF-8 text file, /inputs/ JSON/text sidecar, or frozen upstream "
                    "/stages/<dep_id>/ text artifact within the task Read Set and return its text slice "
                    "and full-file SHA256 (`file_hash`)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_code",
                "description": (
                    "Search literal text across files authorized by the task Read Set "
                    "(staged/candidate code by default, an authorized inputs/ prefix, or a frozen "
                    "upstream /stages/<dep_id>/ prefix)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "path": {"type": "string"},
                        "max_results": {"type": "integer"},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "stage_write_file",
                "description": (
                    "Create a new plain-text file in the isolated staging directory (or overwrite "
                    "a file newly created within this lease and absent from base_tree). Pre-existing "
                    "base_tree files cannot be overwritten unless the host lease grants allow_overwrite."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "stage_edit_blocks",
                "description": (
                    "Apply non-overlapping whole-line block edits to an existing authorized file in "
                    "staging after verifying full-file `base_file_hash`. Each `old_text` must match "
                    f"complete line(s) uniquely and verbatim within ±{win} lines of `[start_line, end_line]`."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "base_file_hash": {"type": "string"},
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start_line": {"type": "integer"},
                                    "end_line": {"type": "integer"},
                                    "old_text": {"type": "string"},
                                    "new_text": {"type": "string"},
                                },
                                "required": ["start_line", "end_line", "old_text", "new_text"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["path", "base_file_hash", "edits"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "stage_run_check",
                "description": (
                    "Run static guards and execute the staged code in `check` mode inside the isolated "
                    "sandbox as a dry-run self-check without submitting for review or mutating candidate/. "
                    "Use this right after writing/editing files to verify your code before calling submit_stage_patch."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_stage_patch",
                "description": (
                    "Validate staged files against lease/Write Set/plain-text/size constraints and "
                    "have the host generate a Unified Diff for audit/review evidence."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "note": {"type": "string"},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
    ]
    if include_probe_tool:
        schemas.append(PROBE_TOOL_SCHEMA)
    return schemas


def _build_mutation_detail(norm_path: str, text: str, line_ranges: list[tuple[int, int]] | None = None) -> dict:
    """Capture hash-bound edit locations and affected top-level Python symbols for handoff."""
    file_hash = sha256_text(text)
    n_lines = len(text.splitlines())
    ranges = line_ranges if line_ranges else ([(1, min(n_lines, 40))] if n_lines else [])
    symbols: list[str] = []
    if norm_path.endswith(".py"):
        import ast

        try:
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    s_ln = int(getattr(node, "lineno", 1))
                    e_ln = int(getattr(node, "end_lineno", s_ln) or s_ln)
                    if not line_ranges or any(not (r_end < s_ln or r_start > e_ln) for r_start, r_end in ranges):
                        symbols.append(f"{node.name}@L{s_ln}-{e_ln}")
        except SyntaxError:
            pass
    return {
        "file": norm_path,
        "file_sha256": file_hash,
        "line_ranges": [[int(a), int(b)] for a, b in ranges[:6]],
        "symbols": symbols[:10],
    }


def _atomic_write_staged_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".stage_tmp_{uuid.uuid4().hex[:12]}"
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _index_file_lines(file_text: str) -> list[tuple[int, int, int]]:
    """Return 1-based line span table `[(line_start, body_end, full_end), ...]`."""
    spans: list[tuple[int, int, int]] = []
    pos = 0
    for raw_line in file_text.splitlines(keepends=True):
        start = pos
        full_end = pos + len(raw_line)
        if raw_line.endswith("\r\n"):
            body_end = full_end - 2
        elif raw_line.endswith(("\n", "\r")):
            body_end = full_end - 1
        else:
            body_end = full_end
        spans.append((start, body_end, full_end))
        pos = full_end
    return spans


def _resolve_single_edit_block(
    file_text: str,
    line_spans: Sequence[tuple[int, int, int]],
    edit: dict,
    *,
    window: int,
    index: int,
) -> dict:
    """Resolve one `{start_line, end_line, old_text, new_text}` block strictly and uniquely."""
    if not isinstance(edit, dict):
        raise ValueError(f"edits[{index}] must be an object")
    if "expected_range_hash" in edit:
        raise ValueError(
            f"edits[{index}] contains forbidden key 'expected_range_hash'; "
            "stage_edit_blocks validates full-file base_file_hash only"
        )
    expected_keys = {"start_line", "end_line", "old_text", "new_text"}
    if set(edit.keys()) != expected_keys:
        extra = sorted(set(edit.keys()) - expected_keys)
        missing = sorted(expected_keys - set(edit.keys()))
        raise ValueError(f"edits[{index}] invalid keys (extra={extra}, missing={missing})")

    start_line = edit["start_line"]
    end_line = edit["end_line"]
    old_text = edit["old_text"]
    new_text = edit["new_text"]

    if type(start_line) is not int or type(end_line) is not int:
        raise ValueError(f"edits[{index}] start_line and end_line must be integers")
    if start_line < 1 or end_line < start_line:
        raise ValueError(
            f"edits[{index}] invalid line range [{start_line}, {end_line}]; require 1 <= start_line <= end_line"
        )
    _validate_plain_text_content(old_text, label=f"edits[{index}].old_text")
    _validate_plain_text_content(new_text, label=f"edits[{index}].new_text")
    if not old_text:
        raise ValueError(f"edits[{index}].old_text must be nonempty")

    n_lines = len(line_spans)
    if n_lines == 0:
        raise ValueError(f"edits[{index}] cannot match old_text in an empty file (0 matches)")

    min_k = max(1, start_line - window)
    max_k = min(n_lines, start_line + window)
    min_m = max(1, end_line - window)
    max_m = min(n_lines, end_line + window)

    use_full_end = old_text.endswith(("\n", "\r"))
    matches: list[tuple[int, int, int, int]] = []
    if min_k <= max_k and min_m <= max_m:
        for k in range(min_k, max_k + 1):
            c_start = line_spans[k - 1][0]
            m_low = max(k, min_m)
            for m in range(m_low, max_m + 1):
                c_end = line_spans[m - 1][2] if use_full_end else line_spans[m - 1][1]
                if file_text[c_start:c_end] == old_text:
                    matches.append((k, m, c_start, c_end))

    if len(matches) == 0:
        raise ValueError(
            f"edits[{index}].old_text found 0 exact whole-line matches within ±{window} lines "
            f"of [{start_line}, {end_line}] (fuzzy matching and whitespace normalization are disabled)"
        )
    if len(matches) > 1:
        locs = [f"{k}-{m}" for k, m, _, _ in matches]
        raise ValueError(
            f"edits[{index}].old_text is ambiguous: found {len(matches)} exact matches at lines {locs} "
            f"within ±{window} lines of [{start_line}, {end_line}]"
        )

    matched_start, matched_end, char_start, char_end = matches[0]
    return {
        "index": index,
        "matched_start": matched_start,
        "matched_end": matched_end,
        "char_start": char_start,
        "char_end": char_end,
        "new_text": new_text,
    }


class ExecutorToolGateway:
    """Capability-bounded host tool dispatcher for a single `TaskLease`.

    Exposes ONLY the 5 MVP tools and optional `BeadsReadOnlyView`. Physically rejects
    attaching a writable `HostBeadsStore` or invoking `.beads`/`bd`/`sqlite3`/shell tools.
    """

    def __init__(
        self,
        lease: TaskLease,
        *,
        assets: Mapping[str, Path | str] | None = None,
        plan: Mapping[str, object] | None = None,
        beads_view: BeadsReadOnlyView | None = None,
        max_read_lines: int = DEFAULT_MAX_READ_LINES,
        max_read_chars: int = DEFAULT_MAX_READ_CHARS,
        max_input_text_bytes: int = DEFAULT_MAX_INPUT_TEXT_BYTES,
        container_runner: Callable[..., dict] | None = None,
        test_timeout_seconds: int = DEFAULT_TEST_TIMEOUT_SECONDS,
        post_stage_validator: Callable[[TaskLease, dict[str, str], str], dict] | None = None,
        frozen_stage_manifest: Mapping[str, Mapping[str, object]] | None = None,
        on_staging_mutated: Callable[[TaskLease, str], None] | None = None,
        on_check_completed: Callable[[TaskLease, dict], None] | None = None,
        on_probe_completed: Callable[[TaskLease, str, Path, dict], None] | None = None,
        include_probe_tool: bool = False,
    ) -> None:
        if not isinstance(lease, TaskLease):
            raise LeaseViolationError("ExecutorToolGateway requires a host-minted TaskLease")
        lease.verify_integrity()

        if isinstance(beads_view, HostBeadsStore):
            raise BeadsPermissionError(
                "Model execution gateway must receive BeadsReadOnlyView, never writable HostBeadsStore"
            )
        if beads_view is not None and not isinstance(beads_view, BeadsReadOnlyView):
            raise TypeError("beads_view must be a BeadsReadOnlyView or None")

        self._lease = lease
        self._expected_lease_spec = copy.deepcopy(lease.to_spec_dict())
        self._beads_view = beads_view
        self._assets: dict[str, Path] = {}
        for name, raw_p in (assets or {}).items():
            p = Path(raw_p)
            if p.is_symlink():
                raise LeaseViolationError(f"Mounted asset {name!r} cannot be a symlink: {p}")
            self._assets[name] = p.resolve()

        if plan is not None:
            self._plan: Mapping[str, object] = copy.deepcopy(dict(plan))
        else:
            self._plan = read_json(lease.run_root / "plan.locked.json")

        self._max_read_lines = max_read_lines
        self._max_read_chars = max_read_chars
        self._max_input_text_bytes = max_input_text_bytes
        self._container_runner = container_runner
        self._test_timeout_seconds = test_timeout_seconds
        self._post_stage_validator = post_stage_validator
        self._frozen_stage_manifest = copy.deepcopy(dict(frozen_stage_manifest)) if frozen_stage_manifest is not None else None
        # Lock contract: on_staging_mutated runs INSIDE dispatch()'s _serial_lock (must not re-lock);
        # on_check_completed and on_probe_completed run OUTSIDE _serial_lock.
        self._on_staging_mutated = on_staging_mutated
        self._on_check_completed = on_check_completed
        self._on_probe_completed = on_probe_completed
        self._include_probe_tool = bool(include_probe_tool)
        self.last_mutation_detail: dict | None = None

    @property
    def lease(self) -> TaskLease:
        return self._lease

    @property
    def beads_view(self) -> BeadsReadOnlyView | None:
        return self._beads_view

    def tool_schemas(self) -> list[dict]:
        return mvp_tool_schemas(
            match_window_lines=self._lease.match_window_lines,
            include_probe_tool=self._include_probe_tool,
        )

    def _get_frozen_stage_manifest(self) -> dict[str, dict]:
        if self._frozen_stage_manifest is not None:
            return {k: dict(v) for k, v in self._frozen_stage_manifest.items()}
        if self._beads_view is None:
            return {}
        try:
            task_doc = self._beads_view.get_task(self._lease.task_id)
        except KeyError:
            return {}
        deps = list(task_doc.get("depends_on") or [])
        if not deps:
            return {}
        from host_execution import resolve_frozen_stage_manifest

        return resolve_frozen_stage_manifest(self._lease.run_root, deps)

    def _verify_lease_untampered(self) -> None:
        self._lease.verify_integrity()
        if self._lease.to_spec_dict() != self._expected_lease_spec:
            raise LeaseViolationError("TaskLease state diverged from initial host specification")

    def dispatch(self, tool_name: str, arguments: dict | None = None, *, role: str = "executor") -> dict:
        """Validate model role/tool guardrails and execute one of the 5 MVP tools."""
        self._verify_lease_untampered()
        guard_model_tool_call(role, tool_name, arguments)

        allowed = set(MVP_TOOL_NAMES)
        if self._include_probe_tool:
            allowed.add("probe_input_schema")
        if tool_name not in allowed:
            raise LeaseViolationError(
                f"Tool {tool_name!r} is not available in MVP executor; allowed tools: {sorted(allowed)}"
            )
        if arguments is None:
            args: dict = {}
        elif isinstance(arguments, dict):
            args = arguments
        else:
            raise ValueError("Tool arguments must be a JSON object")

        if tool_name == "read_file":
            return self._tool_read_file(args)
        if tool_name == "probe_input_schema":
            return self._tool_probe_input_schema(args)
        if tool_name == "search_code":
            return self._tool_search_code(args)
        if tool_name in {"stage_write_file", "stage_edit_blocks"}:
            from stage_review import _serial_lock

            with _serial_lock(self._lease.run_root):
                if tool_name == "stage_write_file":
                    return self._tool_stage_write_file(args)
                return self._tool_stage_edit_blocks(args)
        if tool_name == "stage_run_check":
            return self._tool_stage_run_check(args)
        return self._tool_submit_stage_patch(args)

    def _resolve_authorized_input_file(self, raw_path: str) -> tuple[str, Path]:
        canonical_in, asset_name, rel, _ = normalize_inputs_path(raw_path, allow_dir_prefix=False)
        if not self._lease.is_input_readable(canonical_in):
            raise LeaseViolationError(f"Path {canonical_in!r} is outside task Read Set")
        if asset_name not in self._assets:
            raise LeaseViolationError(f"Unknown or unmounted input asset: {asset_name!r}")
        _check_plan_data_access_file(self._plan, asset_name, rel)

        asset_root = self._assets[asset_name]
        if not rel:
            if asset_root.is_dir():
                raise ValueError(f"Input asset {canonical_in!r} is a directory; specify a file subpath")
            _assert_no_symlink_chain(asset_root.parent, asset_root)
            return canonical_in, asset_root
        if asset_root.is_file():
            raise ValueError(f"Asset {asset_name!r} is a single file; unexpected subpath {rel!r}")
        target = asset_root / rel
        _assert_no_symlink_chain(asset_root, target)
        return canonical_in, target

    def _resolve_authorized_candidate_read(self, raw_path: str) -> tuple[str, Path]:
        norm_p, _ = normalize_candidate_path(raw_path, allow_dir_prefix=False)
        if not self._lease.is_candidate_readable(norm_p):
            raise LeaseViolationError(f"Path {norm_p!r} is outside task Read Set")
        target = self._lease.staging_dir / norm_p
        _assert_no_symlink_chain(self._lease.staging_dir, target)
        return norm_p, target

    def _tool_read_file(self, args: dict) -> dict:
        allowed_keys = {"path", "start_line", "end_line"}
        extra = sorted(set(args.keys()) - allowed_keys)
        if extra or "path" not in args:
            raise ValueError(f"read_file requires 'path' and optional start_line/end_line; extra={extra}")

        raw_path = args["path"]
        start_line = args.get("start_line", 1)
        if type(start_line) is not int or start_line < 1:
            raise ValueError("start_line must be an integer >= 1")
        end_line = args.get("end_line", start_line + self._max_read_lines - 1)
        if type(end_line) is not int or not (start_line <= end_line <= start_line + self._max_read_lines - 1):
            raise ValueError(
                f"Supply an inclusive 1-based range of at most {self._max_read_lines} lines"
            )

        if is_inputs_path(raw_path):
            norm_label, target = self._resolve_authorized_input_file(raw_path)
            max_bytes = self._max_input_text_bytes
            source_space = "inputs"
        elif is_stage_output_path(raw_path):
            from host_execution import resolve_frozen_stage_file

            _, dep_id, rel_stage, _ = normalize_stage_output_path(raw_path, allow_dir_prefix=False)
            manifest = self._get_frozen_stage_manifest()
            norm_label, target, _ = resolve_frozen_stage_file(
                manifest, dep_id=dep_id, rel_path=rel_stage, view="worker"
            )
            max_bytes = self._max_input_text_bytes
            source_space = "stage_output"
        else:
            norm_label, target = self._resolve_authorized_candidate_read(raw_path)
            max_bytes = max(self._lease.max_write_bytes, self._max_input_text_bytes)
            source_space = "staging"

        full_text = _read_verified_plain_text_file(target, max_bytes=max_bytes, label=norm_label)
        all_lines = full_text.splitlines(keepends=True)
        total_lines = len(all_lines)
        selected = all_lines[start_line - 1:end_line]
        raw_block = "".join(selected)
        if raw_block.endswith("\r\n"):
            raw_block = raw_block[:-2]
        elif raw_block.endswith(("\n", "\r")):
            raw_block = raw_block[:-1]
        truncated = len(raw_block) > self._max_read_chars
        shown_end = start_line + len(selected) - 1 if selected else start_line - 1

        return {
            "path": norm_label,
            "source": source_space,
            "file_hash": sha256_file(target),
            "total_lines": total_lines,
            "start_line": start_line,
            "end_line": shown_end,
            "text": raw_block[:self._max_read_chars],
            "truncated": truncated,
        }

    def _tool_probe_input_schema(self, args: dict) -> dict:
        if not self._include_probe_tool:
            raise LeaseViolationError("probe_input_schema is not enabled for this session")
        if set(args.keys()) != {"path"}:
            extra = sorted(set(args.keys()) - {"path"})
            raise ValueError(f"probe_input_schema requires only 'path'; extra={extra}")
        raw_path = args["path"]
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a nonempty string")

        if is_inputs_path(raw_path):
            norm_label, target = self._resolve_authorized_input_file(raw_path)
            source_space = "inputs"
        elif is_stage_output_path(raw_path):
            from host_execution import resolve_frozen_stage_file

            _, dep_id, rel_stage, _ = normalize_stage_output_path(raw_path, allow_dir_prefix=False)
            if not rel_stage or Path(rel_stage).name == "guards.json":
                raise LeaseViolationError("Protected guards.json cannot be probed")
            manifest = self._get_frozen_stage_manifest()
            view_mode = "sandbox" if Path(rel_stage).suffix.lower() == ".npz" else "worker"
            norm_label, target, _ = resolve_frozen_stage_file(
                manifest, dep_id=dep_id, rel_path=rel_stage, view=view_mode
            )
            source_space = "stage_output"
        else:
            raise LeaseViolationError(
                "probe_input_schema only inspects authorized /inputs/<asset>/ or /stages/<dep_id>/ artifacts; "
                "use read_file for staged code files"
            )

        if not target.is_file():
            raise FileNotFoundError(f"Artifact not found: {norm_label}")

        import csv
        from repo_contract import value_pattern

        suffix = target.suffix.lower()
        file_bytes = target.stat().st_size
        out: dict = {
            "path": norm_label,
            "source": source_space,
            "bytes": file_bytes,
            "file_hash": sha256_file(target),
        }

        if suffix == ".npz":
            import numpy as np

            arrays_meta: dict[str, dict] = {}
            with np.load(target, allow_pickle=False) as archive:
                for key in sorted(archive.files)[:32]:
                    try:
                        arr = archive[key]
                        arrays_meta[str(key)] = {
                            "shape": [int(x) for x in arr.shape],
                            "dtype": str(arr.dtype),
                        }
                    except ValueError as exc:
                        arrays_meta[str(key)] = {"error": str(exc)[:120]}
                out["total_keys"] = len(archive.files)
            out["kind"] = "npz"
            out["arrays"] = arrays_meta
        elif suffix in {".csv", ".tsv"}:
            delim = "\t" if suffix == ".tsv" else ","
            columns: list[str] = []
            col_patterns: dict[str, list[str]] = {}
            n_rows = 0
            with target.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                reader = csv.DictReader(handle, delimiter=delim)
                columns = list(reader.fieldnames or [])
                seen: dict[str, set[str]] = {c: set() for c in columns[:24]}
                for row in reader:
                    n_rows += 1
                    for c in columns[:24]:
                        if len(seen[c]) < 5:
                            seen[c].add(value_pattern(str(row.get(c) or ""))[:48])
                    if n_rows >= 50_000:
                        break
                col_patterns = {c: sorted(seen[c]) for c in columns[:24]}
            out["kind"] = suffix.lstrip(".")
            out["columns"] = columns[:32]
            out["rows_scanned"] = n_rows
            out["column_patterns"] = col_patterns
        elif suffix == ".json":
            if file_bytes > self._max_input_text_bytes:
                raise ValueError(f"JSON file too large to probe ({file_bytes} bytes)")
            doc = json.loads(target.read_text(encoding="utf-8"))
            out["kind"] = "json"
            out["top_type"] = type(doc).__name__
            if isinstance(doc, dict):
                schema: dict[str, dict] = {}
                for k in list(doc.keys())[:32]:
                    v = doc[k]
                    entry: dict = {"type": type(v).__name__}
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
            if out["kind"] == "text" and file_bytes <= self._max_input_text_bytes:
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                out["total_lines"] = len(lines)
                out["head_preview"] = "\n".join(lines[:5])[:400]

        serialized = json.dumps(out, ensure_ascii=False)
        if len(serialized) > 4096:
            out.pop("column_patterns", None)
            out.pop("head_preview", None)
            if isinstance(out.get("schema"), dict):
                out["schema"] = {k: out["schema"][k] for k in list(out["schema"].keys())[:16]}
            if isinstance(out.get("arrays"), dict):
                out["arrays"] = {k: out["arrays"][k] for k in list(out["arrays"].keys())[:16]}
            out["truncated"] = True
        if self._on_probe_completed is not None:
            self._on_probe_completed(self._lease, norm_label, target, copy.deepcopy(out))
        return out

    def _tool_search_code(self, args: dict) -> dict:
        allowed_keys = {"query", "path", "max_results"}
        extra = sorted(set(args.keys()) - allowed_keys)
        if extra or "query" not in args:
            raise ValueError(f"search_code requires 'query' and optional path/max_results; extra={extra}")

        query = args["query"]
        if not isinstance(query, str) or not query or "\x00" in query:
            raise ValueError("query must be a nonempty plain-text string")

        max_results = args.get("max_results", DEFAULT_MAX_SEARCH_RESULTS)
        if type(max_results) is not int or not (1 <= max_results <= MAX_SEARCH_RESULTS_CAP):
            raise ValueError(f"max_results must be an integer in [1, {MAX_SEARCH_RESULTS_CAP}]")

        scope_arg = args.get("path")
        candidates_to_scan: list[tuple[str, Path, int]] = []

        if scope_arg is not None and is_inputs_path(scope_arg):
            canonical_in, asset_name, rel, is_pref = normalize_inputs_path(scope_arg, allow_dir_prefix=True)
            if asset_name not in self._assets:
                raise LeaseViolationError(f"Unknown or unmounted input asset: {asset_name!r}")
            asset_root = self._assets[asset_name]
            if not is_pref:
                _, target = self._resolve_authorized_input_file(scope_arg)
                candidates_to_scan.append((canonical_in, target, self._max_input_text_bytes))
            else:
                prefix_no_slash = canonical_in.rstrip("/")
                has_any_grant = (
                    self._lease.is_input_readable(canonical_in)
                    or any(f.startswith(prefix_no_slash + "/") for f in self._lease.input_read_files)
                    or any(p.startswith(prefix_no_slash + "/") for p in self._lease.input_read_prefixes)
                )
                if not has_any_grant:
                    raise LeaseViolationError(f"Search scope {canonical_in!r} is outside task Read Set")
                scan_base = (asset_root / rel) if rel else asset_root
                _assert_no_symlink_chain(asset_root, scan_base)
                if scan_base.is_dir():
                    for p in sorted(scan_base.rglob("*")):
                        if p.is_symlink() or not p.is_file():
                            continue
                        sub_rel = p.relative_to(asset_root).as_posix()
                        if any(_is_forbidden_segment(seg) for seg in sub_rel.split("/")):
                            continue
                        can_file = f"inputs/{asset_name}/{sub_rel}"
                        if not self._lease.is_input_readable(can_file):
                            continue
                        if _has_binary_extension(can_file):
                            continue
                        try:
                            _check_plan_data_access_file(self._plan, asset_name, sub_rel)
                        except LeaseViolationError:
                            continue
                        candidates_to_scan.append((can_file, p, self._max_input_text_bytes))
        elif scope_arg is not None and is_stage_output_path(scope_arg):
            from host_execution import resolve_frozen_stage_file

            _, dep_id, rel_stage, is_pref = normalize_stage_output_path(scope_arg, allow_dir_prefix=True)
            manifest = self._get_frozen_stage_manifest()
            if dep_id not in manifest:
                raise LeaseViolationError(
                    f"Search scope /stages/{dep_id}/ is outside authorized frozen upstream dependencies"
                )
            entry = manifest[dep_id]
            dep_out = Path(entry["out_dir"])
            expected_artifacts = dict(entry.get("out_artifacts") or {})
            if file_map(dep_out) != expected_artifacts:
                raise LeaseViolationError(
                    f"Frozen stage output directory for {dep_id!r} diverged from verified manifest"
                )
            if not is_pref and rel_stage:
                norm_label, target, _ = resolve_frozen_stage_file(
                    manifest, dep_id=dep_id, rel_path=rel_stage, view="worker"
                )
                candidates_to_scan.append((norm_label, target, self._max_input_text_bytes))
            else:
                sub_prefix = rel_stage.rstrip("/") + "/" if rel_stage else ""
                for art_rel in sorted(expected_artifacts):
                    if Path(art_rel).name == "guards.json" or _has_binary_extension(art_rel):
                        continue
                    if sub_prefix and art_rel != rel_stage and not art_rel.startswith(sub_prefix):
                        continue
                    norm_label, target, _ = resolve_frozen_stage_file(
                        manifest, dep_id=dep_id, rel_path=art_rel, view="worker"
                    )
                    candidates_to_scan.append((norm_label, target, self._max_input_text_bytes))
        else:
            filter_prefix: str | None = None
            if scope_arg is not None:
                norm_scope, is_pref = normalize_candidate_path(scope_arg, allow_dir_prefix=True)
                if not is_pref:
                    norm_label, target = self._resolve_authorized_candidate_read(norm_scope)
                    if target.exists():
                        candidates_to_scan.append((norm_label, target, self._max_input_text_bytes))
                    filter_prefix = "__SINGLE_FILE_HANDLED__"
                else:
                    has_any_grant = (
                        self._lease.is_candidate_readable(norm_scope)
                        or any(f.startswith(norm_scope) for f in self._lease.read_files)
                        or any(p.startswith(norm_scope) for p in self._lease.read_prefixes)
                    )
                    if not has_any_grant:
                        raise LeaseViolationError(f"Search scope {norm_scope!r} is outside task Read Set")
                    filter_prefix = norm_scope

            if filter_prefix != "__SINGLE_FILE_HANDLED__":
                for path in sorted(self._lease.staging_dir.rglob("*")):
                    if path.is_symlink():
                        raise LeaseViolationError(f"Unexpected symlink in staging_dir: {path.name}")
                    if not path.is_file():
                        continue
                    rel = path.relative_to(self._lease.staging_dir).as_posix()
                    if filter_prefix is not None and not rel.startswith(filter_prefix):
                        continue
                    if not self._lease.is_candidate_readable(rel) or _has_binary_extension(rel):
                        continue
                    candidates_to_scan.append((rel, path, self._max_input_text_bytes))

        matches: list[dict] = []
        truncated = False
        for rel_label, file_path, byte_cap in candidates_to_scan:
            try:
                text = _read_verified_plain_text_file(file_path, max_bytes=byte_cap, label=rel_label)
            except ValueError:
                continue
            f_hash = sha256_file(file_path)
            for line_no, raw_line in enumerate(text.splitlines(), start=1):
                if query in raw_line:
                    if len(matches) >= max_results:
                        truncated = True
                        break
                    matches.append({
                        "path": rel_label,
                        "line": line_no,
                        "text": raw_line[:240],
                        "file_hash": f_hash,
                    })
            if truncated:
                break

        return {"query": query, "matches": matches, "truncated": truncated}

    def _tool_stage_write_file(self, args: dict) -> dict:
        _check_lease_not_stale(self._lease)
        # Strict argument check: block model attempts to self-declare `is_new` or `allow_overwrite`.
        forbidden_self_decl = {"is_new", "create", "overwrite", "allow_overwrite", "write_set"} & set(args.keys())
        if forbidden_self_decl:
            raise LeaseViolationError(
                f"Model cannot self-declare creation/overwrite authority ({sorted(forbidden_self_decl)}); "
                "host determines new-vs-existing strictly from base_tree"
            )
        if set(args.keys()) != {"path", "content"}:
            extra = sorted(set(args.keys()) - {"path", "content"})
            missing = sorted({"path", "content"} - set(args.keys()))
            raise ValueError(f"stage_write_file invalid keys (extra={extra}, missing={missing})")

        norm_path, _ = normalize_candidate_path(args["path"], allow_dir_prefix=False)
        if norm_path not in self._lease.write_set:
            raise LeaseViolationError(f"Path {norm_path!r} is outside task Write Set")
        _reject_frozen_mutation(self._lease.run_root, norm_path)
        if _has_binary_extension(norm_path):
            raise ValueError(f"Binary file extension is forbidden in MVP staging: {norm_path!r}")

        encoded = _validate_plain_text_content(args["content"], label=norm_path)
        if len(encoded) > self._lease.max_write_bytes:
            raise ValueError(
                f"Content size ({len(encoded)} bytes) exceeds single-write cap "
                f"({self._lease.max_write_bytes} bytes); split into smaller modules"
            )

        target = self._lease.staging_dir / norm_path
        _assert_no_symlink_chain(self._lease.staging_dir, target)
        if target.exists() and target.is_dir():
            raise ValueError(f"Cannot overwrite directory with file: {norm_path!r}")

        in_base_tree = norm_path in self._lease.base_file_map
        if in_base_tree and norm_path not in self._lease.allow_overwrite:
            raise LeaseViolationError(
                f"Upstream file {norm_path!r} already exists in base_tree; whole-file overwrite is "
                "forbidden unless host lease sets allow_overwrite (use stage_edit_blocks instead)"
            )

        _atomic_write_staged_text(target, args["content"])
        self.last_mutation_detail = _build_mutation_detail(norm_path, args["content"])
        if self._on_staging_mutated is not None:
            self._on_staging_mutated(self._lease, norm_path)
        return {
            "path": norm_path,
            "created_in_lease": not in_base_tree,
            "bytes_written": len(encoded),
            "staged_file_hash": sha256_file(target),
        }

    def _tool_stage_edit_blocks(self, args: dict) -> dict:
        _check_lease_not_stale(self._lease)
        if "expected_range_hash" in args:
            raise ValueError("stage_edit_blocks does not use expected_range_hash; pass base_file_hash")
        if set(args.keys()) != {"path", "base_file_hash", "edits"}:
            extra = sorted(set(args.keys()) - {"path", "base_file_hash", "edits"})
            missing = sorted({"path", "base_file_hash", "edits"} - set(args.keys()))
            raise ValueError(f"stage_edit_blocks invalid keys (extra={extra}, missing={missing})")

        norm_path, _ = normalize_candidate_path(args["path"], allow_dir_prefix=False)
        if norm_path not in self._lease.write_set:
            raise LeaseViolationError(f"Path {norm_path!r} is outside task Write Set")
        _reject_frozen_mutation(self._lease.run_root, norm_path)
        if _has_binary_extension(norm_path):
            raise ValueError(f"Binary file extension is forbidden in MVP staging: {norm_path!r}")

        base_file_hash = args["base_file_hash"]
        if not isinstance(base_file_hash, str) or not base_file_hash.strip():
            raise ValueError("base_file_hash must be a nonempty SHA256 hex string")

        edits = args["edits"]
        if not isinstance(edits, list) or not edits:
            raise ValueError("edits must be a nonempty list of edit blocks")

        target = self._lease.staging_dir / norm_path
        _assert_no_symlink_chain(self._lease.staging_dir, target)
        if not target.is_file():
            raise FileNotFoundError(
                f"Staged file {norm_path!r} does not exist; use stage_write_file to create new files"
            )

        current_hash = sha256_file(target)
        if base_file_hash != current_hash:
            raise StaleBaseHashError(
                f"base_file_hash mismatch for {norm_path!r}: expected {current_hash}, got {base_file_hash}"
            )

        file_text = _read_verified_plain_text_file(
            target,
            max_bytes=max(self._lease.max_write_bytes, self._max_input_text_bytes),
            label=norm_path,
        )
        line_spans = _index_file_lines(file_text)

        resolved: list[dict] = []
        total_new_bytes = 0
        for idx, edit in enumerate(edits):
            item = _resolve_single_edit_block(
                file_text,
                line_spans,
                edit,
                window=self._lease.match_window_lines,
                index=idx,
            )
            total_new_bytes += len(item["new_text"].encode("utf-8"))
            resolved.append(item)

        if total_new_bytes > self._lease.max_write_bytes:
            raise ValueError(
                f"Batch new_text payload ({total_new_bytes} bytes) exceeds cap ({self._lease.max_write_bytes} bytes)"
            )

        # Verify non-overlapping resolved line intervals AND character spans on the same base snapshot.
        ordered_asc = sorted(resolved, key=lambda r: (r["matched_start"], r["matched_end"], r["index"]))
        for prev, cur in itertools.pairwise(ordered_asc):
            if cur["matched_start"] <= prev["matched_end"] or cur["char_start"] < prev["char_end"]:
                raise ValueError(
                    f"Overlapping edit blocks on {norm_path!r}: edits[{prev['index']}] "
                    f"(lines {prev['matched_start']}-{prev['matched_end']}) overlaps edits[{cur['index']}] "
                    f"(lines {cur['matched_start']}-{cur['matched_end']})"
                )

        # Apply strictly bottom-up in a single pass against `file_text`.
        updated_text = file_text
        for item in reversed(ordered_asc):
            updated_text = (
                updated_text[:item["char_start"]]
                + item["new_text"]
                + updated_text[item["char_end"]:]
            )

        updated_bytes = _validate_plain_text_content(updated_text, label=norm_path)
        if len(updated_bytes) > self._lease.max_write_bytes:
            raise ValueError(
                f"Updated file {norm_path!r} ({len(updated_bytes)} bytes) exceeds module cap "
                f"({self._lease.max_write_bytes} bytes); split into smaller modules"
            )

        updated_ranges: list[tuple[int, int]] = []
        line_delta = 0
        for item in ordered_asc:
            old_seg_lines = max(1, item["matched_end"] - item["matched_start"] + 1)
            new_seg_lines = max(1, len(item["new_text"].splitlines()))
            new_start = max(1, item["matched_start"] + line_delta)
            new_end = max(new_start, new_start + new_seg_lines - 1)
            updated_ranges.append((new_start, new_end))
            line_delta += new_seg_lines - old_seg_lines

        _atomic_write_staged_text(target, updated_text)
        self.last_mutation_detail = _build_mutation_detail(norm_path, updated_text, updated_ranges)
        if self._on_staging_mutated is not None:
            self._on_staging_mutated(self._lease, norm_path)
        return {
            "path": norm_path,
            "edits_applied": len(resolved),
            "staged_file_hash": sha256_file(target),
        }

    def _fail_patch_submission(self, error_code: str, detail: str, *, stage_status: str = "REJECTED") -> dict:
        summary = _truncate_failure_summary(
            f"[{error_code}] {detail}",
            max_chars=self._lease.max_failure_summary_chars,
        )
        return {
            "ok": False,
            "stage_status": stage_status,
            "promoted": False,
            "frozen": False,
            "error_code": error_code,
            "failure_summary": summary,
        }

    def _resolve_task_validation_meta(self) -> tuple[list[str] | None, list[str] | None, bool]:
        task_checks: list[str] | None = None
        task_primary_claims: list[str] | None = None
        is_loader_only = False
        if self._beads_view is not None:
            try:
                t_info = self._beads_view.get_task(self._lease.task_id)
                t_meta = t_info.get("metadata") or {}
                if "checks" in t_meta:
                    task_checks = list(t_meta.get("checks") or [])
                raw_prim = t_meta["primary_claims"] if "primary_claims" in t_meta else t_meta.get("claims", [])
                task_primary_claims = list(raw_prim or [])
                is_loader_only = len(task_primary_claims) == 0 and bool(task_checks)
            except KeyError:
                pass
        return task_checks, task_primary_claims, is_loader_only

    def _prepare_staged_diff_payload(
        self, *, fail_stage_status: str = "REJECTED"
    ) -> tuple[dict | None, dict | None]:
        try:
            _check_lease_not_stale(self._lease)
        except LeaseViolationError as exc:
            return self._fail_patch_submission("STALE_LEASE", str(exc), stage_status=fail_stage_status), None

        try:
            _, live_contract_hash = compute_locked_contract_hashes(self._lease.run_root)
            if live_contract_hash != self._lease.contract_hash:
                return self._fail_patch_submission(
                    "CONTRACT_DRIFT",
                    f"Locked contract hash changed ({self._lease.contract_hash[:16]} -> {live_contract_hash[:16]})",
                    stage_status=fail_stage_status,
                ), None
            live_cand_map = file_map(self._lease.candidate_dir)
            if (
                live_cand_map != dict(self._lease.base_file_map)
                or canonical_sha256(live_cand_map) != self._lease.base_tree_hash
            ):
                return self._fail_patch_submission(
                    "BASE_TREE_DRIFT",
                    "Stable candidate/ directory changed since lease creation; rebase/new lease required",
                    stage_status=fail_stage_status,
                ), None
            staged_map = file_map(self._lease.staging_dir)
        except (LeaseViolationError, ValueError, OSError) as exc:
            return self._fail_patch_submission("STAGING_INTEGRITY_ERROR", str(exc), stage_status=fail_stage_status), None

        base_keys = set(self._lease.base_file_map.keys())
        staged_keys = set(staged_map.keys())
        deleted = sorted(base_keys - staged_keys)
        added = sorted(staged_keys - base_keys)
        if deleted:
            base_hashes_deleted = {self._lease.base_file_map[d]: d for d in deleted}
            renamed = [
                f"{base_hashes_deleted[staged_map[a]]} -> {a}"
                for a in added
                if staged_map[a] in base_hashes_deleted
            ]
            if renamed:
                return self._fail_patch_submission(
                    "UNAUTHORIZED_RENAME",
                    f"Unauthorized file rename(s) in staging: {renamed}",
                    stage_status=fail_stage_status,
                ), None
            return self._fail_patch_submission(
                "UNAUTHORIZED_DELETION",
                f"Unauthorized deletion of base_tree file(s): {deleted}",
                stage_status=fail_stage_status,
            ), None

        modified = sorted(
            p for p in (base_keys & staged_keys)
            if staged_map[p] != self._lease.base_file_map[p]
        )
        touched = sorted(set(added) | set(modified))
        if not touched:
            return self._fail_patch_submission(
                "EMPTY_PATCH",
                "No staged additions or modifications found relative to base_tree",
                stage_status=fail_stage_status,
            ), None

        outside_write_set = sorted(set(touched) - set(self._lease.write_set))
        if outside_write_set:
            return self._fail_patch_submission(
                "WRITE_SET_VIOLATION",
                f"Staged modifications outside lease Write Set: {outside_write_set}",
                stage_status=fail_stage_status,
            ), None

        from stage_review import FreezeViolation

        try:
            for rel_p in touched:
                _reject_frozen_mutation(self._lease.run_root, rel_p)
        except FreezeViolation as exc:
            return self._fail_patch_submission("FROZEN_PATH", str(exc), stage_status=fail_stage_status), None

        diff_chunks: list[str] = []
        for rel_p in touched:
            try:
                normalize_candidate_path(rel_p, allow_dir_prefix=False)
                staged_file = self._lease.staging_dir / rel_p
                _assert_no_symlink_chain(self._lease.staging_dir, staged_file)
                if _has_binary_extension(rel_p):
                    raise ValueError(f"Binary file extension is forbidden: {rel_p}")
                new_text = _read_verified_plain_text_file(
                    staged_file,
                    max_bytes=self._lease.max_write_bytes,
                    label=rel_p,
                )
            except (LeaseViolationError, ValueError, OSError) as exc:
                return self._fail_patch_submission("TEXT_OR_SIZE_VIOLATION", str(exc), stage_status=fail_stage_status), None

            if rel_p in self._lease.base_file_map:
                base_file = self._lease.candidate_dir / rel_p
                old_raw = base_file.read_text(encoding="utf-8")
                old_lines = [
                    ln if ln.endswith("\n") else ln + "\n"
                    for ln in old_raw.splitlines(keepends=True)
                ]
                fromfile = f"a/{rel_p}"
            else:
                old_lines = []
                fromfile = "/dev/null"
            new_lines = [
                ln if ln.endswith("\n") else ln + "\n"
                for ln in new_text.splitlines(keepends=True)
            ]
            udiff = "".join(
                difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=f"b/{rel_p}")
            )
            diff_chunks.append(udiff)

        full_diff = "\n".join(chunk.rstrip("\n") for chunk in diff_chunks if chunk).rstrip("\n") + "\n"
        return None, {
            "staged_map": staged_map,
            "staged_tree_hash": canonical_sha256(staged_map),
            "added": added,
            "modified": modified,
            "touched": touched,
            "full_diff": full_diff,
            "diff_sha256": sha256_text(full_diff),
        }

    def _finish_check_result(self, res: dict) -> dict:
        if self._on_check_completed is not None:
            self._on_check_completed(self._lease, res)
        return res

    def _tool_stage_run_check(self, args: dict) -> dict:
        if args:
            raise ValueError(f"stage_run_check takes no arguments; received {sorted(args.keys())}")
        err_res, payload = self._prepare_staged_diff_payload(fail_stage_status="CHECK_FAILED")
        if err_res is not None:
            return self._finish_check_result(err_res)
        assert payload is not None
        staged_tree_hash = payload["staged_tree_hash"]
        diff_sha256 = payload["diff_sha256"]
        task_checks, task_primary_claims, is_loader_only = self._resolve_task_validation_meta()
        check_report_name = f"{self._lease.lease_id}.check_report.json"

        try:
            t04b_res = validate_and_test_staged_tree(
                run_root=self._lease.run_root,
                staging_dir=self._lease.staging_dir,
                candidate_dir=self._lease.candidate_dir,
                lease_id=self._lease.lease_id,
                task_id=self._lease.task_id,
                base_tree_hash=self._lease.base_tree_hash,
                staged_tree_hash=staged_tree_hash,
                diff_sha256=diff_sha256,
                contract_hash=self._lease.contract_hash,
                contract_hashes=self._lease.contract_hashes,
                plan=dict(self._plan),
                assets=self._assets,
                task_checks=task_checks,
                task_primary_claims=task_primary_claims,
                is_prerequisite_loader_only=is_loader_only,
                container_runner=self._container_runner,
                timeout_seconds=self._test_timeout_seconds,
                write_report=True,
                report_filename=check_report_name,
                task_owned_files=sorted(self._lease.write_set),
            )
        except GuardValidationError as exc:
            return self._finish_check_result(
                self._fail_patch_submission(exc.error_code, str(exc), stage_status="CHECK_FAILED")
            )
        except (ValueError, OSError, RuntimeError) as exc:
            return self._finish_check_result(
                self._fail_patch_submission("VALIDATION_OR_TEST_ERROR", str(exc), stage_status="CHECK_FAILED")
            )

        ok_res = {
            "ok": True,
            "stage_status": "CHECK_PASSED",
            "promoted": False,
            "frozen": False,
            "staged_tree_hash": staged_tree_hash,
            "diff_sha256": diff_sha256,
            "check_report_sha256": t04b_res["test_report_sha256"],
            "check_report_artifact": check_report_name,
            "out_dir": t04b_res["out_dir"].relative_to(self._lease.run_root).as_posix(),
            "out_artifacts": sorted((t04b_res.get("out_artifacts") or {}).keys()),
            "ready_for_full": t04b_res["ready_for_full"],
            "log": t04b_res.get("log"),
            "tail": t04b_res.get("tail", ""),
        }
        return self._finish_check_result(ok_res)

    def _tool_submit_stage_patch(self, args: dict) -> dict:
        forbidden_diff_keys = {"diff", "patch", "unified_diff"} & set(args.keys())
        if forbidden_diff_keys:
            raise LeaseViolationError(
                f"Model-authored Unified Diff ({sorted(forbidden_diff_keys)}) is forbidden; "
                "host generates Unified Diff exclusively via difflib"
            )
        extra = sorted(set(args.keys()) - {"note"})
        if extra:
            raise ValueError(f"submit_stage_patch received unexpected arguments: {extra}")
        if "note" in args and not isinstance(args["note"], str):
            raise ValueError("note must be a string when provided")

        err_res, payload = self._prepare_staged_diff_payload(fail_stage_status="REJECTED")
        if err_res is not None:
            return err_res
        assert payload is not None
        staged_map = payload["staged_map"]
        staged_tree_hash = payload["staged_tree_hash"]
        added = payload["added"]
        modified = payload["modified"]
        touched = payload["touched"]
        full_diff = payload["full_diff"]
        diff_sha256 = payload["diff_sha256"]

        if self._post_stage_validator is not None:
            try:
                hook_result = self._post_stage_validator(self._lease, staged_map, full_diff)
            except Exception as exc:  # noqa: BLE001
                return self._fail_patch_submission("POST_STAGE_HOOK_FAILED", str(exc))
            if isinstance(hook_result, dict) and not hook_result.get("ok", False):
                return self._fail_patch_submission(
                    str(hook_result.get("error_code") or "POST_STAGE_REJECTED"),
                    str(hook_result.get("detail") or "Post-stage hook rejected patch"),
                )

        # P3: Reuse verified CHECKED check_report when host_state matches the exact staged tree and diff.
        host_state_path = self._lease.run_root / "execution" / "host_state.json"
        if host_state_path.is_file():
            try:
                from host_execution import _host_state_path, _load_or_migrate_host_state_unlocked
                from stage_review import _serial_lock

                with _serial_lock(self._lease.run_root):
                    if _host_state_path(self._lease.run_root).is_file():
                        hs, _ = _load_or_migrate_host_state_unlocked(self._lease.run_root)
                        cur_att = (hs.get("attempts") or {}).get(self._lease.task_id)
                        can_reuse = (
                            isinstance(cur_att, dict)
                            and cur_att.get("lease_id") == self._lease.lease_id
                            and cur_att.get("status") == "CHECKED"
                            and cur_att.get("checked_tree_hash") == staged_tree_hash
                            and cur_att.get("checked_diff_sha256") == diff_sha256
                            and bool(cur_att.get("checked_report_sha256"))
                        )
                        report_sha = str(cur_att.get("checked_report_sha256") or "") if can_reuse else ""
                    else:
                        can_reuse = False
                        report_sha = ""
                if can_reuse:
                    reused = self.submit_verified_checked_attempt(
                        expected_staged_tree_hash=staged_tree_hash,
                        expected_check_report_sha256=report_sha,
                        expected_diff_sha256=diff_sha256,
                        actor="host",
                    )
                    if reused.get("stage_status") == "VALIDATED_AWAITING_REVIEW":
                        return {**reused, "reused_checked_evidence": True}
                    if reused.get("error_code") in {"STALE_LEASE", "ATTEMPT_LEASE_SUPERSEDED"}:
                        return reused
            except (ValueError, OSError, LeaseViolationError):
                pass

        task_checks, task_primary_claims, is_loader_only = self._resolve_task_validation_meta()

        try:
            t04b_res = validate_and_test_staged_tree(
                run_root=self._lease.run_root,
                staging_dir=self._lease.staging_dir,
                candidate_dir=self._lease.candidate_dir,
                lease_id=self._lease.lease_id,
                task_id=self._lease.task_id,
                base_tree_hash=self._lease.base_tree_hash,
                staged_tree_hash=staged_tree_hash,
                diff_sha256=diff_sha256,
                contract_hash=self._lease.contract_hash,
                contract_hashes=self._lease.contract_hashes,
                plan=dict(self._plan),
                assets=self._assets,
                task_checks=task_checks,
                task_primary_claims=task_primary_claims,
                is_prerequisite_loader_only=is_loader_only,
                container_runner=self._container_runner,
                timeout_seconds=self._test_timeout_seconds,
                task_owned_files=sorted(self._lease.write_set),
            )
        except GuardValidationError as exc:
            return self._fail_patch_submission(exc.error_code, str(exc))
        except (ValueError, OSError, RuntimeError) as exc:
            return self._fail_patch_submission("VALIDATION_OR_TEST_ERROR", str(exc))

        leases_dir = self._lease.lease_record_path.parent
        diff_artifact = leases_dir / f"{self._lease.lease_id}.diff"
        submission_artifact = leases_dir / f"{self._lease.lease_id}.submission.json"
        submission_record = {
            "lease_id": self._lease.lease_id,
            "task_id": self._lease.task_id,
            "stage_status": "VALIDATED_AWAITING_REVIEW",
            "promoted": False,
            "frozen": False,
            "pending_gates": ["T04-C:review_and_promotion"],
            "base_tree_hash": self._lease.base_tree_hash,
            "staged_tree_hash": staged_tree_hash,
            "contract_hash": self._lease.contract_hash,
            "contract_slices_sha256": t04b_res["contract_slices_sha256"],
            "diff_sha256": diff_sha256,
            "diff_artifact": diff_artifact.name,
            "test_report_sha256": t04b_res["test_report_sha256"],
            "test_report_artifact": t04b_res["report_path"].name,
            "ready_for_full": t04b_res["ready_for_full"],
            "added_files": added,
            "modified_files": modified,
            "touched_file_hashes": {p: staged_map[p] for p in touched},
        }
        from host_execution import find_superseding_lease_unlocked
        from stage_review import _serial_lock

        with _serial_lock(self._lease.run_root):
            try:
                _check_lease_not_stale(self._lease)
            except LeaseViolationError as exc:
                return self._fail_patch_submission("STALE_LEASE", str(exc))
            superseding = find_superseding_lease_unlocked(
                self._lease.run_root, self._lease.task_id, self._lease.lease_id
            )
            if superseding is not None:
                return self._fail_patch_submission(
                    "ATTEMPT_LEASE_SUPERSEDED",
                    f"Active host_state attempt belongs to {superseding!r}, not {self._lease.lease_id!r}",
                )
            _atomic_write_staged_text(diff_artifact, full_diff)
            atomic_json(submission_artifact, submission_record)

        return {
            "ok": True,
            "stage_status": "VALIDATED_AWAITING_REVIEW",
            "promoted": False,
            "frozen": False,
            "pending_gates": ["T04-C:review_and_promotion"],
            "base_tree_hash": self._lease.base_tree_hash,
            "staged_tree_hash": staged_tree_hash,
            "contract_hash": self._lease.contract_hash,
            "contract_slices_sha256": t04b_res["contract_slices_sha256"],
            "diff_sha256": diff_sha256,
            "test_report_sha256": t04b_res["test_report_sha256"],
            "ready_for_full": t04b_res["ready_for_full"],
            "added_files": added,
            "modified_files": modified,
            "touched_file_hashes": {p: staged_map[p] for p in touched},
        }

    def submit_verified_checked_attempt(
        self,
        *,
        expected_staged_tree_hash: str,
        expected_check_report_sha256: str,
        expected_diff_sha256: str,
        actor: str = "host",
    ) -> dict:
        """Host-only zero-worker-turn submission reusing an exact verified `CHECKED` check report.

        Acquires `_serial_lock` across host_state verification, tree/report hash binding checks,
        and atomic submission evidence writes so concurrent edits/demotions cannot race past checks.
        """
        if not isinstance(actor, str) or actor.strip().lower() != "host":
            raise LeaseViolationError(f"Actor {actor!r} cannot invoke submit_verified_checked_attempt; host only")

        from host_execution import _load_or_migrate_host_state_unlocked
        from stage_review import _serial_lock

        leases_dir = self._lease.lease_record_path.parent
        check_report_path = leases_dir / f"{self._lease.lease_id}.check_report.json"
        diff_artifact = leases_dir / f"{self._lease.lease_id}.diff"
        test_report_artifact = leases_dir / f"{self._lease.lease_id}.test_report.json"
        submission_artifact = leases_dir / f"{self._lease.lease_id}.submission.json"

        with _serial_lock(self._lease.run_root):
            self._verify_lease_untampered()
            try:
                _check_lease_not_stale(self._lease)
            except LeaseViolationError as exc:
                return self._fail_patch_submission("STALE_LEASE", str(exc))

            # Re-read authoritative host_state under `_serial_lock` before checking tree/report bindings.
            try:
                host_state, _ = _load_or_migrate_host_state_unlocked(self._lease.run_root)
            except (ValueError, OSError) as exc:
                return self._fail_patch_submission("ATTEMPT_NOT_CHECKED", f"Failed to read host_state: {exc}")
            cur_att = (host_state.get("attempts") or {}).get(self._lease.task_id)
            if not isinstance(cur_att, dict) or cur_att.get("lease_id") != self._lease.lease_id:
                return self._fail_patch_submission(
                    "ATTEMPT_LEASE_SUPERSEDED",
                    f"Active host_state attempt for {self._lease.task_id!r} no longer matches lease {self._lease.lease_id!r}",
                )
            if cur_att.get("status") != "CHECKED":
                return self._fail_patch_submission(
                    "ATTEMPT_NOT_CHECKED",
                    f"Attempt for {self._lease.task_id!r} is {cur_att.get('status')!r}, not CHECKED",
                )
            if (
                cur_att.get("checked_tree_hash") != expected_staged_tree_hash
                or cur_att.get("checked_report_sha256") != expected_check_report_sha256
                or cur_att.get("checked_diff_sha256") != expected_diff_sha256
            ):
                return self._fail_patch_submission(
                    "CHECK_BINDING_MISMATCH",
                    "host_state CHECKED binding hashes diverged from requested submission",
                )

            err_res, payload = self._prepare_staged_diff_payload(fail_stage_status="REJECTED")
            if err_res is not None:
                return err_res
            assert payload is not None
            staged_map = payload["staged_map"]
            staged_tree_hash = payload["staged_tree_hash"]
            added = payload["added"]
            modified = payload["modified"]
            touched = payload["touched"]
            full_diff = payload["full_diff"]
            diff_sha256 = payload["diff_sha256"]

            if staged_tree_hash != expected_staged_tree_hash or diff_sha256 != expected_diff_sha256:
                return self._fail_patch_submission(
                    "CHECK_BINDING_MISMATCH",
                    "Staged tree or generated diff diverged from verified CHECKED attempt",
                )

            if not check_report_path.is_file() or check_report_path.is_symlink():
                return self._fail_patch_submission(
                    "CHECK_BINDING_MISMATCH",
                    f"Verified check report missing: {check_report_path.name}",
                )
            if sha256_file(check_report_path) != expected_check_report_sha256:
                return self._fail_patch_submission(
                    "CHECK_BINDING_MISMATCH",
                    "Check report sha256 mismatch against CHECKED attempt binding",
                )

            try:
                check_doc = read_json(check_report_path)
                if (
                    check_doc.get("lease_id") != self._lease.lease_id
                    or check_doc.get("task_id") != self._lease.task_id
                    or check_doc.get("base_tree_hash") != self._lease.base_tree_hash
                    or check_doc.get("staged_tree_hash") != expected_staged_tree_hash
                    or check_doc.get("diff_sha256") != expected_diff_sha256
                    or check_doc.get("contract_hash") != self._lease.contract_hash
                ):
                    return self._fail_patch_submission(
                        "CHECK_BINDING_MISMATCH",
                        "Check report metadata does not match active lease hashes",
                    )
                _, live_slices_hash = compute_task_contract_slices_hash(
                    self._lease.run_root, self._lease.task_id, self._lease.contract_hashes
                )
                if live_slices_hash != check_doc.get("contract_slices_sha256"):
                    return self._fail_patch_submission(
                        "CHECK_BINDING_MISMATCH",
                        "contract_slices_sha256 changed since last stage_run_check",
                    )
                execution = check_doc.get("execution") or {}
                out_dir = self._lease.run_root / str(execution.get("out_dir") or "")
                _assert_no_symlink_chain(self._lease.run_root, out_dir)
                live_out_map = file_map(out_dir)
                if (
                    live_out_map != execution.get("out_artifacts")
                    or canonical_sha256(live_out_map) != execution.get("out_tree_hash")
                ):
                    return self._fail_patch_submission(
                        "CHECK_BINDING_MISMATCH",
                        "Check output directory artifacts diverged from verified check report",
                    )
                check_report_text = check_report_path.read_text(encoding="utf-8")
            except (LeaseViolationError, ValueError, OSError) as exc:
                return self._fail_patch_submission("CHECK_BINDING_MISMATCH", str(exc))

            submission_record = {
                "lease_id": self._lease.lease_id,
                "task_id": self._lease.task_id,
                "stage_status": "VALIDATED_AWAITING_REVIEW",
                "promoted": False,
                "frozen": False,
                "pending_gates": ["T04-C:review_and_promotion"],
                "base_tree_hash": self._lease.base_tree_hash,
                "staged_tree_hash": staged_tree_hash,
                "contract_hash": self._lease.contract_hash,
                "contract_slices_sha256": check_doc["contract_slices_sha256"],
                "diff_sha256": diff_sha256,
                "diff_artifact": diff_artifact.name,
                "test_report_sha256": expected_check_report_sha256,
                "test_report_artifact": test_report_artifact.name,
                "ready_for_full": check_doc["ready_for_full"],
                "added_files": added,
                "modified_files": modified,
                "touched_file_hashes": {p: staged_map[p] for p in touched},
            }
            _atomic_write_staged_text(diff_artifact, full_diff)
            _atomic_write_staged_text(test_report_artifact, check_report_text)
            atomic_json(submission_artifact, submission_record)
            try:
                verify_submission_evidence_hashes(submission_artifact)
            except (ValueError, FileNotFoundError, OSError, LeaseViolationError) as exc:
                submission_artifact.unlink(missing_ok=True)
                return self._fail_patch_submission("CHECK_BINDING_MISMATCH", str(exc))

        return {
            "ok": True,
            "stage_status": "VALIDATED_AWAITING_REVIEW",
            "promoted": False,
            "frozen": False,
            "pending_gates": ["T04-C:review_and_promotion"],
            "base_tree_hash": self._lease.base_tree_hash,
            "staged_tree_hash": staged_tree_hash,
            "contract_hash": self._lease.contract_hash,
            "contract_slices_sha256": check_doc["contract_slices_sha256"],
            "diff_sha256": diff_sha256,
            "test_report_sha256": expected_check_report_sha256,
            "ready_for_full": check_doc["ready_for_full"],
            "added_files": added,
            "modified_files": modified,
            "touched_file_hashes": {p: staged_map[p] for p in touched},
        }


def prepare_scheduled_task_session(
    run_root: Path | str,
    *,
    beads_store: HostBeadsStore,
    task_id: str,
    objective: str,
    dynamic_instruction: str,
    read_set: Sequence[str] = (),
    allow_overwrite: Sequence[str] = (),
    slice_specs: Sequence[dict | tuple[str, str]] | None = None,
    assets: Mapping[str, Path | str] | None = None,
    max_write_bytes: int = DEFAULT_MAX_WRITE_BYTES,
    match_window_lines: int = DEFAULT_MATCH_WINDOW_LINES,
    container_runner: Callable[..., dict] | None = None,
    primitives_path: Path | str | None = None,
    spec_path: Path | str | None = None,
    resume_lease: TaskLease | None = None,
    frozen_stage_manifest: Mapping[str, Mapping[str, object]] | None = None,
    on_staging_mutated: Callable[[TaskLease, str], None] | None = None,
    on_check_completed: Callable[[TaskLease, dict], None] | None = None,
    on_probe_completed: Callable[[TaskLease, str, Path, dict], None] | None = None,
    include_probe_tool: bool = False,
) -> dict:
    """Host orchestration entry point wiring T03 (`beads_host` + `prompt_assembler`) to T04-A.

    - Verifies `task_id` is ready in Beads and transitions it to `in_progress` on the host
      (never exposes `HostBeadsStore` to the returned executor gateway; only `BeadsReadOnlyView`).
    - Mints (or resumes a verified non-stale) `TaskLease` from `task.metadata.owned_files` (`Write Set`) + `read_set`.
    - Assembles `[Stage Header + Verbatim Contract Slices + Tail Instruction]` using narrow
      selectors and returns `{lease, gateway, prompt, tools, beads_view}` without starting
      any container or reproduction run.
    """
    if not isinstance(beads_store, HostBeadsStore):
        raise LeaseViolationError("prepare_scheduled_task_session is a host-only coordinator")
    if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id.strip()):
        raise ValueError(f"Invalid task_id {task_id!r}")
    clean_task_id = task_id.strip()
    raw_root = Path(run_root)
    if raw_root.is_symlink():
        raise LeaseViolationError(f"Refusing symlink run_root: {raw_root}")
    resolved_root = raw_root.resolve()
    if beads_store.run_root != resolved_root:
        raise BeadsPermissionError("Host Beads store belongs to a different run_root")

    from stage_review import _pending_stale_transaction, _serial_lock

    with _serial_lock(resolved_root):
        if _pending_stale_transaction(resolved_root) is not None:
            raise LeaseViolationError("Cannot schedule a task while a host stale invalidation is pending")

        ro_view = beads_store.read_only_view()
        ready_ids = {t["id"] for t in ro_view.ready_tasks()}
        current = ro_view.get_task(clean_task_id)
        if current["status"] == "open":
            if clean_task_id not in ready_ids:
                raise ValueError(f"Task {clean_task_id!r} is not ready in Beads (unmet prerequisites)")
            beads_store.transition_task(clean_task_id, "in_progress", actor="host")
        elif current["status"] != "in_progress":
            raise ValueError(f"Task {clean_task_id!r} has status {current['status']!r}; cannot start session")

        meta = current.get("metadata") or {}
        owned_files = list(meta.get("owned_files") or [])
        raw_slices = list(slice_specs if slice_specs is not None else (meta.get("contract_slices") or []))
        effective_slices = [
            tuple(item)
            if isinstance(item, list) and len(item) == 2 and all(isinstance(x, str) for x in item)
            else item
            for item in raw_slices
        ]
        if not effective_slices:
            raise ValueError(f"Task {clean_task_id!r} requires at least one narrow contract slice specification")

        if resume_lease is not None:
            if not isinstance(resume_lease, TaskLease):
                raise LeaseViolationError("resume_lease must be a host-loaded TaskLease")
            if resume_lease.task_id != clean_task_id or resume_lease.run_root != resolved_root:
                raise LeaseViolationError("resume_lease does not match target task or run_root")
            _check_lease_not_stale(resume_lease)
            resume_lease.verify_integrity()
            lease = resume_lease
        else:
            lease = _create_task_lease_unlocked(
                resolved_root,
                clean_task_id=clean_task_id,
                write_set=owned_files,
                read_set=read_set,
                allow_overwrite=allow_overwrite,
                max_write_bytes=max_write_bytes,
                match_window_lines=match_window_lines,
            )
    gateway = ExecutorToolGateway(
        lease,
        assets=assets,
        beads_view=ro_view,
        container_runner=container_runner,
        frozen_stage_manifest=frozen_stage_manifest,
        on_staging_mutated=on_staging_mutated,
        on_check_completed=on_check_completed,
        on_probe_completed=on_probe_completed,
        include_probe_tool=include_probe_tool,
    )
    assembled = assemble_prompt(
        lease.run_root,
        stage="execute",
        task_id=task_id,
        objective=objective,
        slice_specs=effective_slices,
        dynamic_instruction=dynamic_instruction,
        primitives_path=primitives_path,
        spec_path=spec_path,
    )
    return {
        "lease": lease,
        "gateway": gateway,
        "prompt": assembled,
        "tools": gateway.tool_schemas(),
        "beads_view": ro_view,
    }
