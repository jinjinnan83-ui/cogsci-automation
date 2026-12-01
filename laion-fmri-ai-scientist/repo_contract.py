"""Automatic engineering contract detection and on-demand literal slicing (T02).

Builds and locks `repo_contract.locked.json` deterministically from host files and
mounted read-only assets, and extracts verbatim slices on demand from locked sources
(`repo_contract.locked.json`, `plan.locked.json`, `inputs.json`, read-only
`initial_code_plan.json`, and `prompts/laion_spec.md`) while recording slice
provenance into `prompt_manifest.json` without creating static slice files on disk.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_CONTRACT_FILENAME = "repo_contract.locked.json"
PROMPT_MANIFEST_FILENAME = "prompt_manifest.json"

FORBIDDEN_NAMES = {
    "LAION复现参考", "上下文备份.md", "LAION生成实验自动复现规范.md",
    "results", "output", "review_sets", "paper_gemini", "_buggy_v1", "presentation_assets",
    "nsd", "nsddata_betas", "nsd_preprocessed",
    "nsd_preprocessed_face_rois", "nsd_preprocessed_session_z",
}
MANIFEST_FILENAMES = {
    "bundle_manifest.json", "run_manifest.json", "package_manifest.json",
    "weights_manifest.json", "manifest.json", "scope.json",
}
KNOWN_EXTENSIONS = (
    ".nii.gz", ".jpg", ".jpeg", ".png", ".webp", ".npz", ".npy",
    ".h5", ".hdf5", ".csv", ".tsv", ".json", ".pt", ".pth", ".txt", ".md",
)

DEFAULT_MAX_ENUM_VALUES = 32
DEFAULT_MAX_PATTERNS = 16
DEFAULT_MAX_TABLE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_TABLES_PER_ASSET = 32
DEFAULT_MAX_MANIFEST_BYTES = 2 * 1024 * 1024
MAX_MANIFEST_LIST_ITEMS = 16
MAX_MANIFEST_DICT_ITEMS = 16
MAX_SCALAR_CHARS = 200
MAX_TOP_ENTRIES = 32

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$|^[+-]?\d+[eE][+-]?\d+$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SECTION_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)(?:[.\s、:：)]|$)")

SOURCE_ALIASES = {
    "repo_contract": REPO_CONTRACT_FILENAME,
    REPO_CONTRACT_FILENAME: REPO_CONTRACT_FILENAME,
    "plan": "plan.locked.json",
    "plan.locked.json": "plan.locked.json",
    "inputs": "inputs.json",
    "inputs.json": "inputs.json",
    "initial_code_plan": "initial_code_plan.json",
    "initial_code_plan.json": "initial_code_plan.json",
    "laion_spec": "laion_spec.md",
    "laion_spec.md": "laion_spec.md",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"Refusing symlink: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def canonical_sha256(value) -> str:
    return sha256_text(canonical_json(value))


def compact_verbatim_json(value) -> str:
    """Serialize an extracted locked JSON node without altering key order or values."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_json(path: Path | str):
    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"Refusing symlink: {target}")
    return json.loads(target.read_text(encoding="utf-8"))


def atomic_json(path: Path | str, value) -> None:
    target = Path(path)
    if target.is_symlink():
        raise ValueError(f"Refusing symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _is_forbidden_segment(name: str) -> bool:
    low = name.lower()
    return name in FORBIDDEN_NAMES or low.startswith("paper_source")


def _assert_clean_path(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Unexpected symlink: {path}")
    for part in path.parts:
        if _is_forbidden_segment(part):
            raise ValueError(f"Forbidden or contaminated path segment: {part}")


def value_pattern(raw: str) -> str:
    """Map a cell string to a value-free structural skeleton safe for high-cardinality summaries."""
    if raw == "":
        return "<empty>"
    if _INT_RE.fullmatch(raw):
        return "<int>"
    if _FLOAT_RE.fullmatch(raw):
        try:
            if math.isfinite(float(raw)):
                return "<float>"
        except ValueError:
            pass
    lower = raw.lower()
    stem, suffix = raw, ""
    for ext in KNOWN_EXTENSIONS:
        if lower.endswith(ext) and len(raw) > len(ext):
            stem = raw[:-len(ext)]
            suffix = ext
            break
    masked = re.sub(r"[A-Za-z]+", "<alpha>", stem)
    masked = re.sub(r"\d+", "<int>", masked)
    masked = re.sub(r"[^\x00-\x7f]+", "<uword>", masked)
    if " " in masked and masked.count("<alpha>") + masked.count("<uword>") >= 4:
        return "<text>" + suffix
    if len(masked) > 96:
        return "<complex>" + suffix
    return masked + suffix


def _bounded_pattern_counts(counter: collections.Counter, max_patterns: int) -> dict[str, int]:
    if len(counter) <= max_patterns:
        return {k: int(counter[k]) for k in sorted(counter)}
    ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    kept = {k: int(v) for k, v in ranked[:max_patterns]}
    kept["<other>"] = int(sum(v for _, v in ranked[max_patterns:]))
    return kept


def inspect_table_schema(
    path: Path | str,
    *,
    max_enum_values: int = DEFAULT_MAX_ENUM_VALUES,
    max_patterns: int = DEFAULT_MAX_PATTERNS,
    max_table_bytes: int = DEFAULT_MAX_TABLE_BYTES,
) -> dict:
    """Full-table exact schema and pattern profiler for small metadata tables.

    Low-cardinality columns (`unique_non_empty <= max_enum_values`) emit exact full-table
    `value_counts` and `pattern_counts`. High-cardinality columns emit ONLY summary statistics
    and value-free `pattern_counts`, never leaking raw unique values into contracts or prompts.
    """
    target = Path(path)
    _assert_clean_path(target)
    if not target.is_file():
        raise FileNotFoundError(f"Metadata table not found: {target}")
    size = target.stat().st_size
    if size > max_table_bytes:
        raise ValueError(f"Table {target.name} ({size} bytes) exceeds max_table_bytes={max_table_bytes}")
    delimiter = "\t" if target.suffix.lower() == ".tsv" else ","

    with target.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames or any(name is None or name == "" for name in fieldnames):
            raise ValueError(f"Table {target.name} lacks valid column headers")
        if len(set(fieldnames)) != len(fieldnames):
            raise ValueError(f"Table {target.name} contains duplicate column headers")

        col_counts = {col: collections.Counter() for col in fieldnames}
        col_patterns = {col: collections.Counter() for col in fieldnames}
        empty_counts = {col: 0 for col in fieldnames}
        min_lens: dict[str, int | None] = {col: None for col in fieldnames}
        max_lens = {col: 0 for col in fieldnames}
        all_int = {col: True for col in fieldnames}
        all_float = {col: True for col in fieldnames}
        row_count = 0

        for row_idx, row in enumerate(reader, start=1):
            if None in row or any(row.get(col) is None for col in fieldnames):
                raise ValueError(f"Table {target.name} has ragged row at data row {row_idx}")
            row_count += 1
            for col in fieldnames:
                val = row[col]
                col_patterns[col][value_pattern(val)] += 1
                if val == "":
                    empty_counts[col] += 1
                    continue
                col_counts[col][val] += 1
                vlen = len(val)
                prev_min = min_lens[col]
                min_lens[col] = vlen if prev_min is None or vlen < prev_min else prev_min
                if vlen > max_lens[col]:
                    max_lens[col] = vlen
                if all_int[col] and not _INT_RE.fullmatch(val):
                    all_int[col] = False
                if all_float[col]:
                    if _INT_RE.fullmatch(val):
                        pass
                    elif _FLOAT_RE.fullmatch(val):
                        try:
                            if not math.isfinite(float(val)):
                                all_float[col] = False
                        except ValueError:
                            all_float[col] = False
                    else:
                        all_float[col] = False

    schema: dict[str, dict] = {}
    for col in fieldnames:
        empties = empty_counts[col]
        non_empty = row_count - empties
        unique_non_empty = len(col_counts[col])
        unique_total = unique_non_empty + (1 if empties > 0 else 0)
        if non_empty == 0:
            inferred = "empty"
        elif all_int[col]:
            inferred = "int"
        elif all_float[col]:
            inferred = "float"
        else:
            inferred = "str"
        patterns_out = _bounded_pattern_counts(col_patterns[col], max_patterns)
        if unique_non_empty <= max_enum_values:
            val_counts: dict[str, int] = {}
            if empties > 0:
                val_counts[""] = int(empties)
            for k in sorted(col_counts[col]):
                val_counts[k] = int(col_counts[col][k])
            schema[col] = {
                "cardinality": "low",
                "inferred_type": inferred,
                "row_count": row_count,
                "non_empty_count": non_empty,
                "empty_count": empties,
                "has_empty_string": empties > 0,
                "unique_count": unique_total,
                "value_counts": val_counts,
                "pattern_counts": patterns_out,
            }
        else:
            schema[col] = {
                "cardinality": "high",
                "inferred_type": inferred,
                "row_count": row_count,
                "non_empty_count": non_empty,
                "empty_count": empties,
                "has_empty_string": empties > 0,
                "unique_count": unique_total,
                "min_len": int(min_lens[col] or 0),
                "max_len": int(max_lens[col]),
                "pattern_counts": patterns_out,
            }

    return {
        "sha256": sha256_file(target),
        "bytes": size,
        "row_count": row_count,
        "columns": fieldnames,
        "schema": schema,
    }


def _summarize_manifest_value(value, *, depth: int = 0, max_patterns: int = DEFAULT_MAX_PATTERNS):
    """Preserve compact manifest fields verbatim while summarizing high-cardinality collections."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value if len(value) <= MAX_SCALAR_CHARS else {
            "_summary": "str", "len": len(value), "pattern": value_pattern(value)
        }
    if isinstance(value, list):
        if len(value) <= MAX_MANIFEST_LIST_ITEMS and depth < 3 and all(
            v is None or isinstance(v, (bool, int, float, str)) and len(str(v)) <= MAX_SCALAR_CHARS
            for v in value
        ):
            return [_summarize_manifest_value(v, depth=depth + 1, max_patterns=max_patterns) for v in value]
        patterns = collections.Counter(value_pattern(str(v)) for v in value)
        return {
            "_summary": "list",
            "len": len(value),
            "pattern_counts": _bounded_pattern_counts(patterns, max_patterns),
        }
    if isinstance(value, dict):
        if len(value) <= MAX_MANIFEST_DICT_ITEMS and depth < 3:
            return {
                str(k): _summarize_manifest_value(value[k], depth=depth + 1, max_patterns=max_patterns)
                for k in sorted(value, key=str)
            }
        key_patterns = collections.Counter(value_pattern(str(k)) for k in value)
        return {
            "_summary": "dict",
            "len": len(value),
            "key_pattern_counts": _bounded_pattern_counts(key_patterns, max_patterns),
        }
    return {"_summary": type(value).__name__}


def _iter_scope_nodes(stmts: list[ast.stmt]):
    """Yield AST nodes inside a function body without descending into nested defs or classes."""
    stack = list(reversed(stmts))
    while stack:
        node = stack.pop()
        yield node
        for child in reversed(list(ast.iter_child_nodes(node))):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stack.append(child)


def _dict_literal_keys(node: ast.Dict) -> tuple[list[str], list[str]]:
    keys: list[str] = []
    meta_keys: list[str] = []
    for k, v in zip(node.keys, node.values):
        if isinstance(k, ast.Constant) and isinstance(k.value, str):
            if k.value not in keys:
                keys.append(k.value)
            if k.value == "meta" and isinstance(v, ast.Dict):
                for mk in v.keys:
                    if isinstance(mk, ast.Constant) and isinstance(mk.value, str) and mk.value not in meta_keys:
                        meta_keys.append(mk.value)
    return keys, meta_keys


def _inspect_function_node(node: ast.FunctionDef) -> dict:
    sig = f"{node.name}({ast.unparse(node.args)})"
    ret_ann = ast.unparse(node.returns) if node.returns is not None else ""
    if ret_ann:
        sig += f" -> {ret_ann}"
    doc = (ast.get_docstring(node) or "").strip().splitlines()
    first_doc = doc[0].strip()[:160] if doc else ""

    local_dicts: dict[str, list[str]] = {}
    local_meta: dict[str, list[str]] = {}
    for item in _iter_scope_nodes(node.body):
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
            var = item.targets[0].id
            if isinstance(item.value, ast.Dict):
                dkeys, mkeys = _dict_literal_keys(item.value)
                acc = local_dicts.setdefault(var, [])
                for k in dkeys:
                    if k not in acc:
                        acc.append(k)
                macc = local_meta.setdefault(var, [])
                for mk in mkeys:
                    if mk not in macc:
                        macc.append(mk)
        elif (
            isinstance(item, ast.Assign)
            and len(item.targets) == 1
            and isinstance(item.targets[0], ast.Subscript)
            and isinstance(item.targets[0].value, ast.Name)
            and item.targets[0].value.id in local_dicts
            and isinstance(item.targets[0].slice, ast.Constant)
            and isinstance(item.targets[0].slice.value, str)
        ):
            var = item.targets[0].value.id
            key = item.targets[0].slice.value
            if key not in local_dicts[var]:
                local_dicts[var].append(key)
        elif (
            isinstance(item, ast.Call)
            and isinstance(item.func, ast.Attribute)
            and isinstance(item.func.value, ast.Name)
            and item.func.value.id in local_dicts
            and item.func.attr == "update"
        ):
            var = item.func.value.id
            for arg in item.args:
                if isinstance(arg, ast.Dict):
                    dkeys, _ = _dict_literal_keys(arg)
                    for k in dkeys:
                        if k not in local_dicts[var]:
                            local_dicts[var].append(k)
            for kw in item.keywords:
                if kw.arg and kw.arg not in local_dicts[var]:
                    local_dicts[var].append(kw.arg)

    return_keys: list[str] = []
    meta_keys: list[str] = []
    guards: list[str] = []
    returned_dict = False
    has_value_return = False

    for item in _iter_scope_nodes(node.body):
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id == "record_guard":
            if item.args and isinstance(item.args[0], ast.Constant) and isinstance(item.args[0].value, str):
                gname = item.args[0].value
                if gname not in guards:
                    guards.append(gname)
        elif isinstance(item, ast.Return) and item.value is not None:
            has_value_return = True
            if isinstance(item.value, ast.Dict):
                returned_dict = True
                dkeys, mkeys = _dict_literal_keys(item.value)
                for k in dkeys:
                    if k not in return_keys:
                        return_keys.append(k)
                for mk in mkeys:
                    if mk not in meta_keys:
                        meta_keys.append(mk)
            elif isinstance(item.value, ast.Name) and item.value.id in local_dicts:
                returned_dict = True
                for k in local_dicts[item.value.id]:
                    if k not in return_keys:
                        return_keys.append(k)
                for mk in local_meta.get(item.value.id, []):
                    if mk not in meta_keys:
                        meta_keys.append(mk)

    out: dict = {"kind": "function", "signature": sig}
    if first_doc:
        out["doc"] = first_doc
    inferred_ret = ret_ann or ("dict" if returned_dict else ("None" if not has_value_return else ""))
    if inferred_ret:
        out["return_type"] = inferred_ret
    if return_keys:
        out["return_keys"] = return_keys
    if meta_keys:
        out["meta_keys"] = meta_keys
    if guards:
        out["guards"] = guards
    return out


def inspect_primitives_contract(primitives_path: Path | str | None = None) -> dict:
    """Deterministically extract public constants, signatures, return dict keys, and guards."""
    target = Path(primitives_path) if primitives_path is not None else (ROOT / "primitives.py")
    if target.is_symlink() or not target.is_file():
        raise FileNotFoundError(f"Primitives module not found: {target}")
    source = target.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=target.name)

    constants: dict = {}
    symbols: dict = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if not name.startswith("_") and name.isupper():
                try:
                    raw_val = ast.literal_eval(stmt.value)
                except (ValueError, SyntaxError):
                    continue
                if isinstance(raw_val, tuple):
                    raw_val = list(raw_val)
                elif isinstance(raw_val, (set, frozenset)):
                    raw_val = sorted(raw_val, key=str)
                constants[name] = _summarize_manifest_value(raw_val)
        elif isinstance(stmt, ast.FunctionDef) and not stmt.name.startswith("_"):
            symbols[stmt.name] = _inspect_function_node(stmt)
        elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
            methods: dict[str, str] = {}
            guards: list[str] = []
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                    msig = f"{item.name}({ast.unparse(item.args)})"
                    if item.returns is not None:
                        msig += f" -> {ast.unparse(item.returns)}"
                    methods[item.name] = msig
                    for sub in _iter_scope_nodes(item.body):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Name)
                            and sub.func.id == "record_guard"
                            and sub.args
                            and isinstance(sub.args[0], ast.Constant)
                            and isinstance(sub.args[0].value, str)
                        ):
                            if sub.args[0].value not in guards:
                                guards.append(sub.args[0].value)
            cls_entry: dict = {"kind": "class", "methods": methods}
            doc = (ast.get_docstring(stmt) or "").strip().splitlines()
            if doc:
                cls_entry["doc"] = doc[0].strip()[:160]
            if guards:
                cls_entry["guards"] = guards
            symbols[stmt.name] = cls_entry

    return {
        "source_sha256": sha256_text(source),
        "constants": constants,
        "symbols": symbols,
    }


def parse_spec_sections(spec_text: str) -> list[dict]:
    """Index Markdown headings outside fenced code blocks with 1-based inclusive line bounds."""
    lines = spec_text.splitlines()
    raw_headings: list[tuple[int, int, str]] = []
    fence_marker: str | None = None
    for idx, line in enumerate(lines, start=1):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            token = fence_match.group(1)
            if fence_marker is None:
                fence_marker = token[0] * len(token)
            elif line.lstrip().startswith(fence_marker):
                fence_marker = None
            continue
        if fence_marker is not None:
            continue
        hmatch = _HEADING_RE.match(line)
        if hmatch:
            raw_headings.append((idx, len(hmatch.group(1)), hmatch.group(2).strip()))

    sections: list[dict] = []
    total_lines = len(lines)
    for pos, (start_line, level, title) in enumerate(raw_headings):
        end_line = total_lines
        for next_start, next_level, _ in raw_headings[pos + 1:]:
            if next_level <= level:
                end_line = next_start - 1
                break
        while end_line > start_line and not lines[end_line - 1].strip():
            end_line -= 1
        num_match = _SECTION_NUM_RE.match(title)
        entry: dict = {
            "level": level,
            "heading": title,
            "start_line": start_line,
            "end_line": end_line,
        }
        if num_match:
            entry["number"] = num_match.group(1)
        sections.append(entry)
    return sections


def inspect_spec_contract(spec_path: Path | str | None = None) -> dict:
    target = Path(spec_path) if spec_path is not None else (ROOT / "prompts/laion_spec.md")
    if target.is_symlink() or not target.is_file():
        raise FileNotFoundError(f"Spec file not found: {target}")
    text = target.read_text(encoding="utf-8")
    return {
        "source_sha256": sha256_text(text),
        "line_count": len(text.splitlines()),
        "sections": parse_spec_sections(text),
    }


def _deterministic_asset_digest(asset_path: Path, visible_top: list[Path]) -> str:
    if asset_path.is_file():
        return sha256_file(asset_path)
    for name in ("bundle_manifest.json", "weights_manifest.json", "package_manifest.json", "run_manifest.json"):
        candidate = asset_path / name
        if candidate.is_file() and not candidate.is_symlink():
            return f"manifest:{sha256_file(candidate)}"
    listing = [
        {"name": p.name, "kind": "dir" if p.is_dir() else "file", "size": 0 if p.is_dir() else p.stat().st_size}
        for p in visible_top
    ]
    return f"tree:{canonical_sha256(listing)}"


def _subpath_allowed(rel_posix: str, declared: list[str] | None, *, is_dir: bool = False) -> bool:
    if declared is None:
        return True
    cleaned = [entry.strip("/") for entry in declared]
    if "" in cleaned:
        return True
    target = rel_posix.strip("/")
    for entry in cleaned:
        if not entry:
            return True
        if target == entry or target.startswith(entry + "/"):
            return True
        if is_dir and entry.startswith(target + "/"):
            return True
    return False


def inspect_asset_contract(
    asset_path: Path | str,
    *,
    declared_subpaths: list[str] | None = None,
    max_enum_values: int = DEFAULT_MAX_ENUM_VALUES,
    max_patterns: int = DEFAULT_MAX_PATTERNS,
    max_table_bytes: int = DEFAULT_MAX_TABLE_BYTES,
    max_tables: int = DEFAULT_MAX_TABLES_PER_ASSET,
) -> dict:
    """Inspect a mounted read-only asset for manifests and small metadata tables."""
    root = Path(asset_path)
    _assert_clean_path(root)
    if not root.exists():
        raise FileNotFoundError(f"Asset path does not exist: {root}")

    if root.is_file():
        manifests: dict[str, dict] = {}
        tables: dict[str, dict] = {}
        if _subpath_allowed("", declared_subpaths):
            if root.name in MANIFEST_FILENAMES and root.stat().st_size <= DEFAULT_MAX_MANIFEST_BYTES:
                manifests[root.name] = {
                    "sha256": sha256_file(root),
                    "bytes": root.stat().st_size,
                    "fields": _summarize_manifest_value(read_json(root), max_patterns=max_patterns),
                }
            elif root.suffix.lower() in {".csv", ".tsv"} and root.stat().st_size <= max_table_bytes:
                tables[root.name] = inspect_table_schema(
                    root, max_enum_values=max_enum_values, max_patterns=max_patterns, max_table_bytes=max_table_bytes
                )
        return {
            "kind": "file",
            "digest": sha256_file(root),
            "manifests": manifests,
            "tables": tables,
        }

    all_top_entries: list[Path] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if child.name.startswith("."):
            continue
        if child.is_symlink():
            raise ValueError(f"Unexpected symlink in asset {root}: {child.name}")
        if _is_forbidden_segment(child.name):
            raise ValueError(f"Asset directory {root} contains forbidden entry: {child.name}")
        all_top_entries.append(child)

    top_entries = [
        p for p in all_top_entries
        if _subpath_allowed(p.name, declared_subpaths, is_dir=p.is_dir())
    ]

    manifests = {}
    tables = {}
    stack = [root]
    while stack:
        current = stack.pop()
        children = sorted(current.iterdir(), key=lambda p: p.name)
        dirs_next: list[Path] = []
        for entry in children:
            if entry.name.startswith("."):
                continue
            if entry.is_symlink():
                raise ValueError(f"Unexpected symlink in asset {root}: {entry}")
            if _is_forbidden_segment(entry.name):
                raise ValueError(f"Asset {root} contains forbidden path segment: {entry.name}")
            rel = entry.relative_to(root).as_posix()
            if entry.is_dir():
                if _subpath_allowed(rel, declared_subpaths, is_dir=True):
                    dirs_next.append(entry)
                continue
            if not entry.is_file() or not _subpath_allowed(rel, declared_subpaths, is_dir=False):
                continue
            size = entry.stat().st_size
            if entry.name in MANIFEST_FILENAMES and size <= DEFAULT_MAX_MANIFEST_BYTES:
                manifests[rel] = {
                    "sha256": sha256_file(entry),
                    "bytes": size,
                    "fields": _summarize_manifest_value(read_json(entry), max_patterns=max_patterns),
                }
            elif entry.suffix.lower() in {".csv", ".tsv"} and size <= max_table_bytes:
                if len(tables) < max_tables:
                    tables[rel] = inspect_table_schema(
                        entry,
                        max_enum_values=max_enum_values,
                        max_patterns=max_patterns,
                        max_table_bytes=max_table_bytes,
                    )
        stack.extend(reversed(dirs_next))

    asset_info: dict = {
        "kind": "dir",
        "digest": _deterministic_asset_digest(root, all_top_entries),
        "entry_count": len(top_entries),
    }
    if declared_subpaths is not None:
        asset_info["declared_subpaths"] = list(declared_subpaths)
    if len(top_entries) <= MAX_TOP_ENTRIES:
        asset_info["top_entries"] = [p.name for p in top_entries]
    else:
        entry_patterns = collections.Counter(value_pattern(p.name) for p in top_entries)
        asset_info["top_entry_patterns"] = _bounded_pattern_counts(entry_patterns, max_patterns)
    asset_info["manifests"] = {k: manifests[k] for k in sorted(manifests)}
    asset_info["tables"] = {k: tables[k] for k in sorted(tables)}
    return asset_info


def detect_repo_contract(
    *,
    primitives_path: Path | str | None = None,
    spec_path: Path | str | None = None,
    assets: dict[str, Path | str] | None = None,
    plan: dict | None = None,
    max_enum_values: int = DEFAULT_MAX_ENUM_VALUES,
    max_patterns: int = DEFAULT_MAX_PATTERNS,
    max_table_bytes: int = DEFAULT_MAX_TABLE_BYTES,
) -> dict:
    """Build the complete deterministic engineering contract dictionary."""
    access = plan.get("data_access") if isinstance(plan, dict) else None
    uses_brain = (
        plan.get("response_source", "measured") in {"model", "both"}
        if isinstance(plan, dict) else True
    )
    asset_contracts = {}
    for name, path in sorted((assets or {}).items()):
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"Invalid asset name: {name!r}")
        declared: list[str] | None = None
        if isinstance(access, dict):
            subpaths = access.get(name) or []
            if not subpaths or (name == "brain" and not uses_brain):
                continue
            declared = list(subpaths)
        asset_contracts[name] = inspect_asset_contract(
            path,
            declared_subpaths=declared,
            max_enum_values=max_enum_values,
            max_patterns=max_patterns,
            max_table_bytes=max_table_bytes,
        )

    runtime_contract = {
        "mounts": {
            "code": "/code",
            "out": "/out",
            "shards": "/shards",
            "plan": "/plan.json",
            "primitives": "/support/primitives.py",
            "inputs": "/inputs/<asset>",
        },
        "pythonpath": "/support",
        "entrypoint": ["bash", "reproduce.sh", "check|full"],
        "results_tables": {
            "smoke": "/out/smoke.csv",
            "full": "/out/results.csv",
            "required_columns": ["claim_id", "metric", "value"],
            "claim_id_source": "plan.locked.json#/claims/*/id",
            "not_testable_metric": "not_testable",
        },
        "guards_file": "/out/guards.json",
        "analysis_check_primitive": "primitives.record_analysis_check(check, True)",
        "forbidden_raw_io": [
            "h5py", "numpy.load", "numpy.memmap", "numpy.fromfile", "pickle.load", "pickle.loads"
        ],
    }

    return {
        "schema_version": 1,
        "primitives": inspect_primitives_contract(primitives_path),
        "spec": inspect_spec_contract(spec_path),
        "runtime_contract": runtime_contract,
        "assets": asset_contracts,
    }


def lock_repo_contract(
    run_root: Path | str,
    *,
    primitives_path: Path | str | None = None,
    spec_path: Path | str | None = None,
    assets: dict[str, Path | str] | None = None,
    plan: dict | None = None,
    max_enum_values: int = DEFAULT_MAX_ENUM_VALUES,
    max_patterns: int = DEFAULT_MAX_PATTERNS,
    max_table_bytes: int = DEFAULT_MAX_TABLE_BYTES,
) -> tuple[dict, Path]:
    """Detect and atomically lock `repo_contract.locked.json` in `run_root`.

    Idempotent on identical repository and asset inputs; raises `ValueError` if an
    existing `repo_contract.locked.json` disagrees with the detected contract.
    """
    root = Path(run_root)
    if root.is_symlink():
        raise ValueError(f"Refusing symlink run_root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if plan is None and (root / "plan.locked.json").is_file():
        loaded_plan = read_json(root / "plan.locked.json")
        if isinstance(loaded_plan, dict):
            plan = loaded_plan
    contract = detect_repo_contract(
        primitives_path=primitives_path,
        spec_path=spec_path,
        assets=assets,
        plan=plan,
        max_enum_values=max_enum_values,
        max_patterns=max_patterns,
        max_table_bytes=max_table_bytes,
    )
    target = root / REPO_CONTRACT_FILENAME
    if target.exists():
        existing = read_json(target)
        if existing != contract:
            raise ValueError(
                "Locked repo_contract.locked.json disagrees with current repository or asset state"
            )
        return existing, target
    atomic_json(target, contract)
    return contract, target


def _escape_pointer_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _resolve_json_pointer(document, pointer: str):
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError(f"JSON pointer must start with '/' or be empty: {pointer!r}")
    current = document
    for raw_part in pointer.split("/")[1:]:
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if part not in current:
                raise KeyError(f"Pointer segment {part!r} not found in {pointer!r}")
            current = current[part]
        elif isinstance(current, list):
            if not part.isdigit():
                raise KeyError(f"Expected list index at {part!r} in {pointer!r}")
            idx = int(part)
            if not 0 <= idx < len(current):
                raise KeyError(f"List index {idx} out of range in {pointer!r}")
            current = current[idx]
        else:
            raise KeyError(f"Cannot traverse scalar at {part!r} in {pointer!r}")
    return current


def _resolve_asset_submap(assets_obj: dict, kind_key: str, query: str) -> tuple[str, str, dict]:
    """Match `<asset>/<rel_path>`, `<rel_path>`, or unique basename across `assets[*][kind_key]`."""
    clean = query.strip("/")
    if "/" in clean:
        first, rest = clean.split("/", 1)
        if first in assets_obj and rest in assets_obj[first].get(kind_key, {}):
            return first, rest, assets_obj[first][kind_key][rest]
    matches: list[tuple[str, str, dict]] = []
    for asset_name, asset_data in sorted(assets_obj.items()):
        mapping = asset_data.get(kind_key, {})
        for rel_path, payload in sorted(mapping.items()):
            if rel_path == clean or Path(rel_path).name == clean:
                matches.append((asset_name, rel_path, payload))
    if not matches:
        raise KeyError(f"No {kind_key} entry matching {query!r} in repo_contract.locked.json")
    if len(matches) > 1:
        labels = [f"{a}/{r}" for a, r, _ in matches]
        raise ValueError(f"Ambiguous {kind_key} selector {query!r}; candidates: {labels}")
    return matches[0]


def _resolve_json_selector(source_name: str, document: dict, selector: str) -> tuple[str, object]:
    if selector == "" or selector.startswith("/"):
        return selector, _resolve_json_pointer(document, selector)

    if source_name == REPO_CONTRACT_FILENAME:
        if selector == "runtime":
            return "/runtime_contract", document["runtime_contract"]
        if selector.startswith("symbol:"):
            sym = selector.partition(":")[2]
            symbols = document.get("primitives", {}).get("symbols", {})
            constants = document.get("primitives", {}).get("constants", {})
            if sym in symbols:
                ptr = f"/primitives/symbols/{_escape_pointer_token(sym)}"
                return ptr, symbols[sym]
            if sym in constants:
                ptr = f"/primitives/constants/{_escape_pointer_token(sym)}"
                return ptr, constants[sym]
            raise KeyError(f"Symbol {sym!r} not found in repo_contract.locked.json")
        if selector.startswith("constant:"):
            cname = selector.partition(":")[2]
            constants = document.get("primitives", {}).get("constants", {})
            if cname not in constants:
                raise KeyError(f"Constant {cname!r} not found in repo_contract.locked.json")
            return f"/primitives/constants/{_escape_pointer_token(cname)}", constants[cname]
        if selector.startswith("manifest:"):
            query = selector.partition(":")[2]
            asset_name, rel_path, payload = _resolve_asset_submap(
                document.get("assets", {}), "manifests", query
            )
            ptr = f"/assets/{_escape_pointer_token(asset_name)}/manifests/{_escape_pointer_token(rel_path)}"
            return ptr, payload
        if selector.startswith("table:"):
            query = selector.partition(":")[2]
            asset_name, rel_path, payload = _resolve_asset_submap(
                document.get("assets", {}), "tables", query
            )
            ptr = f"/assets/{_escape_pointer_token(asset_name)}/tables/{_escape_pointer_token(rel_path)}"
            return ptr, payload
        if selector.startswith("column:"):
            rest = selector.partition(":")[2]
            table_query, sep, col_name = rest.rpartition(":")
            if not sep or not table_query or not col_name:
                raise ValueError(f"Column selector must be 'column:<table>:<column>', got {selector!r}")
            asset_name, rel_path, table_payload = _resolve_asset_submap(
                document.get("assets", {}), "tables", table_query
            )
            col_schema = table_payload.get("schema", {})
            if col_name not in col_schema:
                raise KeyError(f"Column {col_name!r} not found in table {asset_name}/{rel_path}")
            ptr = (
                f"/assets/{_escape_pointer_token(asset_name)}"
                f"/tables/{_escape_pointer_token(rel_path)}"
                f"/schema/{_escape_pointer_token(col_name)}"
            )
            return ptr, col_schema[col_name]

    if source_name == "plan.locked.json":
        if selector.startswith("claim:"):
            cid = selector.partition(":")[2]
            for idx, claim in enumerate(document.get("claims") or []):
                if isinstance(claim, dict) and claim.get("id") == cid:
                    return f"/claims/{idx}", claim
            raise KeyError(f"Claim {cid!r} not found in plan.locked.json")
        if selector.startswith("check:"):
            chk = selector.partition(":")[2]
            for idx, name in enumerate(document.get("checks") or []):
                if name == chk:
                    return f"/checks/{idx}", name
            raise KeyError(f"Check {chk!r} not found in plan.locked.json")

    if source_name == "initial_code_plan.json":
        kind, sep, target_id = selector.partition(":")
        if sep and kind in {"task", "module"}:
            plural = f"{kind}s"
            items = document.get(plural)
            if isinstance(items, list):
                for idx, entry in enumerate(items):
                    if isinstance(entry, dict) and entry.get("id") == target_id or (
                        isinstance(entry, dict) and entry.get("name") == target_id
                    ) or (isinstance(entry, dict) and entry.get("path") == target_id):
                        return f"/{plural}/{idx}", entry
            elif isinstance(items, dict) and target_id in items:
                return f"/{plural}/{_escape_pointer_token(target_id)}", items[target_id]
            raise KeyError(f"{kind} {target_id!r} not found in initial_code_plan.json")

    raise ValueError(f"Unsupported selector {selector!r} for source {source_name!r}")


def _extract_spec_slice(spec_text: str, selector: str) -> tuple[str, str]:
    lines = spec_text.splitlines()
    if selector == "":
        return f"lines:1-{len(lines)}", spec_text
    if selector.startswith("lines:"):
        span = selector.partition(":")[2]
        start_s, sep, end_s = span.partition("-")
        if not sep or not start_s.isdigit() or not end_s.isdigit():
            raise ValueError(f"Line selector must be 'lines:<start>-<end>', got {selector!r}")
        start, end = int(start_s), int(end_s)
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f"Line range {start}-{end} out of bounds (1..{len(lines)})")
        return f"lines:{start}-{end}", "\n".join(lines[start - 1:end])
    if selector.startswith("section:"):
        query = selector.partition(":")[2].strip()
        if not query:
            raise ValueError("Empty section selector")
        sections = parse_spec_sections(spec_text)
        exact_num = [s for s in sections if s.get("number") == query]
        if len(exact_num) == 1:
            chosen = exact_num[0]
        else:
            exact_head = [s for s in sections if s["heading"] == query]
            if len(exact_head) == 1:
                chosen = exact_head[0]
            else:
                sub_matches = [s for s in sections if query.lower() in s["heading"].lower()]
                if not sub_matches:
                    raise KeyError(f"Section {query!r} not found in laion_spec.md")
                if len(sub_matches) > 1:
                    raise ValueError(
                        f"Ambiguous section selector {query!r}; matched {[s['heading'] for s in sub_matches]}"
                    )
                chosen = sub_matches[0]
        s_line, e_line = chosen["start_line"], chosen["end_line"]
        return f"lines:{s_line}-{e_line}", "\n".join(lines[s_line - 1:e_line])
    raise ValueError(f"Unsupported spec selector {selector!r}; use 'section:<id>' or 'lines:<start>-<end>'")


def _load_verified_locked_source(
    run_root: Path,
    canonical_source: str,
    *,
    spec_path: Path | None = None,
) -> tuple[str, object]:
    """Load and hash-verify a locked source without mutating any input file."""
    if canonical_source == "laion_spec.md":
        target = spec_path if spec_path is not None else (ROOT / "prompts/laion_spec.md")
        if target.is_symlink() or not target.is_file():
            raise FileNotFoundError(f"Locked spec file not found: {target}")
        text = target.read_text(encoding="utf-8")
        digest = sha256_text(text)
        rc_path = run_root / REPO_CONTRACT_FILENAME
        if rc_path.is_file():
            expected = read_json(rc_path).get("spec", {}).get("source_sha256")
            if expected and expected != digest:
                raise ValueError("laion_spec.md SHA256 disagrees with repo_contract.locked.json")
        inputs_path = run_root / "inputs.json"
        if inputs_path.is_file():
            expected_in = read_json(inputs_path).get("laion_spec")
            if expected_in and expected_in != digest:
                raise ValueError("laion_spec.md SHA256 disagrees with inputs.json")
        return digest, text

    target = run_root / canonical_source
    if target.is_symlink() or not target.is_file():
        raise FileNotFoundError(f"Locked source file not found: {target}")
    digest = sha256_file(target)
    document = read_json(target)
    if not isinstance(document, dict):
        raise ValueError(f"Locked source {canonical_source} must contain a JSON object")
    if canonical_source == "plan.locked.json":
        audit_path = run_root / "audit.json"
        if audit_path.is_file():
            audit = read_json(audit_path)
            if audit.get("verdict") != "PASS" or audit.get("plan_sha256") != digest:
                raise ValueError("plan.locked.json disagrees with audit.json")
    return digest, document


def extract_slices(
    run_root: Path | str,
    specs: list[dict | tuple[str, str]],
    *,
    consumer: str = "host",
    manifest_path: Path | str | None = None,
    spec_path: Path | str | None = None,
) -> list[dict]:
    """Extract verbatim slices on demand from locked sources and log to `prompt_manifest.json`.

    Never creates static slice files on disk. Preserves pre-existing keys in
    `prompt_manifest.json` and enforces SHA256 consistency across calls.
    """
    if not specs:
        raise ValueError("Supply at least one slice specification")
    if not isinstance(consumer, str) or not consumer.strip():
        raise ValueError("consumer must be a nonempty string")

    root = Path(run_root).resolve()
    if Path(run_root).is_symlink():
        raise ValueError(f"Refusing symlink run_root: {run_root}")
    if manifest_path is None:
        manifest_target = root / PROMPT_MANIFEST_FILENAME
    else:
        raw_manifest = Path(manifest_path)
        if raw_manifest.is_symlink():
            raise ValueError(f"Refusing symlink manifest_path: {raw_manifest}")
        manifest_target = raw_manifest if raw_manifest.is_absolute() else (root / raw_manifest)
        if not raw_manifest.is_absolute() and not manifest_target.resolve().is_relative_to(root):
            raise ValueError("Relative manifest_path must stay inside run_root")

    resolved_spec = Path(spec_path) if spec_path is not None else None
    source_cache: dict[str, tuple[str, object]] = {}
    extracted: list[dict] = []

    for item in specs:
        if isinstance(item, tuple) and len(item) == 2:
            raw_source, selector = item
        elif isinstance(item, dict) and isinstance(item.get("source"), str) and isinstance(item.get("selector"), str):
            raw_source, selector = item["source"], item["selector"]
        else:
            raise ValueError(f"Invalid slice spec: {item!r}")

        canonical_source = SOURCE_ALIASES.get(raw_source)
        if canonical_source is None:
            raise ValueError(f"Unsupported slice source: {raw_source!r}")
        if canonical_source not in source_cache:
            source_cache[canonical_source] = _load_verified_locked_source(
                root, canonical_source, spec_path=resolved_spec
            )
        source_sha256, payload = source_cache[canonical_source]

        if canonical_source == "laion_spec.md":
            assert isinstance(payload, str)
            resolved_pointer, slice_text = _extract_spec_slice(payload, selector)
        else:
            assert isinstance(payload, dict)
            resolved_pointer, subnode = _resolve_json_selector(canonical_source, payload, selector)
            slice_text = compact_verbatim_json(subnode)

        extracted.append({
            "consumer": consumer,
            "source": canonical_source,
            "selector": selector,
            "resolved_pointer": resolved_pointer,
            "source_sha256": source_sha256,
            "slice_sha256": sha256_text(slice_text),
            "chars": len(slice_text),
            "bytes": len(slice_text.encode("utf-8")),
            "text": slice_text,
        })

    if manifest_target.exists():
        manifest = read_json(manifest_target)
        if not isinstance(manifest, dict):
            raise ValueError(f"{manifest_target.name} must contain a JSON object")
    else:
        manifest = {"schema_version": 1}

    locked_sources = manifest.setdefault("locked_sources", {})
    if not isinstance(locked_sources, dict):
        raise ValueError("prompt_manifest.json locked_sources must be an object")
    input_hashes = manifest.get("input_file_sha256")
    for src_name, (src_hash, _) in source_cache.items():
        if src_name in locked_sources and locked_sources[src_name] != src_hash:
            raise ValueError(
                f"Locked source {src_name} changed since previous prompt_manifest.json record"
            )
        if isinstance(input_hashes, dict) and src_name in input_hashes and input_hashes[src_name] != src_hash:
            raise ValueError(
                f"Locked source {src_name} disagrees with input_file_sha256 in {manifest_target.name}"
            )
        locked_sources[src_name] = src_hash

    recorded_slices = manifest.setdefault("slices", [])
    if not isinstance(recorded_slices, list):
        raise ValueError("prompt_manifest.json slices must be a list")
    for entry in extracted:
        recorded_slices.append({k: v for k, v in entry.items() if k != "text"})

    atomic_json(manifest_target, manifest)
    return extracted


def extract_slice(
    run_root: Path | str,
    source: str,
    selector: str,
    *,
    consumer: str = "host",
    manifest_path: Path | str | None = None,
    spec_path: Path | str | None = None,
) -> dict:
    """Convenience wrapper to extract and record a single verbatim slice."""
    return extract_slices(
        run_root,
        [(source, selector)],
        consumer=consumer,
        manifest_path=manifest_path,
        spec_path=spec_path,
    )[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    det = sub.add_parser("detect", help="Detect and lock repo_contract.locked.json")
    det.add_argument("--run-root", type=Path, required=True)
    det.add_argument("--asset", action="append", default=[], help="NAME=PATH")
    det.add_argument("--primitives", type=Path, default=None)
    det.add_argument("--spec", type=Path, default=None)

    slc = sub.add_parser("slice", help="Extract verbatim slices and record in prompt_manifest.json")
    slc.add_argument("--run-root", type=Path, required=True)
    slc.add_argument("--consumer", default="cli")
    slc.add_argument("--manifest", type=Path, default=None)
    slc.add_argument("--spec", type=Path, default=None)
    slc.add_argument("items", nargs="+", help="SOURCE::SELECTOR")

    args = parser.parse_args(argv)
    if args.cmd == "detect":
        assets = {}
        for entry in args.asset:
            name, sep, raw = entry.partition("=")
            if not sep or not name or name in assets:
                parser.error(f"Expected unique NAME=PATH for --asset, got {entry!r}")
            assets[name] = Path(raw)
        _, path = lock_repo_contract(
            args.run_root, primitives_path=args.primitives, spec_path=args.spec, assets=assets
        )
        print(str(path))
        return 0

    specs = []
    for raw_item in args.items:
        src, sep, sel = raw_item.partition("::")
        if not sep:
            parser.error(f"Expected SOURCE::SELECTOR, got {raw_item!r}")
        specs.append((src, sel))
    results = extract_slices(
        args.run_root, specs, consumer=args.consumer, manifest_path=args.manifest, spec_path=args.spec
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
