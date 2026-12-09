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
MAX_SCALAR_CHARS = 200
MAX_TOP_ENTRIES = 32

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$|^[+-]?\d+[eE][+-]?\d+$")
_SHA256_RE = re.compile(r"^(?:sha256:)?[0-9a-fA-F]{64}$")
_HEX_DIGEST_RE = re.compile(r"^(?:sha(?:1|256|384|512):)?[0-9a-fA-F]{32,128}$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SECTION_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)(?:[.\s、:：)]|$)")

SOURCE_ALIASES = {
    "repo_contract": REPO_CONTRACT_FILENAME,
    REPO_CONTRACT_FILENAME: REPO_CONTRACT_FILENAME,
    "primitives": "primitives.py",
    "primitives.py": "primitives.py",
    "plan": "plan.locked.json",
    "plan.locked.json": "plan.locked.json",
    "inputs": "inputs.json",
    "inputs.json": "inputs.json",
    "initial_code_plan": "initial_code_plan.json",
    "initial_code_plan.json": "initial_code_plan.json",
    "laion_spec": "laion_spec.md",
    "laion_spec.md": "laion_spec.md",
    "domain_spec": "generic_neuro_spec.md",
    "generic_neuro_spec.md": "generic_neuro_spec.md",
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


def _digest_placeholder(raw: str) -> str | None:
    if _SHA256_RE.fullmatch(raw):
        return "<sha256>"
    if _HEX_DIGEST_RE.fullmatch(raw):
        return "<hex_digest>"
    return None


def _collapse_container(raw_node, *, max_patterns: int = DEFAULT_MAX_PATTERNS) -> dict:
    """Summarize a high-cardinality list or dict without emitting any raw keys or leaf values."""
    leaf_patterns: collections.Counter = collections.Counter()
    nested_key_patterns: collections.Counter = collections.Counter()
    unique_leaves: set[tuple[str, str]] = set()
    leaf_count = 0

    stack = [raw_node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            if cur is not raw_node:
                for k in cur:
                    nested_key_patterns[value_pattern(str(k))] += 1
            for v in cur.values():
                stack.append(v)
        elif isinstance(cur, list):
            for v in cur:
                stack.append(v)
        else:
            leaf_count += 1
            unique_leaves.add((type(cur).__name__, str(cur)))
            if cur is None:
                leaf_patterns["<null>"] += 1
            elif isinstance(cur, bool):
                leaf_patterns["<bool>"] += 1
            elif isinstance(cur, str):
                ph = _digest_placeholder(cur)
                leaf_patterns[ph if ph is not None else value_pattern(cur)] += 1
            else:
                leaf_patterns[value_pattern(str(cur))] += 1

    if isinstance(raw_node, list):
        out: dict = {
            "_summary": "list",
            "len": len(raw_node),
            "leaf_count": leaf_count,
            "unique_leaf_count": len(unique_leaves),
            "pattern_counts": _bounded_pattern_counts(leaf_patterns, max_patterns),
        }
        if nested_key_patterns:
            out["key_pattern_counts"] = _bounded_pattern_counts(nested_key_patterns, max_patterns)
        return out

    key_patterns = collections.Counter(value_pattern(str(k)) for k in raw_node)
    key_patterns.update(nested_key_patterns)
    return {
        "_summary": "dict",
        "len": len(raw_node),
        "leaf_count": leaf_count,
        "unique_leaf_count": len(unique_leaves),
        "key_pattern_counts": _bounded_pattern_counts(key_patterns, max_patterns),
        "leaf_pattern_counts": _bounded_pattern_counts(leaf_patterns, max_patterns),
    }


def summarize_structured_value(
    value,
    *,
    max_enum_values: int = DEFAULT_MAX_ENUM_VALUES,
    max_patterns: int = DEFAULT_MAX_PATTERNS,
):
    """Apply the same `max_enum_values` cardinality ceiling to nested manifests and constants.

    Guarantees at most `max_enum_values` distinct non-digest scalar leaves and at most
    `max_enum_values` distinct dict keys survive anywhere in the returned tree.
    """
    def _inner(node) -> tuple[object, set[str], set[str]]:
        if node is None or isinstance(node, bool):
            return node, set(), set()
        if isinstance(node, int):
            return node, {f"int:{node}"}, set()
        if isinstance(node, float):
            if not math.isfinite(node):
                return str(node), set(), set()
            return node, {f"float:{node}"}, set()
        if isinstance(node, str):
            ph = _digest_placeholder(node)
            if ph is not None:
                return ph, set(), set()
            if len(node) > MAX_SCALAR_CHARS:
                return {"_summary": "str", "len": len(node), "pattern": value_pattern(node)}, set(), set()
            return node, {f"str:{node}"}, set()
        if isinstance(node, list):
            if len(node) > max_enum_values:
                return _collapse_container(node, max_patterns=max_patterns), set(), set()
            items_out = []
            leaves: set[str] = set()
            keys: set[str] = set()
            for elem in node:
                sub_val, sub_leaves, sub_keys = _inner(elem)
                items_out.append(sub_val)
                leaves |= sub_leaves
                keys |= sub_keys
            if len(leaves) > max_enum_values or len(keys) > max_enum_values:
                return _collapse_container(node, max_patterns=max_patterns), set(), set()
            return items_out, leaves, keys
        if isinstance(node, dict):
            if len(node) > max_enum_values:
                return _collapse_container(node, max_patterns=max_patterns), set(), set()
            ordered_keys = sorted(node, key=str)
            out_dict: dict[str, object] = {}
            scalar_leaves: set[str] = set()
            all_leaves: set[str] = set()
            own_keys: set[str] = set()
            all_keys: set[str] = set()
            for raw_k in ordered_keys:
                k_str = str(raw_k)
                k_tok = f"key:{k_str}"
                own_keys.add(k_tok)
                all_keys.add(k_tok)
                raw_v = node[raw_k]
                sub_val, sub_leaves, sub_keys = _inner(raw_v)
                out_dict[k_str] = sub_val
                all_leaves |= sub_leaves
                all_keys |= sub_keys
                if not isinstance(raw_v, (dict, list)):
                    scalar_leaves |= sub_leaves
            if len(all_leaves) > max_enum_values or len(all_keys) > max_enum_values:
                # Preserve top-level scalar metadata while collapsing container subtrees that caused overflow.
                collapsed_dict: dict[str, object] = {}
                for raw_k in ordered_keys:
                    k_str = str(raw_k)
                    raw_v = node[raw_k]
                    if isinstance(raw_v, (dict, list)):
                        collapsed_dict[k_str] = _collapse_container(raw_v, max_patterns=max_patterns)
                    else:
                        collapsed_dict[k_str] = out_dict[k_str]
                if len(scalar_leaves) > max_enum_values or len(own_keys) > max_enum_values:
                    return _collapse_container(node, max_patterns=max_patterns), set(), set()
                return collapsed_dict, scalar_leaves, own_keys
            return out_dict, all_leaves, all_keys
        return {"_summary": type(node).__name__}, set(), set()

    summarized, _, _ = _inner(value)
    return summarized


def _extract_literal_header(lines: list[str], node: ast.FunctionDef | ast.ClassDef, *, strip_indent: bool = False) -> str:
    """Extract the exact `def ...:` or `class ...:` header directly from source lines (no ast.unparse)."""
    first_stmt = node.body[0]
    if first_stmt.lineno == node.lineno:
        raw_header = lines[node.lineno - 1][:first_stmt.col_offset].rstrip()
        return raw_header.lstrip() if strip_indent else raw_header
    end_idx = first_stmt.lineno - 1
    while end_idx > node.lineno and (
        not lines[end_idx - 1].strip() or lines[end_idx - 1].lstrip().startswith("#")
    ):
        end_idx -= 1
    header_lines = lines[node.lineno - 1:end_idx]
    if strip_indent and header_lines:
        indent = len(header_lines[0]) - len(header_lines[0].lstrip())
        header_lines = [
            line[indent:] if len(line) >= indent and not line[:indent].strip() else line.lstrip()
            for line in header_lines
        ]
    return "\n".join(line.rstrip() for line in header_lines)


def _node_line_bounds(node: ast.AST) -> tuple[int, int]:
    decorators = getattr(node, "decorator_list", None) or []
    start = min([node.lineno, *(d.lineno for d in decorators)])
    end = getattr(node, "end_lineno", None) or node.lineno
    return int(start), int(end)


def inspect_primitives_contract(
    primitives_path: Path | str | None = None,
    *,
    max_enum_values: int = DEFAULT_MAX_ENUM_VALUES,
    max_patterns: int = DEFAULT_MAX_PATTERNS,
) -> dict:
    """Index public constants and exact source line bounds + literal headers of symbols."""
    target = Path(primitives_path) if primitives_path is not None else (ROOT / "primitives.py")
    if target.is_symlink() or not target.is_file():
        raise FileNotFoundError(f"Primitives module not found: {target}")
    source = target.read_text(encoding="utf-8")
    lines = source.splitlines()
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
                constants[name] = summarize_structured_value(
                    raw_val, max_enum_values=max_enum_values, max_patterns=max_patterns
                )
        elif isinstance(stmt, ast.FunctionDef) and not stmt.name.startswith("_"):
            start_line, end_line = _node_line_bounds(stmt)
            symbols[stmt.name] = {
                "kind": "function",
                "start_line": start_line,
                "end_line": end_line,
                "signature": _extract_literal_header(lines, stmt),
            }
        elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
            start_line, end_line = _node_line_bounds(stmt)
            methods: dict[str, dict] = {}
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                    m_start, m_end = _node_line_bounds(item)
                    methods[item.name] = {
                        "start_line": m_start,
                        "end_line": m_end,
                        "signature": _extract_literal_header(lines, item, strip_indent=True),
                    }
            symbols[stmt.name] = {
                "kind": "class",
                "start_line": start_line,
                "end_line": end_line,
                "signature": _extract_literal_header(lines, stmt),
                "methods": methods,
            }

    return {
        "source_sha256": sha256_text(source),
        "line_count": len(lines),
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
        if declared_subpaths is not None and any(s.strip("/") for s in declared_subpaths):
            raise ValueError(f"Single-file asset {root} only accepts [''] in data_access")
        manifests: dict[str, dict] = {}
        tables: dict[str, dict] = {}
        if _subpath_allowed("", declared_subpaths):
            if root.name in MANIFEST_FILENAMES and root.stat().st_size <= DEFAULT_MAX_MANIFEST_BYTES:
                manifests[root.name] = {
                    "sha256": sha256_file(root),
                    "bytes": root.stat().st_size,
                    "fields": summarize_structured_value(
                        read_json(root), max_enum_values=max_enum_values, max_patterns=max_patterns
                    ),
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

    if declared_subpaths is not None:
        root_resolved = root.resolve()
        for raw_sub in declared_subpaths:
            rel_sub = raw_sub.strip("/")
            if not rel_sub:
                continue
            cand = (root / rel_sub).resolve()
            if not cand.is_relative_to(root_resolved) or not (root / rel_sub).exists():
                raise ValueError(f"Declared asset subpath {raw_sub!r} does not exist under {root}")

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
                    "fields": summarize_structured_value(
                        read_json(entry), max_enum_values=max_enum_values, max_patterns=max_patterns
                    ),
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
            "claim_id_source": "plan.locked.json:/claims",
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
        "primitives": inspect_primitives_contract(
            primitives_path, max_enum_values=max_enum_values, max_patterns=max_patterns
        ),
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


def _resolve_symbol_line_span(primitives_meta: dict, sym_query: str) -> tuple[int, int] | None:
    symbols = primitives_meta.get("symbols", {})
    if sym_query in symbols:
        entry = symbols[sym_query]
        return int(entry["start_line"]), int(entry["end_line"])
    if "." in sym_query:
        cls_name, _, meth_name = sym_query.partition(".")
        cls_entry = symbols.get(cls_name)
        if isinstance(cls_entry, dict) and meth_name in (cls_entry.get("methods") or {}):
            m_entry = cls_entry["methods"][meth_name]
            return int(m_entry["start_line"]), int(m_entry["end_line"])
    return None


def _resolve_json_selector(source_name: str, document: dict, selector: str) -> tuple[str, object]:
    if selector == "" or selector.startswith("/"):
        return selector, _resolve_json_pointer(document, selector)

    if source_name == REPO_CONTRACT_FILENAME:
        if selector == "runtime":
            return "/runtime_contract", document["runtime_contract"]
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


def _extract_line_range(text: str, selector: str) -> tuple[str, str]:
    lines = text.splitlines()
    span = selector.partition(":")[2]
    start_s, sep, end_s = span.partition("-")
    if not sep or not start_s.isdigit() or not end_s.isdigit():
        raise ValueError(f"Line selector must be 'lines:<start>-<end>', got {selector!r}")
    start, end = int(start_s), int(end_s)
    if not 1 <= start <= end <= len(lines):
        raise ValueError(f"Line range {start}-{end} out of bounds (1..{len(lines)})")
    return f"lines:{start}-{end}", "\n".join(lines[start - 1:end])


def _extract_spec_slice(spec_text: str, selector: str) -> tuple[str, str]:
    lines = spec_text.splitlines()
    if selector == "":
        return f"lines:1-{len(lines)}", spec_text
    if selector.startswith("lines:"):
        return _extract_line_range(spec_text, selector)
    if selector.startswith("section:"):
        query = re.sub(r"^#+\s*", "", selector.partition(":")[2].strip())
        if not query:
            raise ValueError("Empty section selector")
        sections = parse_spec_sections(spec_text)
        exact_num = [s for s in sections if s.get("number") == query]
        if len(exact_num) == 1:
            chosen = exact_num[0]
        elif len(exact_num) > 1:
            raise ValueError(
                f"Ambiguous section number {query!r}; matched {[s['heading'] for s in exact_num]}"
            )
        else:
            exact_head = [s for s in sections if s["heading"] == query]
            if len(exact_head) == 1:
                chosen = exact_head[0]
            elif len(exact_head) > 1:
                raise ValueError(
                    f"Ambiguous section heading {query!r}; matched {[s['heading'] for s in exact_head]}"
                )
            else:
                raise KeyError(f"Section {query!r} not found in spec document")
        s_line, e_line = chosen["start_line"], chosen["end_line"]
        return f"lines:{s_line}-{e_line}", "\n".join(lines[s_line - 1:e_line])
    raise ValueError(f"Unsupported spec selector {selector!r}; use 'section:<id>' or 'lines:<start>-<end>'")


def _load_verified_locked_source(
    run_root: Path,
    canonical_source: str,
    *,
    primitives_path: Path | None = None,
    spec_path: Path | None = None,
) -> tuple[str, object]:
    """Load and hash-verify a locked source without mutating any input file."""
    if canonical_source == "primitives.py":
        target = primitives_path if primitives_path is not None else (ROOT / "primitives.py")
        if target.is_symlink() or not target.is_file():
            raise FileNotFoundError(f"Locked primitives file not found: {target}")
        text = target.read_text(encoding="utf-8")
        digest = sha256_text(text)
        rc_path = run_root / REPO_CONTRACT_FILENAME
        if rc_path.is_file():
            expected = read_json(rc_path).get("primitives", {}).get("source_sha256")
            if expected and expected != digest:
                raise ValueError("primitives.py SHA256 disagrees with repo_contract.locked.json")
        inputs_path = run_root / "inputs.json"
        if inputs_path.is_file():
            expected_in = read_json(inputs_path).get("primitives.py")
            if expected_in and expected_in != digest:
                raise ValueError("primitives.py SHA256 disagrees with inputs.json")
        return digest, text

    if canonical_source in {"laion_spec.md", "generic_neuro_spec.md"}:
        default_rel = f"prompts/{canonical_source}"
        target = spec_path if spec_path is not None else (ROOT / default_rel)
        if target.is_symlink() or not target.is_file():
            raise FileNotFoundError(f"Locked spec file not found: {target}")
        text = target.read_text(encoding="utf-8")
        digest = sha256_text(text)
        rc_path = run_root / REPO_CONTRACT_FILENAME
        if rc_path.is_file():
            expected = read_json(rc_path).get("spec", {}).get("source_sha256")
            if expected and expected != digest:
                raise ValueError(f"{canonical_source} SHA256 disagrees with repo_contract.locked.json")
        inputs_path = run_root / "inputs.json"
        if inputs_path.is_file():
            in_doc = read_json(inputs_path)
            expected_in = (
                in_doc.get("domain_spec")
                if canonical_source == "generic_neuro_spec.md"
                else in_doc.get("laion_spec") or in_doc.get("domain_spec")
            )
            if expected_in and expected_in != digest:
                raise ValueError(f"{canonical_source} SHA256 disagrees with inputs.json")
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
    primitives_path: Path | str | None = None,
    spec_path: Path | str | None = None,
) -> list[dict]:
    """Extract verbatim slices on demand from locked sources and log to `prompt_manifest.json`.

    Never creates static slice files on disk. Preserves pre-existing keys in
    `prompt_manifest.json`, deduplicates identical slice records, and enforces SHA256
    consistency across calls.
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

    resolved_primitives = Path(primitives_path) if primitives_path is not None else None
    resolved_spec = Path(spec_path) if spec_path is not None else None
    source_cache: dict[str, tuple[str, object]] = {}
    extracted: list[dict] = []

    def _get_source(name: str) -> tuple[str, object]:
        if name not in source_cache:
            source_cache[name] = _load_verified_locked_source(
                root, name, primitives_path=resolved_primitives, spec_path=resolved_spec
            )
        return source_cache[name]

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
        source_sha256, payload = _get_source(canonical_source)

        if canonical_source in {"laion_spec.md", "generic_neuro_spec.md"}:
            assert isinstance(payload, str)
            resolved_pointer, slice_text = _extract_spec_slice(payload, selector)
        elif canonical_source == "primitives.py":
            assert isinstance(payload, str)
            if selector == "":
                prim_lines = payload.splitlines()
                resolved_pointer, slice_text = f"lines:1-{len(prim_lines)}", payload
            elif selector.startswith("lines:"):
                resolved_pointer, slice_text = _extract_line_range(payload, selector)
            elif selector.startswith("symbol:"):
                _, rc_doc = _get_source(REPO_CONTRACT_FILENAME)
                assert isinstance(rc_doc, dict)
                sym = selector.partition(":")[2]
                span = _resolve_symbol_line_span(rc_doc.get("primitives", {}), sym)
                if span is None:
                    raise KeyError(f"Symbol {sym!r} not found in locked primitives index")
                s_line, e_line = span
                prim_lines = payload.splitlines()
                resolved_pointer = f"lines:{s_line}-{e_line}"
                slice_text = "\n".join(prim_lines[s_line - 1:e_line])
            else:
                raise ValueError(f"Unsupported primitives selector {selector!r}")
        elif canonical_source == REPO_CONTRACT_FILENAME and selector.startswith("symbol:"):
            assert isinstance(payload, dict)
            sym = selector.partition(":")[2]
            prim_meta = payload.get("primitives", {})
            span = _resolve_symbol_line_span(prim_meta, sym)
            if span is not None:
                prim_sha, prim_text = _get_source("primitives.py")
                assert isinstance(prim_text, str)
                s_line, e_line = span
                prim_lines = prim_text.splitlines()
                if not 1 <= s_line <= e_line <= len(prim_lines):
                    raise ValueError(f"Locked symbol {sym!r} line span {s_line}-{e_line} out of bounds")
                canonical_source = "primitives.py"
                source_sha256 = prim_sha
                resolved_pointer = f"lines:{s_line}-{e_line}"
                slice_text = "\n".join(prim_lines[s_line - 1:e_line])
            elif sym in prim_meta.get("constants", {}):
                resolved_pointer = f"/primitives/constants/{_escape_pointer_token(sym)}"
                slice_text = compact_verbatim_json(prim_meta["constants"][sym])
            else:
                raise KeyError(f"Symbol {sym!r} not found in repo_contract.locked.json")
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
    seen_keys = {
        (rec.get("consumer"), rec.get("source"), rec.get("selector"), rec.get("slice_sha256"))
        for rec in recorded_slices if isinstance(rec, dict)
    }
    for entry in extracted:
        dedup_key = (entry["consumer"], entry["source"], entry["selector"], entry["slice_sha256"])
        if dedup_key not in seen_keys:
            recorded_slices.append({k: v for k, v in entry.items() if k != "text"})
            seen_keys.add(dedup_key)

    atomic_json(manifest_target, manifest)
    return extracted


def extract_slice(
    run_root: Path | str,
    source: str,
    selector: str,
    *,
    consumer: str = "host",
    manifest_path: Path | str | None = None,
    primitives_path: Path | str | None = None,
    spec_path: Path | str | None = None,
) -> dict:
    """Convenience wrapper to extract and record a single verbatim slice."""
    return extract_slices(
        run_root,
        [(source, selector)],
        consumer=consumer,
        manifest_path=manifest_path,
        primitives_path=primitives_path,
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
    slc.add_argument("--primitives", type=Path, default=None)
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
        args.run_root,
        specs,
        consumer=args.consumer,
        manifest_path=args.manifest,
        primitives_path=args.primitives,
        spec_path=args.spec,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
