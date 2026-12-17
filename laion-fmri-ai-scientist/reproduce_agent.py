"""Single-paper LAION reproduction CLI. Agent-written code runs inside Docker."""
from __future__ import annotations

import argparse
import ast
import base64
import collections
import copy
import csv
import datetime
import difflib
import hashlib
import itertools
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Mapping

from stage_validation import FitStageFailure, StageExecutionFailure
from llm import LLMClient, LLMContextLimit, LLMError
from primitives import (
    FACE_ROIS, MAIN_ROIS, SUPPORTED_TESTS, atomic_json, atomic_text, brain_bundle_digest, canonical_sha256,
    check_stat_reachability, read_json, sha256_file, vision_assets,
)


ROOT = Path(__file__).resolve().parent
LAION_IMAGE_COUNT = 25_052
LAION_DEFAULT_FEATURE_DIMS = {"resnet50": 2048, "clip": 1024, "dinov2": 1024}
FORBIDDEN_NAMES = {
    "LAION复现参考", "上下文备份.md", "LAION生成实验自动复现规范.md",
    "results", "output", "review_sets", "paper_gemini", "_buggy_v1", "presentation_assets",
    "nsd", "nsddata_betas", "nsd_preprocessed",
    "nsd_preprocessed_face_rois", "nsd_preprocessed_session_z",
}
IDENTIFIER = re.compile(r"[a-z0-9_|]{1,80}")
EXECUTION_CONTEXT_BYTES = 96_000
STAGED_EXECUTION_CONTEXT_BYTES = 240_000
FINAL_AUDIT_SCOPE = "冻结代码、正式复跑结果和锁定计划；原论文由规划审查核对。"
VERDICTS = {"fully", "mostly", "partially", "mostly not", "not at all", "unclear"}
PARAMS = {
    "list_files": {"path": "string"},
    "read_file": {"path": "string", "start": "integer", "end": "integer"},
    "write_file": {"path": "string", "content": "string"},
    "edit_file": {"path": "string", "old": "string", "new": "string"},
    "run_check": {},
    "run_experiment": {},
}


def json_object(message):
    value = json.loads(message["content"])
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def relative_file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("File must be inside its designated directory")
    return path


def _is_forbidden_segment(name: str) -> bool:
    low = name.lower()
    return name in FORBIDDEN_NAMES or low.startswith("paper_source")


def verify_allowed_path(path: Path, allow_roots: list[Path]) -> Path:
    resolved = path.resolve(strict=True)
    for part in resolved.parts:
        if _is_forbidden_segment(part):
            raise ValueError(f"Path touches benchmark-isolated or cross-dataset material: {part}")
    if resolved == ROOT or resolved in ROOT.parents:
        raise ValueError("Cannot mount project root or its ancestor directories")
    if allow_roots and not any(resolved.is_relative_to(root) for root in allow_roots):
        raise ValueError(f"Input path {resolved} is outside --allow-root directories")
    return resolved


def split_checklist(text: str) -> tuple[str, str]:
    _, sep, rest = text.partition("<!-- PLAN_REVIEW -->")
    if not sep:
        return text, text
    plan_part, sep2, final_part = rest.partition("<!-- FINAL_REVIEW -->")
    return plan_part.strip(), (final_part.strip() if sep2 else plan_part.strip())


def file_map(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in {root}: {path.name}")
        if path.is_file():
            files[str(path.relative_to(root))] = sha256_file(path)
        elif not path.is_dir():
            raise ValueError(f"Expected a regular file or directory: {path.name}")
    return files


def asset_digest(path: Path) -> str:
    if path.is_file():
        return sha256_file(path)
    for name in ("bundle_manifest.json", "weights_manifest.json", "package_manifest.json", "run_manifest.json"):
        manifest = path / name
        if manifest.is_file():
            return f"manifest:{sha256_file(manifest)}"
    st = path.stat()
    return f"dir:{path}:{st.st_mtime_ns}"


def asset_depth(path: Path) -> int:
    """Directory levels the planner sees; early-stops at 81 files to avoid unbounded scans."""
    try:
        total = sum(1 for _ in itertools.islice((p for p in path.rglob("*") if p.is_file()), 81))
    except OSError:
        total = 81
    return 3 if total <= 80 else 2


def asset_listing(path: Path, *, max_children: int = 8, max_depth: int | None = None,
                  max_chars: int = 700) -> str:
    """Bounded directory tree generated from disk, shared by planner and reviewer prompts.

    Depth adapts to size: small bundles are expanded deeply enough to reveal ROI/session
    layout, large bundles stop early and let max_chars bound the result.
    """
    if max_depth is None:
        max_depth = asset_depth(path)
    out: list[str] = []
    budget = [max_chars]

    def _visible(node: Path) -> list[Path]:
        return [
            p for p in node.iterdir()
            if not p.name.startswith(".") and not _is_forbidden_segment(p.name)
        ]

    def walk(node: Path, prefix: str, depth: int) -> None:
        try:
            entries = sorted(_visible(node), key=lambda p: (p.is_file(), p.name))
        except OSError:
            out.append(f"{prefix}<unreadable>")
            budget[0] = 0
            return
        shown = entries[:max_children]
        parts = []
        for entry in shown:
            if entry.is_dir():
                try:
                    names = sorted(x.name for x in _visible(entry))
                except OSError:
                    names = []
                if depth + 1 >= max_depth and 0 < len(names) <= max_children:
                    parts.append(f"{entry.name}/ ({len(names)}): {', '.join(names)}")
                else:
                    parts.append(f"{entry.name}/ ({len(names)})")
            else:
                parts.append(entry.name)
        line = prefix + ", ".join(parts)
        if len(entries) > len(shown):
            line += f", …(+{len(entries) - len(shown)})"
        budget[0] -= len(line) + 1
        out.append(line)
        if budget[0] <= 0 or depth + 1 >= max_depth:
            return
        for entry in shown:
            if entry.is_dir():
                walk(entry, prefix + "  ", depth + 1)
                if budget[0] <= 0:
                    return

    walk(path, "", 0)
    return "\n".join(out)


def paper_text(path: Path) -> str:
    if path.suffix.lower() != ".pdf":
        return path.read_text(encoding="utf-8")
    if not shutil.which("pdftotext"):
        raise RuntimeError("pdftotext is required to extract PDF papers")
    pdf = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"],
        capture_output=True, check=True, text=True,
    ).stdout
    pages = [f"PAGE {i}\n{text}" for i, text in enumerate(pdf.split("\f"), 1) if text.strip()]
    if not pages:
        raise ValueError("PDF contains no extractable text. Supply an OCR text version.")
    return "\n".join(pages)


PAPER_EXCERPT_CHARS = 45000
_STRONG_HINT = re.compile(
    r"(materials and methods|\bmethods\b|statistical analys|data availability|participants?|"
    r"stimuli|apparatus|procedure|experimental design|imaging params|preprocess)", re.I)
_SECTION_HINT = re.compile(
    r"(abstract|introduction|\bresults?\b|discussion|analys[ei]s|analyses|decoding|"
    r"encoding model|\brois?\b)", re.I)
_CAPTION_HINT = re.compile(r"((?:Figure|Fig\.|Table)\s*\d+[a-z]?[.:\s])", re.I)


def paper_excerpt(text: str, *, budget_chars: int = PAPER_EXCERPT_CHARS) -> tuple[str, dict]:
    """Keep title/abstract, method-and-result pages and captions; drop the rest. Deterministic."""
    starts = [(m.start(), int(m.group(1))) for m in re.finditer(r"(?m)^PAGE (\d+)$", text)]
    pages = []
    for index, (position, number) in enumerate(starts):
        end = starts[index + 1][0] if index + 1 < len(starts) else len(text)
        pages.append((number, text[position:end]))
    if not pages:
        pages = [(1, text)]
    # 两轮填充：先保方法/数据可得性等硬性页，再按页序补结果讨论，最后才用剩余预算填其余页。
    # 按索引而非页号处理，容忍抽取产生重复页号。
    records = [{"number": number, "body": body, "index": index}
               for index, (number, body) in enumerate(pages)]
    for record in records:
        record["tier"] = (0 if record["number"] == 1 or _STRONG_HINT.search(record["body"])
                          else 1 if _SECTION_HINT.search(record["body"]) else 2)
    chosen, used = set(), 0
    for level in (0, 1, 2):
        for record in sorted((r for r in records if r["tier"] == level), key=lambda r: r["index"]):
            if record["number"] != 1 and used + len(record["body"]) > budget_chars:
                continue
            chosen.add(record["index"])
            used += len(record["body"])
    picked = sorted((r for r in records if r["index"] in chosen), key=lambda r: r["index"])
    emitted = [r["number"] for r in picked]
    out = [r["body"] for r in picked]
    dropped = {r["number"]: r["body"] for r in records if r["index"] not in chosen}
    excerpt = "\n".join(out)
    captions = []
    for body in dropped.values():
        for match in _CAPTION_HINT.finditer(body):
            snippet = body[match.start():match.start() + 320].replace("\n", " ").strip()
            if snippet not in captions:
                captions.append(snippet)
    if captions:
        tail = ("\n\nFIGURE/TABLE CAPTIONS FROM OMITTED PAGES:\n"
                + "\n".join(f"- {item}" for item in captions[:12]))
        if len(excerpt) + len(tail) <= int(budget_chars * 1.15):
            excerpt += tail
    meta = {
        "pages_total": len(pages),
        "pages_kept": emitted,
        "pages_dropped": sorted(dropped),
        "captions_kept": len(captions),
        "chars_in": len(text),
        "chars_out": len(excerpt),
    }
    return excerpt, meta


def image_part(path: Path) -> dict:
    media_type = mimetypes.guess_type(path.name)[0]
    if media_type not in {"image/png", "image/jpeg", "image/webp"}:
        raise ValueError(f"Unsupported figure format: {path.name}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}}


def tool_schemas() -> list[dict]:
    descriptions = {
        "list_files": "List one directory level (pass '' for root overview, 'inputs/<asset>' or a subpath).",
        "read_file": "Read a focused UTF-8 range (inclusive 1-based, up to 400 lines or 8000 chars); narrow the range if truncated.",
        "write_file": "Create or overwrite a UTF-8 file in the candidate directory.",
        "edit_file": "Replace one exact unique substring `old` with `new` in a candidate file.",
        "run_check": "Run `bash reproduce.sh check` in sandbox; verifies the smoke table and locked checks.",
        "run_experiment": "Run `bash reproduce.sh full` after this exact code passes run_check.",
    }
    return [
        {"type": "function", "function": {
            "name": name,
            "description": descriptions[name],
            "parameters": {"type": "object", "properties": {
                key: {"type": kind} for key, kind in params.items()
            }, "required": list(params), "additionalProperties": False},
        }} for name, params in PARAMS.items()
    ]


def _compact_failed_write_reply(reply: dict, results: list) -> dict:
    calls = reply.get("tool_calls") or []
    if not calls:
        return reply
    res_by_id = {r.get("tool_call_id"): str(r.get("content", "")) for r in results if isinstance(r, dict)}
    changed = False
    new_calls = []
    for call in calls:
        fn = call.get("function") or {}
        raw_args = fn.get("arguments")
        res_text = res_by_id.get(call.get("id"), "")
        if (
            fn.get("name") in {"stage_write_file", "write_file"}
            and isinstance(raw_args, str)
            and len(raw_args) > 8_000
            and '"error"' in res_text
        ):
            try:
                parsed = json.loads(raw_args)
                path = parsed.get("path", "") if isinstance(parsed, dict) else ""
            except ValueError:
                path = ""
            slim = copy.deepcopy(call)
            slim["function"]["arguments"] = json.dumps(
                {"path": path, "content": f"<omitted failed write: {len(raw_args)} chars>"},
                ensure_ascii=False,
            )
            new_calls.append(slim)
            changed = True
        else:
            new_calls.append(call)
    if not changed:
        return reply
    return {**reply, "tool_calls": new_calls}


def execution_messages(
    prefix: list,
    turns: list,
    max_bytes: int | None,
    *,
    nudge: str = "Call tools until run_experiment succeeds.",
) -> list:
    """Build a request from a fixed prefix and tool turns (pure append-only when max_bytes is None)."""
    if max_bytes is None:
        out = list(prefix)
        for turn in turns:
            reply = _compact_failed_write_reply(turn["reply"], turn["results"])
            out.append(reply)
            out.extend(turn["results"])
            if not reply.get("tool_calls"):
                out.append({"role": "user", "content": nudge})
        return out

    def size(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    if size(prefix) > max_bytes:
        raise ValueError("Locked plan and execution instructions exceed the execution context budget")
    remaining = max_bytes - size(prefix)
    tail, retained = [], 0
    for turn in reversed(turns):
        reply = _compact_failed_write_reply(turn["reply"], turn["results"])
        block = [reply, *turn["results"]]
        if not reply.get("tool_calls"):
            block.append({"role": "user", "content": nudge})
        cost = size(block) + 1
        if cost > remaining:
            break
        tail.append(block)
        retained += 1
        remaining -= cost
    older = turns[:len(turns) - retained]
    notes = []
    if older:
        for turn in older[-6:]:
            calls = turn["reply"].get("tool_calls") or []
            for call, result in list(zip(calls, turn["results"]))[-3:]:
                try:
                    path = json.loads(call["function"]["arguments"]).get("path", "")
                    output = json.loads(result["content"])
                    outcome = str(output.get("error") or (
                        f"exit {output['exit_code']}" if "exit_code" in output else "completed"
                    ))
                except (KeyError, TypeError, ValueError, AttributeError):
                    path, outcome = "", "recorded"
                notes.append(f"{call['function']['name']} {str(path)[:100]}: {outcome[:200]}")
        summary = {"role": "user", "content": (
            f"Folded {len(older)} earlier execution turns. "
            "Files on disk are current; use targeted reads if needed.\n" + "\n".join(notes)
        )}
        while notes and size(summary) + 1 > remaining:
            notes.pop(0)
            summary["content"] = summary["content"].split("\n", 1)[0] + "\n" + "\n".join(notes)
        if size(summary) + 1 <= remaining:
            prefix = [*prefix, summary]
    return [*prefix, *(m for block in reversed(tail) for m in block)]


def _plan_type_error(name: str, expected: type, value) -> ValueError:
    """Explain a schema mismatch so the planner can patch the field without re-deriving the plan."""
    got = "missing" if value is None and name not in () else type(value).__name__
    detail = ""
    if isinstance(value, dict) and expected is list:
        keys = ", ".join(sorted(str(k) for k in value)[:6])
        detail = (f" — got a dict with keys [{keys}]; convert it to a list while preserving "
                  "the field's contents and intended element structure")
    elif isinstance(value, str) and expected is list:
        detail = " — got a single string; wrap it in a list"
    elif value is None:
        detail = " — the field is missing; add it"
    return ValueError(f"plan.{name} must be a {expected.__name__}; got {got}{detail}")


PLAN_REPAIR_PATH = re.compile(r"(?:plan\.)?([a-z_]+)(?:\[(\d+)\])?(?:\.([a-z_]+))?")
PLAN_REPAIR_ROOTS = {
    "plan_version", "domain", "claims", "rois", "conditions", "preprocessing_chain",
    "preprocessing", "experimental_units", "design", "resources", "observations",
    "analyses", "declarative_checks", "result_specs", "execution_policy",
    "paper_code_conflicts", "undisclosed_assumptions", "response_source", "protocol",
    "statistics", "seeds", "checks", "require_figures", "data_access", "untestable_claims",
}


def repair_paths(location: str, plan: dict) -> list[list]:
    """Locate the smallest plan object that can be edited without losing related fields."""
    paths = []
    claims = plan.get("claims") if isinstance(plan, dict) else None
    claim_index = ({item.get("id"): i for i, item in enumerate(claims)
                    if isinstance(item, dict) and isinstance(item.get("id"), str)}
                   if isinstance(claims, list) else {})
    for cid_match in re.finditer(r"(?:plan\.)?claims(?:\[['\"]?([A-Za-z0-9_|.-]+)['\"]?\]|\.([A-Za-z0-9_|-]+))", location):
        cid = cid_match.group(1) or cid_match.group(2)
        if cid in claim_index and ["claims", claim_index[cid]] not in paths:
            paths.append(["claims", claim_index[cid]])
    for match in PLAN_REPAIR_PATH.finditer(location):
        root, index, field = match.groups()
        if root not in PLAN_REPAIR_ROOTS and not (isinstance(plan, dict) and root in plan):
            continue
        if root == "claims" and index is None and any(p[0] == "claims" and len(p) == 2 for p in paths):
            continue
        path = [root]
        if index is not None:
            path.append(int(index))
        elif (field and root not in {"statistics", "claims", "seeds"}
              and isinstance(plan, dict) and isinstance(plan.get(root), dict) and field in plan[root]):
            path.append(field)
        if path not in paths:
            paths.append(path)
    if not paths:
        claim = re.search(r"\bClaim ([A-Za-z0-9_|-]+)\b", location)
        if claim and claim.group(1) in claim_index:
            paths = [["claims", claim_index[claim.group(1)]]]
        elif location.strip() in claim_index:
            paths = [["claims", claim_index[location.strip()]]]
    if not paths and "brain" in location.lower() and isinstance(plan, dict) and "response_source" in plan:
        paths = [["response_source"]]
    if not paths:
        raise ValueError(f"Cannot locate plan field for repair: {location[:200]}")
    return paths


def repair_context(plan: dict, paths: list[list]) -> list[dict]:
    fields = []
    for path in paths:
        if path == ["claims"]:
            claims = plan.get("claims")
            value = ({"existing_claim_ids": [item.get("id") if isinstance(item, dict) else None
                                             for item in claims], "count": len(claims)}
                     if isinstance(claims, list) else claims)
            fields.append({"path": path, "value": value})
            continue
        value = plan
        for key in path:
            if isinstance(value, dict):
                value = value.get(key)
            elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
                value = value[key]
            else:
                value = None
                break
        fields.append({"path": path, "value": value})
    return fields


def apply_plan_edits(plan: dict, edits: list, allowed: list[list]) -> dict:
    if not isinstance(edits, list) or not edits:
        raise ValueError("Planner must return a nonempty edits list")
    updated = copy.deepcopy(plan)
    for edit in edits:
        if not isinstance(edit, dict) or not isinstance(edit.get("path"), list):
            raise ValueError("Every edit needs a path array")
        path = edit["path"]
        if not any(path[:len(parent)] == parent for parent in allowed):
            raise ValueError(f"Edit outside reviewed fields: {path!r}")
        if "append" in edit:
            if path != ["claims"] or "value" in edit or not isinstance(edit["append"], list) or not edit["append"]:
                raise ValueError("Only claims accepts a nonempty append list")
            if not isinstance(updated.get("claims"), list):
                raise ValueError("Cannot append to plan.claims because it is not a list")
            updated["claims"].extend(edit["append"])
            continue
        if "value" not in edit:
            raise ValueError("Every replacement edit needs a value")
        target = updated
        for depth, key in enumerate(path[:-1]):
            if isinstance(target, dict) and isinstance(key, str):
                if key not in target and depth == 0 and key in {"seeds", "data_access"}:
                    target[key] = {}
                if key in target:
                    target = target[key]
                    continue
            elif isinstance(target, list) and type(key) is int and 0 <= key < len(target):
                target = target[key]
                continue
            raise ValueError(f"Edit path does not exist: {path!r}")
        key = path[-1]
        if isinstance(target, dict) and isinstance(key, str):
            target[key] = edit["value"]
        elif isinstance(target, list) and type(key) is int and 0 <= key < len(target):
            target[key] = edit["value"]
        else:
            raise ValueError(f"Edit path does not exist: {path!r}")
    original_claims = plan.get("claims")
    if not isinstance(original_claims, list):
        original_claims = []
    revised_claims = updated.get("claims", [])
    if not isinstance(revised_claims, list) or len(revised_claims) < len(original_claims):
        raise ValueError("Plan repair dropped an existing claim")
    editable_claims = {path[1] for path in allowed
                       if len(path) > 1 and path[0] == "claims" and type(path[1]) is int}
    for index, original in enumerate(original_claims):
        revised = revised_claims[index]
        if index not in editable_claims and revised != original:
            label = original.get("id", index) if isinstance(original, dict) else index
            raise ValueError(f"Plan repair changed unreviewed claim {label}")
    return updated


def _validate_laion_protocol_rois(response_source: str, protocol, rois: list) -> None:
    if response_source == "none" and protocol is not None:
        raise ValueError("Leave plan.protocol unset or change plan.response_source when no brain responses are analyzed")
    if response_source != "none" and protocol not in ("main", "face", "legacy_session"):
        raise ValueError(f"plan.protocol must be 'main', 'face', or 'legacy_session', got {protocol!r}")
    if (response_source != "none" and not rois) or any(
            not isinstance(r, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", r) for r in rois):
        bad = [r for r in rois if not isinstance(r, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", r)]
        raise ValueError(
            f"plan.rois must be a nonempty list of ROI names matching [A-Za-z0-9_-]"
            f" (got {rois!r}; offending entries {bad[:4]!r}); use the dataset ROI names "
            f"such as {list(MAIN_ROIS)}")
    if len(set(rois)) != len(rois):
        raise ValueError("plan.rois must not contain duplicates")
    if protocol == "main" and not set(rois) <= set(MAIN_ROIS):
        raise ValueError(f"plan.protocol='main' only allows ROIs {list(MAIN_ROIS)}, got {rois}")
    if protocol == "face" and not set(rois) <= set(FACE_ROIS):
        raise ValueError(f"plan.protocol='face' only allows ROIs {list(FACE_ROIS)}, got {rois}")
    if response_source in ("model", "both") and protocol != "main":
        raise ValueError("LAION Individual prediction (plan.response_source) supports only plan.protocol='main'")


def validate_plan(plan: dict, *, legacy_identifiers=False, domain=None) -> None:
    from experiment_plan import get_plan_version, validate_experiment_plan_v2

    if get_plan_version(plan) == 2:
        validate_experiment_plan_v2(plan, legacy_identifiers=legacy_identifiers)
        return
    if isinstance(plan.get("roi"), str) and "rois" not in plan:
        plan["rois"] = [plan["roi"]]
    expected = {
        "claims": list, "rois": list, "conditions": list, "preprocessing_chain": list,
        "paper_code_conflicts": list, "undisclosed_assumptions": list,
    }
    for name, kind in expected.items():
        if not isinstance(plan.get(name), kind):
            raise _plan_type_error(name, kind, plan.get(name))
    response_source = plan.get("response_source", "measured")
    if response_source not in ("measured", "model", "both", "none"):
        raise ValueError("plan.response_source must be measured, model, both, or none")
    protocol = plan.get("protocol")
    rois = plan["rois"]
    if (domain or plan.get("domain") or "laion_fmri") == "generic":
        if protocol is not None and (
                not isinstance(protocol, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", protocol)):
            raise ValueError("plan.protocol must be null or a short [A-Za-z0-9_.-] label in the generic domain")
        if any(not isinstance(r, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", r) for r in rois):
            raise ValueError("plan.rois entries must be strings matching [A-Za-z0-9_-]")
        if len(set(rois)) != len(rois):
            raise ValueError("plan.rois must not contain duplicates")
        if plan.get("declarative_checks") is not None:
            from declarative_checks import DeclarativeCheckError, validate_declarative_checks_spec
            try:
                validate_declarative_checks_spec(plan)
            except DeclarativeCheckError as exc:
                raise ValueError(f"{exc.error_code}: {exc}") from exc
    else:
        _validate_laion_protocol_rois(response_source, protocol, rois)
    if not plan["claims"]:
        raise ValueError("plan.claims must declare at least one claim")
    stats = plan.get("statistics", [])
    if not isinstance(stats, list):
        raise _plan_type_error("statistics", list, stats)
    for index, spec in enumerate(stats):
        if not isinstance(spec, dict):
            raise ValueError(f"statistics[{index}] must be an object; got {type(spec).__name__}")
        if spec.get("test") not in SUPPORTED_TESTS:
            raise ValueError(
                f"statistics[{index}].test={spec.get('test')!r} is not supported; "
                f"set it to one of: {', '.join(SUPPORTED_TESTS)} (or 'estimate' to run a "
                "declared custom method) and keep every other field as planned")
    ids = set()
    for claim in plan["claims"]:
        if not isinstance(claim, dict):
            raise ValueError(f"claims[{len(ids)}] must be an object; got {type(claim).__name__}")
        for key in ("id", "source", "prediction"):
            if not isinstance(claim.get(key), str) or not claim[key].strip():
                raise ValueError(
                    f"claims[{len(ids)}].{key} must be a nonempty string; got {claim.get(key)!r} "
                    "— fill it in and keep the rest of the claim unchanged")
        if claim["id"] in ids:
            raise ValueError(
                f"claims[{len(ids)}].id={claim['id']!r} is duplicated; give this claim a new id")
        controls = claim.get("control_metrics", [])
        if not isinstance(controls, list) or any(not isinstance(name, str) for name in controls):
            raise ValueError(f"claims[{len(ids)}].control_metrics must be a list of strings")
        metrics = [claim.get("primary_metric"), *controls]
        if "not_testable" in metrics:
            raise ValueError(
                f"Claim {claim['id']}: do not set primary_metric or control_metrics to 'not_testable' "
                "in the plan; declare the target [a-z0-9_|] metric identifier and explain why it "
                "cannot be tested in prediction."
            )
        if any(not isinstance(name, str) or not name.strip() or name != name.strip()
               for name in metrics) or len(set(metrics)) != len(metrics):
            raise ValueError(f"claims[{len(ids)}].primary_metric and control_metrics must be distinct nonempty names")
        if not legacy_identifiers and any(not IDENTIFIER.fullmatch(name) for name in metrics):
            raise ValueError(
                f"Claim {claim['id']}: primary_metric and control_metrics must use "
                "[a-z0-9_|] identifiers of 1–80 characters. Put descriptions in prediction."
            )
        ids.add(claim["id"])
    if plan.get("untestable_claims"):
        raise ValueError(
            "plan.untestable_claims is outside the results contract; move each entry into "
            "plan.claims with source, prediction, primary_metric and a reason it cannot be "
            "tested, then clear plan.untestable_claims. Preserve all existing claims."
        )
    seeds = plan.get("seeds", {})
    if not isinstance(seeds, dict) or any(type(seed) is not int or seed < 0 for seed in seeds.values()):
        raise ValueError("Optional seeds must map steps to nonnegative integers")
    checks = plan.get("checks", [])
    if not isinstance(checks, list) or any(not isinstance(check, str) or not check.strip() for check in checks):
        raise ValueError(
            "plan.checks must be a list of nonempty check names; got "
            f"{type(checks).__name__} {checks!r}"
            " — e.g. [\"metadata_image_ids_unique_nonempty\", \"train_test_image_id_disjoint\"]")
    if not legacy_identifiers and (len(checks) != len(set(checks)) or any(not IDENTIFIER.fullmatch(check) for check in checks)):
        raise ValueError("plan.checks must use distinct [a-z0-9_|] identifiers of 1–80 characters")
    if type(plan.get("require_figures", False)) is not bool:
        raise ValueError("require_figures must be a boolean")
    access = plan.get("data_access")
    if not isinstance(access, dict):
        raise _plan_type_error("data_access", dict, access)
    for asset_name, paths in access.items():
        if not isinstance(asset_name, str) or not asset_name.strip():
            raise ValueError("data_access keys must be nonempty asset names")
        if not isinstance(paths, list) or any(not isinstance(x, str) for x in paths):
            raise ValueError(f"data_access[{asset_name}] must be a list of relative subpaths")
        for entry in paths:
            if entry.startswith("/") or ".." in entry.split("/"):
                raise ValueError(f"data_access[{asset_name}] must use relative paths without '..': {entry!r}")


def validate_plan_evidence_feasibility(
    plan: dict,
    *,
    assets: dict[str, Path] | None = None,
    repo_contract: dict | None = None,
    catalog: dict | None = None,
) -> list[dict]:
    """Verify planned resource, capability (5-state), and declarative check feasibility for the mounted bundle."""
    del repo_contract
    from experiment_plan import effective_response_source, is_plan_v2

    response_source = effective_response_source(plan)
    issues: list[dict] = []
    if assets is not None:
        if response_source in {"model", "both"} and "brain" not in assets:
            issues.append({
                "code": "UNFULFILLABLE_PLAN_EVIDENCE",
                "paths": ["plan.response_source"],
                "problem": f"response_source={response_source!r} needs a mounted 'brain' encoder asset, but none is mounted.",
                "fix": "Change response_source to 'measured' or 'none', or mount the required encoder asset.",
            })
        access = plan.get("data_access")
        if (
            response_source != "none"
            and assets
            and isinstance(access, dict)
            and not any(access.get(name) for name in assets)
        ):
            issues.append({
                "code": "UNFULFILLABLE_PLAN_EVIDENCE",
                "paths": ["plan.data_access"],
                "problem": "response_source needs data, but plan.data_access declares no readable subpaths for any mounted asset.",
                "fix": "Declare the asset subpaths the analysis reads in plan.data_access, or set response_source to 'none'.",
            })
    has_claim_requires = any(
        isinstance(c, dict) and bool(c.get("requires"))
        for c in (plan.get("claims") or [])
    )
    if is_plan_v2(plan) or has_claim_requires:
        from capability_catalog import bind, discover

        eff_catalog = catalog
        if eff_catalog is None and assets is not None:
            eff_catalog = discover(assets, plan=plan)
        if eff_catalog is not None:
            contract = bind(plan, eff_catalog)
            issues.extend(contract.get("blocking_issues") or [])
            return issues
    if plan.get("declarative_checks") is not None:
        from declarative_checks import DeclarativeCheckError, validate_declarative_checks_spec
        try:
            validate_declarative_checks_spec(plan)
        except DeclarativeCheckError as exc:
            issues.append({
                "code": "INVALID_DECLARATIVE_SPEC",
                "paths": ["plan.declarative_checks"],
                "problem": str(exc),
                "fix": "Rewrite plan.declarative_checks to satisfy the supported rule schema.",
            })
    return issues


def load_results(path: Path, plan: dict, *, full=True) -> list[dict]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or invalid results file: {path.name}")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"claim_id", "metric", "value"} <= set(reader.fieldnames):
            raise ValueError(f"{path.name} requires columns claim_id, metric and value")
        rows = list(reader)
    by_claim = {claim["id"]: set() for claim in plan["claims"]}
    if not rows:
        raise ValueError(f"{path.name} is empty")
    for row in rows:
        claim_id, metric, value = (row[key] for key in ("claim_id", "metric", "value"))
        if claim_id not in by_claim or not metric or not metric.strip() or not value or not value.strip():
            raise ValueError(f"{path.name} contains untraceable rows")
        if metric in by_claim[claim_id]:
            raise ValueError(f"Duplicate result metric {claim_id}/{metric}")
        by_claim[claim_id].add(metric)
        if metric != "not_testable":
            try:
                finite = math.isfinite(float(value))
            except ValueError:
                finite = False
            if not finite:
                raise ValueError(f"Expected a finite numeric result for {claim_id}/{metric}")
    if full:
        for claim in plan["claims"]:
            actual = by_claim[claim["id"]]
            required = {claim["primary_metric"], *claim.get("control_metrics", [])}
            if actual != {"not_testable"} and ("not_testable" in actual or not required <= actual):
                raise ValueError(f"Incomplete evidence for {claim['id']}: missing {sorted(required - actual)}")
    return rows


def check_no_raw_data_io(code_dir: Path) -> None:
    for py in sorted(code_dir.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=py.name)
        np_aliases, pickle_aliases = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top == "h5py":
                        raise ValueError(f"{py.name} imports h5py directly; use primitives.load_input_h5 / primitives.load_features")
                    if top == "numpy":
                        np_aliases.add(alias.asname or "numpy")
                    if top == "pickle":
                        pickle_aliases.add(alias.asname or "pickle")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                if top == "h5py":
                    raise ValueError(f"{py.name} imports from h5py directly; use primitives.load_input_h5 / primitives.load_features")
                if top in {"numpy", "pickle"} and any(
                    a.name in {"load", "loads", "memmap", "fromfile"} for a in node.names
                ):
                    raise ValueError(f"{py.name} imports raw {top} loader; use primitives data layer")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in np_aliases and node.attr in {"load", "memmap", "fromfile"}:
                    raise ValueError(
                        f"{py.name} calls {node.value.id}.{node.attr} directly; "
                        "use primitives.load_input_* / load_stage_artifact / load_shard"
                    )
                if node.value.id in pickle_aliases and node.attr in {"load", "loads"}:
                    raise ValueError(f"{py.name} calls {node.value.id}.{node.attr} directly; use primitives data layer")
    for sh in sorted(code_dir.rglob("*.sh")):
        active = "\n".join(
            line.split("#", 1)[0] for line in sh.read_text(encoding="utf-8").splitlines()
        )
        if re.search(
            r"\b(np|numpy|pickle)\.(load|loads|memmap|fromfile)\b|\bfrom\s+(numpy|pickle)\s+import\b|\bh5py\b",
            active,
        ):
            raise ValueError(f"{sh.name} invokes raw numpy/pickle/h5py loader directly")


def verify_guards(
    guards_path: Path,
    plan: dict,
    *,
    full: bool,
    code_dir: Path | None = None,
    intermediate_stage: bool = False,
) -> dict:
    from experiment_plan import effective_response_source, is_plan_v2

    if code_dir is not None:
        check_no_raw_data_io(code_dir)
    source = effective_response_source(plan)
    guards = read_json(guards_path) if guards_path.is_file() else {}
    uses_measured = source in {"measured", "both"}
    protocols = guards.get("protocols_used") or []
    plan_v2 = is_plan_v2(plan)
    is_laion_protocol = (
        not plan_v2
        and plan.get("domain") != "generic"
        and plan.get("protocol") in {"main", "face", "legacy_session"}
    )
    if uses_measured and not is_laion_protocol and (plan_v2 or plan.get("domain") == "generic"):
        expected_protocols = list(protocols)
    else:
        expected_protocols = [plan.get("protocol")] if uses_measured else []
    if intermediate_stage:
        if protocols and protocols != expected_protocols:
            raise ValueError(f"Loaded response protocols {protocols} disagree with locked protocol or response_source")
    elif protocols != expected_protocols:
        raise ValueError(f"Loaded response protocols {protocols} disagree with locked protocol or response_source")
    events = guards.get("events", {})
    plan_rois = list(plan.get("rois") or [])
    predicted_rois = {event.get("roi") for event in events.get("predict_roi", [])}
    if predicted_rois - set(plan_rois) or (predicted_rois and source in {"measured", "none"}):
        raise ValueError("Brain predictions disagree with locked ROIs or response_source")
    if not intermediate_stage and source in {"model", "both"} and (
        not predicted_rois or full and predicted_rois != set(plan_rois)
    ):
        raise ValueError("Run must call predict_roi for the locked ROI(s)")
    passed_checks = {event.get("check") for event in events.get("analysis_check", [])}
    missing_checks = set(plan.get("checks", [])) - passed_checks
    if missing_checks:
        raise ValueError(f"Missing planned analysis checks: {sorted(missing_checks)}")
    if full:
        verify_statistical_events(guards_path, plan, mode="full")
    return guards


def verify_statistical_events(guards_path: Path, plan: dict, *, mode: str = "full") -> None:
    """Verify planned confirmatory statistical events.

    In `full` and `clean_verify` modes, EVERY planned built-in test must execute at the exact
    locked `n` and parameters, and any `deferred_statistic` event is strictly forbidden.
    In `check` mode ONLY, if `plan.execution_policy.check_sampling.defer_confirmatory_stats` is
    True, a planned test may be satisfied by an explicit `primitives.record_deferred_statistic(...)`
    guard event matching the test name and `planned_n` (while static AST guards still require the
    real statistical primitive call site in code).
    """
    from experiment_plan import plan_allows_deferred_check_stats

    events = read_json(guards_path).get("events", {}) if guards_path.is_file() else {}
    deferred_events = [ev for ev in (events.get("deferred_statistic") or []) if isinstance(ev, dict)]
    allow_deferred = (mode == "check") and plan_allows_deferred_check_stats(plan)

    if mode != "check" and deferred_events:
        raise ValueError(
            f"Deferred confirmatory statistics are forbidden in mode={mode!r}; "
            f"found deferred events {[e.get('test') for e in deferred_events]}"
        )

    for spec in plan.get("statistics", []):
        test = spec["test"]
        if test in {"estimate", "custom"}:
            continue
        expected = {"n": spec["n"], "alternative": spec.get("alternative", "two-sided")}
        if test == "within_subject_roi_permutation":
            expected["n_roi"] = spec["n_roi"]
        if test == "paired_tost":
            expected["margin"] = float(spec["margin"])
        if test in {"paired_t", "paired_tost"}:
            expected["alpha"] = float(spec.get("alpha", .05))
        ran_exact = any(all(event.get(k) == v for k, v in expected.items()) for event in events.get(test, []))
        def _deferred_matches(ev: dict) -> bool:
            if ev.get("test") != test or ev.get("planned_n") != spec["n"]:
                return False
            for k in ("alternative", "margin", "alpha", "n_roi"):
                if k in ev and k in expected and ev.get(k) != expected[k]:
                    return False
            return True

        deferred_ok = allow_deferred and any(_deferred_matches(ev) for ev in deferred_events)
        if not ran_exact and not deferred_ok:
            raise ValueError(f"Full run did not execute {test} with {expected}")
        family_size = spec.get("family_size", 1)
        if spec.get("correction") == "holm" and family_size > 1:
            holm_ran = any(event.get("family_size") == family_size for event in events.get("holm_adjust", []))
            holm_deferred = allow_deferred and (
                any(ev.get("test") == "holm_adjust" and ev.get("family_size") == family_size for ev in deferred_events)
                or any(
                    ev.get("test") == test
                    and ev.get("planned_n") == spec["n"]
                    and ev.get("family_size") == family_size
                    for ev in deferred_events
                )
            )
            if not holm_ran and not holm_deferred:
                raise ValueError(f"Full run did not execute Holm adjustment for family_size={family_size}")



def append_lesson(root: Path, status: str, note: str, *, retries: int = 0) -> None:
    record = {
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": status, "retries": retries, "note": note[:500],
    }
    path = root / "lessons.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_runtime(backend: str, runtime_arg: str) -> tuple[str, Path | None, str]:
    candidate = Path(runtime_arg).expanduser()
    chosen = ("bwrap" if candidate.exists() else "docker") if backend == "auto" else backend
    if chosen == "bwrap":
        if not shutil.which("bwrap"):
            raise RuntimeError("Bubblewrap (bwrap) is required for --backend bwrap.")
        resolved = candidate.resolve(strict=True)
        if resolved.is_file():
            env_root = resolved.parent.parent if resolved.parent.name == "bin" else resolved.parent
            py_bin = resolved
        else:
            env_root = resolved
            py_bin = (env_root / "bin/python").resolve(strict=True)
        return "bwrap", env_root, f"bwrap:{env_root}:{sha256_file(py_bin)}"
    if not shutil.which("docker"):
        raise RuntimeError("Docker is required for --backend docker.")
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", runtime_arg],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return "docker", None, image_id


_NON_INHERITABLE_GUARD_EVENTS = frozenset(SUPPORTED_TESTS) | {"holm_adjust", "analysis_check", "deferred_statistic"}
_INHERITABLE_GUARD_EVENTS = frozenset({"predict_roi"})


def merge_guards_files(upstream_dirs, target_output: Path) -> None:
    """Merge upstream loader/protocol provenance into target_output/guards.json.

    Never inherits downstream acceptance events (`analysis_check`, `holm_adjust`,
    or any test in `SUPPORTED_TESTS`) so `final` must earn its own checks and
    statistical verification events.
    """
    merged = {"called": [], "checks": {}, "protocols_used": [], "events": {}}
    found = False
    for dep_dir in upstream_dirs:
        gpath = Path(dep_dir) / "guards.json"
        if not gpath.is_file():
            continue
        found = True
        state = read_json(gpath)
        for name in state.get("called") or []:
            if name in _NON_INHERITABLE_GUARD_EVENTS:
                continue
            if name not in merged["called"]:
                merged["called"].append(name)
        for proto in state.get("protocols_used") or []:
            if proto not in merged["protocols_used"]:
                merged["protocols_used"].append(proto)
        for k, v in (state.get("checks") or {}).items():
            if k in _NON_INHERITABLE_GUARD_EVENTS:
                continue
            merged["checks"][k] = v
        for ev_name, items in (state.get("events") or {}).items():
            if ev_name not in _INHERITABLE_GUARD_EVENTS:
                continue
            bucket = merged["events"].setdefault(ev_name, [])
            for item in items or []:
                if item not in bucket:
                    bucket.append(item)
    if found:
        merged["upstream_provenance"] = {
            "called": list(merged["called"]),
            "protocols_used": list(merged["protocols_used"]),
        }
        atomic_json(target_output / "guards.json", merged)


_LAION_ASSET_NAMES = frozenset({"laion", "laion_main", "brain"})
_LAION_PATH_MARKERS = ("laion_voxelz_v1", "laion", "bundle_manifest.json")


def _detect_run_domain(requested: str, entries) -> str:
    """Resolve `laion_fmri` vs `generic`; `auto` stays LAION unless only non-LAION assets are mounted."""
    requested = str(requested or "auto")
    if requested in {"laion_fmri", "generic"}:
        return requested
    if requested != "auto":
        raise ValueError(f"Unknown domain {requested!r}")
    entries = list(entries or [])
    if not entries:
        return "laion_fmri"
    for entry in entries:
        name, _, source = entry.partition("=")
        if name in _LAION_ASSET_NAMES:
            return "laion_fmri"
        try:
            root = Path(source)
            if root.is_dir() and any((root / marker).exists() for marker in _LAION_PATH_MARKERS):
                return "laion_fmri"
            if (root / "stimuli" / "task-images_metadata.csv").is_file():
                return "laion_fmri"
        except OSError:
            continue
    return "generic"


class Reproduction:
    def __init__(self, args):
        if args.paper.suffix.lower() == ".pdf" and not shutil.which("pdftotext"):
            raise RuntimeError("pdftotext is required to parse PDF inputs.")
        self.args = args
        self.execution_mode = getattr(args, "execution_mode", "legacy")
        self.staged_coder = getattr(args, "staged_coder", "deepseek")
        self.staged_scheduler = getattr(args, "staged_scheduler", "kimi")
        self.worker_turns = getattr(args, "worker_turns", 12)
        self.backend, self.env_root, runtime_id = resolve_runtime(
            getattr(args, "backend", "auto"), args.runtime
        )
        self.root = args.output.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.allow_roots = [p.resolve(strict=True) for p in args.allow_root]
        if any(any(part in FORBIDDEN_NAMES for part in r.parts) for r in self.allow_roots):
            raise ValueError("--allow-root cannot point to reference answer directories")
        self.paper_path = verify_allowed_path(args.paper, self.allow_roots)
        self.figure_paths = [verify_allowed_path(p, self.allow_roots) for p in args.figure]
        self.code = self.root / "candidate"
        self.code.mkdir(exist_ok=True)
        self.work = self.root / "execution"
        self.work.mkdir(exist_ok=True)
        self.logs = self.root / "logs"
        self.logs.mkdir(exist_ok=True)
        entries = list(args.asset)
        self.domain = _detect_run_domain(getattr(args, "domain", "auto"), entries)
        if self.domain == "generic":
            spec_name, checklist_name = "generic_neuro_spec.md", "generic_checklist.md"
        else:
            spec_name, checklist_name = "laion_spec.md", "expert_checklist.md"
        self.spec_path = ROOT / "prompts" / spec_name
        self.spec = self.spec_path.read_text(encoding="utf-8")
        raw_checklist = (ROOT / "prompts" / checklist_name).read_text(encoding="utf-8")
        self.plan_checklist, self.final_checklist = split_checklist(raw_checklist)
        self.started = time.monotonic()
        self.retry_count = 0
        self.last_out_dir: Path | None = None
        self.assets = {}
        explicit_laion = any(entry.partition("=")[0] in {"laion", "laion_main"} for entry in entries)
        default_bundle = Path.home() / "projects/revision/laion_bundle"
        # Implicit LAION/brain mounts are a laion_fmri preset only. generic and
        # auto-detected non-LAION runs mount nothing that was not passed as --asset.
        use_default_bundle = self.domain == "laion_fmri" and not explicit_laion and default_bundle.is_dir()
        if use_default_bundle:
            self.allow_roots.append(default_bundle.resolve(strict=True))
            entries.append(f"laion={default_bundle}")
        default_brain = default_bundle.with_name("laion_individual_bundle")
        if (
            self.domain == "laion_fmri"
            and not any(entry.partition("=")[0] == "brain" for entry in entries)
            and default_brain.is_dir()
        ):
            self.allow_roots.append(default_brain.resolve(strict=True))
            entries.append(f"brain={default_brain}")
        rev = Path(os.environ.get("REVISION_ROOT", "/Users/isa/Desktop/revision")).resolve()
        for entry in entries:
            name, sep, source = entry.partition("=")
            if not sep or not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in self.assets:
                raise ValueError("Use unique --asset NAME=PATH entries")
            path = verify_allowed_path(Path(source), self.allow_roots)
            if path == self.root or path in self.root.parents or path == rev or path in rev.parents:
                raise ValueError("Mount specific data, code or weights, not run/REVISION_ROOT")
            if path.is_dir():
                contaminated = sorted(c.name for c in path.iterdir() if _is_forbidden_segment(c.name))
                if contaminated:
                    raise ValueError(f"Asset directory {path} contains forbidden/contaminated entries: {contaminated}")
            self.assets[name] = path
        laion_assets = self.assets.keys() & {"laion", "laion_main"}
        if len(laion_assets) > 1:
            raise ValueError("Choose one LAION data bundle")
        self.laion_asset = next(iter(laion_assets), None)
        self.laion_vision = vision_assets(self.assets[self.laion_asset]) if self.laion_asset else None
        if use_default_bundle:
            missing = []
            if self.laion_vision["stimuli"] != [LAION_IMAGE_COUNT, 3, 227, 227]:
                missing.append("stimuli_227 (pixels and order)")
            missing += [
                kind for kind, dim in LAION_DEFAULT_FEATURE_DIMS.items()
                if self.laion_vision["features"].get(kind) != [LAION_IMAGE_COUNT, dim]
            ]
            if missing:
                raise ValueError(f"Default LAION bundle {default_bundle} is incomplete or misaligned: {', '.join(missing)}")
        self.inputs = {
            "laion_vision": self.laion_vision,
            str(self.paper_path): sha256_file(self.paper_path),
            **{str(path): sha256_file(path) for path in self.figure_paths},
            **{f"asset:{name}": brain_bundle_digest(path, verify_contents=False) if name == "brain" else asset_digest(path)
               for name, path in self.assets.items()},
            "primitives.py": sha256_file(ROOT / "primitives.py"),
            "execution_mode": self.execution_mode,
            **({"staged_coder": self.staged_coder, "staged_scheduler": self.staged_scheduler}
               if self.execution_mode == "staged" else {}),
            "stage_modules": {name: sha256_file(ROOT / name) for name in (
                "capability_catalog.py", "declarative_checks.py", "experiment_plan.py", "host_execution.py",
                "kimi_coordinator.py", "performance_profiler.py", "prompt_composer.py", "staged_execution.py",
                "stage_review.py", "stage_validation.py", "structured_results.py", "task_memory.py",
                "task_staging.py", "beads_host.py", "prompt_assembler.py", "repo_contract.py",
            )},
            "runner": sha256_file(Path(__file__).resolve()),
            "laion_spec": hashlib.sha256(self.spec.encode()).hexdigest(),
            **({"domain": "generic", "domain_spec": hashlib.sha256(self.spec.encode()).hexdigest()}
               if self.domain == "generic" else {}),
            "expert_checklist": hashlib.sha256(raw_checklist.encode()).hexdigest(),
            "backend": self.backend,
            "runtime": runtime_id,
            "kimi_base_url": os.environ["KIMI_BASE_URL"].strip().rstrip("/"),
            "kimi_model": os.environ["KIMI_MODEL"].strip(),
            "deepseek_base_url": os.environ["DEEPSEEK_BASE_URL"].strip().rstrip("/"),
            "deepseek_model": os.environ["DEEPSEEK_MODEL"].strip(),
        }
        state_path = self.root / "inputs.json"
        if state_path.exists() and read_json(state_path) != self.inputs:
            raise ValueError("Run inputs changed. Use a new output directory.")
        atomic_json(state_path, self.inputs)
        self.kimi = LLMClient(
            os.environ["KIMI_BASE_URL"], os.environ["KIMI_API_KEY"], os.environ["KIMI_MODEL"],
            log_dir=self.logs / "kimi",
        )
        self.reviewer = LLMClient(
            os.environ["DEEPSEEK_BASE_URL"], os.environ["DEEPSEEK_API_KEY"],
            os.environ["DEEPSEEK_MODEL"], log_dir=self.logs / "deepseek",
        )
        self.repairer = LLMClient(
            os.environ["DEEPSEEK_BASE_URL"], os.environ["DEEPSEEK_API_KEY"],
            "deepseek-v4-flash",
            log_dir=self.logs / "repair",
            options={"reasoning_effort": "none"},
        )
        if self.kimi.hostname == self.reviewer.hostname or self.kimi.model.lower() == self.reviewer.model.lower():
            raise ValueError("Generation and review require distinct provider hosts and model families")
        if self.staged_coder == "deepseek":
            self.stage_coder = self.reviewer
            self.stage_reviewer = self.kimi
        else:
            self.stage_coder = self.kimi
            self.stage_reviewer = self.reviewer
        self.known_code = None

    def model(self, client: LLMClient, messages: list[dict], *, json_output=False, tools=None):
        used = self.kimi.total_tokens + self.reviewer.total_tokens + self.repairer.total_tokens
        remaining = self.args.tokens - used
        if remaining < 512 or time.monotonic() - self.started >= self.args.seconds:
            raise RuntimeError("Run budget exhausted")
        return client.complete(
            messages, tools=tools, json_output=json_output, max_tokens=min(65536, remaining),
            input_hashes=self.inputs,
        )

    def _validate_data_access(self, plan: dict) -> None:
        from experiment_plan import effective_response_source

        source = effective_response_source(plan)
        uses_brain = source in {"model", "both"}
        brain_available = "brain" in self.assets
        access = plan["data_access"]
        if set(access) != set(self.assets):
            raise ValueError(
                "plan.data_access must name every mounted asset exactly once; "
                f"mounted={sorted(self.assets)}, declared={sorted(access)}"
            )
        non_brain = set(self.assets) - {"brain"}
        if source in {"measured", "both"} and non_brain and not any(access.get(k) for k in non_brain):
            raise ValueError("plan.data_access declares no active readable data")
        if uses_brain and not brain_available:
            raise ValueError("Model predictions require an available brain bundle")
        if uses_brain and not access.get("brain"):
            raise ValueError("response_source needs brain but data_access['brain'] is empty")
        for asset_name, subpaths in access.items():
            root = self.assets[asset_name]
            for sub in subpaths:
                rel = sub.strip("/")
                if not rel:
                    continue
                if not root.is_dir():
                    raise ValueError(f"Asset {asset_name!r} is a single file; use [''] instead of {sub!r}")
                target = relative_file(root, rel)
                if any(_is_forbidden_segment(p) for p in Path(rel).parts):
                    raise ValueError(f"data_access[{asset_name!r}] subpath {sub!r} is forbidden")
                if not target.exists():
                    cands: list[str] = []
                    for d1 in sorted(root.iterdir()):
                        if d1.name.startswith(".") or _is_forbidden_segment(d1.name):
                            continue
                        cands.append(d1.name)
                        if d1.is_dir():
                            for d2 in sorted(d1.iterdir()):
                                if not d2.name.startswith(".") and not _is_forbidden_segment(d2.name):
                                    cands.append(f"{d1.name}/{d2.name}")
                    near = difflib.get_close_matches(rel, cands, n=4, cutoff=0.4) or cands[:8]
                    raise ValueError(
                        f"data_access[{asset_name!r}] subpath {sub!r} does not exist; "
                        f"closest valid paths: {near}"
                    )

    def schema_repair(self, error: str, plan: dict | None, response_text: str = "") -> dict:
        paths = repair_paths(error, plan) if plan is not None else []
        fields = repair_context(plan, paths) if plan is not None else []
        request = {
            "error": error[:1200], "affected_fields": fields,
            "response_excerpt": response_text[:1200] if plan is None else "",
        }
        if len(json.dumps(request, ensure_ascii=False)) > 16_000:
            raise ValueError("Schema repair context exceeds 16,000 characters; narrow the failing field")
        instruction = json_object(self.model(self.repairer, [
            {"role": "system", "content": self.spec + (
                "\nYou format deterministic plan-validation errors for a planner. "
                "Use only the supplied error and affected fields. Return one JSON object "
                "{\"instruction\": \"short, concrete correction\"}. "
                "Preserve scientific decisions. Never turn a confirmatory test into an estimate "
                "just to pass a statistical reachability check."
            )},
            {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
        ], json_output=True)).get("instruction")
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 1500:
            raise ValueError("Schema repair model must return a short instruction")
        return {"kind": "schema", "error": error[:1200], "instruction": instruction.strip(), "paths": paths}

    def plan_and_audit(self, revision_reason: str = "") -> tuple[dict, dict]:
        path = self.root / "plan.locked.json"
        state_path = self.root / "planning.state.json"
        if path.exists() and not revision_reason and not state_path.exists():
            plan = read_json(path)
            if not (self.root / "audit.json").is_file():
                raise ValueError("Locked plan lacks its audit record")
            audit = read_json(self.root / "audit.json")
            if audit.get("independent_model_review") is False:
                raise ValueError(
                    "Locked plan was produced by host structural --lock-and-check without independent model review; "
                    "use a fresh output directory or --revise-plan to run independent plan review"
                )
            if audit.get("plan_sha256") != sha256_file(path) or audit.get("verdict") != "PASS":
                raise ValueError("Audit and locked plan disagree")
            validate_plan(plan, legacy_identifiers=True)
            self._validate_data_access(plan)
            feasibility_issues = validate_plan_evidence_feasibility(plan, assets=self.assets)
            if feasibility_issues:
                detail = "; ".join(f"{it['code']}: {it['problem']} Fix: {it['fix']}" for it in feasibility_issues)
                raise ValueError(detail)
            preflight = check_stat_reachability(plan)
            if preflight["blocking_issues"]:
                raise ValueError(str(preflight["blocking_issues"]))
            if plan.get("response_source", "measured") in {"model", "both"}:
                brain_bundle_digest(self.assets["brain"])
            return plan, preflight
        paper, excerpt_meta = paper_excerpt(paper_text(self.paper_path))
        atomic_json(self.root / "paper_excerpt.json", excerpt_meta)
        def _asset_block(name, path):
            head = f"/inputs/{name} -> ({'dir' if path.is_dir() else path.name})"
            if not path.is_dir():
                return head
            tree = asset_listing(path)
            return head + "\n" + "\n".join("    " + line for line in tree.splitlines()) if tree else head
        available = "\n".join(_asset_block(name, path) for name, path in self.assets.items())
        from capability_catalog import bind, discover

        pre_catalog = discover(self.assets, run_root=self.root) if self.assets else discover({}, run_root=self.root)
        if pre_catalog.get("resources"):
            compact_res = [
                {
                    k: r[k]
                    for k in (
                        "id", "asset", "path", "kind", "format", "modality",
                        "columns", "rows_scanned", "shape", "axes", "unit",
                        "sampling_rate_hz", "has_time_axis", "reader_status", "unsupported_reason",
                    )
                    if k in r
                }
                for r in pre_catalog["resources"][:24]
            ]
            available += "\nVerified discovered catalog resources:\n" + json.dumps(compact_res, ensure_ascii=False)
        if pre_catalog.get("relations"):
            available += "\nVerified resource relations:\n" + json.dumps(pre_catalog["relations"][:12], ensure_ascii=False)
        if pre_catalog.get("capabilities"):
            cap_summary = {k: v.get("status") for k, v in sorted(pre_catalog["capabilities"].items())[:40]}
            available += "\nVerified catalog capabilities:\n" + json.dumps(cap_summary, ensure_ascii=False)
        if self.laion_vision:
            available += "\nVerified LAION image inputs: " + json.dumps(self.laion_vision, ensure_ascii=False)
        brain_available = "brain" in self.assets
        generic_domain = getattr(self, "domain", "laion_fmri") == "generic"
        if generic_domain:
            available += "\nGeneric domain preset: executability is governed strictly by verified catalog resources & capabilities."
        elif brain_available:
            available += ("\nOptional brain backend: LAION Individual five-model mean. ROI: " + ", ".join(MAIN_ROIS))
        else:
            available += "\nNo brain backend available. Choose measured or none."
        if generic_domain:
            from prompt_composer import compose_prompt

            composed_planner = compose_prompt(role="planner", catalog=pre_catalog, domain="generic")
            system = self.spec + "\n\n" + composed_planner["text"] + (
                "\nReturn a valid ExperimentPlan v2 JSON object with `plan_version`: 2 (and optional `domain`: \"generic\" preset). "
                "Required top-level fields: "
                "`plan_version`: 2, "
                "`experimental_units`: {\"inference\": str, \"observation\": str, \"grouping\"?: [str]}, "
                "`design`: {\"type\": \"within_subject\"|\"between_subject\"|\"mixed\"|\"longitudinal\"|\"repeated_measures\"|\"observational\"|\"simulation\", \"factors\"?: [...], \"conditions\"?: [...], \"split_unit\"?: str}, "
                "`conditions`: [...], "
                "`resources`: [{\"id\": str, \"asset\"?: str, \"path\"?: str, \"modality\"?: str}], "
                "`observations`: [{\"id\": str, \"resource\"?: str, \"measure\"?: str, \"extensions\"?: {...}}], "
                "`preprocessing`: [str|{\"id\": str, \"description\": str, \"inputs\"?: [str], \"outputs\"?: [str], \"derives\"?: [str]}], "
                "`analyses`: [{\"id\": str, \"method\": str, \"inputs\": [str], \"outputs\": [str], \"derives\"?: [str], \"extensions\"?: {...}}], "
                "`claims`: [{\"id\": str, \"source\": str, \"prediction\": str, \"primary_metric\": str, \"control_metrics\"?: [str], "
                "\"requires\": [str], \"evidence\": [str], \"expected_testability\"?: \"testable\"|\"not_testable\"}], "
                "`data_access`: {asset_name: [relative_subpaths]}. "
                "Each claim MUST explicitly list every required capability in `requires` (never omit required capabilities to bypass the host 5-state gate) "
                "and expected evidence in `evidence`. Never conflate UNSUPPORTED (engineering reader/runtime gap) with scientific not_testable. "
                "Optional fields: `statistics` (list of objects with `test` in "
                f"{SUPPORTED_TESTS}), `checks` (list of 1–80 char [a-z0-9_|] identifiers), "
                "`declarative_checks` (bound to stable logical `artifact_id`), `result_specs`, `execution_policy`, "
                "`paper_code_conflicts`, `undisclosed_assumptions`, `seeds`, `require_figures` (bool). "
                "primary_metric and control_metrics must be 1–80 char [a-z0-9_|] identifiers (never 'not_testable')."
            )
        else:
            response_instruction = (
                "Set response_source (measured|model|both|none) and protocol (main|face|legacy_session) for brain "
                "responses. Use none and omit protocol when analyzing no brain responses. "
            )
            system = self.spec + (
                "\nReturn JSON with claims [{id,source,prediction,primary_metric,control_metrics?:[str]}], "
                "primary_metric, each control_metrics entry and each check must be short literal "
                "identifiers (1–80 characters from a-z, 0-9, underscore or pipe). Put descriptions in prediction. "
                "rois [str], conditions [str|object], preprocessing_chain [str], paper_code_conflicts [str], "
                "undisclosed_assumptions [str] (all five must be JSON arrays/lists, never dicts). "
                + response_instruction +
                f"Optional statistics [{{\"test\": ...}}] must be a JSON list of objects with test in {SUPPORTED_TESTS} "
                "(never a dict); for custom, describe method, analysis unit and "
                "decision rule in method; for built-ins declare n, alternative, alpha and applicable parameters. "
                "A built-in test is read as confirmatory (decision=significance) unless you set "
                "decision=estimate for a purely descriptive number; only confirmatory tests must clear alpha. "
                "Only use seeds (object mapping step names to nonnegative ints), checks (list of names) "
                "and require_figures (bool) as the paper needs. "
                "Also return data_access: an object mapping EVERY mounted asset name to the list of relative "
                "subpaths your implementation needs ([] if the asset is not needed at all, \"\" for the whole "
                "asset). The executor can only read the subpaths you declare here, so declare exactly what the "
                "analysis touches and nothing broader."
            )
        content = [{"type": "text", "text": f"Available assets:\n{available}\nPaper:\n{paper}"}]
        content += [image_part(p) for p in self.figure_paths]
        if state_path.exists():
            state = read_json(state_path)
            plan, feedback, attempt = state["plan"], state["feedback"], state["attempt"]
        elif path.exists() and revision_reason:
            plan = read_json(path)
            feedback = {"kind": "review", "issues": [{"problem": revision_reason,
                         "fix": revision_reason}], "paths": repair_paths(revision_reason, plan)}
            attempt = 0
        else:
            plan, feedback, attempt = None, None, 0

        def checkpoint() -> None:
            atomic_json(state_path, {"plan": plan, "feedback": feedback, "attempt": attempt})

        if revision_reason and not state_path.exists():
            checkpoint()
        while True:
            attempt += 1
            if plan is None:
                response = self.model(self.kimi, [
                    {"role": "system", "content": system},
                    {"role": "user", "content": content + [{"type": "text", "text": (
                        feedback["instruction"] if feedback else revision_reason or "Plan the experiment."
                    )}]},
                ], json_output=True)
                try:
                    plan = json_object(response)
                    feedback = None
                    checkpoint()
                except (ValueError, KeyError, TypeError) as exc:
                    self.retry_count += 1
                    atomic_json(self.root / f"plan.invalid-{attempt}.json", {"error": str(exc)})
                    feedback = self.schema_repair(str(exc), None, str(response.get("content", "")))
                    checkpoint()
                    continue
            elif feedback is not None:
                fields = repair_context(plan, feedback["paths"])
                base_issues = (feedback["issues"] if feedback["kind"] == "review" else [
                    {"problem": feedback["error"], "fix": feedback["instruction"]}])
                issues_payload = ([*base_issues, feedback["edit_error"]]
                                  if feedback.get("edit_error") else base_issues)
                repair_request = {"issues": issues_payload, "allowed_fields": fields}
                if len(json.dumps(repair_request, ensure_ascii=False)) > 20_000:
                    raise ValueError("Plan repair request exceeds 20,000 characters; narrow review locations")
                response = self.model(self.kimi, [
                    {"role": "system", "content": (
                        "Return JSON {\"edits\":[{\"path\":[...],\"value\":...}]}. "
                        "To add missing claims, use {\"path\":[\"claims\"],\"append\":[...]}. "
                        "Change only paths within allowed_fields. Keep unreviewed claims unchanged "
                        "and retain the order and IDs of every existing claim. "
                        "Every claim needs {id,source,prediction,primary_metric,control_metrics?:[str]}; "
                        "primary_metric, each control_metrics entry and each check must be 1–80 char "
                        "[a-z0-9_|] identifiers (never 'not_testable'; put descriptions, formulas and "
                        "untestable reasons in prediction). "
                        f"Optional statistics use test in {SUPPORTED_TESTS}. "
                        "The program will merge these edits, run full local validation, and submit the "
                        "whole plan to the independent scientific reviewer."
                    )},
                    {"role": "user", "content": json.dumps(repair_request, ensure_ascii=False)},
                ], json_output=True)
                try:
                    plan = apply_plan_edits(plan, json_object(response).get("edits"), feedback["paths"])
                    feedback = None
                    checkpoint()
                except (ValueError, KeyError, TypeError) as exc:
                    self.retry_count += 1
                    atomic_json(self.root / f"plan.invalid-{attempt}.json", {"error": str(exc)})
                    feedback["edit_error"] = {"problem": str(exc),
                                              "fix": "Return valid edits within allowed_fields"}
                    checkpoint()
                    continue
            try:
                from experiment_plan import effective_response_source

                if getattr(self, "domain", "laion_fmri") == "generic" and plan.get("plan_version") != 2:
                    plan["domain"] = "generic"
                validate_plan(plan)
                uses_brain = effective_response_source(plan) in {"model", "both"}
                self._validate_data_access(plan)
                plan_catalog = discover(self.assets, run_root=self.root, plan=plan)
                plan_binding = bind(plan, plan_catalog, run_root=self.root)
                feasibility_issues = validate_plan_evidence_feasibility(
                    plan, assets=self.assets, catalog=plan_catalog
                )
                if feasibility_issues:
                    detail = "; ".join(
                        f"{it['code']} ({', '.join(it.get('paths') or [])}): {it['problem']} Fix: {it['fix']}"
                        for it in feasibility_issues
                    )
                    raise ValueError(detail)
                preflight = check_stat_reachability(plan)
                if preflight["blocking_issues"]:
                    raise ValueError(str(preflight["blocking_issues"]))
            except (ValueError, KeyError, TypeError) as exc:
                self.retry_count += 1
                atomic_json(self.root / f"plan.invalid-{attempt}.json", {"error": str(exc)})
                feedback = self.schema_repair(str(exc), plan)
                checkpoint()
                continue
            atomic_json(self.root / f"plan.attempt-{attempt}.json", plan)
            reviewer_catalog_view = {
                "modalities": plan_catalog.get("modalities") or [],
                "resources": [
                    {
                        k: r[k]
                        for k in (
                            "id", "asset", "path", "kind", "format", "modality",
                            "columns", "rows_scanned", "shape", "axes", "unit",
                            "sampling_rate_hz", "has_time_axis", "reader_status", "unsupported_reason",
                        )
                        if k in r
                    }
                    for r in (plan_catalog.get("resources") or [])[:24]
                ],
                "relations": (plan_catalog.get("relations") or [])[:12],
                "unsupported_resources": plan_catalog.get("unsupported_resources") or [],
                "uninspected_files": plan_catalog.get("uninspected_files") or [],
                "catalog_sha256": plan_catalog.get("catalog_sha256"),
            }
            reviewer_binding_view = {
                "plan_version": plan_binding.get("plan_version"),
                "state_counts": plan_binding.get("state_counts"),
                "bound_resources": plan_binding.get("bound_resources"),
                "claim_feasibility": plan_binding.get("claim_feasibility"),
                "capability_matrix": plan_binding.get("capability_matrix"),
                "engineering_gaps": plan_binding.get("engineering_gaps"),
                "testability_review_required": plan_binding.get("testability_review_required"),
                "contract_sha256": plan_binding.get("contract_sha256"),
            }
            reviewer_system = self.plan_checklist
            if generic_domain:
                from prompt_composer import compose_prompt

                composed_rev = compose_prompt(role="reviewer", catalog=plan_catalog, plan=plan, domain="generic")
                reviewer_system = self.plan_checklist + "\n\n" + composed_rev["text"]
            audit = json_object(self.model(self.reviewer, [
                {"role": "system", "content": reviewer_system},
                {"role": "user", "content": json.dumps({
                    "laion_spec": self.spec, "domain_spec": self.spec, "domain": getattr(self, "domain", "laion_fmri"),
                    "paper": paper, "paper_excerpt_meta": excerpt_meta,
                    "laion_vision": self.laion_vision,
                    "brain_available": brain_available, "plan": plan, "preflight": preflight,
                    "capability_catalog": reviewer_catalog_view,
                    "feasibility_binding": reviewer_binding_view,
                    "assets": {name: asset_listing(path) for name, path in self.assets.items()},
                }, ensure_ascii=False)},
            ], json_output=True))
            atomic_json(self.root / f"audit.attempt-{attempt}.json", audit)
            if audit.get("verdict") == "PASS" and audit.get("blocking_issues") == []:
                if uses_brain:
                    brain_bundle_digest(self.assets["brain"])
                staged = self.root / "plan.pending.json"
                atomic_json(staged, plan)
                work_dir = getattr(self, "work", self.root / "execution")
                work_dir.mkdir(parents=True, exist_ok=True)
                atomic_json(work_dir / "capability_catalog.json", plan_catalog)
                atomic_json(work_dir / "plan_binding.json", plan_binding)
                from prompt_composer import write_experiment_context

                exp_ctx = write_experiment_context(
                    self.root,
                    plan=plan,
                    catalog=plan_catalog,
                    binding=plan_binding,
                    domain=getattr(self, "domain", "laion_fmri"),
                    plan_path_override=staged,
                )
                atomic_json(self.root / "audit.json", {
                    **audit,
                    "plan_sha256": sha256_file(staged),
                    "catalog_sha256": plan_catalog.get("catalog_sha256"),
                    "contract_sha256": plan_binding.get("contract_sha256"),
                    "experiment_context_sha256": exp_ctx.get("context_sha256"),
                })
                staged.replace(path)
                state_path.unlink(missing_ok=True)
                return plan, preflight
            issues = audit.get("blocking_issues")
            if audit.get("verdict") != "REVISE" or not isinstance(issues, list) or not issues:
                raise ValueError("Plan reviewer must return PASS with no issues or REVISE with located blocking issues")
            paths = []
            compact_issues = []
            for issue in issues:
                if not isinstance(issue, dict) or not isinstance(issue.get("fix"), str) or not issue["fix"].strip():
                    raise ValueError("Plan reviewer must give a concrete fix for each blocking issue")
                locations = issue.get("paths") or [issue.get("where", "")]
                if not isinstance(locations, list) or not all(isinstance(x, str) for x in locations):
                    raise ValueError("Plan reviewer must locate each blocking issue by plan field")
                for location in locations:
                    for item in repair_paths(location, plan):
                        if item not in paths:
                            paths.append(item)
                compact_issues.append({
                    "paths": locations,
                    **{key: issue[key] for key in ("issue", "why", "fix", "evidence_ref", "evidence")
                       if isinstance(issue.get(key), str) and issue[key].strip()},
                })
            self.retry_count += 1
            feedback = {"kind": "review", "issues": compact_issues, "paths": paths}
            checkpoint()

    def _beads_pipeline_stages(self) -> tuple[list[dict], dict | None] | None:
        """Return (topo_sorted_reachable_intermediate_stages, final_task) from Beads if multi-stage DAG is present."""
        db_path = self.root / ".beads" / "beads.db"
        if not db_path.is_file():
            return None
        from beads_host import _SqliteBeadsBackend
        from stage_validation import get_intermediate_stage_info

        issues = _SqliteBeadsBackend(db_path).list_issues_ro()
        if not issues:
            return None
        inter_by_id: dict[str, dict] = {}
        final_task: dict | None = None
        by_id = {issue["id"]: issue for issue in issues}
        for issue in issues:
            info = get_intermediate_stage_info(self.root, issue["id"])
            if info is not None:
                meta = issue.get("metadata") or {}
                inter_by_id[issue["id"]] = {
                    **info,
                    "depends_on": list(issue.get("depends_on") or []),
                    "owned_files": list(meta.get("owned_files") or []),
                    "checks": list(meta.get("checks") or info.get("checks") or []),
                    "produces": list(meta.get("produces") or []),
                    "status": str(issue.get("status") or ""),
                }
            else:
                final_task = issue
        if len(inter_by_id) == 1 and "fit" in inter_by_id and inter_by_id["fit"]["legacy_fit"]:
            return None
        if final_task is not None:
            reachable: set[str] = {final_task["id"]}
            q = collections.deque([final_task["id"]])
            while q:
                cur = q.popleft()
                for dep in (by_id.get(cur) or {}).get("depends_on") or []:
                    if dep in by_id and dep not in reachable:
                        reachable.add(dep)
                        q.append(dep)
            inter_by_id = {tid: info for tid, info in inter_by_id.items() if tid in reachable}
        in_deg = {tid: 0 for tid in inter_by_id}
        children: dict[str, list[str]] = {tid: [] for tid in inter_by_id}
        for tid, info in inter_by_id.items():
            for dep in info["depends_on"]:
                if dep in inter_by_id:
                    children[dep].append(tid)
                    in_deg[tid] += 1
        queue = collections.deque(tid for tid in inter_by_id if in_deg[tid] == 0)
        ordered: list[dict] = []
        while queue:
            cur = queue.popleft()
            ordered.append(inter_by_id[cur])
            for nxt in children[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    queue.append(nxt)
        if len(ordered) != len(inter_by_id):
            raise ValueError("Cycle detected among intermediate artifact stages in Beads")
        return ordered, final_task

    def _attach_final_declarative_evidence(
        self,
        final_res: dict,
        *,
        code: Path,
        output: Path,
        ev_mode: str,
        final_id: str,
        upstream_outs: Mapping[str, Path] | None = None,
        stage_decl_reports: Mapping[str, dict] | None = None,
        produced_artifact_ids: list[str] | None = None,
        claimed_artifact_ids: list[str] | None = None,
        bind_all_in_mode: bool = False,
    ) -> None:
        if final_res.get("exit_code") != 0:
            return
        plan_path = self.root / "plan.locked.json"
        if not plan_path.is_file():
            return
        locked_plan = read_json(plan_path) or {}
        if not locked_plan.get("declarative_checks"):
            return
        from declarative_checks import (
            DeclarativeCheckError,
            assert_declarative_checks_pass,
            close_check_coverage,
        )

        try:
            final_decl = assert_declarative_checks_pass(
                locked_plan,
                task_id=final_id,
                out_dir=output,
                mode=ev_mode,
                upstream_out_dirs=upstream_outs,
                is_final=True,
                produced_artifact_ids=produced_artifact_ids,
                claimed_artifact_ids=claimed_artifact_ids,
                bind_all_in_mode=bind_all_in_mode,
            )
            all_tasks = dict(stage_decl_reports or {})
            all_tasks[final_id] = final_decl
            coverage = close_check_coverage(
                locked_plan,
                mode=ev_mode,
                reports=list(all_tasks.values()),
            )
        except DeclarativeCheckError as exc:
            raise StageExecutionFailure(
                f"Final stage {final_id!r} declarative check coverage failed: {exc.error_code}: {exc}",
                task_id=final_id,
            ) from exc
        decl_ev = {
            "version": 1,
            "mode": ev_mode,
            "final_task_id": final_id,
            "passed": bool(coverage["closed"]),
            "coverage": coverage,
            "tasks": all_tasks,
        }
        ev_dir = self.work / "evidence"
        ev_dir.mkdir(parents=True, exist_ok=True)
        code_short = canonical_sha256(file_map(code))[:16]
        ev_path = ev_dir / f"{ev_mode}-{code_short}-{uuid.uuid4().hex[:8]}.declarative_checks.json"
        atomic_json(ev_path, decl_ev)
        final_res["declarative_checks_evidence"] = decl_ev
        final_res["declarative_checks_evidence_path"] = ev_path.resolve().relative_to(self.root.resolve()).as_posix()
        final_res["declarative_checks_evidence_sha256"] = sha256_file(ev_path)

    def run_pipeline(self, code: Path, output: Path, shards: Path, mode: str, *, clean=False) -> dict:
        """Run upstream artifact stages in topological isolation and expose verified outputs read-only."""
        from performance_profiler import (
            capture_rusage_snapshot,
            diff_rusage_snapshot,
            evaluate_performance_bottlenecks,
            measure_dir_stats,
            record_stage_performance,
        )

        ev_mode = "clean_verify" if clean else mode
        gpu_used = bool(getattr(getattr(self, "args", None), "gpu", False))
        dag = self._beads_pipeline_stages()
        if dag is not None:
            inter_stages, final_task = dag
            if not inter_stages:
                final_id = final_task["id"] if final_task is not None else "final_pipeline"
                t0 = time.perf_counter()
                ru0 = capture_rusage_snapshot()
                in_bytes, _ = measure_dir_stats(code)
                res_single = self.run_container(code, output, shards, mode, read_only=True)
                wall_s = time.perf_counter() - t0
                ru_diff = diff_rusage_snapshot(ru0, capture_rusage_snapshot())
                out_bytes, out_count = measure_dir_stats(output)
                record_stage_performance(
                    self.root,
                    final_id,
                    mode=ev_mode,
                    wall_seconds=wall_s,
                    cpu_user_seconds=ru_diff["cpu_user_seconds"],
                    cpu_system_seconds=ru_diff["cpu_system_seconds"],
                    max_rss_mb=ru_diff["max_rss_mb"],
                    gpu_used=gpu_used,
                    input_bytes=in_bytes,
                    output_bytes=out_bytes,
                    output_file_count=out_count,
                    cache_hit=False,
                    exit_code=int(res_single.get("exit_code", 0)),
                )
                final_produces = list(((final_task or {}).get("metadata") or {}).get("produces") or []) or None
                self._attach_final_declarative_evidence(
                    res_single,
                    code=code,
                    output=output,
                    ev_mode=ev_mode,
                    final_id=final_id,
                    produced_artifact_ids=final_produces,
                )
                res_single["performance_summary"] = evaluate_performance_bottlenecks(self.root)
                return res_single
            from declarative_checks import DeclarativeCheckError, assert_declarative_checks_pass

            claimed_artifact_ids = list(dict.fromkeys(
                [str(item) for stage in inter_stages for item in (stage.get("produces") or [])]
                + [str(item) for item in (((final_task or {}).get("metadata") or {}).get("produces") or [])]
            )) or None
            from stage_validation import (
                GuardValidationError,
                _resolve_check_scope_files,
                _verify_stage_checks_static_and_runtime,
                resolve_dag_check_assignments,
            )

            plan_path = self.root / "plan.locked.json"
            plan_sha = sha256_file(plan_path)
            locked_plan = read_json(plan_path)
            freeze_manifest_path = self.root / "execution" / "freeze_manifest.json"
            freeze_files = (
                (read_json(freeze_manifest_path) or {}).get("files") or {}
                if freeze_manifest_path.is_file()
                else {}
            )
            dag_assignments = resolve_dag_check_assignments(
                self.root,
                locked_plan,
                final_task_id=final_task["id"] if final_task is not None else None,
            )
            owner_by_check = (dag_assignments or {}).get("owner_by_check") or {}
            has_upstream_checks = bool((dag_assignments or {}).get("has_upstream_checks"))

            cache = self.work / (f"clean-stages-{uuid.uuid4().hex}" if clean else "stage_outputs")
            cache.mkdir(exist_ok=True)
            stage_out_map: dict[str, Path] = {}
            stage_files_map: dict[str, dict] = {}
            stage_evidence_map: dict[str, dict] = {}
            stage_decl_reports: dict[str, dict] = {}
            for stage in inter_stages:
                tid = stage["task_id"]
                stage_dir = code / stage["stage_dir"]
                if not (stage_dir / "reproduce.sh").is_file():
                    raise ValueError(f"{stage['entry']} is required for stage {tid!r}")
                stage_checks = list(stage.get("checks") or [])
                stage_owned = list(stage.get("owned_files") or [])
                upstream_outs = {dep: stage_out_map[dep] for dep in stage["depends_on"] if dep in stage_out_map}
                upstream_hashes = {dep: stage_files_map[dep] for dep in upstream_outs}
                key = canonical_sha256({
                    "stage": tid, "code": file_map(stage_dir), "upstream": upstream_hashes,
                    "mode": mode, "inputs": self.inputs, "gpu": self.args.gpu, "plan": plan_sha,
                })
                record = cache / (key + ".json")
                in_bytes = measure_dir_stats(stage_dir)[0] + sum(
                    measure_dir_stats(p)[0] for p in upstream_outs.values()
                )
                if record.exists() and not clean:
                    t0 = time.perf_counter()
                    saved = read_json(record)
                    stage_out = cache / saved["directory"]
                    if stage_out.parent != cache or stage_out.is_symlink() or file_map(stage_out) != saved["files"]:
                        raise ValueError(f"Frozen artifacts for stage {tid!r} differ from the host record")
                    files = saved["files"]
                    out_bytes, out_count = measure_dir_stats(stage_out)
                    record_stage_performance(
                        self.root,
                        tid,
                        mode=ev_mode,
                        wall_seconds=time.perf_counter() - t0,
                        gpu_used=False,
                        input_bytes=in_bytes,
                        output_bytes=out_bytes,
                        output_file_count=out_count,
                        cache_hit=True,
                        exit_code=0,
                        stage_dir=stage.get("stage_dir"),
                    )
                else:
                    attempt = f"{tid}-{uuid.uuid4().hex[:12]}"
                    stage_out = cache / attempt
                    stage_out.mkdir()
                    stage_shards = cache / (attempt + "-shards")
                    stage_shards.mkdir()
                    if upstream_outs:
                        merge_guards_files(upstream_outs.values(), stage_out)
                    kwargs = {"stage_outputs": upstream_outs} if upstream_outs else {}
                    t0 = time.perf_counter()
                    ru0 = capture_rusage_snapshot()
                    result = self.run_container(stage_dir, stage_out, stage_shards, mode, read_only=True, **kwargs)
                    wall_s = time.perf_counter() - t0
                    ru_diff = diff_rusage_snapshot(ru0, capture_rusage_snapshot())
                    out_bytes, out_count = measure_dir_stats(stage_out)
                    record_stage_performance(
                        self.root,
                        tid,
                        mode=ev_mode,
                        wall_seconds=wall_s,
                        cpu_user_seconds=ru_diff["cpu_user_seconds"],
                        cpu_system_seconds=ru_diff["cpu_system_seconds"],
                        max_rss_mb=ru_diff["max_rss_mb"],
                        gpu_used=gpu_used,
                        input_bytes=in_bytes,
                        output_bytes=out_bytes,
                        output_file_count=out_count,
                        cache_hit=False,
                        exit_code=int(result.get("exit_code", 0)),
                        stage_dir=stage.get("stage_dir"),
                    )
                    if result["exit_code"]:
                        raise StageExecutionFailure(
                            f"Stage {tid!r} failed ({result.get('log')}): {result.get('tail', '')}",
                            task_id=tid,
                        )
                    files = file_map(stage_out)
                    if not (files.keys() - {"guards.json"}):
                        raise StageExecutionFailure(
                            f"Stage {tid!r} produced no intermediate artifacts",
                            task_id=tid,
                        )
                try:
                    if not stage["legacy_fit"] and (stage_checks or has_upstream_checks):
                        stage_res = _verify_stage_checks_static_and_runtime(
                            code_dir=code,
                            guards_path=stage_out / "guards.json",
                            guards_code_dir=stage_dir,
                            plan=locked_plan,
                            task_id=tid,
                            stage_checks=stage_checks,
                            scope_files=stage_owned,
                            intermediate_stage=True,
                            full=False,
                            owner_by_check=owner_by_check,
                        )
                    else:
                        stage_plan = {**locked_plan, "checks": stage_checks}
                        verify_guards(
                            stage_out / "guards.json",
                            stage_plan,
                            full=False,
                            code_dir=stage_dir,
                            intermediate_stage=not stage["legacy_fit"],
                        )
                        stage_res = None
                    if not stage["legacy_fit"] and locked_plan.get("declarative_checks"):
                        stage_produces = list(stage.get("produces") or []) or None
                        stage_decl = assert_declarative_checks_pass(
                            locked_plan,
                            task_id=tid,
                            out_dir=stage_out,
                            mode=ev_mode,
                            upstream_out_dirs=upstream_outs,
                            is_final=False,
                            produced_artifact_ids=stage_produces,
                            claimed_artifact_ids=claimed_artifact_ids,
                        )
                        if stage_decl.get("checked_count"):
                            stage_decl_reports[tid] = stage_decl
                except (GuardValidationError, DeclarativeCheckError, ValueError, OSError) as exc:
                    raise StageExecutionFailure(
                        f"Stage {tid!r} artifact validation failed: {exc}",
                        task_id=tid,
                    ) from exc
                if not record.exists() and not clean:
                    atomic_json(record, {"directory": stage_out.name, "files": files})
                stage_out_map[tid] = stage_out
                stage_files_map[tid] = files
                if stage_res is not None:
                    stage_out_rel = (
                        stage_out.resolve().relative_to(self.root.resolve()).as_posix()
                        if stage_out.resolve().is_relative_to(self.root.resolve())
                        else str(stage_out)
                    )
                    stage_lease_id = (
                        (freeze_files.get(stage["entry"]) or {}).get("lease_id")
                        if isinstance(freeze_files, dict)
                        else None
                    )
                    stage_evidence_map[tid] = {
                        "task_id": tid,
                        "lease_id": stage_lease_id,
                        "code_sha256": canonical_sha256(file_map(stage_dir)),
                        "out_dir": stage_out_rel,
                        "out_tree_hash": canonical_sha256(files),
                        "guards_sha256": stage_res["guards_sha256"],
                        "checks": stage_checks,
                        "static_call_sites": stage_res["static_call_sites"],
                    }
            final_deps = list((final_task or {}).get("depends_on") or [])
            final_upstream = (
                {dep: stage_out_map[dep] for dep in final_deps if dep in stage_out_map}
                if final_deps
                else dict(stage_out_map)
            )
            final_id = final_task["id"] if final_task is not None else "final_pipeline"
            fin_in_bytes = measure_dir_stats(code)[0] + sum(
                measure_dir_stats(p)[0] for p in final_upstream.values()
            )
            fin_t0 = time.perf_counter()
            fin_ru0 = capture_rusage_snapshot()
            final_res = self.run_analysis(code, output, shards, mode, stage_outputs=final_upstream)
            fin_wall_s = time.perf_counter() - fin_t0
            fin_ru_diff = diff_rusage_snapshot(fin_ru0, capture_rusage_snapshot())
            fin_out_bytes, fin_out_count = measure_dir_stats(output)
            record_stage_performance(
                self.root,
                final_id,
                mode=ev_mode,
                wall_seconds=fin_wall_s,
                cpu_user_seconds=fin_ru_diff["cpu_user_seconds"],
                cpu_system_seconds=fin_ru_diff["cpu_system_seconds"],
                max_rss_mb=fin_ru_diff["max_rss_mb"],
                gpu_used=gpu_used,
                input_bytes=fin_in_bytes,
                output_bytes=fin_out_bytes,
                output_file_count=fin_out_count,
                cache_hit=False,
                exit_code=int(final_res.get("exit_code", 0)),
            )
            if final_res.get("exit_code") == 0 and has_upstream_checks and final_task is not None:
                final_checks = list(((final_task.get("metadata") or {}).get("checks")) or [])
                final_owned = list(((final_task.get("metadata") or {}).get("owned_files")) or [])
                final_scope = _resolve_check_scope_files(self.root, code, final_id, final_owned or None)
                try:
                    fin_check_res = _verify_stage_checks_static_and_runtime(
                        code_dir=code,
                        guards_path=output / "guards.json",
                        guards_code_dir=code,
                        plan=locked_plan,
                        task_id=final_id,
                        stage_checks=final_checks,
                        scope_files=final_scope,
                        intermediate_stage=False,
                        full=(mode == "full"),
                        owner_by_check=owner_by_check,
                    )
                except (GuardValidationError, ValueError, OSError) as exc:
                    raise StageExecutionFailure(
                        f"Final stage {final_id!r} check evidence validation failed: {exc}",
                        task_id=final_id,
                    ) from exc
                fin_out_rel = (
                    output.resolve().relative_to(self.root.resolve()).as_posix()
                    if output.resolve().is_relative_to(self.root.resolve())
                    else str(output)
                )
                final_lease_id = (
                    (freeze_files.get("reproduce.sh") or {}).get("lease_id")
                    if isinstance(freeze_files, dict)
                    else None
                )
                stage_evidence_map[final_id] = {
                    "task_id": final_id,
                    "lease_id": final_lease_id,
                    "code_sha256": canonical_sha256(file_map(code)),
                    "out_dir": fin_out_rel,
                    "out_tree_hash": canonical_sha256(file_map(output)),
                    "guards_sha256": fin_check_res["guards_sha256"],
                    "checks": final_checks,
                    "static_call_sites": fin_check_res["static_call_sites"],
                }
                checks_evidence: dict[str, dict] = {}
                for tid_ev, t_entry in stage_evidence_map.items():
                    for chk in t_entry["checks"]:
                        checks_evidence[chk] = {
                            "owner_task_id": tid_ev,
                            "lease_id": t_entry.get("lease_id"),
                            "code_sha256": t_entry["code_sha256"],
                            "out_dir": t_entry["out_dir"],
                            "out_tree_hash": t_entry["out_tree_hash"],
                            "guards_sha256": t_entry["guards_sha256"],
                            "static_call_sites": (t_entry["static_call_sites"] or {}).get(chk, []),
                            "runtime_verified": True,
                        }
                ev_mode = "clean_verify" if clean else mode
                dag_ev = {
                    "version": 1,
                    "mode": ev_mode,
                    "final_task_id": final_id,
                    "plan_checks": list(locked_plan.get("checks") or []),
                    "checks": checks_evidence,
                    "tasks": stage_evidence_map,
                }
                ev_dir = self.work / "evidence"
                ev_dir.mkdir(parents=True, exist_ok=True)
                code_short = canonical_sha256(file_map(code))[:16]
                ev_path = ev_dir / f"{ev_mode}-{code_short}-{uuid.uuid4().hex[:8]}.dag_check_evidence.json"
                atomic_json(ev_path, dag_ev)
                final_res["dag_check_evidence"] = dag_ev
                final_res["dag_check_evidence_path"] = ev_path.resolve().relative_to(self.root.resolve()).as_posix()
                final_res["dag_check_evidence_sha256"] = sha256_file(ev_path)
            final_produces = list(((final_task or {}).get("metadata") or {}).get("produces") or []) or None
            self._attach_final_declarative_evidence(
                final_res,
                code=code,
                output=output,
                ev_mode=ev_mode,
                final_id=final_task["id"] if final_task is not None else "final_pipeline",
                upstream_outs=final_upstream,
                stage_decl_reports=stage_decl_reports,
                produced_artifact_ids=final_produces,
                claimed_artifact_ids=claimed_artifact_ids,
            )
            final_res["performance_summary"] = evaluate_performance_bottlenecks(self.root)
            return final_res

        fit = code / "fit"
        if not fit.exists():
            res_plain = self.run_container(code, output, shards, mode, read_only=True)
            self._attach_final_declarative_evidence(
                res_plain,
                code=code,
                output=output,
                ev_mode=ev_mode,
                final_id="final_pipeline",
                bind_all_in_mode=True,
            )
            return res_plain
        if not (fit / "reproduce.sh").is_file():
            raise ValueError("fit/reproduce.sh is required for the fit stage")
        key = canonical_sha256({
            "fit": file_map(fit), "mode": mode, "inputs": self.inputs,
            "gpu": self.args.gpu, "plan": sha256_file(self.root / "plan.locked.json"),
        })
        cache = self.work / (f"clean-fit-{uuid.uuid4().hex}" if clean else "fit_outputs")
        cache.mkdir(exist_ok=True)
        record = cache / (key + ".json")
        if record.exists() and not clean:
            saved = read_json(record)
            fit_out = cache / saved["directory"]
            if fit_out.parent != cache or fit_out.is_symlink() or file_map(fit_out) != saved["files"]:
                raise ValueError("Frozen fit artifacts differ from the host record")
        else:
            attempt = uuid.uuid4().hex
            fit_out = cache / attempt
            fit_out.mkdir()
            fit_shards = cache / (attempt + "-shards")
            fit_shards.mkdir()
            result = self.run_container(fit, fit_out, fit_shards, mode, read_only=True)
            if result["exit_code"]:
                raise FitStageFailure(f"Fit stage failed ({result['log']}): {result['tail']}")
            files = file_map(fit_out)
            if not (files.keys() - {"guards.json"}):
                raise FitStageFailure("Fit stage produced no intermediate artifacts")
            fit_plan = {**read_json(self.root / "plan.locked.json"), "checks": []}
            try:
                verify_guards(fit_out / "guards.json", fit_plan, full=False, code_dir=fit)
            except (ValueError, OSError) as exc:
                raise FitStageFailure(f"Fit artifact validation failed: {exc}") from exc
            if not clean:
                atomic_json(record, {"directory": attempt, "files": files})
        res_fit = self.run_analysis(code, output, shards, mode, fit_out)
        self._attach_final_declarative_evidence(
            res_fit,
            code=code,
            output=output,
            ev_mode=ev_mode,
            final_id="final_pipeline",
            bind_all_in_mode=True,
        )
        return res_fit

    def run_analysis(self, code, output, shards, mode, fit_out=None, *, stage_outputs=None):
        if stage_outputs:
            merge_guards_files(stage_outputs.values(), output)
            non_fit = {k: v for k, v in stage_outputs.items() if k != "fit"}
            if not non_fit and "fit" in stage_outputs:
                return self.run_container(code, output, shards, mode, read_only=True, fit_output=stage_outputs["fit"])
            kwargs = {"stage_outputs": stage_outputs}
            if fit_out is not None:
                kwargs["fit_output"] = fit_out
            return self.run_container(code, output, shards, mode, read_only=True, **kwargs)
        if fit_out is not None and (fit_out / "guards.json").exists():
            merge_guards_files([fit_out], output)
        return self.run_container(code, output, shards, mode, read_only=True, fit_output=fit_out)

    def run_container(
        self,
        code: Path,
        output: Path,
        shards: Path,
        mode: str,
        *,
        read_only=False,
        fit_output=None,
        stage_outputs=None,
    ) -> dict:
        remaining = int(self.args.seconds - (time.monotonic() - self.started))
        if remaining < 5:
            raise RuntimeError("Run time budget exhausted")
        name = f"laion-{uuid.uuid4().hex[:12]}"
        plan_path = self.root / "plan.locked.json"
        locked = read_json(plan_path)
        uses_brain = locked.get("response_source", "measured") in {"model", "both"}
        if uses_brain and "brain" not in self.assets:
            raise ValueError("Locked plan requires an available brain bundle")
        access = locked.get("data_access") or {}
        mounted = {name: path for name, path in self.assets.items()
                   if access.get(name) and (name != "brain" or uses_brain)}
        mounts = [
            (code, "/code", read_only), (output, "/out", False), (shards, "/shards", False),
            (plan_path, "/plan.json", True),
            (ROOT / "primitives.py", "/support/primitives.py", True),
            *((path, f"/inputs/{key}", True) for key, path in mounted.items()),
        ]
        if fit_output is not None:
            mounts.append((fit_output, "/fit", True))
        if stage_outputs:
            for dep_id, dep_out in sorted(stage_outputs.items()):
                if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", str(dep_id)):
                    raise ValueError(f"Unsafe upstream stage_id mount name: {dep_id!r}")
                mounts.append((dep_out, f"/stages/{dep_id}", True))
                if dep_id == "fit" and fit_output is None:
                    mounts.append((dep_out, "/fit", True))
        clean_env = None
        if self.backend == "bwrap":
            assert self.env_root is not None
            command = [
                "bwrap", "--ro-bind", "/usr", "/usr",
                "--ro-bind", "/etc", "/etc", "--ro-bind", "/sys", "/sys",
            ]
            for link_name in ("/bin", "/lib", "/lib64", "/sbin"):
                p = Path(link_name)
                if p.is_symlink():
                    command += ["--symlink", os.readlink(p), link_name]
                elif p.is_dir():
                    command += ["--ro-bind", link_name, link_name]
            command += ["--dev-bind", "/dev", "/dev"] if self.args.gpu else ["--dev", "/dev"]
            command += [
                "--proc", "/proc", "--tmpfs", "/tmp",
                "--ro-bind", str(self.env_root), str(self.env_root),
                "--unshare-net", "--die-with-parent",
            ]
            for source, target, ro in mounts:
                command += ["--ro-bind" if ro else "--bind", str(source), target]
            command += ["--chdir", "/code", "bash", "reproduce.sh", mode]
            clean_env = {
                "PATH": f"{self.env_root / 'bin'}:/usr/local/bin:/usr/bin:/bin",
                "HOME": "/tmp", "MPLCONFIGDIR": "/tmp/mpl",
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "/support",
                "LAION_GUARDS_PATH": "/out/guards.json",
                "LAION_SHARDS_DIR": "/shards",
            }
            if self.laion_asset in mounted:
                clean_env["LAION_DATA_ROOT"] = f"/inputs/{self.laion_asset}"
        else:
            command = [
                "docker", "run", "--rm", "--name", name, "--network", "none",
                "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", "/code",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--env", "PYTHONDONTWRITEBYTECODE=1", "--env", "HOME=/tmp",
                "--env", "MPLCONFIGDIR=/tmp/mpl",
                "--env", "LAION_GUARDS_PATH=/out/guards.json",
                "--env", "LAION_SHARDS_DIR=/shards",
            ]
            if self.args.gpu:
                command += ["--gpus", "all"]
            for source, target, ro in mounts:
                if "," in str(source):
                    raise ValueError("Docker bind sources cannot contain commas")
                command += ["--mount", f"type=bind,source={source},target={target}" + (",readonly" if ro else "")]
            if self.laion_asset in mounted:
                command += ["--env", f"LAION_DATA_ROOT=/inputs/{self.laion_asset}"]
            command += ["--env", "PYTHONPATH=/support", self.inputs["runtime"], "bash", "reproduce.sh", mode]
        log = self.logs / f"{name}.log"
        with log.open("wb") as handle:
            try:
                result = subprocess.run(command, stdout=handle, stderr=handle, timeout=remaining, env=clean_env)
            except subprocess.TimeoutExpired:
                if self.backend == "docker":
                    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
                raise RuntimeError(f"Execution timed out: {log.name}") from None
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 4000))
            tail = handle.read().decode(errors="replace")
        return {"exit_code": result.returncode, "log": log.name, "tail": tail}

    @staticmethod
    def declared_assets(plan: dict) -> set:
        uses_brain = plan.get("response_source", "measured") in {"model", "both"}
        return {
            name for name, paths in (plan.get("data_access") or {}).items()
            if paths and (name != "brain" or uses_brain)
        }

    @staticmethod
    def filter_declared(plan: dict, asset_name: str, rel: str, entries: list) -> list:
        """Hide sibling names the planner did not declare, while keeping ancestors walkable."""
        access = (plan.get("data_access") or {}).get(asset_name) or []
        if "" in access:
            return entries
        base = rel.strip("/")
        allowed, deep_open = set(), False
        for entry in access:
            entry = entry.strip("/")
            if not entry:
                continue
            if not base:
                allowed.add(entry.split("/")[0])
            elif entry == base:
                deep_open = True
            elif entry.startswith(base + "/"):
                allowed.add(entry[len(base) + 1:].split("/")[0])
        return entries if deep_open else [e for e in entries if e in allowed]

    def check_data_access(self, plan: dict, asset_name: str, rel: str) -> None:
        """The planner decides what the executor may read; anything else is refused."""
        if asset_name == "brain" and plan.get("response_source", "measured") not in {"model", "both"}:
            raise ValueError("Asset 'brain' is only mounted when response_source is 'model' or 'both'")
        access = (plan.get("data_access") or {}).get(asset_name) or []
        if not access:
            raise ValueError(
                f"Asset {asset_name!r} is not declared in plan.data_access; it is not readable this run")
        if "" in access:
            return
        target = rel.strip("/")
        if not target:
            return
        for entry in access:
            entry = entry.strip("/")
            if not entry:
                return
            if target == entry or target.startswith(entry + "/"):
                return
            if entry.startswith(target + "/"):
                return
        raise ValueError(
            f"inputs/{asset_name}/{target} is outside plan.data_access {access}; "
            "only the subpaths chosen by the planning stage are visible")

    def dispatch(self, name: str, args: dict, plan: dict) -> dict:
        if not isinstance(args, dict) or name not in PARAMS or set(args) != set(PARAMS[name]):
            raise ValueError("Unknown tool or incorrect arguments")
        for param, expected_type in PARAMS[name].items():
            value = args[param]
            if expected_type == "string" and not isinstance(value, str):
                raise ValueError(f"{name}.{param} must be a string; got {type(value).__name__}")
            if expected_type == "integer" and type(value) is not int:
                raise ValueError(f"{name}.{param} must be an integer; got {type(value).__name__}")
        if name == "list_files":
            sub = args["path"].strip().strip("/")
            if not sub:
                return {"candidate": sorted(file_map(self.code)),
                        "readable_inputs": sorted(self.declared_assets(plan))}
            if sub == "inputs":
                return {"entries": sorted(self.declared_assets(plan))}
            if sub.startswith("inputs/"):
                parts = sub.split("/", 2)
                asset = self.assets[parts[1]]
                rel = parts[2] if len(parts) > 2 else ""
                self.check_data_access(plan, parts[1], rel)
                level = len([x for x in rel.split("/") if x])
                decl = (plan.get("data_access") or {}).get(parts[1]) or []
                max_decl = max((len([x for x in d.split("/") if x]) for d in decl), default=0)
                allowed = max(asset_depth(asset), max_decl)
                if level > allowed:
                    raise ValueError(
                        f"Listing {sub!r} is {level} levels deep; this asset exposes {allowed} "
                        "level(s). Read values through primitives loaders instead of browsing deeper."
                    )
                target = relative_file(asset, rel) if rel else asset
            else:
                target = relative_file(self.code, sub)
            if not target.is_dir():
                if any(_is_forbidden_segment(p) for p in target.parts):
                    raise ValueError("Access to forbidden or cross-dataset files is blocked")
                return {"file": target.name, "bytes": target.stat().st_size}
            entries = sorted(e for e in os.listdir(target) if not _is_forbidden_segment(e))[:120]
            if sub.startswith("inputs/"):
                entries = self.filter_declared(plan, parts[1], rel, entries)
            return {"entries": entries}
        if name == "read_file":
            path = args["path"]
            start, end = args["start"], args["end"]
            if type(start) is not int or type(end) is not int or not 1 <= start <= end <= start + 399:
                raise ValueError("Supply an inclusive 1-based range of at most 400 lines")
            if path.startswith("inputs/"):
                parts = path.split("/", 2)
                asset = self.assets[parts[1]]
                rel = parts[2] if len(parts) > 2 else ""
                self.check_data_access(plan, parts[1], rel)
                target = relative_file(asset, rel) if rel else asset
            else:
                target = relative_file(self.code, path)
            if any(_is_forbidden_segment(p) for p in target.parts):
                raise ValueError("Access to forbidden or cross-dataset files is blocked")
            if target.stat().st_size > 2_000_000:
                raise ValueError("File too large for text tool")
            with target.open(encoding="utf-8") as handle:
                lines = list(itertools.islice(handle, start - 1, end))
            block = "".join(lines).rstrip("\n")
            return {"path": path, "start": start, "end": start + len(lines) - 1,
                    "text": block[:8000], "truncated": len(block) > 8000}
        if name == "write_file":
            target = relative_file(self.code, args["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_text(target, args["content"])
            return {"written": args["path"]}
        if name == "edit_file":
            target = relative_file(self.code, args["path"])
            if not target.is_file():
                raise ValueError(f"File does not exist: {args['path']}")
            text = target.read_text(encoding="utf-8")
            count = text.count(args["old"])
            if not args["old"] or count != 1:
                raise ValueError(f"old snippet must appear exactly once (found {count})")
            atomic_text(target, text.replace(args["old"], args["new"], 1))
            return {"edited": args["path"]}
        code = file_map(self.code)
        if "reproduce.sh" not in code:
            raise ValueError("Write reproduce.sh before running")
        if name == "run_experiment" and self.known_code != code:
            raise ValueError("Run run_check on this exact code version first")
        mode = "check" if name == "run_check" else "full"
        code_digest = canonical_sha256(code)[:16]
        shards = self.work / "shards" / code_digest
        shards.mkdir(parents=True, exist_ok=True)
        directory = self.work / f"{mode}-{code_digest}-{uuid.uuid4().hex[:6]}"
        directory.mkdir()
        result = self.run_pipeline(self.code, directory, shards, mode)
        self.last_out_dir = directory
        if result["exit_code"] == 0:
            from stage_validation import verify_pipeline_guards

            file_map(directory)
            verify_pipeline_guards(
                self.root,
                directory,
                plan,
                full=(mode == "full"),
                code_dir=self.code,
                mode=mode,
                dag_evidence=result.get("dag_check_evidence"),
            )
            if mode == "check":
                load_results(directory / "smoke.csv", plan, full=False)
                if (self.code / "fit").exists() or (self.code / "stages").exists():
                    verify_statistical_events(directory / "guards.json", plan, mode="check")
                from structured_results import load_and_verify_result_manifest

                load_and_verify_result_manifest(directory, plan, mode="check")
                self.known_code = code
            else:
                load_results(directory / "results.csv", plan)
                from structured_results import load_and_verify_result_manifest

                struct_manifest = load_and_verify_result_manifest(directory, plan, mode="full")
                if plan.get("require_figures") and not list((directory / "figures").glob("*.png")):
                    raise ValueError("Full run must write at least one PNG under /out/figures/")
                done_payload = {
                    "code": code, "code_sha256": code_digest, "path": str(directory),
                }
                if struct_manifest is not None:
                    done_payload["structured_results_manifest_sha256"] = struct_manifest.get("manifest_sha256")
                    done_payload["structured_results_count"] = struct_manifest.get("result_count")
                if result.get("dag_check_evidence_path"):
                    done_payload["dag_check_evidence_path"] = result["dag_check_evidence_path"]
                    done_payload["dag_check_evidence_sha256"] = result.get("dag_check_evidence_sha256")
                if result.get("declarative_checks_evidence_path"):
                    done_payload["declarative_checks_evidence_path"] = result["declarative_checks_evidence_path"]
                    done_payload["declarative_checks_evidence_sha256"] = result.get("declarative_checks_evidence_sha256")
                atomic_json(self.root / "execution.done.json", done_payload)
        else:
            self.retry_count += 1
        return result

    def environment_note(self, plan: dict) -> dict:
        """What the executor may see: the plan's declared data access, blocked paths, review history."""
        access = plan.get("data_access") or {}
        uses_brain = plan.get("response_source", "measured") in {"model", "both"}
        assets = {}
        for name, path in self.assets.items():
            declared = access.get(name) or []
            active = bool(declared) and (name != "brain" or uses_brain)
            info = {
                "readable": active,
                "declared_subpaths": declared if active else [],
                "whole_asset": active and ("" in declared),
                "visible_levels": asset_depth(path) if path.is_dir() else 0,
            }
            if name == "brain" and not uses_brain:
                info["mount_note"] = "brain mounts only when response_source is model or both"
            assets[name] = info
        blocked = sorted(FORBIDDEN_NAMES)
        objections, invalid = [], []
        for path in sorted(self.root.glob("audit.attempt-*.json")):
            try:
                issues = read_json(path).get("blocking_issues") or []
            except (OSError, ValueError):
                continue
            for issue in issues[:4]:
                text = str(issue)
                if text not in objections:
                    objections.append(text)
        for path in sorted(self.root.glob("plan.invalid-*.json")):
            try:
                invalid.append(str(read_json(path).get("error", ""))[:200])
            except (OSError, ValueError):
                continue
        return {
            "assets": assets,
            "access_rule": "list_files/read_file on inputs/<asset> only accept the declared_subpaths",
            "not_mounted_and_refused": blocked,
            "raw_loaders_blocked_in_code": ["numpy.load", "numpy.fromfile", "pickle.load", "h5py"],
            "use_instead": ["primitives.load_*", "primitives.save_shard/load_shard", "primitives.predict_roi"],
            "reviewer_objections_seen_in_planning": objections[:6],
            "plan_validation_errors_seen": invalid[:4],
        }

    def execute(self, plan: dict, repair_note: str | Exception = "") -> None:
        if getattr(self, "execution_mode", "legacy") == "staged":
            from staged_execution import execute_stages
            return execute_stages(self, plan, repair_note)
        repair_text = str(repair_note) if repair_note else ""
        done = self.root / "execution.done.json"
        if not repair_text and done.exists() and read_json(done).get("code") == file_map(self.code):
            return
        done.unlink(missing_ok=True)
        transcript = self.work / "transcript.json"
        identity = canonical_sha256({"plan": plan, "inputs": self.inputs})
        state = {"identity": identity, "known_code": None, "turns": [], "repair_note": ""}
        if transcript.exists():
            state = read_json(transcript)
            if state.get("identity") != identity:
                raise ValueError("Execution transcript differs from the locked plan or run inputs")
        if repair_text:
            state["repair_note"] = repair_text
        self.known_code = state["known_code"]
        turns = state["turns"]
        prompt_note = ("\nClean verification failed; fix this issue:\n" + str(state["repair_note"])
                       if state.get("repair_note") else "")
        atomic_json(transcript, state)
        env_note = self.environment_note(plan)
        prefix = [
            {"role": "system", "content": self.spec + (
                "\nImplement the locked plan using local tools. Python inside Docker imports `primitives` "
                "from /support (`PYTHONPATH=/support`), reads `/plan.json` and `/inputs/*`, may cache "
                "per-code-version shards in `/shards`, and writes outputs to `/out`. "
                "Write `reproduce.sh` accepting `check` or `full`: "
                "Both modes must execute the named checks and log each through primitives.record_analysis_check. "
                "`check` writes `/out/smoke.csv`. "
                "`full` runs any locked built-in tests or the exact custom method and writes `/out/results.csv` "
                "(columns: claim_id,metric,value — one row per metric; CIs can use separate endpoints). "
                "Use the exact locked identifiers as metric and check names. "
                "Each claim needs the locked primary_metric and all control_metrics, with finite values, "
                "or a single metric=not_testable row with a concrete reason in value. "
                "Use predict_roi if response_source is model or both. "
                "When require_figures is true, save PNGs in /out/figures from the official result data."
            )},
            {"role": "user", "content": json.dumps({
                "plan": plan, "laion_vision": self.laion_vision, "environment": env_note,
            }, ensure_ascii=False) + prompt_note},
        ]
        context_bytes = getattr(self.args, "context_bytes", EXECUTION_CONTEXT_BYTES)
        tools = tool_schemas()
        while True:
            turn = turns[-1] if turns else None
            pending = turn and len(turn["results"]) < len(turn["reply"].get("tool_calls") or [])
            if not pending:
                if len(turns) >= self.args.turns:
                    raise RuntimeError(f"Execution turn budget exhausted after {len(turns)} turns; saved execution/transcript.json")
                messages = execution_messages(prefix, turns, context_bytes)
                for attempt in range(3):
                    try:
                        reply = self.model(self.kimi, messages, tools=tools)
                        break
                    except LLMContextLimit:
                        next_limit = max(len(json.dumps(prefix, ensure_ascii=False).encode("utf-8")) + 256,
                                         context_bytes // 2)
                        compact = execution_messages(prefix, turns, next_limit)
                        if attempt == 2 or compact == messages:
                            raise
                        context_bytes, messages = next_limit, compact
                turn = {"reply": reply, "results": [], "inflight": None,
                        "prompt_tokens": self.kimi.last_usage.get("prompt_tokens")}
                turns.append(turn)
                atomic_json(transcript, state)
            calls = turn["reply"].get("tool_calls") or []
            finished = False
            for call in calls[len(turn["results"]):]:
                if turn["inflight"] == call["id"]:
                    result = {"error": "Previous tool call was interrupted. Inspect current files before retrying."}
                elif finished:
                    result = {"skipped": "Experiment already passed"}
                else:
                    turn["inflight"] = call["id"]
                    atomic_json(transcript, state)
                    try:
                        name = call["function"]["name"]
                        raw_args = call["function"]["arguments"]
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        result = self.dispatch(name, parsed_args, plan)
                        finished = (name == "run_experiment" and result.get("exit_code") == 0 and done.is_file())
                    except (ValueError, KeyError, IndexError, OSError, TypeError) as exc:
                        self.retry_count += 1
                        result = {"error": str(exc)}
                turn["results"].append({
                    "role": "tool", "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                })
                turn["inflight"] = None
                state["known_code"] = self.known_code
                atomic_json(transcript, state)
            if finished:
                return

    def current_verification(self, code: dict) -> dict | None:
        try:
            record = read_json(self.root / "verification.done.json")
            out = relative_file(self.root, record["directory"])
            frozen = relative_file(self.root, record["frozen"])
            if (out.is_dir() and frozen.is_dir() and record["code"] == code == file_map(frozen)
                    and record["plan_sha256"] == sha256_file(self.root / "plan.locked.json")
                    and record["artifacts"] == file_map(out)):
                return record
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def completed(self) -> bool:
        marker = self.root / "completion.done.json"
        if marker.is_file() and self.current_verification(file_map(self.code)):
            try:
                return read_json(marker) == self.completion_hashes()
            except (OSError, ValueError):
                pass
        return False

    def completion_hashes(self) -> dict:
        return {
            name: sha256_file(self.root / name)
            for name in ("verification.done.json", "report.md", "claim_to_source_map.json",
                         "figure_audit.json", "final_audit.json")
        }

    def clean_verify(self, plan: dict, preflight: dict) -> None:
        code = file_map(self.code)
        code_digest = canonical_sha256(code)[:16]
        record = self.root / "verification.done.json"
        verification = self.current_verification(code)
        if verification is None:
            frozen = self.root / f"frozen-{code_digest}-{uuid.uuid4().hex[:6]}"
            shutil.copytree(self.code, frozen)
            if file_map(frozen) != code:
                raise ValueError("Candidate changed during freeze")
            out = self.root / f"clean_verify-{code_digest}-{uuid.uuid4().hex[:6]}"
            clean_shards = self.work / f"clean_shards-{uuid.uuid4().hex[:8]}"
            out.mkdir()
            clean_shards.mkdir(parents=True)
            result = self.run_pipeline(frozen, out, clean_shards, "full", clean=True)
            if result["exit_code"]:
                raise RuntimeError(f"Independent replay failed ({result['log']}): {result['tail'][-600:]}")
            artifacts = file_map(out)
            from stage_validation import verify_pipeline_guards

            verify_pipeline_guards(
                self.root,
                out,
                plan,
                full=True,
                code_dir=frozen,
                mode="clean_verify",
                dag_evidence=result.get("dag_check_evidence"),
            )
            load_results(out / "results.csv", plan)
            from structured_results import (
                REPLAY_EQUIVALENCE_FILENAME,
                load_and_verify_result_manifest,
                verify_replay_numerical_equivalence,
            )

            clean_struct_manifest = load_and_verify_result_manifest(out, plan, mode="clean_verify")
            replay_equiv: dict | None = None
            replay_equiv_rel: str | None = None
            replay_equiv_sha: str | None = None
            done_marker = self.root / "execution.done.json"
            if done_marker.exists() or done_marker.is_symlink():
                if done_marker.is_symlink() or not done_marker.is_file():
                    if clean_struct_manifest is not None:
                        raise ValueError("Cannot verify replay numerical equivalence: execution.done.json is invalid")
                else:
                    try:
                        done_doc = read_json(done_marker) or {}
                    except (OSError, ValueError) as exc:
                        if clean_struct_manifest is not None:
                            raise ValueError(f"Cannot verify replay numerical equivalence: invalid execution.done.json ({exc})") from exc
                        done_doc = {}
                    ref_path_str = done_doc.get("path")
                    ref_dir = Path(ref_path_str) if isinstance(ref_path_str, str) and ref_path_str else None
                    if clean_struct_manifest is not None and (ref_dir is None or not ref_dir.is_dir()):
                        raise ValueError(
                            f"Cannot verify replay numerical equivalence: full output directory missing ({ref_path_str!r})"
                        )
                    if ref_dir is not None and ref_dir.is_dir():
                        replay_equiv = verify_replay_numerical_equivalence(
                            ref_dir, out, plan, clean_manifest=clean_struct_manifest
                        )
                        if replay_equiv is not None:
                            eq_path = self.work / REPLAY_EQUIVALENCE_FILENAME
                            atomic_json(eq_path, replay_equiv)
                            replay_equiv_rel = eq_path.resolve().relative_to(self.root.resolve()).as_posix()
                            replay_equiv_sha = sha256_file(eq_path)
            if plan.get("require_figures") and not list((out / "figures").glob("*.png")):
                raise ValueError("Independent replay did not produce figures under figures/")
            verification = {
                "code": code, "code_sha256": code_digest, "frozen": frozen.name,
                "directory": out.name, "artifacts": artifacts,
                "plan_sha256": sha256_file(self.root / "plan.locked.json"),
                **({
                    "dag_check_evidence_path": result["dag_check_evidence_path"],
                    "dag_check_evidence_sha256": result.get("dag_check_evidence_sha256"),
                } if result.get("dag_check_evidence_path") else {}),
                **({
                    "declarative_checks_evidence_path": result["declarative_checks_evidence_path"],
                    "declarative_checks_evidence_sha256": result.get("declarative_checks_evidence_sha256"),
                } if result.get("declarative_checks_evidence_path") else {}),
                **({
                    "structured_results_manifest_sha256": clean_struct_manifest.get("manifest_sha256"),
                    "structured_results_count": clean_struct_manifest.get("result_count"),
                } if clean_struct_manifest is not None else {}),
                **({
                    "replay_equivalence_path": replay_equiv_rel,
                    "replay_equivalence_sha256": replay_equiv_sha,
                } if replay_equiv_rel else {}),
            }
            atomic_json(record, verification)
        out = relative_file(self.root, verification["directory"])
        figures = sorted((out / "figures").glob("*.png"))
        rows = load_results(out / "results.csv", plan)
        from structured_results import load_and_verify_result_manifest

        verified_struct_manifest = load_and_verify_result_manifest(out, plan, mode="clean_verify")
        verified_replay_equiv = None
        eq_rel = verification.get("replay_equivalence_path")
        if isinstance(eq_rel, str) and eq_rel:
            eq_path = relative_file(self.root, eq_rel)
            if sha256_file(eq_path) != verification.get("replay_equivalence_sha256"):
                raise ValueError("Saved clean_verify replay_equivalence hash mismatch")
            verified_replay_equiv = read_json(eq_path)
        evidence = json.dumps({
            "plan": plan, "design_resolution": preflight["tests"], "rows": rows,
        }, ensure_ascii=False)
        visual = {"verdict": "SKIP", "reason": "No figures produced"}
        if figures:
            visual = json_object(self.model(self.kimi, [
                {"role": "system", "content": (
                    "Layout/label sanity check only: verify panel titles, legends, and plotted numbers "
                    "do not contradict supplied `rows`. Return JSON {\"verdict\": \"PASS\"|\"REVISE\", \"issues\": [...]}."
                )},
                {"role": "user", "content": [{"type": "text", "text": evidence}] + [image_part(p) for p in figures]},
            ], json_output=True))
        atomic_json(self.root / "figure_audit.json", visual)
        if figures and visual.get("verdict") != "PASS":
            record.unlink(missing_ok=True)
            raise RuntimeError(f"Figure audit REVISE: {visual.get('issues')}")
        frozen = relative_file(self.root, verification["frozen"])
        code_for_review = {}
        omitted_frozen_sources = {}
        total_chars = 0
        is_staged_mode = getattr(self, "execution_mode", "legacy") == "staged"
        source_names = [
            name for name in code
            if (frozen / name).suffix in {".py", ".sh", ".r", ".R", ".jl", ".m"}
        ]
        if is_staged_mode:
            final_names = [
                name for name in source_names
                if not (name.startswith("fit/") or name.startswith("stages/"))
            ]
            upstream_names = [
                name for name in source_names
                if name.startswith("fit/") or name.startswith("stages/")
            ]
            for name in final_names:
                path = frozen / name
                size = path.stat().st_size
                if total_chars + size > 240_000:
                    raise ValueError("Frozen analysis source exceeds the 240 KB review limit")
                code_for_review[name] = path.read_text(encoding="utf-8")
                total_chars += size
            for name in upstream_names:
                path = frozen / name
                size = path.stat().st_size
                if total_chars + size > 240_000:
                    omitted_frozen_sources[name] = {"bytes": size, "sha256": code[name]}
                    continue
                code_for_review[name] = path.read_text(encoding="utf-8")
                total_chars += size
        else:
            for name in source_names:
                path = frozen / name
                if total_chars + path.stat().st_size > 240_000:
                    raise ValueError("Frozen analysis source exceeds the 240 KB review limit")
                code_for_review[name] = path.read_text(encoding="utf-8")
                total_chars += path.stat().st_size
        from stage_validation import verify_pipeline_guards

        saved_dag_evidence = None
        ev_rel = verification.get("dag_check_evidence_path")
        if isinstance(ev_rel, str) and ev_rel:
            ev_path = relative_file(self.root, ev_rel)
            if sha256_file(ev_path) != verification.get("dag_check_evidence_sha256"):
                raise ValueError("Saved clean_verify dag_check_evidence hash mismatch")
            saved_dag_evidence = read_json(ev_path)
        verified_clean_guards = verify_pipeline_guards(
            self.root,
            out,
            plan,
            full=True,
            code_dir=frozen,
            mode="clean_verify",
            dag_evidence=saved_dag_evidence,
        )
        evidence_payload = {
            "plan": plan, "design_resolution": preflight["tests"], "rows": rows,
            "guards": verified_clean_guards, "frozen_source": code_for_review,
        }
        decl_rel = verification.get("declarative_checks_evidence_path")
        if isinstance(decl_rel, str) and decl_rel:
            decl_path = relative_file(self.root, decl_rel)
            if sha256_file(decl_path) != verification.get("declarative_checks_evidence_sha256"):
                raise ValueError("Saved clean_verify declarative_checks_evidence hash mismatch")
            evidence_payload["declarative_checks"] = read_json(decl_path)
        if verified_struct_manifest is not None:
            evidence_payload["structured_results"] = verified_struct_manifest
        if verified_replay_equiv is not None:
            evidence_payload["replay_equivalence"] = verified_replay_equiv
        if omitted_frozen_sources:
            evidence_payload["omitted_frozen_sources"] = omitted_frozen_sources
        review_evidence = json.dumps(evidence_payload, ensure_ascii=False)
        final_reviewer = (
            getattr(self, "stage_reviewer", self.reviewer)
            if getattr(self, "execution_mode", "legacy") == "staged"
            else self.reviewer
        )
        not_testable = sum(row["metric"] == "not_testable" for row in rows)
        for _ in range(3):
            conclusion = json_object(self.model(final_reviewer, [
                {"role": "system", "content": self.final_checklist},
                {"role": "user", "content": review_evidence},
            ], json_output=True))
            atomic_json(self.root / "final_audit.json", {**conclusion, "audit_scope": FINAL_AUDIT_SCOPE})
            if conclusion.get("verdict") == "REVISE":
                raise ValueError(f"Final evidence review REVISE: {conclusion.get('issues')}")
            grade, summary = conclusion.get("grade"), conclusion.get("summary")
            if (conclusion.get("verdict") == "PASS" and grade in VERDICTS
                    and (not not_testable or grade != "fully")
                    and (not_testable < len(plan["claims"]) or grade == "unclear")
                    and isinstance(summary, str) and summary.strip()
                    and not re.search(r"(?<!\w)[+-]?\d+(?:\.\d+|%)", summary)):
                break
            self.retry_count += 1
        else:
            raise ValueError("Reviewer did not produce a compliant qualitative verdict within 3 attempts")
        mapping = [
            {"claim_id": row["claim_id"], "metric": row["metric"],
             "file": f"{out.name}/results.csv", "data_row": i + 1, "column": "value"}
            for i, row in enumerate(rows)
        ]
        atomic_json(self.root / "claim_to_source_map.json", mapping)
        from report_writer import write_verified_report

        write_verified_report(
            run_root=self.root,
            model_fn=self.model,
            kimi_client=self.kimi,
            image_part_fn=image_part,
            plan=plan,
            preflight=preflight,
            rows=rows,
            figures=figures,
            out_name=out.name,
            grade=grade,
            summary=summary,
            audit_scope=FINAL_AUDIT_SCOPE,
            figure_audit=visual,
            verdicts=VERDICTS,
            structured_results=verified_struct_manifest,
            replay_equivalence=verified_replay_equiv,
        )
        atomic_json(self.root / "completion.done.json", self.completion_hashes())
        lesson_tag = (
            f"units={plan['experimental_units']}"
            if isinstance(plan.get("experimental_units"), dict)
            else f"rois={plan.get('rois', [])}"
        )
        append_lesson(self.root, f"completed:{grade}", lesson_tag, retries=self.retry_count)

    def render_failure_report(self, reason: str) -> None:
        completed = [name for name in ("plan.locked.json", "execution.done.json", "verification.done.json")
                     if (self.root / name).is_file()]
        title = "# 科研复现实验报告" if getattr(self, "domain", "laion_fmri") == "generic" else "# LAION 复现实验报告"
        lines = [
            f"{title}（未完成 / 技术中断）", "",
            "**结论评级**：`unclear` (`technical_failure`)", "",
            f"- **中断原因**：{reason}",
            f"- **已完成检查点**：{', '.join(completed) if completed else '无'}",
            *(["- 已保存执行对话与工具记录。用相同参数和输出目录可继续。"]
              if (self.work / "transcript.json").is_file() else []),
            "- **局限性说明**：运行在预算或验证约束内未能走完独立终审，依据规范不作肯定性科学推断。",
        ]
        atomic_text(self.root / "report.md", "\n".join(lines) + "\n")

    def lock_and_check(self, plan_file: Path) -> int:
        """Discover assets, validate a plan, bind catalog contract, lock it, and run ``check`` in the real sandbox.

        This does not call a planner or reviewer model. ``audit.json`` records a
        host structural lock, not an independent scientific review.
        """
        from capability_catalog import bind, describe_dataset, discover

        plan_path = Path(plan_file)
        if plan_path.is_symlink() or not plan_path.is_file():
            raise ValueError(f"lock-and-check plan is missing: {plan_path}")
        plan = read_json(plan_path)
        if not isinstance(plan, dict):
            raise ValueError("lock-and-check plan must be a JSON object")
        catalog = discover(self.assets, run_root=self.root, plan=plan)
        discovery = describe_dataset(self.root, assets=self.assets, plan=plan)
        atomic_json(self.work / "dataset_discovery.json", discovery)
        atomic_json(self.work / "capability_catalog.json", catalog)
        if self.domain == "generic" and plan.get("plan_version") != 2:
            plan["domain"] = "generic"
        validate_plan(plan)
        self._validate_data_access(plan)
        plan_binding = bind(plan, catalog, run_root=self.root)
        atomic_json(self.work / "plan_binding.json", plan_binding)
        feasibility_issues = validate_plan_evidence_feasibility(plan, assets=self.assets, catalog=catalog)
        if feasibility_issues:
            detail = "; ".join(f"{item['code']}: {item['problem']}" for item in feasibility_issues)
            raise ValueError(detail)
        preflight = check_stat_reachability(plan)
        if preflight["blocking_issues"]:
            raise ValueError(str(preflight["blocking_issues"]))
        if not (self.code / "reproduce.sh").is_file():
            raise ValueError("candidate/reproduce.sh is required before lock-and-check")
        staged = self.root / "plan.pending.json"
        atomic_json(staged, plan)
        from prompt_composer import write_experiment_context

        exp_ctx = write_experiment_context(
            self.root,
            plan=plan,
            catalog=catalog,
            binding=plan_binding,
            domain=self.domain,
            plan_path_override=staged,
        )
        atomic_json(self.root / "audit.json", {
            "verdict": "PASS",
            "blocking_issues": [],
            "plan_sha256": sha256_file(staged),
            "catalog_sha256": catalog.get("catalog_sha256"),
            "contract_sha256": plan_binding.get("contract_sha256"),
            "experiment_context_sha256": exp_ctx.get("context_sha256"),
            "reviewer": "host-structural-lock",
            "independent_model_review": False,
        })
        staged.replace(self.root / "plan.locked.json")
        result = self.dispatch("run_check", {}, plan)
        if result.get("exit_code") != 0:
            raise RuntimeError(f"check failed ({result.get('log')}): {result.get('tail', '')}")
        if plan.get("declarative_checks"):
            coverage = (result.get("declarative_checks_evidence") or {}).get("coverage") or {}
            if not coverage.get("closed"):
                raise RuntimeError("check finished without closing declarative check coverage")
        atomic_json(self.work / "lock_and_check.done.json", {
            "status": "checked",
            "sandbox_backend": self.backend,
            "discovery_modalities": discovery.get("modalities"),
            "plan_version": plan.get("plan_version", 1),
            "plan_sha256": sha256_file(self.root / "plan.locked.json"),
            "catalog_sha256": catalog.get("catalog_sha256"),
            "contract_sha256": plan_binding.get("contract_sha256"),
            "out_dir": str(self.last_out_dir) if self.last_out_dir else "",
            "check_log": result.get("log"),
            "declarative_checks_evidence_path": result.get("declarative_checks_evidence_path"),
            "independent_model_review": False,
        })
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", required=True, help="Python env path (for bwrap) or Docker image tag")
    parser.add_argument("--backend", choices=("auto", "bwrap", "docker"), default="auto",
                        help="Isolation sandbox backend (default: auto)")
    parser.add_argument("--allow-root", type=Path, action="append", required=True,
                        help="Positive allowlist directory for --paper, --figure, and --asset")
    parser.add_argument("--asset", action="append", default=[], help="Explicit read-only NAME=PATH")
    parser.add_argument("--figure", type=Path, action="append", default=[])
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--turns", type=int, default=24)
    parser.add_argument("--context-bytes", type=int, default=None,
                        help="Bound the UTF-8 size of the executor's message window")
    parser.add_argument("--execution-mode", choices=("staged", "legacy"), default="staged")
    parser.add_argument("--staged-coder", choices=("deepseek", "kimi"), default="deepseek",
                        help="Coding executor in staged mode (default: deepseek; Kimi coordinates & reviews)")
    parser.add_argument("--staged-scheduler", choices=("kimi", "static"), default="kimi",
                        help="Staged orchestrator mode (default: kimi coordinator; static for fixed fit->analysis)")
    parser.add_argument("--worker-turns", type=int, default=12,
                        help="Max turns per single coding worker dispatch in Kimi coordinator mode (default: 12)")
    parser.add_argument("--revise-plan", default="",
                        help="Revise an existing plan.locked.json locally with the given reason and re-audit before executing")
    parser.add_argument("--domain", choices=("auto", "laion_fmri", "generic"), default="auto",
                        help="Prompt preset only (auto: LAION unless only non-LAION assets are mounted)")
    parser.add_argument("--lock-and-check", type=Path, default=None,
                        help="Validate this plan, lock it, and run check in the real sandbox without a planner model")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if getattr(args, "context_bytes", None) is None:
        args.context_bytes = (
            STAGED_EXECUTION_CONTEXT_BYTES
            if getattr(args, "execution_mode", "staged") == "staged"
            else EXECUTION_CONTEXT_BYTES
        )
    if min(args.seconds, args.tokens, args.turns, args.context_bytes) <= 0:
        parser.error("Budgets and turn count must be positive")
    required = ("KIMI_BASE_URL", "KIMI_API_KEY", "KIMI_MODEL",
                "DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL")
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    if missing:
        parser.error("Missing environment variables: " + ", ".join(missing))
    run = None
    try:
        run = Reproduction(args)
        if getattr(args, "lock_and_check", None):
            return run.lock_and_check(args.lock_and_check)
        revise_reason = str(getattr(args, "revise_plan", "") or "")
        plan, preflight = (
            run.plan_and_audit(revision_reason=revise_reason)
            if revise_reason
            else run.plan_and_audit()
        )
        if run.completed():
            (run.root / "failure.json").unlink(missing_ok=True)
            return 0
        (run.root / "completion.done.json").unlink(missing_ok=True)
        (run.root / "report.md").unlink(missing_ok=True)
        repair_note = ""
        for verify_attempt in range(2):
            run.execute(plan, repair_note=repair_note)
            try:
                run.clean_verify(plan, preflight)
                (run.root / "failure.json").unlink(missing_ok=True)
                break
            except LLMError:
                raise
            except (RuntimeError, ValueError) as verify_exc:
                if verify_attempt == 1:
                    raise
                repair_note = verify_exc if isinstance(verify_exc, FitStageFailure) else str(verify_exc)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        out_dir = args.output.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(out_dir / "failure.json", {
            "status": "technical_failure", "reason": str(exc),
            "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })
        if run is not None:
            run.render_failure_report(str(exc))
        append_lesson(out_dir, "technical_failure", str(exc), retries=run.retry_count if run else 0)
        print(f"Run stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
