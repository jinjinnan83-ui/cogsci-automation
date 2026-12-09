"""T03 Prompt Assembler: [Stage Header + Verbatim Contract Slices + Tail Instruction].

Enforces:
- Concise, stage-scoped, non-normative task header (no cross-stage shared mega-prefix).
- Host-extracted verbatim slices from locked files via `repo_contract.extract_slices`,
  automatically recorded in `prompt_manifest.json` without static slice files.
- Strict narrow-selector guards: rejects empty `""` / root `"/"` selectors, forbids raw
  `lines:` or whole-file slices on `primitives.py` (preventing 45 KB dumps and raw
  checkpoint hash leakage; functions/classes must use `symbol:`, constants must use
  `constant:`), forbids whole-file `laion_spec.md` dumps, and blocks broad container
  pointers before `prompt_manifest.json` is touched.
- Dynamic turn-specific instructions strictly placed at the prompt tail.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from repo_contract import (
    REPO_CONTRACT_FILENAME,
    ROOT,
    SOURCE_ALIASES,
    _extract_spec_slice,
    _load_verified_locked_source,
    extract_slices,
)

MAX_STAGE_NAME_CHARS = 64
MAX_TASK_ID_CHARS = 80
MAX_OBJECTIVE_CHARS = 240

BROAD_REPO_CONTRACT_POINTERS = frozenset({
    "/primitives",
    "/primitives/symbols",
    "/primitives/constants",
    "/assets",
})


def _normalize_slice_spec(item: dict | tuple[str, str]) -> tuple[str, str, str]:
    if isinstance(item, tuple) and len(item) == 2:
        raw_source, selector = item
    elif isinstance(item, dict) and isinstance(item.get("source"), str) and isinstance(item.get("selector"), str):
        raw_source, selector = item["source"], item["selector"]
    else:
        raise ValueError(f"Invalid slice spec: {item!r}")

    if not isinstance(raw_source, str) or not isinstance(selector, str):
        raise ValueError(f"Slice source and selector must be strings: {item!r}")

    canonical_source = SOURCE_ALIASES.get(raw_source)
    if canonical_source is None:
        raise ValueError(f"Unsupported slice source: {raw_source!r}")

    stripped = selector.strip()
    if not stripped or stripped == "/":
        raise ValueError(
            f"Empty or root selector {selector!r} on {canonical_source} is forbidden in prompt assembly; "
            "use narrow symbol:, constant:, section:, table:, column:, or field pointers"
        )
    return raw_source, canonical_source, selector


def validate_assembler_slice_specs(
    run_root: Path | str,
    slice_specs: Sequence[dict | tuple[str, str]],
    *,
    primitives_path: Path | str | None = None,
    spec_path: Path | str | None = None,
) -> list[tuple[str, str]]:
    """Pre-validate all slice selectors before any write to `prompt_manifest.json`."""
    if not slice_specs:
        raise ValueError("Prompt assembly requires at least one contract slice specification")

    root = Path(run_root).resolve()
    resolved_primitives = Path(primitives_path) if primitives_path is not None else None
    resolved_spec = Path(spec_path) if spec_path is not None else None
    cached_spec_text: str | None = None
    normalized: list[tuple[str, str]] = []

    for item in slice_specs:
        raw_source, canonical_source, selector = _normalize_slice_spec(item)
        stripped = selector.strip()

        if canonical_source == "primitives.py":
            # Raw `lines:` on primitives.py could slice top-level hash maps (e.g. INDIVIDUAL_SHA256)
            # or the entire 45 KB file. Require `symbol:` for code; use `repo_contract` + `constant:`
            # for hash-masked constants.
            if not stripped.startswith("symbol:") or not stripped.partition(":")[2].strip():
                raise ValueError(
                    f"Selector {selector!r} on primitives.py is forbidden; "
                    "use 'symbol:<name>' for functions/classes or ('repo_contract', 'constant:<NAME>') for constants"
                )

        elif canonical_source == REPO_CONTRACT_FILENAME:
            clean_ptr = stripped.rstrip("/") if stripped.startswith("/") else stripped
            if clean_ptr in BROAD_REPO_CONTRACT_POINTERS:
                raise ValueError(
                    f"Broad container pointer {selector!r} on {REPO_CONTRACT_FILENAME} is forbidden; "
                    "select specific symbols, constants, manifests, tables, or columns"
                )
            for prefix in ("symbol:", "constant:", "manifest:", "table:", "column:"):
                if stripped.startswith(prefix) and not stripped.partition(":")[2].strip():
                    raise ValueError(f"Incomplete selector {selector!r}")

        elif canonical_source in {"laion_spec.md", "generic_neuro_spec.md"}:
            if cached_spec_text is None:
                _, spec_obj = _load_verified_locked_source(
                    root, canonical_source, primitives_path=resolved_primitives, spec_path=resolved_spec
                )
                assert isinstance(spec_obj, str)
                cached_spec_text = spec_obj
            resolved_ptr, _ = _extract_spec_slice(cached_spec_text, selector)
            spec_lines = cached_spec_text.splitlines()
            non_empty_end = len(spec_lines)
            while non_empty_end > 1 and not spec_lines[non_empty_end - 1].strip():
                non_empty_end -= 1
            start_s, _, end_s = resolved_ptr.partition(":")[2].partition("-")
            if non_empty_end > 1 and int(start_s) == 1 and int(end_s) >= non_empty_end:
                raise ValueError(
                    f"Selector {selector!r} resolves to the entire {canonical_source} (1..{end_s}); "
                    "select a specific section (e.g. 'section:3') or bounded line range"
                )

        normalized.append((raw_source, selector))

    return normalized


def format_stage_header(*, stage: str, task_id: str, objective: str) -> str:
    """Render a short, stage-local, non-normative orientation header."""
    for label, val, limit in (
        ("stage", stage, MAX_STAGE_NAME_CHARS),
        ("task_id", task_id, MAX_TASK_ID_CHARS),
        ("objective", objective, MAX_OBJECTIVE_CHARS),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{label} must be a nonempty string")
        if "\n" in val.strip() or "\r" in val.strip():
            raise ValueError(f"{label} must be a single-line summary without embedded blocks")
        if len(val.strip()) > limit:
            raise ValueError(f"{label} exceeds {limit} characters ({len(val.strip())})")

    return "\n".join([
        "[TASK HEADER | orientation-only, non-normative]",
        f"stage: {stage.strip()}",
        f"task_id: {task_id.strip()}",
        f"objective: {objective.strip()}",
        "note: 本环节头仅作任务定位，无独立规范约束力；一切接口、Schema、主张与检查项均以紧随其后的锁定契约切片原文为准。",
    ])


def format_contract_slices_block(slices: Sequence[dict]) -> str:
    """Render host-extracted verbatim slices without altering a single character of slice text."""
    lines = [
        "[CONTRACT SLICES | authoritative verbatim]",
        "rule: 以下契约正文由宿主从锁定文件按指针/符号原样提取并记录于 prompt_manifest.json；"
        "若锁定科学计划与工程契约冲突或所需契约缺失，必须报告 BLOCK，严禁猜测或自行改写契约。",
    ]
    for idx, entry in enumerate(slices, start=1):
        header = (
            f"--- SLICE {idx} "
            f"[source={entry['source']} selector={entry['selector']} "
            f"pointer={entry['resolved_pointer']} sha256={entry['slice_sha256'][:16]}] ---"
        )
        lines.append(header)
        lines.append(entry["text"])
    return "\n".join(lines)


def format_tail_instruction(dynamic_instruction: str) -> str:
    if not isinstance(dynamic_instruction, str) or not dynamic_instruction.strip():
        raise ValueError("dynamic_instruction must be a nonempty string")
    return "[DYNAMIC INSTRUCTION]\n" + dynamic_instruction.strip()


def assemble_prompt(
    run_root: Path | str,
    *,
    stage: str,
    task_id: str,
    objective: str,
    slice_specs: Sequence[dict | tuple[str, str]],
    dynamic_instruction: str,
    turns: Sequence[dict] | None = None,
    consumer: str | None = None,
    manifest_path: Path | str | None = None,
    primitives_path: Path | str | None = None,
    spec_path: Path | str | None = None,
) -> dict:
    """Assemble `[Stage Header + Verbatim Contract Slices + Tail Dynamic Instruction]`.

    Validates all selectors up front, extracts verbatim slices via `repo_contract.extract_slices`
    (updating `prompt_manifest.json` with zero static slice files), and returns both the
    ordered OpenAI `messages` list and full `text` view.
    """
    header_block = format_stage_header(stage=stage, task_id=task_id, objective=objective)
    tail_block = format_tail_instruction(dynamic_instruction)
    validated_specs = validate_assembler_slice_specs(
        run_root, slice_specs, primitives_path=primitives_path, spec_path=spec_path
    )

    effective_consumer = (consumer or f"{stage.strip()}:{task_id.strip()}").strip()
    extracted = extract_slices(
        run_root,
        validated_specs,
        consumer=effective_consumer,
        manifest_path=manifest_path,
        primitives_path=primitives_path,
        spec_path=spec_path,
    )
    contract_block = format_contract_slices_block(extracted)

    history = list(turns or [])
    for msg in history:
        if not isinstance(msg, dict) or msg.get("role") == "system":
            raise ValueError("Intra-task turns must be non-system message dicts")

    system_content = f"{header_block}\n\n{contract_block}"
    messages = [
        {"role": "system", "content": system_content},
        *history,
        {"role": "user", "content": tail_block},
    ]
    full_text = f"{header_block}\n\n{contract_block}\n\n{tail_block}"

    return {
        "stage": stage.strip(),
        "task_id": task_id.strip(),
        "consumer": effective_consumer,
        "header_block": header_block,
        "contract_block": contract_block,
        "tail_block": tail_block,
        "messages": messages,
        "text": full_text,
        "slices": [{k: v for k, v in item.items() if k != "text"} for item in extracted],
    }
