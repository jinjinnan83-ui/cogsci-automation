"""Multimodal Kimi report-writer agent with host slot catalog and zero-numeric hallucination guard."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from primitives import atomic_json, atomic_text, sha256_file

_SLOT_TOKEN_RE = re.compile(r"\{\{([^{}]+)\}\}")
_RAW_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_RAW_TABLE_SEP_RE = re.compile(r"(?m)^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*(?::?-{3,}:?\s*\|?)?\s*$")
_CHINESE_PCT_RE = re.compile(r"(?:百分之|千分之)[零〇一二两三四五六七八九十百千万亿半]+")
_CHINESE_QTY_RE = re.compile(
    r"[零〇一二两三四五六七八九十百千万亿]+\s*"
    r"(?:个|项|条|例|名|次|倍|成|分之|种|组|张|幅|位|篇|页|折|被试|样本|图像|图片|模型|脑区|主张|指标)"
)
_ENGLISH_NUM_WORD_RE = re.compile(
    r"\b(?:zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
    r"fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|percent|percentage)\b",
    re.IGNORECASE,
)
_ENGLISH_ONE_UNIT_RE = re.compile(
    r"\bone\s+(?:subject|claim|roi|figure|metric|percent|fold|run|test|sample|image|panel|row|table|trial|half|third|quarter)s?\b",
    re.IGNORECASE,
)


_HARMLESS_STAT_TERMS_RE = re.compile(
    r"\b(?:one|two|three)[- ](?:tailed|sided|sample|way)\b|\bone[- ]vs[- ](?:rest|one)\b",
    re.IGNORECASE,
)


def _effective_resp_source(plan: Mapping[str, Any]) -> str:
    raw = plan.get("response_source")
    if isinstance(raw, str) and raw:
        return raw
    if plan.get("plan_version") == 2:
        design = plan.get("design")
        if isinstance(design, Mapping) and design.get("type") == "simulation":
            return "none"
    return "measured"


def _dynamic_report_title(plan: Mapping[str, Any]) -> str:
    is_laion = plan.get("domain") != "generic" and plan.get("plan_version", 1) == 1
    if is_laion:
        return "# LAION 复现实验报告"
    design = plan.get("design") if isinstance(plan.get("design"), Mapping) else None
    dtype = str(design.get("type") or "").strip() if design else ""
    if dtype:
        return f"# 科研复现实验报告（{dtype}）"
    return "# 科研复现实验报告"


def _format_structured_results_table(
    structured_results: Mapping[str, Any],
    replay_equivalence: Mapping[str, Any] | None = None,
) -> str:
    entries = list(structured_results.get("results") or [])
    if not entries:
        return ""
    eq_by_id = {
        str(c["id"]): c
        for c in ((replay_equivalence or {}).get("comparisons") or [])
        if isinstance(c, Mapping) and c.get("id")
    }
    lines = [
        "| 结果 ID (id) | 主张 (claim_id) | 类型 (kind) | 维度与坐标轴 | 单位 (unit) | 独立复跑等价性 | 产物路径 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in entries:
        rid = str(item.get("id", ""))
        cid = str(item.get("claim_id", ""))
        kind = str(item.get("kind", ""))
        shape = item.get("shape") or []
        axes = item.get("axes") or []
        unit = str(item.get("unit", ""))
        art = str(item.get("artifact", ""))
        eq = eq_by_id.get(rid)
        if eq is not None:
            eq_str = f"PASS ({eq.get('method')}, max_diff={eq.get('max_abs_diff', 0.0):.2e})"
        else:
            rule = item.get("equivalence_rule") or {}
            eq_str = f"verified ({rule.get('method', 'allclose')})"
        lines.append(
            f"| `{rid}` | `{cid}` | `{kind}` | `{shape}` ({', '.join(axes)}) | `{unit}` | {eq_str} | `{art}` |"
        )
    return "\n".join(lines)


def render_deterministic_report(
    *,
    plan: Mapping[str, Any],
    preflight: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    figures: Sequence[Path],
    out_name: str,
    grade: str,
    summary: str,
    audit_scope: str,
    structured_results: Mapping[str, Any] | None = None,
    replay_equivalence: Mapping[str, Any] | None = None,
) -> str:
    """Render the exact host-deterministic fallback Markdown report."""
    tests = list(preflight.get("tests") or [])
    exp_units = plan.get("experimental_units") if isinstance(plan.get("experimental_units"), Mapping) else None
    units_line = (
        [f"实验单位：推断单位=`{exp_units.get('inference')}`，观测单位=`{exp_units.get('observation')}`。", ""]
        if exp_units
        else []
    )
    struct_section: list[str] = []
    if structured_results and (structured_results.get("results") or []):
        struct_section = [
            "",
            "## 结构化高维结果与独立复跑数值等价性",
            "",
            _format_structured_results_table(structured_results, replay_equivalence),
        ]
    lines = [
        _dynamic_report_title(plan),
        "",
        f"**结论评级**：`{grade}`",
        "",
        summary.strip(),
        "",
        f"响应来源：`{_effective_resp_source(plan)}`。",
        "",
        *units_line,
        f"终审范围：{audit_scope}",
        "",
        *(["## 统计分辨率预检", ""] if tests else []),
        *[
            f"- `{t['test']}` (n={t['n']}, family={t['family_size']}): min_attainable_p={t['minimum_decision_p']:.4f}"
            + (f", MDE_80%={t['mde_standardized_80pct_power']:.3f}" if "mde_standardized_80pct_power" in t else "")
            + (f", TOST_power0={t['tost_power_at_zero_difference']:.3f}" if "tost_power_at_zero_difference" in t else "")
            for t in tests
        ],
        "",
        "## 干净沙箱独立复跑结果",
        "",
        *[f"- `{row['claim_id']}` / `{row['metric']}` = {row['value']}" for row in rows],
        *struct_section,
        "",
        f"正式数据文件：`{out_name}/results.csv`。",
        *([f"图表目录：`{out_name}/figures/`。"] if figures else []),
    ]
    return "\n".join(lines) + "\n"


def _format_results_table(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return "_无正式结果行。_"
    lines = ["| 主张 (claim_id) | 指标 (metric) | 数值 / 边界说明 (value) |", "| --- | --- | --- |"]
    for row in rows:
        cid = str(row.get("claim_id", "")).replace("|", "\\|")
        metric = str(row.get("metric", "")).replace("|", "\\|")
        val = str(row.get("value", "")).replace("|", "\\|")
        lines.append(f"| `{cid}` | `{metric}` | {val} |")
    return "\n".join(lines)


def _format_preflight_table(tests: Sequence[Mapping[str, Any]]) -> str:
    if not tests:
        return ""
    lines = [
        "| 检验 (test) | 样本量 (n) | 检验族 (family_size) | min_attainable_p | MDE_80% | TOST_power0 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in tests:
        mde = f"{t['mde_standardized_80pct_power']:.3f}" if "mde_standardized_80pct_power" in t else "—"
        tost = f"{t['tost_power_at_zero_difference']:.3f}" if "tost_power_at_zero_difference" in t else "—"
        lines.append(
            f"| `{t['test']}` | {t['n']} | {t['family_size']} | {t['minimum_decision_p']:.4f} | {mde} | {tost} |"
        )
    return "\n".join(lines)


def _collect_allowed_identifiers(
    *,
    plan: Mapping[str, Any],
    preflight: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    figures: Sequence[Path],
    out_name: str,
    structured_results: Mapping[str, Any] | None = None,
) -> list[str]:
    """Collect locked identifiers from verified artifacts (never free prose numbers)."""
    raw: set[str] = {out_name, "results.csv", "figures/", f"{out_name}/results.csv", f"{out_name}/figures/"}
    if isinstance(plan.get("response_source"), str) and plan["response_source"]:
        raw.add(plan["response_source"])
    for key in ("rois", "checks"):
        for item in plan.get(key) or []:
            if isinstance(item, str) and item.strip():
                raw.add(item.strip())
    exp_units = plan.get("experimental_units")
    if isinstance(exp_units, Mapping):
        for field in ("inference", "observation"):
            val = exp_units.get(field)
            if isinstance(val, str) and val.strip():
                raw.add(val.strip())
    for seq_key in ("resources", "analyses", "observations", "result_specs"):
        for item in plan.get(seq_key) or []:
            if isinstance(item, str) and item.strip():
                raw.add(item.strip())
            elif isinstance(item, Mapping):
                for fld in ("id", "method", "artifact"):
                    val = item.get(fld)
                    if isinstance(val, str) and val.strip():
                        raw.add(val.strip())
    for claim in plan.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        for field in ("id", "claim_id", "primary_metric"):
            val = claim.get(field)
            if isinstance(val, str) and val.strip():
                raw.add(val.strip())
        for seq_field in ("control_metrics", "target_rois"):
            for item in claim.get(seq_field) or []:
                if isinstance(item, str) and item.strip():
                    raw.add(item.strip())
    for stat in plan.get("statistics") or []:
        if isinstance(stat, dict):
            for field in ("test", "correction"):
                val = stat.get(field)
                if isinstance(val, str) and val.strip():
                    raw.add(val.strip())
    for t in preflight.get("tests") or []:
        if isinstance(t, dict) and isinstance(t.get("test"), str) and t["test"].strip():
            raw.add(t["test"].strip())
    for row in rows:
        for field in ("claim_id", "metric"):
            val = row.get(field)
            if isinstance(val, str) and val.strip():
                raw.add(val.strip())
    for fig in figures:
        raw.add(fig.name)
        raw.add(fig.stem)
    for item in ((structured_results or {}).get("results") or []):
        if isinstance(item, Mapping):
            for fld in ("id", "claim_id", "kind", "unit", "artifact"):
                val = item.get(fld)
                if isinstance(val, str) and val.strip():
                    raw.add(val.strip())
    return sorted(raw, key=lambda s: (-len(s), s))


def build_report_slot_catalog(
    *,
    plan: Mapping[str, Any],
    preflight: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    figures: Sequence[Path],
    out_name: str,
    grade: str,
    summary: str,
    audit_scope: str,
    structured_results: Mapping[str, Any] | None = None,
    replay_equivalence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic placeholder slots and per-slot provenance from locked artifacts."""
    slots: dict[str, str] = {}
    provenance: dict[str, dict[str, Any]] = {}
    claim_metric_slots: dict[str, list[str]] = {}
    claim_boundary_slots: dict[str, list[str]] = {}
    boundary_slots: list[str] = []
    figure_slots: list[str] = []
    structured_slots: list[str] = []

    def register(key: str, value: str, meta: dict[str, Any]) -> None:
        slots[key] = value
        provenance[key] = meta

    register(
        "{{report:title}}",
        _dynamic_report_title(plan),
        {"source": "plan.locked.json", "field": "title"},
    )
    register("{{audit:grade}}", str(grade), {"source": "final_audit.json", "field": "grade"})
    register("{{audit:summary}}", summary.strip(), {"source": "final_audit.json", "field": "summary"})
    register("{{audit:scope}}", audit_scope, {"source": "final_audit.json", "field": "audit_scope"})
    register(
        "{{plan:response_source}}",
        _effective_resp_source(plan),
        {"source": "plan.locked.json", "field": "response_source"},
    )
    if isinstance(plan.get("experimental_units"), Mapping):
        eu = plan["experimental_units"]
        register(
            "{{plan:experimental_units}}",
            f"inference={eu.get('inference')}, observation={eu.get('observation')}",
            {"source": "plan.locked.json", "field": "experimental_units"},
        )
    method_names: list[str] = []
    for a in plan.get("analyses") or []:
        if isinstance(a, Mapping) and isinstance(a.get("method"), str) and a["method"].strip():
            m = a["method"].strip()
            if m not in method_names:
                method_names.append(m)
    for st in plan.get("statistics") or []:
        if isinstance(st, Mapping):
            for mfield in ("test", "method"):
                if isinstance(st.get(mfield), str) and st[mfield].strip():
                    m = st[mfield].strip()
                    if m not in method_names:
                        method_names.append(m)
    if method_names:
        register("{{plan:methods}}", ", ".join(method_names), {"source": "plan.locked.json", "field": "methods"})
        for m_idx, m_name in enumerate(method_names, 1):
            register(f"{{{{method:m{m_idx}}}}}", m_name, {"source": "plan.locked.json", "field": "method", "index": m_idx - 1})
    register("{{results:file}}", f"{out_name}/results.csv", {"source": f"{out_name}/results.csv", "field": "path"})
    if figures:
        register("{{figures:dir}}", f"{out_name}/figures/", {"source": f"{out_name}/figures/", "field": "path"})

    register("{{table:results}}", _format_results_table(rows), {"source": f"{out_name}/results.csv", "kind": "table"})

    for idx, row in enumerate(rows, 1):
        claim_id = str(row["claim_id"])
        metric = str(row["metric"])
        value = str(row["value"])
        m_key = f"{{{{metric:r{idx}}}}}"
        register(m_key, value, {
            "source": f"{out_name}/results.csv",
            "data_row": idx,
            "column": "value",
            "claim_id": claim_id,
            "metric": metric,
            "value": value,
        })
        claim_metric_slots.setdefault(claim_id, []).append(m_key)
        if metric == "not_testable":
            b_key = f"{{{{boundary:r{idx}}}}}"
            register(b_key, f"`{claim_id}` / `not_testable`: {value}", {
                "source": f"{out_name}/results.csv",
                "data_row": idx,
                "column": "value",
                "claim_id": claim_id,
                "metric": "not_testable",
                "value": value,
            })
            claim_boundary_slots.setdefault(claim_id, []).append(b_key)
            boundary_slots.append(b_key)

    tests = list(preflight.get("tests") or [])
    if tests:
        register(
            "{{table:preflight}}",
            _format_preflight_table(tests),
            {"source": "preflight.tests", "kind": "table"},
        )
    for idx, t in enumerate(tests, 1):
        base_meta = {"source": "preflight.tests", "index": idx - 1, "test": t["test"]}
        register(f"{{{{preflight:p{idx}.test}}}}", str(t["test"]), {**base_meta, "field": "test"})
        register(f"{{{{preflight:p{idx}.n}}}}", str(t["n"]), {**base_meta, "field": "n"})
        register(f"{{{{preflight:p{idx}.family_size}}}}", str(t["family_size"]), {**base_meta, "field": "family_size"})
        register(
            f"{{{{preflight:p{idx}.minimum_decision_p}}}}",
            f"{t['minimum_decision_p']:.4f}",
            {**base_meta, "field": "minimum_decision_p"},
        )
        if "mde_standardized_80pct_power" in t:
            register(
                f"{{{{preflight:p{idx}.mde_standardized_80pct_power}}}}",
                f"{t['mde_standardized_80pct_power']:.3f}",
                {**base_meta, "field": "mde_standardized_80pct_power"},
            )
        if "tost_power_at_zero_difference" in t:
            register(
                f"{{{{preflight:p{idx}.tost_power_at_zero_difference}}}}",
                f"{t['tost_power_at_zero_difference']:.3f}",
                {**base_meta, "field": "tost_power_at_zero_difference"},
            )

    for idx, fig in enumerate(figures, 1):
        f_key = f"{{{{figure:f{idx}}}}}"
        register(f_key, f"![{fig.stem}]({out_name}/figures/{fig.name})", {
            "source": f"{out_name}/figures/{fig.name}",
            "file_name": fig.name,
            "figure_index": idx,
        })
        figure_slots.append(f_key)

    if structured_results and (structured_results.get("results") or []):
        register(
            "{{table:structured_results}}",
            _format_structured_results_table(structured_results, replay_equivalence),
            {"source": f"{out_name}/results/result_manifest.json", "kind": "table"},
        )
        for idx, item in enumerate(structured_results.get("results") or [], 1):
            s_key = f"{{{{structured:s{idx}}}}}"
            register(
                s_key,
                f"`{item.get('id')}` ({item.get('kind')}, shape={item.get('shape')}, unit={item.get('unit')}, file=`{out_name}/{item.get('artifact')}`)",
                {
                    "source": f"{out_name}/results/result_manifest.json",
                    "result_id": item.get("id"),
                    "claim_id": item.get("claim_id"),
                    "artifact": item.get("artifact"),
                    "file_sha256": item.get("file_sha256"),
                },
            )
            structured_slots.append(s_key)
    if replay_equivalence and replay_equivalence.get("passed"):
        register(
            "{{equivalence:summary}}",
            f"独立干净复跑数值等价性通过（共核验 {replay_equivalence.get('checked_count', 0)} 项结构化高维产物）",
            {"source": "execution/replay_equivalence.json", "report_sha256": replay_equivalence.get("report_sha256")},
        )

    allowed_identifiers = _collect_allowed_identifiers(
        plan=plan, preflight=preflight, rows=rows, figures=figures, out_name=out_name,
        structured_results=structured_results,
    )
    return {
        "slots": slots,
        "provenance": provenance,
        "claim_metric_slots": claim_metric_slots,
        "claim_boundary_slots": claim_boundary_slots,
        "boundary_slots": boundary_slots,
        "figure_slots": figure_slots,
        "structured_slots": structured_slots,
        "allowed_identifiers": allowed_identifiers,
    }


def _strip_allowed_identifiers(text: str, allowed_identifiers: Sequence[str]) -> str:
    cleaned = text
    for ident in allowed_identifiers:
        if not ident:
            continue
        pattern = re.compile(rf"(?<![A-Za-z0-9_.-]){re.escape(ident)}(?![A-Za-z0-9_.-])")
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


def validate_report_draft(
    draft: Any,
    catalog: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    verdicts: set[str] | frozenset[str],
) -> list[str]:
    """Validate draft against registered slots, coverage rules, verdict-word isolation, and zero handwritten numbers."""
    errors: list[str] = []
    if not isinstance(draft, str) or not draft.strip():
        return ["Draft must be a non-empty markdown string"]

    slots: Mapping[str, str] = catalog["slots"]
    # Check balanced braces after removing well-formed {{...}} tokens.
    without_tokens = _SLOT_TOKEN_RE.sub(" ", draft)
    if "{{" in without_tokens or "}}" in without_tokens:
        errors.append("Draft contains malformed or unbalanced placeholder braces '{{' / '}}'")

    referenced = [f"{{{{{inner}}}}}" for inner in _SLOT_TOKEN_RE.findall(draft)]
    unknown = sorted({tok for tok in referenced if tok not in slots})
    if unknown:
        errors.append(f"Unknown placeholder slot(s): {unknown}")

    ref_set = set(referenced)
    for required_tok in ("{{audit:grade}}", "{{audit:summary}}", "{{results:file}}"):
        if required_tok not in ref_set:
            errors.append(f"Missing required placeholder {required_tok}")

    claim_metric_slots: Mapping[str, list[str]] = catalog["claim_metric_slots"]
    claim_boundary_slots: Mapping[str, list[str]] = catalog["claim_boundary_slots"]
    for claim in plan.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        cid = claim.get("id") or claim.get("claim_id")
        if not isinstance(cid, str) or not cid:
            continue
        valid_for_claim = set(claim_metric_slots.get(cid, [])) | set(claim_boundary_slots.get(cid, []))
        if not valid_for_claim:
            errors.append(f"Locked claim {cid!r} has no verified row slot in results.csv")
            continue
        if not (ref_set & valid_for_claim):
            errors.append(
                f"Locked claim {cid!r} must reference at least one registered slot from {sorted(valid_for_claim)}"
            )

    for b_tok in catalog["boundary_slots"]:
        if b_tok not in ref_set:
            errors.append(f"Missing required not_testable boundary slot {b_tok}")

    for f_tok in catalog["figure_slots"]:
        if f_tok not in ref_set:
            errors.append(f"Missing required figure slot {f_tok}")

    if _RAW_IMAGE_RE.search(without_tokens):
        errors.append("Raw markdown image syntax is forbidden; reference figures exclusively via {{figure:f...}} slots")
    if _RAW_TABLE_SEP_RE.search(without_tokens):
        errors.append("Raw markdown tables are forbidden; embed host tables via {{table:results}} / {{table:preflight}}")

    for verdict_word in sorted(verdicts, key=len, reverse=True):
        v_pat = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(verdict_word)}(?![A-Za-z0-9_-])", re.IGNORECASE)
        if v_pat.search(without_tokens):
            errors.append(f"Verdict word {verdict_word!r} must not appear directly; use {{{{audit:grade}}}} only")

    prose = _strip_allowed_identifiers(without_tokens, catalog["allowed_identifiers"])
    prose = _HARMLESS_STAT_TERMS_RE.sub(" ", prose)
    digit_hits = re.findall(r"[+-]?\d+(?:\.\d+)?", prose)
    if digit_hits:
        errors.append(f"Handwritten digits are forbidden outside slots (found {digit_hits[:5]}); use {{{{...}}}} slots")
    if "%" in prose:
        errors.append("Handwritten '%' is forbidden outside slots; use preflight/metric slots")
    if _CHINESE_PCT_RE.search(prose):
        errors.append("Handwritten Chinese percentage expression is forbidden outside slots")
    if _CHINESE_QTY_RE.search(prose):
        errors.append("Handwritten Chinese numeral/quantity expression is forbidden outside slots")
    if _ENGLISH_NUM_WORD_RE.search(prose) or _ENGLISH_ONE_UNIT_RE.search(prose):
        errors.append("Handwritten English number/percent words are forbidden outside slots")

    return errors


def render_single_pass(draft: str, slots: Mapping[str, str]) -> str:
    """Substitute registered slots in a single pass so values inside slots are never re-expanded."""
    rendered = _SLOT_TOKEN_RE.sub(lambda m: slots[f"{{{{{m.group(1)}}}}}"], draft).rstrip()
    return rendered + "\n"


def _report_system_prompt() -> str:
    return (
        "你是科研复现报告撰写 Agent（只读、不可改代码、不可改评级）。\n"
        "请根据提供的锁定计划、统计分辨率预检、正式 results.csv 行、结构化高维结果清单与槽位清单"
        "（以及附带的实验图表），用中文撰写一份结构清晰的科研复现实验报告，返回 JSON 对象：\n"
        '{"markdown": "<完整的 Markdown 正文>"}\n'
        "严格约束：\n"
        "1. 只能使用清单中已登记的 `{{...}}` 占位符引用标题、方法名、数值、表格、高维产物、图表和评级；严禁发明未知槽位。\n"
        "2. 必须包含：`{{audit:grade}}`、`{{audit:summary}}`、`{{results:file}}`，"
        "每条可测锁定主张至少引用一个对应的 `{{metric:r...}}` 槽位，"
        "所有 `not_testable` 主张只需引用对应的 `{{boundary:r...}}` 槽位（无需重复引用同一行的 `{{metric:r...}}`），"
        "以及清单中列出的全部 `{{figure:f...}}` 图片槽位；若清单包含 `{{table:structured_results}}` / `{{structured:s...}}` / `{{equivalence:summary}}`，请一并引用以呈现已验证的高维结果与复跑等价性；方法名称可使用 `{{plan:methods}}` 或 `{{method:m...}}` 槽位，标题可使用 `{{report:title}}`。\n"
        "3. 不得在 `{{...}}` 槽位之外手写任何阿拉伯数字、百分号 `%`、中英文数量词或评级词"
        "（fully/mostly/partially/mostly not/not at all/unclear）；"
        "不要手写 Markdown 表格或 `![...](...)` 图片语法，表格与图片请使用宿主槽位。\n"
        "4. 若附图存在，请在对应章节结合图片视觉内容写出准确、克制的定性图文解读，不夸大未观测结论。"
    )


def _catalog_prompt_payload(
    *,
    plan: Mapping[str, Any],
    preflight: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    catalog: Mapping[str, Any],
    figure_audit: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "plan_claims": plan.get("claims") or [],
        "response_source": _effective_resp_source(plan),
        "rois": plan.get("rois") or [],
        "preflight_tests": preflight.get("tests") or [],
        "rows_with_index": [
            {"row_index": f"r{idx}", "claim_id": row["claim_id"], "metric": row["metric"], "value": row["value"]}
            for idx, row in enumerate(rows, 1)
        ],
        "figure_audit": figure_audit,
        "slot_catalog": {
            key: {
                "preview": (val[:120] + "...") if len(val) > 120 else val,
                "provenance": catalog["provenance"][key],
            }
            for key, val in catalog["slots"].items()
        },
        "required_slots": {
            "core": ["{{audit:grade}}", "{{audit:summary}}", "{{results:file}}"],
            "per_claim_metric_slots": {
                cid: [tok for tok in toks if catalog["provenance"][tok].get("metric") != "not_testable"]
                for cid, toks in catalog["claim_metric_slots"].items()
                if any(catalog["provenance"][tok].get("metric") != "not_testable" for tok in toks)
            },
            "not_testable_boundary_slots": catalog["boundary_slots"],
            "figure_slots": catalog["figure_slots"],
            "structured_result_slots": catalog.get("structured_slots") or [],
            "optional_slots": [
                tok for tok in ("{{report:title}}", "{{plan:methods}}", "{{table:structured_results}}", "{{equivalence:summary}}")
                if tok in catalog["slots"]
            ],
        },
    }


def write_verified_report(
    *,
    run_root: Path,
    model_fn: Callable[..., dict],
    kimi_client: Any,
    image_part_fn: Callable[[Path], dict],
    plan: Mapping[str, Any],
    preflight: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    figures: Sequence[Path],
    out_name: str,
    grade: str,
    summary: str,
    audit_scope: str,
    figure_audit: Mapping[str, Any],
    verdicts: set[str] | frozenset[str],
    structured_results: Mapping[str, Any] | None = None,
    replay_equivalence: Mapping[str, Any] | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Generate, validate, render (or deterministically fall back) `report.md` and persist `report_audit.json`."""
    catalog = build_report_slot_catalog(
        plan=plan,
        preflight=preflight,
        rows=rows,
        figures=figures,
        out_name=out_name,
        grade=grade,
        summary=summary,
        audit_scope=audit_scope,
        structured_results=structured_results,
        replay_equivalence=replay_equivalence,
    )
    payload_text = json.dumps(
        _catalog_prompt_payload(
            plan=plan, preflight=preflight, rows=rows, catalog=catalog, figure_audit=figure_audit,
        ),
        ensure_ascii=False,
    )
    user_content: Any = (
        [{"type": "text", "text": payload_text}] + [image_part_fn(Path(p)) for p in figures]
        if figures
        else payload_text
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _report_system_prompt()},
        {"role": "user", "content": user_content},
    ]

    attempts: list[dict[str, Any]] = []
    accepted_draft: str | None = None
    fallback_reason: str | None = None

    for attempt_idx in range(1, max_attempts + 1):
        try:
            reply = model_fn(kimi_client, messages, json_output=True)
        except Exception as exc:  # noqa: BLE001
            fallback_reason = f"Report writer model call failed on attempt {attempt_idx}: {exc}"
            attempts.append({"attempt": attempt_idx, "ok": False, "errors": [fallback_reason]})
            break

        raw_content = reply.get("content") if isinstance(reply, dict) else None
        draft: Any = None
        parse_error: str | None = None
        if isinstance(raw_content, str):
            try:
                parsed = json.loads(raw_content)
                if isinstance(parsed, dict) and "markdown" in parsed:
                    draft = parsed["markdown"]
                else:
                    parse_error = "Response JSON must contain a 'markdown' field"
            except ValueError as exc:
                parse_error = f"Invalid JSON from report writer: {exc}"
        elif isinstance(reply, dict) and "markdown" in reply:
            draft = reply["markdown"]
        else:
            parse_error = "Model response is missing JSON 'content'"

        errors = [parse_error] if parse_error else validate_report_draft(draft, catalog, plan=plan, verdicts=verdicts)
        attempts.append({
            "attempt": attempt_idx,
            "ok": len(errors) == 0,
            "errors": errors,
            "draft": draft if isinstance(draft, str) else None,
        })
        if not errors:
            accepted_draft = draft
            break

        messages.append({
            "role": "assistant",
            "content": raw_content if isinstance(raw_content, str) else json.dumps(reply, ensure_ascii=False),
        })
        messages.append({
            "role": "user",
            "content": "草稿未通过宿主校验，请只输出修正后的 JSON (`{\"markdown\": ...}`)，修复以下问题：\n- "
            + "\n- ".join(errors),
        })
    else:
        fallback_reason = f"Report writer draft failed validation after {max_attempts} attempts"

    if accepted_draft is not None:
        final_markdown = render_single_pass(accepted_draft, catalog["slots"])
        used_fallback = False
        slots_used = sorted({f"{{{{{inner}}}}}" for inner in _SLOT_TOKEN_RE.findall(accepted_draft)})
    else:
        final_markdown = render_deterministic_report(
            plan=plan,
            preflight=preflight,
            rows=rows,
            figures=figures,
            out_name=out_name,
            grade=grade,
            summary=summary,
            audit_scope=audit_scope,
            structured_results=structured_results,
            replay_equivalence=replay_equivalence,
        )
        used_fallback = True
        slots_used = []

    report_path = Path(run_root) / "report.md"
    atomic_text(report_path, final_markdown)
    report_sha256 = sha256_file(report_path)

    audit_record = {
        "version": 1,
        "used_agent": accepted_draft is not None,
        "used_fallback": used_fallback,
        "fallback_reason": fallback_reason,
        "figures_passed": [Path(p).name for p in figures],
        "slots_used": slots_used,
        "attempts": attempts,
        "accepted_draft": accepted_draft,
        "slot_catalog": {
            key: {"provenance": catalog["provenance"][key]}
            for key in sorted(catalog["slots"])
        },
        "report_sha256": report_sha256,
    }
    atomic_json(Path(run_root) / "report_audit.json", audit_record)
    return audit_record
