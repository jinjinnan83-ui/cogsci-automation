"""Acceptance tests for the multimodal Kimi report-writer agent and host slot guards."""
from __future__ import annotations

import base64
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from primitives import atomic_json, canonical_sha256, read_json, sha256_file
from report_writer import (
    build_report_slot_catalog,
    render_single_pass,
    validate_report_draft,
    write_verified_report,
)
import reproduce_agent as ra
from stage_validation import LocalSubprocessRunner
from test_t04b_validation_and_guards import _compliant_full_analysis_py, _seed_t04b_bundle_and_run

# Valid 1x1 PNG bytes for multimodal `image_part` tests.
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a6f0AAAAASUVORK5CYII="
)


def _sample_preflight() -> dict:
    return {
        "tests": [{
            "test": "paired_t",
            "n": 8,
            "family_size": 2,
            "minimum_decision_p": 0.0078,
            "mde_standardized_80pct_power": 1.125,
            "tost_power_at_zero_difference": 0.412,
        }]
    }


def _sample_plan(*, require_figures: bool = False) -> dict:
    return {
        "response_source": "measured",
        "rois": ["FFA1", "V1v", "EBA"],
        "checks": [
            "asset_inventory_and_feature_provenance",
            "metadata_and_feature_alignment",
            "outer_split_disjoint_paired",
        ],
        "require_figures": require_figures,
        "claims": [
            {
                "id": "C1_high_level_encoding",
                "primary_metric": "ffa1_mean_r",
                "control_metrics": ["v1v_mean_r"],
            },
            {
                "id": "C2_cross_roi_consistency",
                "primary_metric": "profile_perm_r",
                "control_metrics": ["eba_mean_r"],
            },
        ],
        "statistics": [
            {"test": "paired_t", "correction": "holm", "family_size": 2},
        ],
    }


def _compliant_draft(*, with_figures: bool = True, not_testable: bool = False) -> str:
    parts = [
        "# LAION 复现实验报告",
        "",
        "结论评级：{{audit:grade}}。",
        "",
        "## 摘要",
        "{{audit:summary}}",
        "",
        "响应来源：{{plan:response_source}}。终审范围：{{audit:scope}}。",
        "",
        "## 统计分辨率预检",
        "检验 {{preflight:p1.test}} 样本量为 {{preflight:p1.n}}，检验族大小为 {{preflight:p1.family_size}}，"
        "最小可达显著性为 {{preflight:p1.minimum_decision_p}}，功效 MDE 为 {{preflight:p1.mde_standardized_80pct_power}}，"
        "TOST 功效为 {{preflight:p1.tost_power_at_zero_difference}}。",
        "",
        "{{table:preflight}}",
        "",
        "## 逐主张复跑结果",
        "- 主张 C1_high_level_encoding：FFA1 相关为 {{metric:r1}}，控制指标 v1v_mean_r 为 {{metric:r2}}。",
    ]
    if not_testable:
        parts.append("- 客观边界声明：{{boundary:r3}}。")
    else:
        parts.append("- 主张 C2_cross_roi_consistency：profile_perm_r 为 {{metric:r3}}，控制指标 eba_mean_r 为 {{metric:r4}}。")
    parts.extend([
        "",
        "{{table:results}}",
    ])
    if with_figures:
        parts.extend([
            "",
            "## 图表解读",
            "下图展示 FFA1、V1v 与 EBA 的模型预测对比（{{figure:f1}}），各面板标签与定量结果一致：",
            "",
            "{{figure:f1}}",
            "",
            "图表目录：{{figures:dir}}。",
        ])
    parts.extend([
        "",
        "## 产物溯源",
        "正式结果表：{{results:file}}。",
    ])
    return "\n".join(parts)


class ReportWriterUnitTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "run"
        self.root.mkdir()
        self.out_dir = self.root / "clean_verify-abc"
        (self.out_dir / "figures").mkdir(parents=True)
        self.fig1 = self.out_dir / "figures" / "fig1_roi_comparison.png"
        self.fig1.write_bytes(_TINY_PNG)
        self.plan = _sample_plan(require_figures=True)
        self.preflight = _sample_preflight()
        self.rows = [
            {"claim_id": "C1_high_level_encoding", "metric": "ffa1_mean_r", "value": "0.184000"},
            {"claim_id": "C1_high_level_encoding", "metric": "v1v_mean_r", "value": "0.041000"},
            {"claim_id": "C2_cross_roi_consistency", "metric": "profile_perm_r", "value": "0.215000"},
            {"claim_id": "C2_cross_roi_consistency", "metric": "eba_mean_r", "value": "0.129000"},
        ]
        self.kimi_client = object()

    def test_multimodal_writer_passes_images_without_tools_and_renders_single_pass(self):
        seen: list[dict] = []

        def fake_model(client, messages, **kwargs):
            seen.append({"client": client, "messages": messages, "kwargs": kwargs})
            return {"content": json.dumps({"markdown": _compliant_draft(with_figures=True)})}

        audit = write_verified_report(
            run_root=self.root,
            model_fn=fake_model,
            kimi_client=self.kimi_client,
            image_part_fn=ra.image_part,
            plan=self.plan,
            preflight=self.preflight,
            rows=self.rows,
            figures=[self.fig1],
            out_name=self.out_dir.name,
            grade="fully",
            summary="Planned encoding and cross-ROI metrics were reproduced cleanly.",
            audit_scope=ra.FINAL_AUDIT_SCOPE,
            figure_audit={"verdict": "PASS"},
            verdicts=ra.VERDICTS,
        )
        self.assertTrue(audit["used_agent"])
        self.assertFalse(audit["used_fallback"])
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0]["client"], self.kimi_client)
        self.assertNotIn("tools", seen[0]["kwargs"])
        self.assertTrue(seen[0]["kwargs"].get("json_output"))
        user_content = seen[0]["messages"][1]["content"]
        self.assertIsInstance(user_content, list)
        self.assertEqual(user_content[0]["type"], "text")
        self.assertEqual(user_content[1]["type"], "image_url")
        self.assertTrue(user_content[1]["image_url"]["url"].startswith("data:image/png;base64,"))

        report_text = (self.root / "report.md").read_text(encoding="utf-8")
        self.assertIn("fully", report_text)
        self.assertIn("0.184000", report_text)
        self.assertIn("0.0078", report_text)
        self.assertIn(f"![fig1_roi_comparison]({self.out_dir.name}/figures/fig1_roi_comparison.png)", report_text)
        self.assertEqual(audit["report_sha256"], sha256_file(self.root / "report.md"))
        self.assertEqual(
            read_json(self.root / "report_audit.json")["slot_catalog"]["{{metric:r1}}"]["provenance"]["data_row"],
            1,
        )

        # Single-pass rendering never re-expands literal {{...}} contained inside a slot value.
        literal_draft = "边界：{{boundary:r3}}，评级 {{audit:grade}}，表 {{results:file}}。"
        single_pass = render_single_pass(literal_draft, {
            "{{boundary:r3}}": "`C2` literal {{metric:r99}}",
            "{{audit:grade}}": "partially",
            "{{results:file}}": "clean/results.csv",
        })
        self.assertIn("{{metric:r99}}", single_pass)

    def test_unknown_slot_and_unbalanced_braces_are_rejected_then_retried(self):
        calls = {"n": 0}
        seen_msgs: list[list] = []

        def fake_model(_client, messages, **_kwargs):
            calls["n"] += 1
            seen_msgs.append(list(messages))
            if calls["n"] == 1:
                bad = _compliant_draft(with_figures=True).replace("{{metric:r1}}", "{{metric:r99}}") + "\n{{unclosed"
                return {"content": json.dumps({"markdown": bad})}
            return {"content": json.dumps({"markdown": _compliant_draft(with_figures=True)})}

        audit = write_verified_report(
            run_root=self.root,
            model_fn=fake_model,
            kimi_client=self.kimi_client,
            image_part_fn=ra.image_part,
            plan=self.plan,
            preflight=self.preflight,
            rows=self.rows,
            figures=[self.fig1],
            out_name=self.out_dir.name,
            grade="fully",
            summary="Planned encoding and cross-ROI metrics were reproduced cleanly.",
            audit_scope=ra.FINAL_AUDIT_SCOPE,
            figure_audit={"verdict": "PASS"},
            verdicts=ra.VERDICTS,
        )
        self.assertEqual(calls["n"], 2)
        self.assertTrue(audit["used_agent"])
        self.assertFalse(audit["used_fallback"])
        self.assertEqual(len(audit["attempts"]), 2)
        self.assertFalse(audit["attempts"][0]["ok"])
        joined_err = " ".join(audit["attempts"][0]["errors"])
        self.assertIn("{{metric:r99}}", joined_err)
        self.assertIn("malformed or unbalanced", joined_err)
        self.assertIn("{{metric:r99}}", seen_msgs[1][-1]["content"])

    def test_handwritten_numbers_percents_quantities_and_verdict_words_are_blocked(self):
        catalog = build_report_slot_catalog(
            plan=self.plan,
            preflight=self.preflight,
            rows=self.rows,
            figures=[self.fig1],
            out_name=self.out_dir.name,
            grade="fully",
            summary="Clean reproduction.",
            audit_scope=ra.FINAL_AUDIT_SCOPE,
        )
        base = _compliant_draft(with_figures=True)
        # Allowlisted evidence identifiers pass cleanly.
        self.assertEqual(validate_report_draft(base, catalog, plan=self.plan, verdicts=ra.VERDICTS), [])

        bad_cases = [
            ("arabic_digit", base + "\n额外样本 r = 0.42。\n"),
            ("percent_sign", base + "\n总体提升约 80%。\n"),
            ("chinese_pct", base + "\n覆盖百分之八十区域。\n"),
            ("chinese_qty", base + "\n本文共检验了两个主张。\n"),
            ("english_word", base + "\nEvaluated three metrics across ROIs.\n"),
            ("verdict_word", base + "\n整体结论为 partially 复现。\n"),
            ("raw_image", base + "\n![extra](extra.png)\n"),
            ("raw_table", base + "\n| a | b |\n| --- | --- |\n| x | y |\n"),
        ]
        for label, bad_draft in bad_cases:
            with self.subTest(case=label):
                errs = validate_report_draft(bad_draft, catalog, plan=self.plan, verdicts=ra.VERDICTS)
                self.assertTrue(errs, msg=f"Expected rejection for {label}")

    def test_missing_claim_or_not_testable_boundary_or_figure_is_rejected(self):
        nt_rows = [
            {"claim_id": "C1_high_level_encoding", "metric": "ffa1_mean_r", "value": "0.184000"},
            {"claim_id": "C1_high_level_encoding", "metric": "v1v_mean_r", "value": "0.041000"},
            {"claim_id": "C2_cross_roi_consistency", "metric": "not_testable", "value": "missing 7T asset"},
        ]
        catalog = build_report_slot_catalog(
            plan=self.plan,
            preflight=self.preflight,
            rows=nt_rows,
            figures=[self.fig1],
            out_name=self.out_dir.name,
            grade="partially",
            summary="Objective asset boundary prevented cross-ROI test.",
            audit_scope=ra.FINAL_AUDIT_SCOPE,
        )

        # Valid not_testable draft passes and preserves boundary verbatim.
        ok_nt = _compliant_draft(with_figures=True, not_testable=True)
        self.assertEqual(validate_report_draft(ok_nt, catalog, plan=self.plan, verdicts=ra.VERDICTS), [])
        rendered = render_single_pass(ok_nt, catalog["slots"])
        self.assertIn("`C2_cross_roi_consistency` / `not_testable`: missing 7T asset", rendered)

        # Missing C1 claim slot -> rejected.
        missing_c1 = ok_nt.replace("{{metric:r1}}", "无").replace("{{metric:r2}}", "无")
        self.assertTrue(any("C1_high_level_encoding" in e for e in validate_report_draft(missing_c1, catalog, plan=self.plan, verdicts=ra.VERDICTS)))

        # Missing boundary slot {{boundary:r3}} (even if replaced by {{metric:r3}}) -> rejected.
        missing_boundary = ok_nt.replace("{{boundary:r3}}", "{{metric:r3}}")
        self.assertTrue(any("{{boundary:r3}}" in e for e in validate_report_draft(missing_boundary, catalog, plan=self.plan, verdicts=ra.VERDICTS)))

        # Missing figure slot {{figure:f1}} -> rejected.
        missing_fig = ok_nt.replace("{{figure:f1}}", "图略")
        self.assertTrue(any("{{figure:f1}}" in e for e in validate_report_draft(missing_fig, catalog, plan=self.plan, verdicts=ra.VERDICTS)))

        # Prompt payload should not require repeating {{metric:rN}} for not_testable rows; boundary slot alone suffices.
        from report_writer import _catalog_prompt_payload

        payload = _catalog_prompt_payload(
            plan=self.plan,
            preflight=self.preflight,
            rows=nt_rows,
            catalog=catalog,
            figure_audit={"verdict": "PASS"},
        )
        self.assertNotIn("C2_cross_roi_consistency", payload["required_slots"]["per_claim_metric_slots"])
        self.assertEqual(payload["required_slots"]["not_testable_boundary_slots"], ["{{boundary:r3}}"])
        boundary_only_draft = (
            "# 报告\n\n评级：{{audit:grade}}。{{audit:summary}}\n"
            "文件：{{results:file}}。\n{{table:results}}\n{{table:preflight}}\n"
            "可测指标：{{metric:r1}}。\n边界：{{boundary:r3}}。\n{{figure:f1}}\n"
        )
        self.assertEqual(validate_report_draft(boundary_only_draft, catalog, plan=self.plan, verdicts=ra.VERDICTS), [])

    def test_three_failures_and_model_exception_both_fallback_to_deterministic_template(self):
        # 1) Three invalid drafts -> deterministic fallback
        calls = {"n": 0}

        def always_invalid(_client, _messages, **_kwargs):
            calls["n"] += 1
            return {"content": json.dumps({"markdown": _compliant_draft(with_figures=True) + "\n手写数值 0.99。"})}

        audit_3fail = write_verified_report(
            run_root=self.root,
            model_fn=always_invalid,
            kimi_client=self.kimi_client,
            image_part_fn=ra.image_part,
            plan=self.plan,
            preflight=self.preflight,
            rows=self.rows,
            figures=[self.fig1],
            out_name=self.out_dir.name,
            grade="fully",
            summary="Clean reproduction.",
            audit_scope=ra.FINAL_AUDIT_SCOPE,
            figure_audit={"verdict": "PASS"},
            verdicts=ra.VERDICTS,
        )
        self.assertEqual(calls["n"], 3)
        self.assertFalse(audit_3fail["used_agent"])
        self.assertTrue(audit_3fail["used_fallback"])
        self.assertIn("3 attempts", audit_3fail["fallback_reason"])
        self.assertEqual(len(audit_3fail["attempts"]), 3)
        report_3fail = (self.root / "report.md").read_text(encoding="utf-8")
        self.assertIn("## 干净沙箱独立复跑结果", report_3fail)
        self.assertIn("`C1_high_level_encoding` / `ffa1_mean_r` = 0.184000", report_3fail)

        # 2) Model exception -> deterministic fallback without raising
        def boom(_client, _messages, **_kwargs):
            raise ra.LLMError("simulated rate limit")

        audit_err = write_verified_report(
            run_root=self.root,
            model_fn=boom,
            kimi_client=self.kimi_client,
            image_part_fn=ra.image_part,
            plan=self.plan,
            preflight=self.preflight,
            rows=self.rows,
            figures=[self.fig1],
            out_name=self.out_dir.name,
            grade="fully",
            summary="Clean reproduction.",
            audit_scope=ra.FINAL_AUDIT_SCOPE,
            figure_audit={"verdict": "PASS"},
            verdicts=ra.VERDICTS,
        )
        self.assertTrue(audit_err["used_fallback"])
        self.assertIn("simulated rate limit", audit_err["fallback_reason"])
        self.assertEqual(audit_err["report_sha256"], sha256_file(self.root / "report.md"))


class CleanVerifyReportWriterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp / "run")
        self.assets = {"laion": self.bundle}

    def test_clean_verify_end_to_end_with_figures_and_without_figures(self):
        # 1) With no figures (existing clean_verify path), using Kimi report writer cleanly.
        (self.run_root / "candidate" / "analysis.py").write_text(_compliant_full_analysis_py(), encoding="utf-8")
        (self.run_root / "candidate" / "reproduce.sh").write_text(
            "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n",
            encoding="utf-8",
        )
        run_obj = ra.Reproduction.__new__(ra.Reproduction)
        run_obj.root = self.run_root
        run_obj.code = self.run_root / "candidate"
        run_obj.work = self.run_root / "execution"
        run_obj.kimi = object()
        run_obj.reviewer = object()
        run_obj.final_checklist = ""
        run_obj.retry_count = 0
        run_obj.run_container = LocalSubprocessRunner(run_root=self.run_root, assets=self.assets)

        seen_clients: list[str] = []

        def dispatch_model(client, _messages, **_kwargs):
            if client is run_obj.reviewer:
                seen_clients.append("reviewer")
                return {
                    "content": json.dumps({
                        "verdict": "PASS",
                        "grade": "fully",
                        "summary": "All planned claims and controls reproduced cleanly.",
                    })
                }
            seen_clients.append("kimi_report")
            return {"content": json.dumps({"markdown": _compliant_draft(with_figures=False)})}

        run_obj.model = dispatch_model
        run_obj.clean_verify(self.plan, _sample_preflight())

        self.assertEqual(seen_clients, ["reviewer", "kimi_report"])
        done = read_json(self.run_root / "completion.done.json")
        self.assertEqual(
            set(done.keys()),
            {"verification.done.json", "report.md", "claim_to_source_map.json", "figure_audit.json", "final_audit.json"},
        )
        report_audit = read_json(self.run_root / "report_audit.json")
        self.assertTrue(report_audit["used_agent"])
        self.assertEqual(report_audit["figures_passed"], [])
        self.assertEqual(report_audit["report_sha256"], done["report.md"])

        # 2) With figures on the cached verification (simulate produced PNG + updated verification.done.json),
        # re-running clean_verify sends image_part to both figure audit and Kimi report writer.
        verification = read_json(self.run_root / "verification.done.json")
        out_dir = self.run_root / verification["directory"]
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(exist_ok=True)
        fig = fig_dir / "fig1_encoding.png"
        fig.write_bytes(_TINY_PNG)
        verification["artifacts"] = {
            rel: sha256_file(out_dir / rel)
            for rel in sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())
        }
        atomic_json(self.run_root / "verification.done.json", verification)
        self.plan["require_figures"] = True

        seen_multimodal: list[tuple[str, bool]] = []

        def dispatch_with_fig(client, messages, **_kwargs):
            if client is run_obj.reviewer:
                seen_multimodal.append(("reviewer", False))
                return {
                    "content": json.dumps({
                        "verdict": "PASS",
                        "grade": "fully",
                        "summary": "All planned claims and figures reproduced cleanly.",
                    })
                }
            content = messages[-1]["content"]
            has_img = isinstance(content, list) and any(item.get("type") == "image_url" for item in content)
            if "Layout/label sanity check" in messages[0]["content"]:
                seen_multimodal.append(("figure_audit", has_img))
                return {"content": json.dumps({"verdict": "PASS", "issues": []})}
            seen_multimodal.append(("kimi_report", has_img))
            return {"content": json.dumps({"markdown": _compliant_draft(with_figures=True)})}

        run_obj.model = dispatch_with_fig
        run_obj.clean_verify(self.plan, _sample_preflight())

        self.assertEqual(
            seen_multimodal,
            [("figure_audit", True), ("reviewer", False), ("kimi_report", True)],
        )
        fig_report = (self.run_root / "report.md").read_text(encoding="utf-8")
        self.assertIn(f"![fig1_encoding]({out_dir.name}/figures/fig1_encoding.png)", fig_report)
        self.assertEqual(read_json(self.run_root / "report_audit.json")["figures_passed"], ["fig1_encoding.png"])
        self.assertTrue(run_obj.completed())


if __name__ == "__main__":
    unittest.main()
