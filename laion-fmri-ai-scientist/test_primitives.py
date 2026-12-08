"""Unit tests for primitives.py, llm.py, and reproduce_agent.py deterministic guards."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from llm import LLMClient
from primitives import (
    TrainOnlyScaler, assert_aligned, check_stat_reachability, data_root,
    describe, holm_adjust, load_features, load_metadata,
    load_nc_values, load_noise_ceiling, load_responses, load_shard, load_stimuli,
    mantel_permutation, paired_inference, read_json, record_guard,
    record_analysis_check, save_shard,
    structured_permutation, verify_alignment,
)
from reproduce_agent import (
    ROOT, split_checklist, validate_plan, verify_allowed_path, verify_guards,
)


def test_c1_holm_family_reachability_blocks_mantel_6_models():
    plan_blocked = {
        "statistics": [{
            "test": "mantel", "n": 5, "alternative": "two-sided",
            "alpha": 0.05, "family_size": 6, "correction": "holm", "decision": "significance",
        }]
    }
    res_blocked = check_stat_reachability(plan_blocked)
    assert res_blocked["tests"][0]["decision_reachable"] is False
    assert len(res_blocked["blocking_issues"]) == 1

    plan_ok = {
        "statistics": [{
            "test": "mantel", "n": 5, "alternative": "two-sided",
            "alpha": 0.05, "family_size": 5, "correction": "holm", "decision": "significance",
        }]
    }
    res_ok = check_stat_reachability(plan_ok)
    assert res_ok["tests"][0]["decision_reachable"] is True
    assert res_ok["blocking_issues"] == []


def test_sign_flip_floor_and_tost_power_report():
    # Two-sided n=5 sign-flip min p is 0.0625 -> blocked as significance, allowed as estimate
    blocked = check_stat_reachability({
        "statistics": [{"test": "exact_sign_flip", "n": 5, "alternative": "two-sided", "decision": "significance"}]
    })
    assert blocked["blocking_issues"]

    allowed = check_stat_reachability({
        "statistics": [{"test": "exact_sign_flip", "n": 5, "alternative": "two-sided", "decision": "estimate"}]
    })
    assert allowed["blocking_issues"] == []

    # Low power is reported for the study design.
    tost = check_stat_reachability({
        "statistics": [{
            "test": "paired_tost", "n": 5, "alpha": 0.05,
            "margin": 0.01, "difference_sd": 0.20, "decision": "significance",
        }]
    })
    assert not tost["blocking_issues"]
    assert tost["tests"][0]["tost_power_at_zero_difference"] < .5

    # Paired t reports finite MDE at 80% power
    pt = check_stat_reachability({"statistics": [{"test": "paired_t", "n": 5, "decision": "significance"}]})
    assert pt["blocking_issues"] == []
    assert 1.5 < pt["tests"][0]["mde_standardized_80pct_power"] < 3.0


def test_builtin_stat_without_decision_is_confirmatory_and_floor_checked():
    # Regression for wang2023_nmi_run2 statistics[1]: a fully specified built-in test
    # (test/n/alternative/alpha + prose decision_rule) that omitted "decision" was
    # classified descriptive, so the n=5 floor was never checked.
    omitted = check_stat_reachability({
        "statistics": [{"test": "exact_sign_flip", "n": 5, "alternative": "two-sided", "alpha": 0.05}]
    })
    assert omitted["tests"][0]["decision"] == "significance"
    assert omitted["blocking_issues"], "two-sided n=5 has min p 0.0625 >= 0.05 and must be blocked"

    reachable = check_stat_reachability({
        "statistics": [{"test": "exact_sign_flip", "n": 5, "alternative": "greater", "alpha": 0.05}]
    })
    assert reachable["tests"][0]["decision"] == "significance"
    assert reachable["blocking_issues"] == []
    assert reachable["tests"][0]["minimum_decision_p"] == 0.03125

    opted_out = check_stat_reachability({
        "statistics": [{"test": "exact_sign_flip", "n": 5, "alternative": "two-sided", "decision": "estimate"}]
    })
    assert opted_out["tests"][0]["decision"] == "estimate"
    assert opted_out["blocking_issues"] == []


def test_paired_inference_dual_track_and_holm():
    a = np.array([0.52, 0.48, 0.61, 0.55, 0.59])
    b = np.array([0.40, 0.39, 0.50, 0.44, 0.47])
    res = paired_inference(a, b, margin=0.25, fisher_z=True)
    assert res["n"] == 5
    assert res["positive"] == 5 and res["negative"] == 0
    assert res["p_exact"] == pytest.approx(0.0625)
    assert res["p_exact_floor"] == pytest.approx(0.0625)
    assert res["p_t"] < 0.005
    assert res["equivalent"] is True

    adj = holm_adjust([0.01, 0.04, 0.03])
    assert list(adj) == pytest.approx([0.03, 0.06, 0.06])


def test_structured_permutation():
    # Construct 5x3 matrix with strong ROI offset + positive within-ROI signal
    base = np.array([[0.1, 0.5, 0.9],
                     [0.2, 0.6, 1.0],
                     [0.15, 0.55, 0.95],
                     [0.25, 0.65, 1.05],
                     [0.3, 0.7, 1.1]])
    roi_res = structured_permutation(base, base * 1.1 + 0.02, scheme="within_subject_roi_permutation")
    assert roi_res["n_permutations"] == 6 ** 5
    assert roi_res["effect"] > 0.99

    subj_res = structured_permutation(base, base, scheme="subject_permutation")
    assert subj_res["n_permutations"] == 120


def test_mantel_uses_strict_upper_triangle():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(5, 5))
    sym = x + x.T
    sym_diag_perturbed = sym.copy()
    np.fill_diagonal(sym_diag_perturbed, [999.0, -500.0, 123.0, 0.0, 42.0])
    res = mantel_permutation(sym, sym_diag_perturbed, alternative="greater")
    assert res["n_pairs"] == 10
    assert res["n_permutations"] == 120
    assert res["effect"] == pytest.approx(1.0)
    assert res["p_exact"] <= 2 / 120


def _make_fake_bundle(root: Path, *, n_images: int = 10) -> list[str]:
    """Create a minimal self-consistent LAION bundle under `root`."""
    (root / "stimuli").mkdir(parents=True, exist_ok=True)
    (root / "laion" / "image_features").mkdir(parents=True, exist_ok=True)
    (root / "noise_ceiling").mkdir(parents=True, exist_ok=True)
    names, rows = [], []
    for i in range(n_images):
        ext = "png" if i == 0 else "jpg"
        name = f"img_{i:03d}.{ext}"
        names.append(name)
        kind = "shared" if i < 4 else "unique"
        rows.append({
            "image_name": name, "dataset": "LAION",
            "participant": "shared" if kind == "shared" else "sub-01",
            "unique_or_shared": kind, "n_reps": "2",
        })
    with (root / "stimuli" / "task-images_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_name", "dataset", "participant", "unique_or_shared", "n_reps"])
        w.writeheader()
        w.writerows(rows)
    # CHW stimuli + order.json
    stim = np.arange(n_images * 3 * 227 * 227, dtype=np.uint8).reshape(n_images, 3, 227, 227)
    np.save(root / "laion" / "stimuli_227.npy", stim)
    (root / "laion" / "stimuli_227_order.json").write_text(
        json.dumps({"n": n_images, "image_names": names}), encoding="utf-8"
    )
    # ResNet50 feature + _names.npy
    feat = np.arange(n_images * 8, dtype=np.float32).reshape(n_images, 8)
    np.save(root / "laion" / "image_features" / "resnet50_227.npy", feat)
    np.save(root / "laion" / "image_features" / "resnet50_227_names.npy", np.asarray(names, dtype=str))
    # Main & Face responses (2 repeats per image)
    rng = np.random.default_rng(7)
    labels = [name for name in names for _ in range(2)]
    for proto, rois, pool in (
        ("main", ["V1v", "FFA1", "EBA", "PPA"], "training trials"),
        ("face", ["OFA", "FFA1", "FFA2"], "non-holdout trials"),
    ):
        resp_dir = root / "laion_voxelz_v1" / proto / "all_nc20" / proto / "roi_responses"
        resp_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            resp_dir / "sub-01.npz",
            responses=rng.normal(size=(len(labels), len(rois))).astype(np.float32),
            image_label=np.asarray(labels, dtype=str),
            session=np.asarray(["ses-01"] * len(labels), dtype=str),
            run=np.asarray(["run-01"] * len(labels), dtype=str),
            beta_index=np.arange(len(labels), dtype=np.int32),
            roi_names=np.asarray(rois, dtype=str),
            analysis_status=np.asarray(["eligible"] * len(rois), dtype=str),
            target_keys=np.asarray([f"{proto}:{r}" for r in rois], dtype=str),
            n_support=np.asarray([20] * len(rois), dtype=np.int32),
            normalization=np.asarray("voxel_z"),
            normalization_pool=np.asarray(pool),
        )
    # Scan + support for sub-01 main V1v
    scan_dir = root / "laion_voxelz_v1" / "main" / "scan" / "sub-01" / "main"
    supp_dir = root / "laion_voxelz_v1" / "main" / "support" / "sub-01" / "main" / "V1v"
    scan_dir.mkdir(parents=True, exist_ok=True)
    supp_dir.mkdir(parents=True, exist_ok=True)
    np.savez(scan_dir / "V1v_inputs.npz", nc_values=np.array([5.0, 22.0, 45.5, 61.0], dtype=np.float32))
    np.savez(
        supp_dir / "all_nc20.npz",
        support_index_in_mask=np.array([1, 2, 3], dtype=np.int64),
        nc_threshold=np.float64(20.0), n_support=np.int64(3),
    )
    # Noise ceiling summary CSV (main 4 ROIs)
    with (root / "noise_ceiling" / "noise_ceiling_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["roi", "n_subjects", "across_subject_nc_mean", "within_subject_nc_mean"])
        w.writeheader()
        w.writerow({"roi": "FFA1", "n_subjects": "5", "across_subject_nc_mean": "0.6019", "within_subject_nc_mean": "0.4248"})
        w.writerow({"roi": "V1v", "n_subjects": "5", "across_subject_nc_mean": "0.6512", "within_subject_nc_mean": "0.5100"})
    return names


def test_train_only_scaler(tmp_path, monkeypatch):
    monkeypatch.setenv("LAION_GUARDS_PATH", str(tmp_path / "guards.json"))
    scaler = TrainOnlyScaler()
    with pytest.raises(ValueError, match="Fit the scaler"):
        scaler.transform(np.ones((2, 3)))
    train_x = np.array([[1.0, 5.0], [3.0, 5.0]])
    out = scaler.fit(train_x).transform(train_x)
    assert np.allclose(out[:, 0], [-1.0, 1.0])
    assert np.allclose(out[:, 1], [0.0, 0.0])


def test_c2_guards_recording_and_verification(tmp_path: Path, monkeypatch):
    guards_file = tmp_path / "guards.json"
    monkeypatch.setenv("LAION_GUARDS_PATH", str(guards_file))

    with pytest.raises(ValueError, match="Analysis check failed"):
        record_analysis_check("matrix_alignment", False)
    assert_aligned(np.array(["a", "b"]), np.array(["a", "b"]))

    record_guard("load_responses", protocol="face", roi="OFA", n_trials=20)
    plan = {
        "protocol": "face",
        "claims": [{"id": "c1", "source": "Results", "prediction": "ROI response differences", "primary_metric": "pooled_r", "control_metrics": []}],
        "rois": ["OFA", "FFA1", "FFA2"],
        "conditions": ["stimulus_conditions"], "controls": ["real_holdout"],
        "preprocessing_chain": ["session_z"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "statistics": [{"test": "within_subject_roi_permutation", "n": 5, "n_roi": 3}],
        "seeds": {"split": 0, "subset": 1, "init": 2, "perm": 3},
    }
    plan["checks"] = ["matrix_alignment"]
    with pytest.raises(ValueError, match="Missing planned analysis checks"):
        verify_guards(guards_file, plan, full=False)
    record_analysis_check("matrix_alignment", True)
    verify_guards(guards_file, plan, full=False)
    # Full check fails until declared statistical primitive is actually executed
    with pytest.raises(ValueError, match="within_subject_roi_permutation"):
        verify_guards(guards_file, plan, full=True)

    mat = np.arange(15, dtype=float).reshape(5, 3)
    structured_permutation(mat, mat, scheme="within_subject_roi_permutation")
    verify_guards(guards_file, plan, full=True)


def test_c3_allowlist_and_multi_roi_validation(tmp_path: Path):
    allowed = tmp_path / "allowed_inputs"
    allowed.mkdir()
    paper = allowed / "paper.md"
    paper.write_text("# Test paper\n", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")

    assert verify_allowed_path(paper, [allowed]) == paper.resolve()
    with pytest.raises(ValueError, match="outside --allow-root"):
        verify_allowed_path(outside, [allowed])

    ref_file = ROOT.parent / "上下文备份.md"
    if ref_file.exists():
        with pytest.raises(ValueError, match="benchmark-isolated"):
            verify_allowed_path(ref_file, [ROOT.parent])

    # Multi-ROI including OFA, FFA1, FFA2 passes validate_plan with protocol="face"
    plan = {
        "protocol": "face",
        "claims": [{"id": "c1", "source": "p.4", "prediction": "Face ROI preference", "primary_metric": "pooled_r", "control_metrics": []}],
        "rois": ["OFA", "FFA1", "FFA2"],
        "conditions": ["stimulus_conditions"], "controls": ["matched_inputs"],
        "preprocessing_chain": ["train_session_zscore", "roi_mean"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "statistics": [{"test": "within_subject_roi_permutation", "n": 5, "n_roi": 3}],
        "seeds": {"split": 1, "subset": 2, "init": 3, "perm": 4},
        "data_access": {},
    }
    validate_plan(plan)

    # Checklist splits cleanly and keeps expert persona + universal verdict rules
    raw = (ROOT / "prompts/expert_checklist.md").read_text(encoding="utf-8")
    plan_ck, final_ck = split_checklist(raw)
    assert "认知神经科学专家兼计算机科学家" in plan_ck
    assert "认知神经科学专家兼计算机科学家" in final_ck
    assert "fully" in final_ck and "unclear" in final_ck


def test_llm_client_hostname_and_validation(tmp_path: Path):
    client = LLMClient("https://api.moonshot.cn/v1", "sk-test-secret", "kimi-k3.1-pro", log_dir=tmp_path)
    assert client.hostname == "api.moonshot.cn"
    assert client.endpoint == "https://api.moonshot.cn/v1/chat/completions"
    client._log_response(tmp_path, 0, '{"err": "sk-test-secret"}')
    logged = read_json(tmp_path / "response-01.json")
    assert logged["err"] == "[redacted]"


def test_c5_d2_m3_c8_orchestrator_flows(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import reproduce_agent as ra

    monkeypatch.setattr(ra.Path, "home", lambda: tmp_path)
    allowed = tmp_path / "inputs"
    allowed.mkdir()
    paper = allowed / "target.md"
    paper.write_text("# Visual ROI response across conditions\n", encoding="utf-8")

    monkeypatch.setattr(ra.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    monkeypatch.setattr(ra.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="sha256:dummyimage\n", returncode=0))
    monkeypatch.setenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1")
    monkeypatch.setenv("KIMI_API_KEY", "sk-kimi")
    monkeypatch.setenv("KIMI_MODEL", "kimi-k3.1-pro")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")

    out_dir = tmp_path / "run_out"
    args = SimpleNamespace(
        paper=paper, output=out_dir, runtime="laion:test",
        allow_root=[allowed], asset=[], figure=[], seconds=300, tokens=50000, turns=5, gpu=False,
    )
    run = ra.Reproduction(args)
    assert run.repairer.model == "deepseek-v4-flash"
    assert run.repairer._api_key == run.reviewer._api_key

    valid_plan = {
        "protocol": "face",
        "claims": [
            {"id": "c1", "source": "Section 2", "prediction": "ROI response differences", "primary_metric": "pooled_r", "control_metrics": []},
            {"id": "c2", "source": "Section 3", "prediction": "Between-subject alignment", "primary_metric": "pooled_r", "control_metrics": []},
        ],
        "rois": ["OFA", "FFA1", "FFA2"],
        "conditions": ["visual_conditions"],
        "controls": ["matched_inputs", "independent_encoder"],
        "preprocessing_chain": ["train_session_zscore", "roi_mean"],
        "paper_code_conflicts": [],
        "undisclosed_assumptions": [],
        "statistics": [
            {"test": "within_subject_roi_permutation", "n": 5, "n_roi": 3, "decision": "significance"},
            {"test": "subject_permutation", "n": 5, "decision": "estimate"},
        ],
        "seeds": {"split": 0, "subset": 1, "init": 2, "perm": 3},
        "data_access": {},
    }
    kimi_replies = iter([
        {"role": "assistant", "content": json.dumps(valid_plan)},
        {"role": "assistant", "content": json.dumps({"edits": [
            {"path": ["claims"], "value": [valid_plan["claims"][0]]}
        ]})},  # must be rejected locally!
        {"role": "assistant", "content": json.dumps({"edits": [
            {"path": ["claims"], "value": valid_plan["claims"]}
        ]})},
    ])
    reviewer_payloads = []
    reviewer_replies = iter([
        {"role": "assistant", "content": json.dumps({"verdict": "REVISE", "blocking_issues": [{
            "issue": "Specify the analysis units", "paths": ["claims"],
            "why": "The inference unit is unclear", "fix": "Clarify the unit in each claim"
        }]})},
        {"role": "assistant", "content": json.dumps({"verdict": "PASS", "blocking_issues": []})},
    ])

    def fake_model(client, messages, **kwargs):
        if client is run.kimi:
            return next(kimi_replies)
        if client is run.reviewer:
            reviewer_payloads.append(json.loads(messages[-1]["content"]))
            return next(reviewer_replies)
        raise AssertionError("Unexpected repair-model call")

    monkeypatch.setattr(run, "model", fake_model)
    locked, preflight = run.plan_and_audit()
    assert locked["rois"] == ["OFA", "FFA1", "FFA2"]
    # C5: REVISE attempt was persisted to disk
    assert (out_dir / "audit.attempt-1.json").is_file()
    assert read_json(out_dir / "audit.attempt-1.json")["verdict"] == "REVISE"
    # Dropped claim attempt was caught and recorded
    assert (out_dir / "plan.invalid-2.json").is_file()
    assert (out_dir / "plan.locked.json").is_file()
    # D2: reviewer received laion_spec
    assert "LAION-fMRI" in reviewer_payloads[0]["laion_spec"]

    # M3: write_file + edit_file tool check
    run.dispatch("write_file", {"path": "script.py", "content": "alpha = 0.1\nbeta = 2\n"}, locked)
    run.dispatch("edit_file", {"path": "script.py", "old": "alpha = 0.1", "new": "alpha = 0.05"}, locked)
    assert "alpha = 0.05" in (run.code / "script.py").read_text(encoding="utf-8")

    # C8: failure report rendering preserves completed checkpoint summary
    run.render_failure_report("Simulated container timeout")
    report_txt = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "technical_failure" in report_txt and "plan.locked.json" in report_txt


def test_bwrap_runtime_resolution(tmp_path: Path, monkeypatch):
    import reproduce_agent as ra

    env_dir = tmp_path / "fake_pytorch"
    (env_dir / "bin").mkdir(parents=True)
    py_bin = env_dir / "bin" / "python"
    py_bin.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr(ra.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    backend, root, runtime_id = ra.resolve_runtime("auto", str(env_dir))
    assert backend == "bwrap"
    assert root == env_dir.resolve()
    assert runtime_id.startswith(f"bwrap:{env_dir.resolve()}:")


def test_s1_1_data_root_allowlist_and_describe_paper_source_block(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LAION_GUARDS_PATH", str(tmp_path / "guards.json"))
    # Clean bundle has 0 other files
    clean = tmp_path / "clean_bundle"
    _make_fake_bundle(clean, n_images=8)
    monkeypatch.setenv("LAION_DATA_ROOT", str(clean))
    summary = describe()
    assert "other" not in summary["roles"]

    # Contaminated top-level directory (nsd_preprocessed with paper_source_fig2.csv) must fail-closed
    contaminated = tmp_path / "contaminated"
    _make_fake_bundle(contaminated, n_images=8)
    (contaminated / "nsd_preprocessed").mkdir()
    (contaminated / "nsd_preprocessed" / "paper_source_fig2.csv").write_text("FFA1,0.5\n", encoding="utf-8")
    monkeypatch.setenv("LAION_DATA_ROOT", str(contaminated))
    with pytest.raises(ValueError):
        data_root()

    # Nested paper_source inside an allowed top-level folder must be blocked by describe()
    nested = tmp_path / "nested_leak"
    _make_fake_bundle(nested, n_images=8)
    (nested / "stimuli" / "paper_source_fig3.csv").write_text("NG-FFA1,0.4\n", encoding="utf-8")
    monkeypatch.setenv("LAION_DATA_ROOT", str(nested))
    with pytest.raises(ValueError, match="paper_source"):
        describe()


def test_s1_2_cache_keyed_by_laion_data_root(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LAION_GUARDS_PATH", str(tmp_path / "guards.json"))
    root_a = tmp_path / "bundle_a"
    root_b = tmp_path / "bundle_b"
    _make_fake_bundle(root_a, n_images=6)
    _make_fake_bundle(root_b, n_images=8)

    monkeypatch.setenv("LAION_DATA_ROOT", str(root_a))
    assert data_root() == root_a
    assert load_metadata()["n"] == 6

    monkeypatch.setenv("LAION_DATA_ROOT", str(root_b))
    assert data_root() == root_b
    assert load_metadata()["n"] == 8


def test_s1_3_load_features_strict_length_names_and_h5(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LAION_GUARDS_PATH", str(tmp_path / "guards.json"))
    bundle = tmp_path / "bundle_feat"
    names = _make_fake_bundle(bundle, n_images=10)
    monkeypatch.setenv("LAION_DATA_ROOT", str(bundle))

    # Valid load + subset join
    sub = load_features("resnet50", [names[3], names[1]])
    assert sub.shape == (2, 8) and sub.dtype == np.float32
    assert np.array_equal(sub[0], np.arange(24, 32, dtype=np.float32))

    # Mid-sequence name swap (leaves index 0, len//2=5, -1 untouched!) must raise ValueError
    swapped = list(names)
    swapped[2], swapped[3] = swapped[3], swapped[2]
    names_file = bundle / "laion" / "image_features" / "resnet50_227_names.npy"
    np.save(names_file, np.asarray(swapped, dtype=str))
    with pytest.raises(ValueError):
        load_features("resnet50")

    # Length mismatch (15-row feature + 10-name metadata) must raise ValueError, NOT short-circuit
    np.save(bundle / "laion" / "image_features" / "resnet50_227.npy", np.zeros((15, 8), dtype=np.float32))
    np.save(names_file, np.asarray([f"x_{i}.jpg" for i in range(15)], dtype=str))
    with pytest.raises(ValueError):
        load_features("resnet50")

    # Missing *_names.npy must raise ValueError (no soft skip)
    np.save(bundle / "laion" / "image_features" / "resnet50_227.npy", np.zeros((10, 8), dtype=np.float32))
    names_file.unlink()
    with pytest.raises(ValueError):
        load_features("resnet50")

    # HDF5 f16 -> f32 + full name alignment check
    h5py = pytest.importorskip("h5py")
    h5_path = bundle / "laion" / "image_features" / "multimodal_features_227.h5"
    with h5py.File(h5_path, "w") as h:
        bad_ids = list(names)
        bad_ids[2], bad_ids[3] = bad_ids[3], bad_ids[2]
        h.create_dataset("image_ids", data=np.asarray(bad_ids, dtype="S32"))
        grp = h.create_group("features")
        grp.create_dataset("clip", data=np.ones((10, 4), dtype=np.float16))
    with pytest.raises(ValueError):
        load_features("clip")


def test_s1_4_record_guard_accumulates_protocols_used(tmp_path: Path, monkeypatch):
    guards_path = tmp_path / "guards.json"
    monkeypatch.setenv("LAION_GUARDS_PATH", str(guards_path))
    record_guard("load_responses", protocol="face", roi="OFA", n_trials=20)
    record_guard("load_responses", protocol="main", roi="FFA1", n_trials=20)
    saved = read_json(guards_path)
    assert saved["protocols_used"] == ["face", "main"]


def test_load_responses_blocks_pool_mismatch(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LAION_GUARDS_PATH", str(tmp_path / "guards.json"))
    bundle = tmp_path / "bundle_pool"
    _make_fake_bundle(bundle, n_images=12)
    monkeypatch.setenv("LAION_DATA_ROOT", str(bundle))

    # Overwrite main sub-01.npz with face's non-holdout normalization_pool -> must raise ValueError
    face_npz = bundle / "laion_voxelz_v1" / "face" / "all_nc20" / "face" / "roi_responses" / "sub-01.npz"
    main_npz = bundle / "laion_voxelz_v1" / "main" / "all_nc20" / "main" / "roi_responses" / "sub-01.npz"
    main_npz.write_bytes(face_npz.read_bytes())
    with pytest.raises(ValueError, match="non-holdout"):
        load_responses("sub-01", "FFA1", protocol="main")


def test_s1_6_load_noise_ceiling_returns_floats(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LAION_GUARDS_PATH", str(tmp_path / "guards.json"))
    bundle = tmp_path / "bundle_nc"
    _make_fake_bundle(bundle, n_images=8)
    monkeypatch.setenv("LAION_DATA_ROOT", str(bundle))

    nc = load_noise_ceiling("FFA1")
    row = nc["rows"][0]
    assert type(row["across_subject_nc_mean"]) is float
    assert row["across_subject_nc_mean"] == pytest.approx(0.6019)
    with pytest.raises(ValueError):
        load_noise_ceiling("OFA")


def test_s1_7_load_nc_values_enforces_threshold_and_stimuli_guard(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LAION_GUARDS_PATH", str(tmp_path / "guards.json"))
    bundle = tmp_path / "bundle_ncv"
    names = _make_fake_bundle(bundle, n_images=8)
    monkeypatch.setenv("LAION_DATA_ROOT", str(bundle))

    valid_nc = load_nc_values("sub-01", "V1v", "main")
    assert valid_nc["units"] == "percent_variance" and (valid_nc["nc_support"] >= 20.0).all()

    # Inject index 0 (nc=5.0 < 20.0) into support_index_in_mask -> must raise ValueError
    supp_file = bundle / "laion_voxelz_v1" / "main" / "support" / "sub-01" / "main" / "V1v" / "all_nc20.npz"
    np.savez(
        supp_file,
        support_index_in_mask=np.array([0, 1, 2], dtype=np.int64),
        nc_threshold=np.float64(20.0), n_support=np.int64(3),
    )
    with pytest.raises(ValueError):
        load_nc_values("sub-01", "V1v", "main")

    # Stimuli CHW -> HWC + max_images guardrail + verify_alignment
    imgs = load_stimuli([names[0], names[2]], max_images=4)
    assert imgs.shape == (2, 227, 227, 3) and imgs.dtype == np.uint8
    with pytest.raises(ValueError, match="max_images"):
        load_stimuli(max_images=3)
    rep = verify_alignment()
    assert rep["ok"] is True


def test_s3_protocol_lock_raw_io_ban_and_asset_contamination_guard(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import reproduce_agent as ra

    # 1) validate_plan requires protocol and blocks cross-protocol ROI mismatch (e.g. OFA under main)
    bad_plan = {
        "protocol": "main",
        "claims": [{"id": "c1", "source": "Fig 2", "prediction": "test", "primary_metric": "pooled_r", "control_metrics": []}],
        "rois": ["OFA", "FFA1"],
        "conditions": ["a"], "controls": ["b"], "preprocessing_chain": ["z"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "statistics": [{"test": "paired_t", "n": 5}],
        "seeds": {"split": 0, "subset": 1, "init": 2, "perm": 3},
        "data_access": {},
    }
    with pytest.raises(ValueError, match="protocol"):
        validate_plan(bad_plan)

    main_plan = {**bad_plan, "rois": ["V1v", "FFA1"]}
    validate_plan(main_plan)

    # 2) Fake reproduce.sh / script using bare np.load must be rejected even if guards.json is mocked
    guards_path = tmp_path / "guards.json"
    monkeypatch.setenv("LAION_GUARDS_PATH", str(guards_path))
    monkeypatch.setenv("LAION_SHARDS_DIR", str(tmp_path / "shards"))
    record_guard("load_responses", protocol="main", roi="FFA1", n_trials=20)

    code_dir = tmp_path / "code_cheating"
    code_dir.mkdir()
    (code_dir / "reproduce.sh").write_text("#!/bin/bash\npython run.py\n", encoding="utf-8")
    (code_dir / "run.py").write_text(
        "import numpy as np\nx = np.load('/inputs/data/sub-01.npz')\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="np.load|raw|numpy"):
        verify_guards(guards_path, main_plan, full=False, code_dir=code_dir)

    # Compliant code using primitives + save_shard/load_shard + comment mentioning np.load passes!
    save_shard("step1", feat=np.array([1.0, 2.0]))
    assert np.allclose(load_shard("step1")["feat"], [1.0, 2.0])
    (code_dir / "run.py").write_text(
        "# Note: never call np.load directly\nimport json, primitives\n", encoding="utf-8"
    )
    verify_guards(guards_path, main_plan, full=False, code_dir=code_dir)

    # 3) Mixed protocols ["main", "face"] in guards.json must fail verify_guards
    record_guard("load_responses", protocol="face", roi="FFA1", n_trials=20)
    with pytest.raises(ValueError, match="protocol"):
        verify_guards(guards_path, main_plan, full=False, code_dir=code_dir)

    # 4) Host --asset guard rejects mounting a directory containing nsd_preprocessed/paper_source_fig2.csv
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    paper = allowed / "paper.md"
    paper.write_text("# Paper\n", encoding="utf-8")
    dirty_data = allowed / "data"
    (dirty_data / "laion_voxelz_v1").mkdir(parents=True)
    (dirty_data / "nsd_preprocessed").mkdir(parents=True)
    (dirty_data / "nsd_preprocessed" / "paper_source_fig2.csv").write_text("ans\n", encoding="utf-8")

    monkeypatch.setattr(ra.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    monkeypatch.setattr(ra.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="sha256:dummy\n", returncode=0))
    monkeypatch.setenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1")
    monkeypatch.setenv("KIMI_API_KEY", "sk-k")
    monkeypatch.setenv("KIMI_MODEL", "kimi-k3.1-pro")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-d")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")

    with pytest.raises(ValueError, match="nsd|forbidden|contaminated"):
        ra.Reproduction(SimpleNamespace(
            paper=paper, output=tmp_path / "out_dirty", runtime="laion:test",
            allow_root=[allowed], asset=[f"data={dirty_data}"], figure=[],
            seconds=60, tokens=10000, turns=3, gpu=False,
        ))


def test_p1_root_meta_results_block_and_sh_from_import(tmp_path: Path, monkeypatch):
    import reproduce_agent as ra

    monkeypatch.setenv("LAION_GUARDS_PATH", str(tmp_path / "guards.json"))

    # P1-a: Root-level task-images_metadata.csv layout must pass _check_root_allowlist & load_metadata
    flat = tmp_path / "flat_bundle"
    _make_fake_bundle(flat, n_images=8)
    shutil.move(str(flat / "stimuli" / "task-images_metadata.csv"), str(flat / "task-images_metadata.csv"))
    (flat / "stimuli").rmdir()
    monkeypatch.setenv("LAION_DATA_ROOT", str(flat))
    assert data_root() == flat
    assert load_metadata()["n"] == 8
    assert "other" not in describe()["roles"]

    # P1-b: _is_forbidden_segment blocks conclusion dirs & exact NSD data dirs, allows NSD weight names
    for bad_seg in ("results", "output", "review_sets", "paper_gemini", "_buggy_v1",
                    "presentation_assets", "nsd", "nsd_preprocessed", "paper_source_fig2.csv"):
        assert ra._is_forbidden_segment(bad_seg) is True, f"Expected {bad_seg} to be forbidden"
    assert ra._is_forbidden_segment("nsd_individual20k_adamw_accum1_20261123") is False
    assert ra._is_forbidden_segment("nsd_main_linear") is False
    assert "blind_classify" not in ra.PARAMS

    # P1-c: reproduce.sh inline `from numpy import load` / `from pickle import loads` must be blocked
    guards_path = tmp_path / "guards_sh.json"
    monkeypatch.setenv("LAION_GUARDS_PATH", str(guards_path))
    record_guard("load_responses", protocol="main", roi="FFA1", n_trials=16)
    plan = {
        "protocol": "main",
        "claims": [{"id": "c1", "source": "Fig 2", "prediction": "test", "primary_metric": "pooled_r", "control_metrics": []}],
        "rois": ["V1v", "FFA1"],
        "conditions": ["a"], "controls": ["b"], "preprocessing_chain": ["z"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "statistics": [{"test": "paired_t", "n": 5}],
        "seeds": {"split": 0, "subset": 1, "init": 2, "perm": 3},
    }
    sh_dir = tmp_path / "code_sh_bypass"
    sh_dir.mkdir()
    (sh_dir / "reproduce.sh").write_text(
        "#!/bin/bash\npython -c 'from numpy import load; print(1)'\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="numpy|raw"):
        verify_guards(guards_path, plan, full=False, code_dir=sh_dir)


def test_v1_coverage_requires_primary_controls_and_each_claim(tmp_path):
    from reproduce_agent import load_results

    path = tmp_path / "results.csv"
    plan = {"claims": [
        {"id": "c1", "primary_metric": "effect", "control_metrics": ["null"]},
        {"id": "c2", "primary_metric": "effect", "control_metrics": []},
    ]}
    rows = "claim_id,metric,value\nc1,effect,0.25\n"
    path.write_text(rows)
    with pytest.raises(ValueError, match="c1.*null"):
        load_results(path, plan)
    rows += "c1,null,0.0\n"
    path.write_text(rows)
    with pytest.raises(ValueError, match="c2.*effect"):
        load_results(path, plan)
    path.write_text(rows + "c2,not_testable,Original ROI unavailable\n")
    assert len(load_results(path, plan)) == 3
    path.write_text(rows + "c2,effect,nan\n")
    with pytest.raises(ValueError, match="finite"):
        load_results(path, plan)


def test_v1_stat_contract_matches_executed_tail(tmp_path, monkeypatch):
    rejected = [
        {"test": "ttest_rel", "n": 5}, {"test": "exact_wilcoxon", "n": 5},
        {"test": "within_subject_roi_permutation", "n": 5, "n_roi": 4},
    ]
    assert len(check_stat_reachability({"statistics": rejected})["blocking_issues"]) == len(rejected)
    path = tmp_path / "guards.json"
    monkeypatch.setenv("LAION_GUARDS_PATH", str(path))
    plan = {"protocol": "main", "rois": ["V1v"], "statistics": [
        {"test": "exact_sign_flip", "n": 5, "alternative": "greater"},
    ]}
    assert not check_stat_reachability(plan)["blocking_issues"]
    record_guard("load_responses", protocol="main")
    a, b = np.arange(1, 6), np.zeros(5)
    assert paired_inference(a, b)["p_exact"] == .0625
    with pytest.raises(ValueError, match="greater"):
        verify_guards(path, plan, full=True)
    assert paired_inference(a, b, alternative="greater")["p_exact"] == .03125
    verify_guards(path, plan, full=True)


def test_v1_completion_after_failure_and_artifact_change(tmp_path, monkeypatch):
    import reproduce_agent as ra

    run = ra.Reproduction.__new__(ra.Reproduction)
    run.root = tmp_path
    run.code = tmp_path / "candidate"
    run.work = tmp_path / "execution"
    run.code.mkdir()
    run.work.mkdir()
    (run.code / "reproduce.sh").write_text("# frozen source")
    run.kimi, run.reviewer = object(), object()
    run.final_checklist, run.retry_count = "", 0
    plan = {"protocol": "main", "rois": ["V1v"], "statistics": [{"test": "estimate", "n": 5}],
            "claims": [{"id": "c1", "primary_metric": "effect", "control_metrics": ["null"]}]}
    ra.atomic_json(tmp_path / "plan.locked.json", plan)
    run.render_failure_report("Timeout")
    assert not run.completed()
    call_count = 0

    def fake_replay(code, out, shards, mode, *, read_only):
        nonlocal call_count
        call_count += 1
        (out / "results.csv").write_text("claim_id,metric,value\nc1,effect,1\nc1,null,0\n")
        (out / "figures").mkdir()
        (out / "figures/figure.png").write_bytes(b"fixture image")
        ra.atomic_json(out / "guards.json", {
            "protocols_used": ["main"], "called": ["load_responses"],
        })
        return {"exit_code": 0}

    def fake_model(client, messages, **kwargs):
        if client is run.kimi:
            return {"content": '{"verdict":"PASS"}'}
        payload = json.loads(messages[-1]["content"])
        assert payload["frozen_source"]["reproduce.sh"] == "# frozen source"
        assert payload["guards"]["protocols_used"] == ["main"]
        assert any(row["metric"] == "null" for row in payload["rows"])
        return {"content": '{"verdict":"PASS","grade":"fully","summary":"Effect reproduced."}'}

    from types import SimpleNamespace
    monkeypatch.setattr(run, "run_container", fake_replay)
    monkeypatch.setattr(run, "model", fake_model)
    monkeypatch.setattr(run, "plan_and_audit", lambda: (plan, {"tests": []}))
    monkeypatch.setattr(run, "execute", lambda *args, **kwargs: None)
    monkeypatch.setattr(ra, "Reproduction", lambda *args: run)
    monkeypatch.setattr(ra.argparse.ArgumentParser, "parse_args", lambda self: SimpleNamespace(
        seconds=60, tokens=10000, turns=4, output=tmp_path,
    ))
    for provider in ("KIMI", "DEEPSEEK"):
        for key in ("BASE_URL", "API_KEY", "MODEL"):
            monkeypatch.setenv(f"{provider}_{key}", "fixture")
    ra.atomic_json(tmp_path / "failure.json", {"status": "technical_failure"})
    assert ra.main() == 0 and call_count == 1
    assert run.completed() and not (tmp_path / "failure.json").exists()
    assert ra.main() == 0 and call_count == 1
    replay = run.current_verification(ra.file_map(run.code))
    (tmp_path / replay["directory"] / "results.csv").write_text("modified")
    assert not run.completed()
    assert ra.main() == 0 and call_count == 2 and run.completed()


def test_v1_brain_bundle_pinning_and_input_contract(tmp_path, monkeypatch):
    import primitives as p

    assert len(p.INDIVIDUAL_SHA256) == len(p.MAIN_ROIS) * len(p.INDIVIDUAL_SUBJECTS) == 20
    path = tmp_path / "ckpt_sub-01_FFA1_imagenet.pt"
    path.write_bytes(b"checkpoint fixture")
    monkeypatch.setattr(p, "INDIVIDUAL_SHA256", {path.name: p.sha256_file(path)})
    assert p.brain_bundle_digest(tmp_path) == p.canonical_sha256(p.INDIVIDUAL_SHA256)
    path.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="Unexpected"):
        p.brain_bundle_digest(tmp_path)
    with pytest.raises(ValueError, match="uint8"):
        p.predict_roi(np.zeros((1, 227, 227, 3), dtype=float), "FFA1")


@pytest.mark.parametrize("response_source", ["none", "measured"])
def test_pca_table_only_check_full_and_replay(tmp_path, monkeypatch, response_source):
    import os
    import subprocess
    import sys
    import reproduce_agent as ra

    bundle = tmp_path / "bundle"
    _make_fake_bundle(bundle, n_images=12)
    plan = {
        "response_source": "none", "rois": [], "conditions": [],
        "preprocessing_chain": ["Center visual features by column"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "claims": [{"id": "pca", "source": "Methods", "prediction": "Variance captured by the first component",
                    "primary_metric": "pc1_variance_fraction"}],
        "checks": ["matrix_valid"],
        "data_access": {},
    }
    if response_source == "measured":
        plan.update(response_source="measured", protocol="main", rois=["FFA1", "V1v"],
                    preprocessing_chain=["Center ROI response by column"])
    validate_plan(plan)
    preflight = check_stat_reachability(plan)
    assert preflight == {"tests": [], "blocking_issues": []}
    run = ra.Reproduction.__new__(ra.Reproduction)
    run.root, run.code, run.work = tmp_path, tmp_path / "candidate", tmp_path / "execution"
    run.code.mkdir()
    run.work.mkdir()
    run.known_code, run.retry_count = None, 0
    run.kimi, run.reviewer, run.final_checklist = object(), object(), ""
    ra.atomic_json(tmp_path / "plan.locked.json", plan)
    run.dispatch("write_file", {"path": "reproduce.sh", "content": 'python pca.py "$1"\n'}, plan)
    run.dispatch("write_file", {"path": "pca.py", "content": """import os
from pathlib import Path
import sys

import numpy as np
from primitives import assert_aligned, load_features, load_responses, record_analysis_check

if os.environ["FIXTURE_SOURCE"] == "measured":
    a = load_responses("sub-01", "FFA1")
    b = load_responses("sub-01", "V1v")
    assert_aligned(a["image_id"], b["image_id"])
    x = np.column_stack([a["y"], b["y"]])
else:
    x = load_features("resnet50")
if sys.argv[1] == "check":
    x = x[:6]
x = x - x.mean(axis=0)
values = np.linalg.svd(x, compute_uv=False)
record_analysis_check("matrix_valid", bool(np.isfinite(values).all() and values[0] > 0))
ratio = values[0] ** 2 / (values ** 2).sum()
name = "smoke.csv" if sys.argv[1] == "check" else "results.csv"
Path(os.environ["OUTPUT"], name).write_text(f"claim_id,metric,value\\npca,pc1_variance_fraction,{ratio}\\n")
"""}, plan)

    def local_execution(code, output, shards, mode, *, read_only):
        env = {**os.environ, "PYTHONPATH": str(ROOT), "LAION_DATA_ROOT": str(bundle),
               "LAION_GUARDS_PATH": str(output / "guards.json"), "OUTPUT": str(output),
               "FIXTURE_SOURCE": response_source}
        completed = subprocess.run([sys.executable, str(code / "pca.py"), mode], cwd=code,
                                   env=env, capture_output=True, text=True, check=True)
        return {"exit_code": completed.returncode}

    def fake_review(client, messages, **kwargs):
        assert client is run.reviewer
        evidence = json.loads(messages[-1]["content"])
        ratio = float(evidence["rows"][0]["value"])
        assert 0 < ratio <= 1
        assert evidence["guards"]["events"]["analysis_check"] == [{"check": "matrix_valid"}]
        return {"content": '{"verdict":"PASS","grade":"fully","summary":"Variance summarized."}'}

    monkeypatch.setattr(run, "run_container", local_execution)
    monkeypatch.setattr(run, "model", fake_review)
    for step in ("run_check", "run_experiment"):
        assert run.dispatch(step, {}, plan)["exit_code"] == 0
    run.clean_verify(plan, preflight)
    assert run.completed()
    assert read_json(tmp_path / "figure_audit.json")["verdict"] == "SKIP"
    assert "pc1_variance_fraction" in (tmp_path / "report.md").read_text()


def test_custom_inference_requires_a_declared_method():
    stats = [{"test": "custom"}]
    assert check_stat_reachability({"statistics": stats})["blocking_issues"]
    stats[0]["method"] = "Welch test on independently sampled subjects with unequal variances"
    assert not check_stat_reachability({"statistics": stats})["blocking_issues"]


def test_default_vision_bundle_is_available_to_agent(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import reproduce_agent as ra

    h5py = pytest.importorskip("h5py")
    monkeypatch.setattr(ra.Path, "home", lambda: tmp_path)
    bundle = tmp_path / "projects/revision/laion_bundle"
    names = _make_fake_bundle(bundle, n_images=12)
    np.save(bundle / "laion/image_features/resnet50_227_names.npy", np.asarray(names, dtype=object))
    with h5py.File(bundle / "laion/image_features/multimodal_features_227.h5", "w") as handle:
        handle["image_ids"] = np.asarray(names, dtype="S")
        handle["features/resnet50"] = np.ones((12, 8), dtype=np.float32)
        handle["features/clip"] = np.arange(12 * 4, dtype=np.float16).reshape(12, 4)
        handle["features/dinov2"] = np.zeros((12, 6), dtype=np.float16)
    monkeypatch.setattr(ra, "LAION_IMAGE_COUNT", 12)
    monkeypatch.setattr(ra, "LAION_DEFAULT_FEATURE_DIMS", {"resnet50": 8, "clip": 4, "dinov2": 6})
    monkeypatch.setattr(ra, "resolve_runtime", lambda *args: ("docker", None, "test-runtime"))
    for provider, host in (("KIMI", "https://planner.example"), ("DEEPSEEK", "https://reviewer.example")):
        monkeypatch.setenv(f"{provider}_BASE_URL", host)
        monkeypatch.setenv(f"{provider}_API_KEY", "fixture")
        monkeypatch.setenv(f"{provider}_MODEL", provider.lower())
    paper_dir = tmp_path / "papers"
    paper_dir.mkdir()
    paper = paper_dir / "example.md"
    paper.write_text("An example")
    args = SimpleNamespace(paper=paper, output=tmp_path / "out", runtime="test-runtime",
                           allow_root=[paper_dir], figure=[], asset=[])
    run = ra.Reproduction(args)
    assert run.assets == {"laion": bundle}
    assert run.laion_vision == {
        "n_metadata": 12, "stimuli": [12, 3, 227, 227],
        "features": {"resnet50": [12, 8], "clip": [12, 4], "dinov2": [12, 6]},
    }
    assert read_json(args.output / "inputs.json")["laion_vision"] == run.laion_vision

    monkeypatch.setenv("LAION_DATA_ROOT", str(bundle))
    ids = [names[8], names[2], names[8]]
    np.testing.assert_array_equal(load_features("clip", ids)[:, 0], [32, 8, 32])
    np.testing.assert_array_equal(load_features("resnet50", ids), np.ones((3, 8)))

    with h5py.File(bundle / "laion/image_features/multimodal_features_227.h5", "r+") as handle:
        handle["image_ids"][0:2] = np.asarray(names[1::-1], dtype="S")
    with pytest.raises(ValueError, match="incomplete or misaligned.*resnet50.*clip.*dinov2"):
        ra.Reproduction(args)


@pytest.mark.parametrize(
    "proposed_source,brain_available,backend",
    [("measured", True, "bwrap"), ("none", True, "docker"), ("model", True, "docker"),
     ("both", True, "bwrap"), ("model", False, "docker"), ("both", False, "docker")],
)
def test_planner_selects_optional_brain_asset(tmp_path, monkeypatch, proposed_source, brain_available, backend):
    from types import SimpleNamespace

    import reproduce_agent as ra

    monkeypatch.setattr(ra.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ra, "resolve_runtime", lambda *args: (backend, tmp_path / "env", "fixture"))
    verified = []

    def brain_digest(path, *, verify_contents=True):
        verified.append(verify_contents)
        return "fixture-digest"

    monkeypatch.setattr(ra, "brain_bundle_digest", brain_digest)
    for prefix in ("KIMI", "DEEPSEEK"):
        monkeypatch.setenv(f"{prefix}_BASE_URL", f"https://{prefix.lower()}.example")
        monkeypatch.setenv(f"{prefix}_API_KEY", "fixture")
        monkeypatch.setenv(f"{prefix}_MODEL", prefix.lower())
    paper = tmp_path / "paper.md"
    paper.write_text("# ROI response")
    brain = tmp_path / "projects/revision/laion_individual_bundle"
    if brain_available:
        brain.mkdir(parents=True)
    run = ra.Reproduction(SimpleNamespace(
        paper=paper, output=tmp_path / "run", runtime="fixture", allow_root=[tmp_path],
        asset=[], figure=[], seconds=60, gpu=False,
    ))

    measured = {
        "protocol": "main", "rois": ["PPA"], "response_source": "measured",
        "conditions": ["observed images"], "preprocessing_chain": ["unaltered ROI values"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "claims": [{"id": "c1", "source": "Methods", "prediction": "PPA differs",
                    "primary_metric": "difference"}],
    }
    measured["data_access"] = {name: [""] for name in run.assets}
    proposal = {**measured, "response_source": proposed_source}
    if proposed_source == "none":
        proposal.update(protocol=None, rois=[])
    planner_calls = 0
    captured = []

    def fake_model(client, messages, **kwargs):
        nonlocal planner_calls
        if client is run.kimi:
            planner_calls += 1
            return {"content": json.dumps(proposal if planner_calls == 1 else {
                "edits": [{"path": ["response_source"], "value": "measured"}]
            })}
        if client is run.repairer:
            return {"content": json.dumps({"instruction": "Use measured responses when brain is unavailable"})}
        audit_input = json.loads(messages[-1]["content"])
        assert audit_input["brain_available"] is brain_available
        return {"content": '{"verdict":"PASS","blocking_issues":[]}'}

    def fake_subprocess(command, **kwargs):
        captured.extend(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run, "model", fake_model)
    monkeypatch.setattr(ra.subprocess, "run", fake_subprocess)
    plan, _ = run.plan_and_audit()
    expected_source = proposed_source if brain_available else "measured"
    assert plan["response_source"] == expected_source
    if not brain_available:
        assert "require an available" in read_json(run.root / "plan.invalid-1.json")["error"]
    run.run_container(run.code, run.work, run.work, "full", read_only=True)
    uses_brain = expected_source in {"model", "both"}
    assert any("/inputs/brain" in item for item in captured) == uses_brain
    assert verified == ([False, True] if uses_brain else [False] if brain_available else [])



def test_asset_listing_is_bounded_and_lists_children(tmp_path):
    import reproduce_agent as ra

    root = tmp_path / "asset"
    (root / "weights").mkdir(parents=True)
    (root / "weights" / "ckpt_a.pt").write_bytes(b"x")
    (root / "weights" / "ckpt_b.pt").write_bytes(b"x")
    for i in range(12):
        (root / f"f{i:02d}.txt").write_text("x")
    text = ra.asset_listing(root)
    assert "f00.txt" in text and "weights/" in text
    assert "ckpt_a.pt" in text
    assert "…(+" in text, text
    assert len(ra.asset_listing(root, max_chars=80)) <= 200


def test_planner_and_reviewer_see_asset_directories(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import reproduce_agent as ra

    monkeypatch.setattr(ra.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ra, "resolve_runtime", lambda *args: ("bwrap", tmp_path / "env", "fixture"))
    for prefix in ("KIMI", "DEEPSEEK"):
        monkeypatch.setenv(f"{prefix}_BASE_URL", f"https://{prefix.lower()}.example")
        monkeypatch.setenv(f"{prefix}_API_KEY", "fixture")
        monkeypatch.setenv(f"{prefix}_MODEL", prefix.lower())
    asset = tmp_path / "asset_data"
    (asset / "nested").mkdir(parents=True)
    (asset / "nested" / "sample.txt").write_text("x")
    paper = tmp_path / "paper.md"
    paper.write_text("# t")
    run = ra.Reproduction(SimpleNamespace(
        paper=paper, output=tmp_path / "run", runtime="fixture", allow_root=[tmp_path],
        asset=[f"data={asset}"], figure=[], seconds=60, gpu=False))

    plan = {
        "protocol": "main", "rois": ["PPA"], "response_source": "measured",
        "conditions": ["a"], "controls": ["b"], "preprocessing_chain": ["c"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "claims": [{"id": "c1", "source": "m", "prediction": "p", "primary_metric": "r"}],
        "statistics": [{"test": "paired_t", "n": 5, "decision": "estimate"}],
        "seeds": {"split": 0, "subset": 1, "init": 2, "perm": 3},
        "data_access": {"data": [""]},
    }
    planner_msgs, reviewer_payloads = [], []

    def fake_model(client, messages, **kwargs):
        if client is run.kimi:
            planner_msgs.append(messages)
            return {"content": json.dumps(plan)}
        reviewer_payloads.append(json.loads(messages[-1]["content"]))
        return {"content": '{"verdict":"PASS","blocking_issues":[]}'}

    monkeypatch.setattr(run, "model", fake_model)
    run.plan_and_audit()
    planner_text = json.dumps(planner_msgs[0], ensure_ascii=False)
    assert "sample.txt" in planner_text and "nested/" in planner_text
    assert "sample.txt" in json.dumps(reviewer_payloads[0]["assets"], ensure_ascii=False)


def _executor_fixture(tmp_path, monkeypatch, files=1):
    from types import SimpleNamespace

    import reproduce_agent as ra

    monkeypatch.setattr(ra.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ra, "resolve_runtime", lambda *args: ("bwrap", tmp_path / "env", "fixture"))
    for prefix in ("KIMI", "DEEPSEEK"):
        monkeypatch.setenv(f"{prefix}_BASE_URL", f"https://{prefix.lower()}.example")
        monkeypatch.setenv(f"{prefix}_API_KEY", "fixture")
        monkeypatch.setenv(f"{prefix}_MODEL", prefix.lower())
    asset = tmp_path / "asset"
    deep = asset / "a" / "b" / "c"
    deep.mkdir(parents=True)
    for i in range(files):
        (deep / f"f{i}.txt").write_text("x")
    paper = tmp_path / "paper.md"
    paper.write_text("# t")
    run = ra.Reproduction(SimpleNamespace(
        paper=paper, output=tmp_path / "run", runtime="fixture", allow_root=[tmp_path],
        asset=[f"data={asset}"], figure=[], seconds=60, gpu=False))
    return ra, run


def test_list_files_is_bounded_by_visible_depth(tmp_path, monkeypatch):
    ra, run = _executor_fixture(tmp_path, monkeypatch)
    allowed = ra.asset_depth(run.assets["data"])
    assert allowed == 3
    plan = {"data_access": {"data": ["a"]}}
    assert "entries" in run.dispatch("list_files", {"path": "inputs/data/a/b/c"}, plan)
    with pytest.raises(ValueError, match="levels deep"):
        run.dispatch("list_files", {"path": "inputs/data/a/b/c/too_deep"}, plan)
    with pytest.raises(ValueError, match="outside plan.data_access"):
        run.dispatch("list_files", {"path": "inputs/data/b"}, {"data_access": {"data": ["a"]}})


def test_executor_receives_environment_facts_and_review_history(tmp_path, monkeypatch):
    import json as _json

    ra, run = _executor_fixture(tmp_path, monkeypatch)
    ra.atomic_json(run.root / "audit.attempt-1.json",
                   {"verdict": "REVISE", "blocking_issues": ["control missing for claim c1"]})
    ra.atomic_json(run.root / "plan.invalid-1.json", {"error": "plan.protocol must be main"})
    plan_access = {"data_access": {"data": [""]}}
    note = run.environment_note(plan_access)
    assert note["assets"]["data"]["visible_levels"] == 3
    assert "results" in note["not_mounted_and_refused"]
    assert "numpy.load" in note["raw_loaders_blocked_in_code"]
    assert note["reviewer_objections_seen_in_planning"] == ["control missing for claim c1"]
    assert note["plan_validation_errors_seen"] == ["plan.protocol must be main"]

    plan = {"protocol": "main", "rois": ["PPA"], "response_source": "measured",
            "conditions": ["a"], "controls": ["b"], "preprocessing_chain": ["c"],
            "paper_code_conflicts": [], "undisclosed_assumptions": [],
            "claims": [{"id": "c1", "source": "m", "prediction": "p", "primary_metric": "r"}],
            "statistics": [{"test": "paired_t", "n": 5, "decision": "estimate"}],
            "seeds": {"split": 0, "subset": 1, "init": 2, "perm": 3},
            "data_access": {"data": [""]}}
    captured = []

    def fake_model(client, messages, **kwargs):
        captured.append(messages)
        return {"content": "done"}

    monkeypatch.setattr(run, "model", fake_model)
    run.args.turns = 1
    with pytest.raises(RuntimeError):
        run.execute(plan)
    payload = _json.loads(captured[0][1]["content"].split("\n")[0])
    assert payload["environment"]["assets"]["data"]["visible_levels"] == 3
    assert payload["environment"]["raw_loaders_blocked_in_code"]


def test_undeclared_assets_are_neither_mounted_nor_listed(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import reproduce_agent as ra

    monkeypatch.setattr(ra.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ra, "resolve_runtime", lambda *args: ("bwrap", tmp_path / "env", "fixture"))
    for prefix in ("KIMI", "DEEPSEEK"):
        monkeypatch.setenv(f"{prefix}_BASE_URL", f"https://{prefix.lower()}.example")
        monkeypatch.setenv(f"{prefix}_API_KEY", "fixture")
        monkeypatch.setenv(f"{prefix}_MODEL", prefix.lower())
    data = tmp_path / "asset_data"
    (data / "used").mkdir(parents=True)
    (data / "used" / "x.txt").write_text("x")
    (data / "unused").mkdir()
    extra = tmp_path / "asset_extra"
    extra.mkdir()
    (extra / "secret.csv").write_text("answer")
    paper = tmp_path / "paper.md"
    paper.write_text("# t")
    run = ra.Reproduction(SimpleNamespace(
        paper=paper, output=tmp_path / "run", runtime="fixture", allow_root=[tmp_path],
        asset=[f"data={data}", f"extra={extra}"], figure=[], seconds=60, gpu=False))
    plan = {"protocol": "main", "rois": ["PPA"], "response_source": "measured",
            "conditions": ["a"], "controls": ["b"], "preprocessing_chain": ["c"],
            "paper_code_conflicts": [], "undisclosed_assumptions": [],
            "claims": [{"id": "c1", "source": "m", "prediction": "p", "primary_metric": "r"}],
            "statistics": [{"test": "paired_t", "n": 5, "decision": "estimate"}],
            "seeds": {"split": 0, "subset": 1, "init": 2, "perm": 3},
            "data_access": {"data": ["used"], "extra": []}}
    ra.atomic_json(run.root / "plan.locked.json", plan)

    # executor only sees the declared asset and subpath
    assert run.dispatch("list_files", {"path": "inputs"}, plan) == {"entries": ["data"]}
    assert run.dispatch("list_files", {"path": "inputs/data"}, plan)["entries"] == ["used"]
    with pytest.raises(ValueError, match="outside plan.data_access"):
        run.dispatch("list_files", {"path": "inputs/data/unused"}, plan)
    with pytest.raises(ValueError, match="not declared"):
        run.dispatch("read_file", {"path": "inputs/extra/secret.csv", "start": 1, "end": 2}, plan)

    # and only the declared asset is physically mounted
    captured = []
    monkeypatch.setattr(ra.subprocess, "run",
                        lambda cmd, **kw: (captured.extend(cmd), SimpleNamespace(returncode=0))[1])
    run.code.mkdir(parents=True, exist_ok=True)
    run.run_container(run.code, run.work, run.work, "check", read_only=True)
    joined = " ".join(captured)
    assert "/inputs/data" in joined
    assert "/inputs/extra" not in joined


def test_round8_data_access_existence_depth_and_brain_consistency(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import reproduce_agent as ra

    # 1) Unused drifting assets.json must be removed
    assert not (ra.ROOT / "assets.json").exists()

    monkeypatch.setattr(ra.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ra, "resolve_runtime", lambda *args: ("bwrap", tmp_path / "env", "fixture"))
    monkeypatch.setattr(ra, "brain_bundle_digest", lambda *a, **kw: "fixture-digest")
    for prefix in ("KIMI", "DEEPSEEK"):
        monkeypatch.setenv(f"{prefix}_BASE_URL", f"https://{prefix.lower()}.example")
        monkeypatch.setenv(f"{prefix}_API_KEY", "fixture")
        monkeypatch.setenv(f"{prefix}_MODEL", prefix.lower())

    # Build a >80-file asset (so default asset_depth == 2) with a 3-level subpath and a hidden .DS_Store
    laion_dir = tmp_path / "laion_custom"
    deep_main = laion_dir / "laion_voxelz_v1" / "main" / "all_nc20"
    deep_main.mkdir(parents=True)
    (laion_dir / "task-images_metadata.csv").write_text(
        "image_name,dataset,participant,unique_or_shared,n_reps\na.jpg,LAION,shared,shared,4\n",
        encoding="utf-8",
    )
    (laion_dir / ".DS_Store").write_bytes(b"junk")
    for i in range(85):
        (deep_main / f"f_{i:03d}.txt").write_text("x", encoding="utf-8")

    brain_dir = tmp_path / "projects" / "revision" / "laion_individual_bundle"
    brain_dir.mkdir(parents=True)
    (brain_dir / "ckpt_sub-01_FFA1_imagenet.pt").write_bytes(b"pt")

    paper = tmp_path / "paper.md"
    paper.write_text("# Paper\n", encoding="utf-8")

    # asset_listing filters hidden dotfiles and asset_depth early-stops cleanly (== 2 for 85 files)
    listing = ra.asset_listing(laion_dir)
    assert ".DS_Store" not in listing
    assert ra.asset_depth(laion_dir) == 2

    run = ra.Reproduction(SimpleNamespace(
        paper=paper, output=tmp_path / "run", runtime="fixture", allow_root=[tmp_path],
        asset=[f"laion={laion_dir}"], figure=[], seconds=60, tokens=50000, turns=3, gpu=False,
    ))

    base_plan = {
        "protocol": "main", "rois": ["FFA1"], "response_source": "measured",
        "conditions": ["a"], "preprocessing_chain": ["z"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "claims": [{"id": "c1", "source": "Fig 1", "prediction": "p", "primary_metric": "r"}],
    }
    # S1: Misspelled subpath 'laion_voxelz_v1/mian' rejected in planning with candidate hint;
    # valid 3-level subpath accepted on retry
    bad_plan = {**base_plan, "data_access": {"laion": ["laion_voxelz_v1/mian"], "brain": [""]}}
    replies = iter([{"content": json.dumps(bad_plan)}, {"content": json.dumps({
        "edits": [{"path": ["data_access", "laion"],
                   "value": ["laion_voxelz_v1/main/all_nc20"]}]
    })}])
    monkeypatch.setattr(
        run, "model",
        lambda client, messages, **kw: next(replies) if client is run.kimi else
        {"content": json.dumps({"instruction": "Use the existing main path"})} if client is run.repairer else
        {"content": '{"verdict":"PASS","blocking_issues":[]}'},
    )
    locked, _ = run.plan_and_audit()
    err_msg = read_json(run.root / "plan.invalid-1.json")["error"]
    assert "mian" in err_msg and "main" in err_msg

    # S2: Declared 3-level subpath 'laion_voxelz_v1/main/all_nc20' is listable despite asset_depth == 2
    listed = run.dispatch("list_files", {"path": "inputs/laion/laion_voxelz_v1/main/all_nc20"}, locked)
    assert "f_000.txt" in listed["entries"]

    # S3 replacement: brain has data_access=[""] while response_source="measured" ->
    # host tools & environment_note agree with run_container that 'brain' is NOT mounted/readable!
    assert "brain" not in run.dispatch("list_files", {"path": "inputs"}, locked)["entries"]
    assert run.environment_note(locked)["assets"]["brain"]["readable"] is False
    with pytest.raises(ValueError, match="brain"):
        run.dispatch("list_files", {"path": "inputs/brain"}, locked)


def test_round9_reasoning_max_tokens_truncation_repair_and_none_data_access(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import llm
    import reproduce_agent as ra

    # 1) LLMClient.complete json_output repair handles finish_reason='length' with concise reasoning prompt
    client = llm.LLMClient("https://kimi.example/v1", "k", "kimi-k3.1-pro", log_dir=tmp_path / "logs")
    seen_payloads = []
    responses = iter([
        {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "", "reasoning_content": "..."}}],
         "usage": {"total_tokens": 4096}},
        {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": 1}'}}],
         "usage": {"total_tokens": 512}},
    ])
    monkeypatch.setattr(client, "_request", lambda payload, hashes: (seen_payloads.append(payload), next(responses))[1])
    msg = client.complete([{"role": "user", "content": "plan"}], json_output=True)
    assert seen_payloads[0]["max_tokens"] == 65536
    assert "hit max_tokens" in seen_payloads[1]["messages"][-1]["content"]
    assert json.loads(msg["content"]) == {"ok": 1}

    # If repair attempt also hits length, LLMError surfaces last finish_reason='length'
    monkeypatch.setattr(
        client, "_request",
        lambda payload, hashes: {
            "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": ""}}],
            "usage": {"total_tokens": 100},
        },
    )
    with pytest.raises(llm.LLMError, match="finish_reason='length'"):
        client.complete([{"role": "user", "content": "plan"}], json_output=True)

    # 2) Reproduction.model passes min(32768, remaining) and _validate_data_access aligns with response_source
    monkeypatch.setattr(ra.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(ra, "resolve_runtime", lambda *args: ("bwrap", tmp_path / "env", "fixture"))
    monkeypatch.setattr(ra, "brain_bundle_digest", lambda *a, **kw: "fixture-digest")
    for prefix in ("KIMI", "DEEPSEEK"):
        monkeypatch.setenv(f"{prefix}_BASE_URL", f"https://{prefix.lower()}.example")
        monkeypatch.setenv(f"{prefix}_API_KEY", "fixture")
        monkeypatch.setenv(f"{prefix}_MODEL", prefix.lower())

    laion_dir = tmp_path / "laion_custom"
    laion_dir.mkdir()
    (laion_dir / "task-images_metadata.csv").write_text(
        "image_name,dataset,participant,unique_or_shared,n_reps\na.jpg,LAION,shared,shared,4\n",
        encoding="utf-8",
    )
    brain_dir = tmp_path / "projects" / "revision" / "laion_individual_bundle"
    brain_dir.mkdir(parents=True)
    paper = tmp_path / "paper.md"
    paper.write_text("# Paper\n", encoding="utf-8")

    run = ra.Reproduction(SimpleNamespace(
        paper=paper, output=tmp_path / "run", runtime="fixture", allow_root=[tmp_path],
        asset=[f"laion={laion_dir}"], figure=[], seconds=60, tokens=100000, turns=3, gpu=False,
    ))
    captured_mt = []
    monkeypatch.setattr(
        run.kimi, "complete",
        lambda msgs, **kw: (captured_mt.append(kw["max_tokens"]), {"content": "{}"})[1],
    )
    run.model(run.kimi, [{"role": "user", "content": "hi"}], json_output=True)
    assert captured_mt == [65536]

    # response_source='none' allows honest empty data_access when no mounted bundle is needed
    none_plan = {
        "rois": [], "response_source": "none",
        "conditions": ["a"], "preprocessing_chain": ["none"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "claims": [{"id": "c1", "source": "Table 1", "prediction": "p", "primary_metric": "r"}],
        "data_access": {"laion": [], "brain": []},
    }
    ra.validate_plan(none_plan)
    run._validate_data_access(none_plan)

    # response_source='measured' with only inactive 'brain' declared is caught immediately
    inactive_only_plan = {
        **none_plan, "protocol": "main", "rois": ["FFA1"], "response_source": "measured",
        "data_access": {"laion": [], "brain": [""]},
    }
    with pytest.raises(ValueError, match="no active readable data"):
        run._validate_data_access(inactive_only_plan)



def test_paper_excerpt_keeps_methods_and_captions_and_is_bounded():
    from reproduce_agent import paper_excerpt

    pages = ["PAGE 1\nTitle. Abstract: we tested objects."]
    pages += [f"PAGE {n}\n" + ("Body text without hints. " * 400) for n in range(2, 10)]
    pages.insert(3, "PAGE 4\nMethods. Participants viewed 720 objects across 12 sessions.")
    pages.append("PAGE 10\nFigure 2: Accuracy across conditions for the pretrained model. "
                 + "filler text. " * 1200)
    text = "\n".join(pages)
    excerpt, meta = paper_excerpt(text, budget_chars=6000)
    assert "Abstract: we tested objects" in excerpt
    assert "Participants viewed 720 objects" in excerpt
    assert len(excerpt) <= int(6000 * 1.15)
    assert meta["chars_in"] == len(text) and meta["chars_out"] == len(excerpt)
    assert 1 in meta["pages_kept"] and meta["pages_total"] == len(pages)
    assert meta["captions_kept"] >= 1
    assert "Accuracy across conditions" in excerpt


def test_max_tokens_downshift_on_provider_400(tmp_path, monkeypatch):
    import io
    import urllib.error

    import llm

    seen = []

    def fake_urlopen(request, timeout=None):
        payload = json.loads(request.data.decode())
        seen.append(payload["max_tokens"])
        if payload["max_tokens"] > 8192:
            raise urllib.error.HTTPError(
                request.full_url, 400, "Bad Request", {},
                io.BytesIO(b'{"error":{"message":"max_tokens is too large"}}'))
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "{}"}}],
                           "usage": {"total_tokens": 5}})
        return io.BytesIO(body.encode())

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    client = llm.LLMClient("https://api.example.com/v1", "k", "m", log_dir=tmp_path)
    message = client.complete([{"role": "user", "content": "hi"}], json_output=True, max_tokens=32768)
    assert message["content"] == "{}"
    assert seen == [32768, 16384, 8192]
    assert client.last_max_tokens == 8192


def test_http_429_uses_rpm_safe_backoff_and_retry_after(tmp_path, monkeypatch):
    import io
    import urllib.error
    import llm

    slept = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: slept.append(s))
    calls = [0]

    def fake_urlopen(request, timeout=None):
        assert timeout == 120
        calls[0] += 1
        if calls[0] == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, io.BytesIO(b'{"error":"rpm"}'))
        if calls[0] == 2:
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many Requests", {"Retry-After": "22"}, io.BytesIO(b'{"error":"rpm"}')
            )
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "{}"}}], "usage": {"total_tokens": 3}})
        return io.BytesIO(body.encode())

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    client = llm.LLMClient("https://api.example.com/v1", "k", "m", log_dir=tmp_path)
    msg = client.complete([{"role": "user", "content": "hi"}], json_output=True)
    assert msg["content"] == "{}"
    assert slept == [15, 22]


def test_round11_sse_stream_reassembly_and_live_progress(tmp_path, monkeypatch):
    import io
    import llm

    sse_body = (
        b': keep-alive\n\n'
        b'data: {"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"think-"}}]}\n\n'
        b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"more","content":"{\\"ok\\":"}}]}\n\n'
        b'data: {"choices":[{"index":0,"delta":{"content":"1}","tool_calls":[{"index":0,"id":"tc1","type":"function","function":{"name":"list_","arguments":"{\\"path\\":"}}]}}]}\n\n'
        b'data: {"choices":[{"index":0,"finish_reason":"tool_calls","delta":{"tool_calls":[{"index":0,"function":{"name":"files","arguments":"\\"\\"}"}}]}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}\n\n'
        b'data: [DONE]\n\n'
    )

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()

    seen_wire = []
    def fake_urlopen(request, timeout=None):
        seen_wire.append(json.loads(request.data.decode()))
        return FakeResp(sse_body)

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    client = llm.LLMClient("https://api.example.com/v1", "k", "m", log_dir=tmp_path / "logs")
    msg = client.complete([{"role": "user", "content": "go"}], tools=[{"type": "function"}])
    assert seen_wire[0]["stream"] is True
    assert seen_wire[0]["stream_options"] == {"include_usage": True}
    assert msg["reasoning_content"] == "think-more"
    assert msg["content"] == '{"ok":1}'
    assert msg["tool_calls"] == [{"id": "tc1", "type": "function", "function": {"name": "list_files", "arguments": '{"path":""}'}}]
    assert client.total_tokens == 30
    log_dirs = list((tmp_path / "logs").iterdir())
    prog = json.loads((log_dirs[0] / "progress.json").read_text())
    assert prog["chunks"] == 5 and prog["reasoning_chars"] == 10 and prog["finish_reason"] == "tool_calls"




def test_schema_errors_are_actionable():
    from reproduce_agent import _plan_type_error, validate_plan

    with pytest.raises(ValueError) as info:
        validate_plan({"claims": [{"id": "c1", "source": "s", "prediction": "p",
                                   "primary_metric": "m"}],
                       "rois": ["V1v"], "conditions": {"subjects": ["s1"], "rois": ["V1v"]},
                       "preprocessing_chain": ["z"], "paper_code_conflicts": [],
                       "undisclosed_assumptions": [], "statistics": [], "data_access": {}})
    message = str(info.value)
    assert "conditions" in message and "dict with keys" in message and "preserving" in message

    assert "wrap it in a list" in str(_plan_type_error("conditions", list, "visual"))

def _executor_reply(*calls):
    return {
        "role": "assistant", "content": None,
        "tool_calls": [
            {"id": str(index), "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}
            for index, (name, args) in enumerate(calls)
        ],
    }


def test_executor_restarts_without_replaying_completed_or_interrupted_tools(tmp_path, monkeypatch):
    from copy import deepcopy

    ra, run = _executor_fixture(tmp_path, monkeypatch)
    run.args.turns = 3
    plan = {"data_access": {"data": ["a"]}}
    dispatch = run.dispatch
    steps = []

    def interrupted(name, args, plan):
        steps.append(name)
        result = dispatch(name, args, plan)
        if name == "edit_file":
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(run, "dispatch", interrupted)
    monkeypatch.setattr(run, "model", lambda *a, **k: _executor_reply(
        ("write_file", {"path": "test.py", "content": "flag = False\n"}),
        ("edit_file", {"path": "test.py", "old": "False", "new": "True"}),
        ("list_files", {"path": ""}),
    ))
    with pytest.raises(KeyboardInterrupt):
        run.execute(plan)
    state = read_json(run.work / "transcript.json")
    assert [result["tool_call_id"] for result in state["turns"][0]["results"]] == ["0"]
    assert state["turns"][0]["inflight"] == "1"
    assert (run.code / "test.py").read_text() == "flag = True\n"

    resumed = ra.Reproduction(run.args)
    resumed_requests = []

    def continue_after_restart(client, messages, **kwargs):
        resumed_requests.append(deepcopy(messages))
        return _executor_reply(("run_experiment", {}))

    def resume_dispatch(name, args, plan):
        steps.append(name)
        if name == "run_experiment":
            ra.atomic_json(resumed.root / "execution.done.json", {"code": ra.file_map(resumed.code)})
            return {"exit_code": 0}
        return dispatch(name, args, plan)

    monkeypatch.setattr(resumed, "model", continue_after_restart)
    monkeypatch.setattr(resumed, "dispatch", resume_dispatch)
    resumed.execute(plan)
    assert steps == ["write_file", "edit_file", "list_files", "run_experiment"]
    assert len(resumed_requests) == 1
    tool_results = [m["content"] for m in resumed_requests[0] if m["role"] == "tool"]
    assert len(tool_results) == 3 and "interrupted" in tool_results[1]
    assert resumed.execute(plan) is None
    assert len(resumed_requests) == 1


def test_executor_compacts_history_and_retries_provider_context_limit(tmp_path, monkeypatch):
    ra, run = _executor_fixture(tmp_path, monkeypatch)
    run.args.turns = 2
    run.args.context_bytes = 80_000
    plan = {"data_access": {}}
    large_source = "# " + "large source text " * 2600
    requests = []

    def fake_model(client, messages, **kwargs):
        requests.append(json.dumps(messages, ensure_ascii=False))
        if len(requests) == 1:
            return _executor_reply(("write_file", {"path": "large.py", "content": large_source}))
        if len(requests) == 2:
            raise ra.LLMContextLimit("input too long")
        return {"role": "assistant", "content": "Continue"}

    monkeypatch.setattr(run, "model", fake_model)
    with pytest.raises(RuntimeError, match="saved execution/transcript.json"):
        run.execute(plan)
    assert len(requests) == 3
    assert "large source text" in requests[1]
    assert "large source text" not in requests[2]
    assert "Folded 1 earlier execution turns" in requests[2]
    assert (run.code / "large.py").read_text() == large_source
    assert len(read_json(run.work / "transcript.json")["turns"]) == 2


def test_plan_requires_literal_metric_and_check_identifiers():
    plan = {
        "response_source": "none", "rois": [], "conditions": [], "data_access": {},
        "preprocessing_chain": [], "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "claims": [{"id": "c1", "source": "Methods", "prediction": "Held-out Pearson correlation",
                    "primary_metric": "Held-out Pearson correlation"}],
        "checks": ["check alignment"],
    }
    with pytest.raises(ValueError, match="primary_metric.*identifiers"):
        validate_plan(plan)
    plan["claims"][0]["primary_metric"] = "heldout_pearson_r"
    with pytest.raises(ValueError, match="plan.checks.*identifiers"):
        validate_plan(plan)
    plan["checks"] = ["verify_alignment"]
    validate_plan(plan)


def test_stage_artifact_rejects_inputs_and_ignores_env_in_support_mount(tmp_path, monkeypatch):
    import numpy as np
    import primitives

    stages_dir = tmp_path / "stages"
    (stages_dir / "stage_a").mkdir(parents=True)
    np.savez(stages_dir / "stage_a" / "secret.npz", x=np.array([1.0]))

    monkeypatch.setenv("LAION_STAGES_DIR", "/inputs")
    with pytest.raises(ValueError, match="cannot point inside /inputs"):
        primitives.load_stage_artifact("stage_a", "secret")

    monkeypatch.setenv("LAION_STAGES_DIR", str(stages_dir))
    monkeypatch.setenv("LAION_FIT_DIR", "/inputs")
    with pytest.raises(ValueError, match="cannot point inside /inputs"):
        primitives.load_stage_artifact("fit", "secret")

    with pytest.raises(ValueError, match="Invalid stage_id"):
        primitives.load_stage_artifact("..", "secret")

    monkeypatch.setenv("LAION_STAGES_DIR", str(stages_dir))
    monkeypatch.setenv("LAION_OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(primitives, "_is_sandbox_support_mount", lambda: True)
    assert primitives._resolve_trusted_dir("LAION_STAGES_DIR", "/stages", label="LAION_STAGES_DIR") == Path("/stages").resolve()
    if not Path("/stages/stage_a").exists():
        with pytest.raises(FileNotFoundError, match="Stage output directory not mounted"):
            primitives.load_stage_artifact("stage_a", "secret")
    if not Path("/out").exists():
        with pytest.raises(OSError):
            primitives.save_stage_artifact("blocked", x=np.array([2.0]))


def test_data_root_enforces_inputs_confinement_in_sandbox_mount(tmp_path, monkeypatch):
    import primitives

    code_data = tmp_path / "code_data"
    code_data.mkdir()
    (code_data / "run_manifest.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(primitives, "_is_sandbox_support_mount", lambda: True)
    monkeypatch.setenv("LAION_DATA_ROOT", str(code_data))
    with pytest.raises(ValueError, match="must reside inside /inputs"):
        primitives.data_root()

    monkeypatch.setenv("LAION_DATA_ROOT", "/inputs")
    with pytest.raises(ValueError, match="must reside inside /inputs"):
        primitives.data_root()

    with pytest.raises(ValueError, match="must reside inside /inputs"):
        primitives.describe(root=str(code_data))
