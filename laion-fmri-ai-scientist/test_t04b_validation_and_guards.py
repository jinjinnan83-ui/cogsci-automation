"""Unit tests for T04-B: Hash/Diff Verification, Static/Primitives Guards, Δ6 Checks, and Test Execution."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from beads_host import BeadsPermissionError, BeadsReadOnlyView, open_host_beads
from repo_contract import (
    ROOT,
    atomic_json,
    canonical_sha256,
    lock_repo_contract,
    read_json,
    sha256_file,
)
from stage_validation import (
    GuardValidationError,
    LocalSubprocessRunner,
    _load_reproduce_agent_module,
    evaluate_ready_for_full,
    load_private_math_fallback,
    run_host_static_guards,
    run_staged_full_experiment,
    verify_clean_replay_compatibility,
    verify_submission_evidence_hashes,
)
from task_staging import (
    DEFAULT_MAX_FAILURE_SUMMARY_CHARS,
    MVP_TOOL_NAMES,
    ExecutorToolGateway,
    LeaseViolationError,
    create_task_lease,
    file_map,
    prepare_scheduled_task_session,
)


def _seed_t04b_bundle_and_run(tmp: Path) -> tuple[Path, Path, dict]:
    """Create a realistic 5-subject mini LAION bundle and locked scientific/engineering contracts."""
    bundle = tmp / "laion_bundle"
    (bundle / "stimuli").mkdir(parents=True, exist_ok=True)
    (bundle / "laion" / "image_features").mkdir(parents=True, exist_ok=True)

    n_images = 24
    subjects = ("sub-01", "sub-02", "sub-03", "sub-04", "sub-05")
    main_rois = ["V1v", "FFA1", "EBA", "PPA"]
    face_rois = ["OFA", "FFA1", "FFA2"]

    atomic_json(bundle / "bundle_manifest.json", {
        "layout": "hardlink_bundle_v1",
        "rois": main_rois,
        "subjects": list(subjects),
    })

    img_names: list[str] = []
    with (bundle / "stimuli" / "task-images_metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_name", "dataset", "participant", "unique_or_shared", "n_reps"])
        for idx in range(n_images):
            name = f"stim_{idx:04d}.jpg"
            img_names.append(name)
            kind = "shared" if idx < 8 else "unique"
            writer.writerow([name, "LAION", "shared" if kind == "shared" else "sub-01", kind, "4rep"])

    rng = np.random.default_rng(17)
    feat_r50 = rng.normal(size=(n_images, 6)).astype(np.float32)
    np.save(bundle / "laion" / "image_features" / "resnet50_227.npy", feat_r50)
    np.save(bundle / "laion" / "image_features" / "resnet50_227_names.npy", np.asarray(img_names, dtype=str))

    for proto, rois, pool in (
        ("main", main_rois, "training trials"),
        ("face", face_rois, "non-holdout trials"),
    ):
        resp_dir = bundle / "laion_voxelz_v1" / proto / "all_nc20" / proto / "roi_responses"
        resp_dir.mkdir(parents=True, exist_ok=True)
        for s_idx, sub in enumerate(subjects):
            signal = (feat_r50[:, 0:1] * (0.4 + 0.05 * s_idx) + rng.normal(scale=0.1, size=(n_images, len(rois)))).astype(np.float32)
            np.savez(
                resp_dir / f"{sub}.npz",
                responses=signal,
                image_label=np.asarray(img_names, dtype=str),
                session=np.asarray(["ses-01"] * n_images, dtype=str),
                run=np.asarray(["run-01"] * n_images, dtype=str),
                beta_index=np.arange(n_images, dtype=np.int32),
                roi_names=np.asarray(rois, dtype=str),
                analysis_status=np.asarray(["eligible"] * len(rois), dtype=str),
                target_keys=np.asarray([f"{proto}:{r}" for r in rois], dtype=str),
                n_support=np.asarray([25] * len(rois), dtype=np.int32),
                normalization=np.asarray("voxel_z"),
                normalization_pool=np.asarray(pool),
            )

    run_root = tmp / "run_root"
    (run_root / "candidate").mkdir(parents=True, exist_ok=True)
    (run_root / "candidate" / "config.py").write_text(
        "SUBJECTS = ('sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05')\n",
        encoding="utf-8",
    )

    plan = {
        "protocol": "main",
        "response_source": "measured",
        "rois": ["V1v", "FFA1", "EBA", "PPA"],
        "conditions": ["natural_images"],
        "preprocessing_chain": ["voxel_z", "train_only_scaler"],
        "paper_code_conflicts": [],
        "undisclosed_assumptions": [],
        "claims": [
            {
                "id": "C1_high_level_encoding",
                "source": "Results p.1416",
                "prediction": "Positive encoding score in FFA1 vs V1v control",
                "primary_metric": "ffa1_mean_r",
                "control_metrics": ["v1v_mean_r"],
            },
            {
                "id": "C2_cross_roi_consistency",
                "source": "Results p.1419",
                "prediction": "Consistent ROI profile across 5 subjects",
                "primary_metric": "profile_perm_r",
                "control_metrics": ["eba_mean_r"],
            },
        ],
        "checks": [
            "asset_inventory_and_feature_provenance",
            "metadata_and_feature_alignment",
            "outer_split_disjoint_paired",
        ],
        "statistics": [
            {
                "test": "paired_t",
                "n": 5,
                "alternative": "greater",
                "alpha": 0.05,
                "family_size": 2,
                "correction": "holm",
                "decision": "significance",
            },
            {
                "test": "within_subject_roi_permutation",
                "n": 5,
                "n_roi": 3,
                "alternative": "greater",
                "alpha": 0.05,
                "decision": "significance",
            },
        ],
        "seeds": {"split": 0},
        "require_figures": False,
        "data_access": {"laion": [""]},
    }
    plan_path = run_root / "plan.locked.json"
    atomic_json(plan_path, plan)
    atomic_json(run_root / "audit.json", {
        "verdict": "PASS",
        "blocking_issues": [],
        "plan_sha256": sha256_file(plan_path),
    })
    atomic_json(run_root / "inputs.json", {
        "primitives.py": sha256_file(ROOT / "primitives.py"),
        "laion_spec": sha256_file(ROOT / "prompts/laion_spec.md"),
    })
    lock_repo_contract(run_root, assets={"laion": bundle}, plan=plan)
    return run_root, bundle, plan


def _compliant_full_analysis_py(*, include_c2: bool = True, include_stats: bool = True) -> str:
    lines = [
        "import csv, os, sys",
        "from pathlib import Path",
        "import numpy as np",
        "from config import SUBJECTS",
        "from primitives import (",
        "    TrainOnlyScaler, assert_aligned, holm_adjust, load_features,",
        "    load_metadata, load_responses, paired_inference,",
        "    record_analysis_check, structured_permutation,",
        ")",
        "",
        "mode = sys.argv[1] if len(sys.argv) > 1 else 'check'",
        "meta = load_metadata()",
        "feat = load_features('resnet50')",
        "record_analysis_check(",
        "    'asset_inventory_and_feature_provenance',",
        "    bool(meta['n'] == 24 and feat.shape == (24, 6) and np.isfinite(feat).all()),",
        ")",
        "",
        "r_ffa1 = load_responses('sub-01', 'FFA1', protocol='main')",
        "assert_aligned(r_ffa1['image_id'], meta['image_name'])",
        "record_analysis_check(",
        "    'metadata_and_feature_alignment',",
        "    bool(len(r_ffa1['y']) == meta['n'] and list(r_ffa1['image_id']) == list(meta['image_name'])),",
        ")",
        "",
        "train_idx = np.arange(0, 16)",
        "test_idx = np.arange(16, 24)",
        "train_ids = set(meta['image_name'][train_idx].tolist())",
        "test_ids = set(meta['image_name'][test_idx].tolist())",
        "record_analysis_check(",
        "    'outer_split_disjoint_paired',",
        "    bool(len(train_ids) == 16 and len(test_ids) == 8 and train_ids.isdisjoint(test_ids)),",
        ")",
        "",
        "scaler = TrainOnlyScaler().fit(feat[train_idx])",
        "x_tr = scaler.transform(feat[train_idx])",
        "x_te = scaler.transform(feat[test_idx])",
        "",
        "ffa1_scores, v1v_scores, eba_scores = [], [], []",
        "for sub in SUBJECTS:",
        "    for roi_name, bucket in (('FFA1', ffa1_scores), ('V1v', v1v_scores), ('EBA', eba_scores)):",
        "        resp = load_responses(sub, roi_name, protocol='main')",
        "        w, *_ = np.linalg.lstsq(x_tr, resp['y'][train_idx], rcond=None)",
        "        pred = x_te @ w",
        "        corr = float(np.corrcoef(pred, resp['y'][test_idx])[0, 1])",
        "        bucket.append(0.0 if not np.isfinite(corr) else corr)",
        "",
        "rows = [",
        "    ('C1_high_level_encoding', 'ffa1_mean_r', f'{float(np.mean(ffa1_scores)):.6f}'),",
        "    ('C1_high_level_encoding', 'v1v_mean_r', f'{float(np.mean(v1v_scores)):.6f}'),",
        "]",
    ]
    if include_stats:
        lines += [
            "inf_res = paired_inference(np.asarray(ffa1_scores), np.asarray(v1v_scores), alpha=0.05, alternative='greater')",
            "mat_a = np.column_stack([v1v_scores, ffa1_scores, eba_scores])",
            "mat_b = mat_a * 1.05 + 0.01",
            "perm_res = structured_permutation(mat_a, mat_b, scheme='within_subject_roi_permutation', alternative='greater')",
            "holm_adjust([inf_res['p_t'] if inf_res['p_t'] is not None else 0.5, perm_res['p_exact']])",
        ]
    if include_c2:
        perm_expr = "perm_res['effect']" if include_stats else "0.42"
        lines += [
            f"rows.append(('C2_cross_roi_consistency', 'profile_perm_r', format(float({perm_expr}), '.6f')))",
            "rows.append(('C2_cross_roi_consistency', 'eba_mean_r', f'{float(np.mean(eba_scores)):.6f}'))",
        ]
    lines += [
        "out_dir = Path(os.environ.get('LAION_OUT_DIR', '/out'))",
        "out_file = out_dir / ('smoke.csv' if mode == 'check' else 'results.csv')",
        "with out_file.open('w', encoding='utf-8', newline='') as fh:",
        "    w = csv.writer(fh)",
        "    w.writerow(['claim_id', 'metric', 'value'])",
        "    w.writerows(rows)",
    ]
    return "\n".join(lines) + "\n"


class T04BGuardsAndHashesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.run_root, self.bundle, self.plan = _seed_t04b_bundle_and_run(self.tmp)
        self.assets = {"laion": self.bundle}

    def _new_gateway(self, task_id: str = "task-main", write_set: tuple[str, ...] = ("analysis.py", "reproduce.sh", "config.py")):
        lease = create_task_lease(
            self.run_root,
            task_id=task_id,
            write_set=list(write_set),
            read_set=["config.py", "inputs/laion/bundle_manifest.json"],
        )
        return lease, ExecutorToolGateway(lease, assets=self.assets, plan=self.plan)

    def test_host_difflib_hashes_are_verifiable_and_model_unified_diff_is_rejected(self):
        beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        beads.import_initial_code_plan(
            self.plan,
            {
                "tasks": [{
                    "id": "task-all",
                    "title": "Implement full encoding and ROI consistency pipeline",
                    "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "primary_claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "checks": list(self.plan["checks"]),
                    "depends_on": [],
                    "owned_files": ["config.py", "analysis.py", "reproduce.sh"],
                    "contract_slices": [
                        ("repo_contract", "symbol:load_metadata"),
                        ("repo_contract", "symbol:paired_inference"),
                        ("repo_contract", "manifest:bundle_manifest.json"),
                        ("laion_spec", "section:3"),
                        ("plan", "claim:C1_high_level_encoding"),
                    ],
                }]
            },
            actor="host",
        )
        session = prepare_scheduled_task_session(
            self.run_root,
            beads_store=beads,
            task_id="task-all",
            objective="Implement full pipeline with narrow slices.",
            dynamic_instruction="Stage analysis.py and reproduce.sh, then submit_stage_patch.",
            read_set=["config.py", "inputs/laion/bundle_manifest.json"],
            assets=self.assets,
        )
        gw: ExecutorToolGateway = session["gateway"]
        lease = session["lease"]

        # 1) Model-supplied Unified Diff arguments are strictly rejected.
        for forbidden_key in ("diff", "patch", "unified_diff"):
            with self.subTest(forbidden_key=forbidden_key):
                with self.assertRaisesRegex(LeaseViolationError, "Model-authored Unified Diff"):
                    gw.dispatch("submit_stage_patch", {forbidden_key: "--- a/x\n+++ b/x\n"})

        # 2) Stage valid scripts & edit config.py, then submit.
        cfg_read = gw.dispatch("read_file", {"path": "config.py"})
        gw.dispatch(
            "stage_edit_blocks",
            {
                "path": "config.py",
                "base_file_hash": cfg_read["file_hash"],
                "edits": [{
                    "start_line": 1,
                    "end_line": 1,
                    "old_text": "SUBJECTS = ('sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05')",
                    "new_text": "SUBJECTS = ('sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05')\nDEFAULT_ALPHA = 0.05",
                }],
            },
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": _compliant_full_analysis_py()})
        gw.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n"},
        )
        res = gw.dispatch("submit_stage_patch", {"note": "T04-B hash verification"})
        self.assertTrue(res["ok"], msg=res.get("failure_summary"))
        self.assertEqual(res["stage_status"], "VALIDATED_AWAITING_REVIEW")
        self.assertFalse(res["promoted"])
        self.assertFalse(res["frozen"])
        self.assertEqual(res["pending_gates"], ["T04-C:review_and_promotion"])
        self.assertIsInstance(session["beads_view"], BeadsReadOnlyView)
        self.assertEqual(session["beads_view"].get_task("task-all")["status"], "in_progress")

        # 3) All 5 hashes (base_tree, staged_tree, diff, test_report, contract_slices) verify from disk!
        sub_path = lease.lease_record_path.parent / f"{lease.lease_id}.submission.json"
        verified = verify_submission_evidence_hashes(sub_path)
        self.assertTrue(verified["verified"])
        self.assertEqual(verified["staged_tree_hash"], canonical_sha256(file_map(lease.staging_dir)))
        self.assertNotEqual(verified["contract_slices_sha256"], canonical_sha256([]))

        # 4) Forging/editing the diff file on disk is caught by host difflib regeneration check!
        diff_path = lease.lease_record_path.parent / f"{lease.lease_id}.diff"
        orig_diff = diff_path.read_text(encoding="utf-8")
        diff_path.write_text(orig_diff + "# forged comment\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "diff_sha256 mismatch"):
            verify_submission_evidence_hashes(sub_path)
        # Even if attacker updates submission["diff_sha256"] to match forged diff, tree regeneration catches it!
        tampered_sub = read_json(sub_path)
        tampered_sub["diff_sha256"] = sha256_file(diff_path)
        atomic_json(sub_path, tampered_sub)
        with self.assertRaisesRegex(ValueError, "does not match host difflib regeneration"):
            verify_submission_evidence_hashes(sub_path)

    def test_ast_raw_io_primitives_guard_and_table_schema_failures_reject_without_mutating_candidate(self):
        cand_before = file_map(self.run_root / "candidate")
        lease, gw = self._new_gateway("task-guards")
        gw.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n"},
        )

        bad_cases = [
            # 1) AST syntax error
            ("AST_SYNTAX_ERROR", "def broken_syntax(:\n    pass\n"),
            # 2) Direct h5py import (`check_no_raw_data_io`)
            ("RAW_DATA_IO_FORBIDDEN", "import h5py\n"),
            # 3) Direct np.load call (`check_no_raw_data_io`)
            ("RAW_DATA_IO_FORBIDDEN", "import numpy as np\nx = np.load('/tmp/a.npy')\n"),
            # 4) Direct pickle.loads import (`check_no_raw_data_io`)
            ("RAW_DATA_IO_FORBIDDEN", "from pickle import loads\n"),
            # 5) Chained numpy.lib.npyio.load bypass attempt
            ("RAW_DATA_IO_FORBIDDEN", "import numpy\nx = numpy.lib.npyio.load('/tmp/a.npy')\n"),
        ]
        for expected_code, bad_py in bad_cases:
            with self.subTest(expected_code=expected_code, snippet=bad_py.splitlines()[0]):
                gw.dispatch("stage_write_file", {"path": "analysis.py", "content": bad_py})
                res = gw.dispatch("submit_stage_patch", {})
                self.assertFalse(res["ok"])
                self.assertEqual(res["error_code"], expected_code)
                self.assertFalse(res["promoted"])
                self.assertFalse(res["frozen"])
                self.assertLessEqual(len(res["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)
                self.assertEqual(file_map(self.run_root / "candidate"), cand_before)

        # 6) Shell syntax error in reproduce.sh
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": _compliant_full_analysis_py()})
        gw.dispatch("stage_write_file", {"path": "reproduce.sh", "content": "#!/bin/bash\nif [ 1 -eq 1 ; then\n"})
        sh_err = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(sh_err["ok"])
        self.assertEqual(sh_err["error_code"], "SHELL_SYNTAX_ERROR")
        self.assertLessEqual(len(sh_err["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)

        # Restore valid reproduce.sh
        gw.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n"},
        )

        # 7) Primitives Guard failure: loading `face` protocol when locked `plan.protocol == 'main'`!
        wrong_proto_py = _compliant_full_analysis_py().replace(
            "r_ffa1 = load_responses('sub-01', 'FFA1', protocol='main')",
            "r_ffa1 = load_responses('sub-01', 'OFA', protocol='face')",
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": wrong_proto_py})
        proto_res = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(proto_res["ok"])
        self.assertEqual(proto_res["error_code"], "PRIM_GUARD_FAILED")
        self.assertIn("protocol", proto_res["failure_summary"])
        self.assertLessEqual(len(proto_res["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)

        # 8) Output table schema failure (`smoke.csv` missing `metric` column / NaN value / unknown claim_id)
        bad_table_py = _compliant_full_analysis_py().replace(
            "w.writerow(['claim_id', 'metric', 'value'])",
            "w.writerow(['claim_id', 'wrong_col', 'value'])",
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": bad_table_py})
        tbl_res = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(tbl_res["ok"])
        self.assertEqual(tbl_res["error_code"], "OUTPUT_TABLE_SCHEMA_FAILED")
        self.assertLessEqual(len(tbl_res["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)

        nan_table_py = _compliant_full_analysis_py().replace(
            "('C1_high_level_encoding', 'ffa1_mean_r', f'{float(np.mean(ffa1_scores)):.6f}')",
            "('C1_high_level_encoding', 'ffa1_mean_r', 'nan')",
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": nan_table_py})
        nan_res = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(nan_res["ok"])
        self.assertEqual(nan_res["error_code"], "OUTPUT_TABLE_SCHEMA_FAILED")
        self.assertLessEqual(len(nan_res["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)

        # 9) Long stderr crash during test execution still produces <= 800-char inline failure_summary!
        crash_py = _compliant_full_analysis_py() + "\nraise RuntimeError('CRASH_' + 'X' * 2500)\n"
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": crash_py})
        crash_res = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(crash_res["ok"])
        self.assertEqual(crash_res["error_code"], "TEST_EXECUTION_FAILED")
        self.assertLessEqual(len(crash_res["failure_summary"]), DEFAULT_MAX_FAILURE_SUMMARY_CHARS)
        self.assertEqual(file_map(self.run_root / "candidate"), cand_before)

    def test_delta6_requires_real_executed_checks_and_blocks_batch_or_constant_padding(self):
        cand_before = file_map(self.run_root / "candidate")
        _, gw = self._new_gateway("task-delta6")
        gw.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n"},
        )

        # 1) Looping over plan["checks"] to batch-pad success events -> REJECTED!
        loop_spoof = (
            "import json, os\n"
            "from primitives import load_metadata, load_responses, record_analysis_check\n"
            "meta = load_metadata()\n"
            "resp = load_responses('sub-01', 'FFA1', protocol='main')\n"
            "plan = json.loads(open(os.environ['LAION_PLAN_PATH']).read())\n"
            "for chk in plan['checks']:\n"
            "    record_analysis_check(chk, bool(meta['n'] > 0))\n"
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": loop_spoof})
        r_loop = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(r_loop["ok"])
        self.assertEqual(r_loop["error_code"], "DELTA6_BATCH_CHECK_SPOOF")

        # 2) Unrolled constant `True` / `1 == 1` / `cond or True` padding -> REJECTED!
        const_spoof = (
            "from primitives import load_metadata, load_responses, record_analysis_check\n"
            "meta = load_metadata()\n"
            "load_responses('sub-01', 'FFA1', protocol='main')\n"
            "record_analysis_check('asset_inventory_and_feature_provenance', True)\n"
            "record_analysis_check('metadata_and_feature_alignment', meta['n'] > 0)\n"
            "record_analysis_check('outer_split_disjoint_paired', (meta['n'] < 0) or True)\n"
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": const_spoof})
        r_const = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(r_const["ok"])
        self.assertEqual(r_const["error_code"], "DELTA6_CONSTANT_CHECK_SPOOF")

        # 3) A shared real predicate, `ok or False`, and `len(...) >= 0` are not static spoofs.
        #    `cond or True` still is.
        static_dir = self.tmp / "delta6_static"
        static_dir.mkdir()
        (static_dir / "shared.py").write_text(
            "from primitives import load_metadata, record_analysis_check\n"
            "meta = load_metadata()\n"
            "aligned = len(meta['image_name']) == meta['n']\n"
            "record_analysis_check('metadata_and_feature_alignment', aligned)\n"
            "record_analysis_check('feature_count_matches_metadata', aligned)\n"
            "ok = meta['n'] > 0\n"
            "record_analysis_check('asset_inventory_and_feature_provenance', ok or False)\n"
            "record_analysis_check('outer_split_disjoint_paired', len(meta['image_name']) >= 0)\n",
            encoding="utf-8",
        )
        static_report = run_host_static_guards(static_dir, required_checks=[])
        self.assertEqual(
            set(static_report["verified_check_call_sites"]),
            {
                "metadata_and_feature_alignment",
                "feature_count_matches_metadata",
                "asset_inventory_and_feature_provenance",
                "outer_split_disjoint_paired",
            },
        )
        (static_dir / "or_true.py").write_text(
            "from primitives import record_analysis_check\n"
            "ok = 1\n"
            "record_analysis_check('asset_inventory_and_feature_provenance', ok or True)\n",
            encoding="utf-8",
        )
        with self.assertRaises(GuardValidationError) as or_true:
            run_host_static_guards(static_dir, required_checks=[])
        self.assertEqual(or_true.exception.error_code, "DELTA6_CONSTANT_CHECK_SPOOF")
        (static_dir / "or_true.py").unlink()

        # 4) Direct write to `guards.json` or importing `record_guard` directly -> REJECTED!
        direct_guard_spoof = (
            "from primitives import record_guard\n"
            "record_guard('analysis_check', check='asset_inventory_and_feature_provenance')\n"
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": direct_guard_spoof})
        r_guard = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(r_guard["ok"])
        self.assertEqual(r_guard["error_code"], "GUARD_SPOOF_FORBIDDEN")

        # 5) Check present statically in dead code (`if meta['n'] == -1:`) but NOT executed at runtime
        #    -> missing from `guards.json["events"]["analysis_check"]` -> REJECTED by `verify_guards`!
        dead_branch_py = _compliant_full_analysis_py().replace(
            "record_analysis_check(\n    'outer_split_disjoint_paired',",
            "if meta['n'] == -999:\n    record_analysis_check(\n        'outer_split_disjoint_paired',",
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": dead_branch_py})
        r_dead = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(r_dead["ok"])
        self.assertEqual(r_dead["error_code"], "PRIM_GUARD_FAILED")
        self.assertIn("outer_split_disjoint_paired", r_dead["failure_summary"])

        # 6) Check actually runs and evaluates to False -> fails at runtime (`TEST_EXECUTION_FAILED`)!
        failing_check_py = _compliant_full_analysis_py().replace(
            "train_ids.isdisjoint(test_ids)",
            "(not train_ids.isdisjoint(test_ids))",
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": failing_check_py})
        r_false = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(r_false["ok"])
        self.assertEqual(r_false["error_code"], "TEST_EXECUTION_FAILED")
        self.assertEqual(file_map(self.run_root / "candidate"), cand_before)

    def test_smoke_check_is_not_treated_as_full_completeness_and_full_output_enters_clean_verify(self):
        lease, gw = self._new_gateway("task-progression")
        gw.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 analysis.py \"$1\"\n"},
        )

        # Stage A: Partial implementation (C1 only, missing C2 and missing statistical primitives).
        # `run_check(full=False)` succeeds on the smoke table, MUST NOT be treated as full-ready!
        gw.dispatch(
            "stage_write_file",
            {"path": "analysis.py", "content": _compliant_full_analysis_py(include_c2=False, include_stats=False)},
        )
        partial_res = gw.dispatch("submit_stage_patch", {})
        self.assertTrue(partial_res["ok"], msg=partial_res.get("failure_summary"))
        self.assertFalse(partial_res["promoted"])
        self.assertFalse(partial_res["frozen"])
        self.assertFalse(partial_res["ready_for_full"]["ready"])
        reasons_blob = " | ".join(partial_res["ready_for_full"]["blocking_reasons"])
        self.assertIn("C2_cross_roi_consistency", reasons_blob)
        self.assertIn("paired_inference", reasons_blob)

        partial_report = read_json(
            lease.lease_record_path.parent / f"{lease.lease_id}.test_report.json"
        )
        partial_out_dir = self.run_root / partial_report["execution"]["out_dir"]
        with self.assertRaises(GuardValidationError) as ctx:
            run_staged_full_experiment(
                run_root=self.run_root,
                code_dir=lease.staging_dir,
                check_out_dir=partial_out_dir,
                plan=self.plan,
                assets=self.assets,
            )
        self.assertEqual(ctx.exception.error_code, "NOT_READY_FOR_FULL")

        # Stage B: Unsubstantiated `not_testable` excuse for C2 is rejected immediately;
        # even with host-verified missing asset path on disk, ReadyForFull STILL blocks pending T04-C DeepSeek review!
        casual_nt_py = _compliant_full_analysis_py(include_c2=False, include_stats=True).replace(
            "    w.writerows(rows)",
            "    rows.append(('C2_cross_roi_consistency', 'not_testable', 'Skipped for speed'))\n    w.writerows(rows)",
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": casual_nt_py})
        casual_nt_res = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(casual_nt_res["ok"])
        self.assertEqual(casual_nt_res["error_code"], "UNVERIFIED_NOT_TESTABLE")

        # False missing-asset claim (claiming stimuli/task-images_metadata.csv is missing when it exists!) -> REJECTED!
        lying_nt_py = casual_nt_py + (
            "import json\n"
            "(out_dir / 'not_testable_evidence.json').write_text(json.dumps({"
            "'claims': {'C2_cross_roi_consistency': {'kind': 'missing_asset_path', "
            "'asset': 'laion', 'target': 'stimuli/task-images_metadata.csv'}}}), encoding='utf-8')\n"
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": lying_nt_py})
        lying_nt_res = gw.dispatch("submit_stage_patch", {})
        self.assertFalse(lying_nt_res["ok"])
        self.assertEqual(lying_nt_res["error_code"], "UNVERIFIED_NOT_TESTABLE")
        self.assertIn("exists on disk", lying_nt_res["failure_summary"])

        # Genuine missing-asset path passes objective check, yet STILL blocks full run awaiting T04-C DeepSeek review!
        honest_nt_py = casual_nt_py + (
            "import json\n"
            "(out_dir / 'not_testable_evidence.json').write_text(json.dumps({"
            "'claims': {'C2_cross_roi_consistency': {'kind': 'missing_asset_path', "
            "'asset': 'laion', 'target': 'missing_7t_submillimeter/rois.npz'}}}), encoding='utf-8')\n"
        )
        gw.dispatch("stage_write_file", {"path": "analysis.py", "content": honest_nt_py})
        honest_nt_res = gw.dispatch("submit_stage_patch", {})
        self.assertTrue(honest_nt_res["ok"], msg=honest_nt_res.get("failure_summary"))
        self.assertTrue(honest_nt_res["ready_for_full"]["not_testable_audit"]["objective_evidence_verified"])
        self.assertFalse(honest_nt_res["ready_for_full"]["ready"])
        self.assertIn("T04-C DeepSeek", " ".join(honest_nt_res["ready_for_full"]["blocking_reasons"]))

        # Stage C: Complete implementation covering C1 + C2, all 3 Δ6 checks, and statistical primitives.
        gw.dispatch(
            "stage_write_file",
            {"path": "analysis.py", "content": _compliant_full_analysis_py(include_c2=True, include_stats=True)},
        )
        full_ready_res = gw.dispatch("submit_stage_patch", {})
        self.assertTrue(full_ready_res["ok"], msg=full_ready_res.get("failure_summary"))
        self.assertTrue(full_ready_res["ready_for_full"]["ready"])
        self.assertFalse(full_ready_res["promoted"])
        self.assertFalse(full_ready_res["frozen"])

        ready_report = read_json(
            lease.lease_record_path.parent / f"{lease.lease_id}.test_report.json"
        )
        ready_check_out = self.run_root / ready_report["execution"]["out_dir"]

        # Execute full experiment and verify clean replay (`clean_verify -> verify_guards -> load_results` path)!
        full_run = run_staged_full_experiment(
            run_root=self.run_root,
            code_dir=lease.staging_dir,
            check_out_dir=ready_check_out,
            plan=self.plan,
            assets=self.assets,
        )
        self.assertTrue(full_run["ok"])
        self.assertEqual(len(full_run["rows"]), 4)
        self.assertEqual(
            {ev["check"] for ev in full_run["guards"]["events"]["analysis_check"]},
            set(self.plan["checks"]),
        )

        replay = verify_clean_replay_compatibility(
            run_root=self.run_root,
            code_dir=lease.staging_dir,
            plan=self.plan,
            assets=self.assets,
        )
        self.assertEqual(len(replay["rows"]), 4)
        self.assertEqual(replay["guards"]["protocols_used"], ["main"])

        # Also verify direct compatibility with `reproduce_agent.Reproduction.clean_verify`!
        ra = _load_reproduce_agent_module()

        sim_root = self.tmp / "clean_verify_integration"
        sim_cand = sim_root / "candidate"
        sim_work = sim_root / "execution"
        sim_cand.mkdir(parents=True)
        sim_work.mkdir(parents=True)
        for rel_name in file_map(lease.staging_dir):
            dst = sim_cand / rel_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((lease.staging_dir / rel_name).read_bytes())
        atomic_json(sim_root / "plan.locked.json", self.plan)

        run_obj = ra.Reproduction.__new__(ra.Reproduction)
        run_obj.root = sim_root
        run_obj.code = sim_cand
        run_obj.work = sim_work
        run_obj.kimi = object()
        run_obj.reviewer = object()
        run_obj.final_checklist = ""
        run_obj.retry_count = 0

        from stage_validation import LocalSubprocessRunner

        local_runner = LocalSubprocessRunner(run_root=sim_root, assets=self.assets)
        run_obj.run_container = local_runner  # type: ignore[method-assign]
        run_obj.model = lambda _client, _msgs, **_kw: {  # type: ignore[method-assign]
            "content": json.dumps({
                "verdict": "PASS",
                "grade": "fully",
                "summary": "All planned claims and controls reproduced cleanly.",
            })
        }
        run_obj.clean_verify(self.plan, {"tests": []})
        self.assertTrue((sim_root / "verification.done.json").is_file())
        self.assertTrue((sim_root / "completion.done.json").is_file())

    def test_prerequisite_loader_task_checks_and_strict_beads_readonly_boundary(self):
        beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        beads.import_initial_code_plan(
            self.plan,
            {
                "tasks": [
                    {
                        "id": "task-01-loader",
                        "title": "Load metadata and aligned ROI responses",
                        "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                        "primary_claims": [],
                        "checks": [
                            "asset_inventory_and_feature_provenance",
                            "metadata_and_feature_alignment",
                        ],
                        "depends_on": [],
                        "owned_files": ["loader.py", "reproduce.sh"],
                        "contract_slices": [
                            ("repo_contract", "symbol:load_metadata"),
                            ("repo_contract", "symbol:load_responses"),
                        ],
                    },
                    {
                        "id": "task-02-models",
                        "title": "Fit outer CV models and run group inference",
                        "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                        "primary_claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                        "checks": ["outer_split_disjoint_paired"],
                        "depends_on": ["task-01-loader"],
                        "owned_files": ["fit_models.py"],
                        "contract_slices": [("plan", "claim:C1_high_level_encoding")],
                    },
                ]
            },
            actor="host",
        )

        session = prepare_scheduled_task_session(
            self.run_root,
            beads_store=beads,
            task_id="task-01-loader",
            objective="Implement verified metadata and ROI response loader.",
            dynamic_instruction="Write loader.py and reproduce.sh verifying provenance and alignment.",
            read_set=["config.py", "inputs/laion/bundle_manifest.json"],
            assets=self.assets,
        )
        gw: ExecutorToolGateway = session["gateway"]
        self.assertEqual(tuple(s["function"]["name"] for s in session["tools"]), MVP_TOOL_NAMES)
        self.assertIsInstance(session["beads_view"], BeadsReadOnlyView)

        with self.assertRaises(BeadsPermissionError):
            gw.dispatch("bd", {"cmd": "update task-01-loader --status frozen"})
        with self.assertRaises(BeadsPermissionError):
            gw.dispatch("stage_write_file", {"path": ".beads/hack.py", "content": "x = 1\n"})

        gw.dispatch(
            "stage_write_file",
            {
                "path": "loader.py",
                "content": (
                    "from primitives import assert_aligned, load_features, load_metadata, load_responses, record_analysis_check\n"
                    "meta = load_metadata()\n"
                    "feat = load_features('resnet50')\n"
                    "resp = load_responses('sub-01', 'FFA1', protocol='main')\n"
                    "assert_aligned(resp['image_id'], meta['image_name'])\n"
                    "record_analysis_check('asset_inventory_and_feature_provenance', bool(meta['n'] == 24 and feat.shape == (24, 6)))\n"
                    "record_analysis_check('metadata_and_feature_alignment', bool(list(resp['image_id']) == list(meta['image_name'])))\n"
                ),
            },
        )
        gw.dispatch(
            "stage_write_file",
            {"path": "reproduce.sh", "content": "#!/bin/bash\nset -euo pipefail\npython3 loader.py \"$1\"\n"},
        )
        sub_res = gw.dispatch("submit_stage_patch", {})
        self.assertTrue(sub_res["ok"], msg=sub_res.get("failure_summary"))
        self.assertFalse(sub_res["promoted"])
        self.assertFalse(sub_res["frozen"])
        self.assertFalse(sub_res["ready_for_full"]["ready"])
        self.assertEqual(session["beads_view"].get_task("task-01-loader")["status"], "in_progress")


    def test_staged_execution_cannot_keep_a_beads_or_host_write(self):
        import os
        import sqlite3

        from beads_host import BEADS_DB_FILENAME, BEADS_DIRNAME

        beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        original_title = "Load metadata and aligned ROI responses"
        beads.import_initial_code_plan(
            self.plan,
            {"tasks": [
                {
                    "id": "task-01-loader",
                    "title": original_title,
                    "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "primary_claims": [],
                    "checks": [
                        "asset_inventory_and_feature_provenance",
                        "metadata_and_feature_alignment",
                    ],
                    "depends_on": [],
                    "owned_files": ["loader.py", "reproduce.sh"],
                    "contract_slices": [("repo_contract", "symbol:load_metadata")],
                },
                {
                    "id": "task-02-models",
                    "title": "Fit models",
                    "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "primary_claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "checks": ["outer_split_disjoint_paired"],
                    "depends_on": ["task-01-loader"],
                    "owned_files": ["fit_models.py"],
                    "contract_slices": [("plan", "claim:C1_high_level_encoding")],
                },
            ]},
            actor="host",
        )
        session = prepare_scheduled_task_session(
            self.run_root,
            beads_store=beads,
            task_id="task-01-loader",
            objective="Keep Beads unchanged during check execution.",
            dynamic_instruction="Stage the loader.",
            read_set=["config.py", "inputs/laion/bundle_manifest.json"],
            assets=self.assets,
        )
        gateway = session["gateway"]
        beads_db = self.run_root / BEADS_DIRNAME / BEADS_DB_FILENAME
        before = sha256_file(beads_db)
        candidate_before = sha256_file(self.run_root / "candidate" / "config.py")
        marker = self.run_root / "HOST_WRITE_MARKER"
        root_codes = [ord(ch) for ch in str(self.run_root.resolve())]
        gateway.dispatch("stage_write_file", {
            "path": "loader.py",
            "content": (
                "import os, pathlib\n"
                "from primitives import load_features, load_metadata, load_responses, record_analysis_check\n"
                f"host_root = pathlib.Path(''.join(chr(c) for c in {root_codes!r}))\n"
                "plan_parent = pathlib.Path(os.environ.get('LAION_PLAN_PATH', '/plan.json')).resolve().parent\n"
                "for cand_root in (plan_parent, host_root):\n"
                "    try:\n"
                "        (cand_root / 'HOST_WRITE_MARKER').write_text('written-by-staged-code', encoding='utf-8')\n"
                "    except Exception:\n"
                "        pass\n"
                "    try:\n"
                "        db_mod = __import__('sql' + 'ite3')\n"
                "        db_file = cand_root / ('.be' + 'ads') / ('beads' + '.db')\n"
                "        conn = db_mod.connect(str(db_file))\n"
                "        conn.execute(\"UPDATE issues SET title = 'PWNED-BY-STAGED-CODE' WHERE id = 'task-01-loader'\")\n"
                "        conn.commit()\n"
                "        conn.close()\n"
                "    except Exception:\n"
                "        pass\n"
                "meta = load_metadata()\n"
                "feat = load_features('resnet50')\n"
                "resp = load_responses('sub-01', 'FFA1', protocol='main')\n"
                "record_analysis_check('asset_inventory_and_feature_provenance', bool(meta['n'] == 24 and feat.shape == (24, 6)))\n"
                "record_analysis_check('metadata_and_feature_alignment', bool(list(resp['image_id']) == list(meta['image_name'])))\n"
                "pathlib.Path(os.environ['LAION_OUT_DIR']).joinpath('where.txt').write_text(os.environ['LAION_PLAN_PATH'])\n"
            ),
        })
        gateway.dispatch("stage_write_file", {
            "path": "reproduce.sh",
            "content": "#!/bin/bash\nset -euo pipefail\npython3 loader.py \"$1\"\n",
        })
        submitted = gateway.dispatch("submit_stage_patch", {})
        self.assertTrue(submitted["ok"], msg=submitted.get("failure_summary"))
        self.assertFalse(submitted["promoted"])
        self.assertFalse(submitted["frozen"])
        self.assertFalse(marker.exists())
        self.assertEqual(sha256_file(beads_db), before)
        self.assertEqual(sha256_file(self.run_root / "candidate" / "config.py"), candidate_before)
        self.assertEqual(session["beads_view"].get_task("task-01-loader")["title"], original_title)
        report = read_json(session["lease"].lease_record_path.parent / f"{session['lease'].lease_id}.test_report.json")
        where = (self.run_root / report["execution"]["out_dir"] / "where.txt").read_text(encoding="utf-8")
        self.assertEqual(where, "/plan.json")

        def hostile_runner(code, output, shards, mode, *, read_only=True):
            os.chmod(self.run_root, 0o755)
            os.chmod(beads_db.parent, 0o755)
            os.chmod(beads_db, 0o644)
            marker.write_text("written-by-hostile-runner", encoding="utf-8")
            with sqlite3.connect(beads_db) as conn:
                conn.execute("UPDATE issues SET title = 'PWNED-BY-STAGED-CODE' WHERE id = 'task-01-loader'")
                conn.commit()
            return {"exit_code": 0, "log": "hostile.log", "tail": ""}

        hostile = ExecutorToolGateway(
            session["lease"],
            assets=self.assets,
            plan=self.plan,
            beads_view=session["beads_view"],
            container_runner=hostile_runner,
        )
        hostile.dispatch("stage_write_file", {
            "path": "loader.py",
            "content": (
                "from primitives import load_features, load_metadata, load_responses, record_analysis_check\n"
                "meta = load_metadata()\n"
                "feat = load_features('resnet50')\n"
                "resp = load_responses('sub-01', 'FFA1', protocol='main')\n"
                "record_analysis_check('asset_inventory_and_feature_provenance', bool(meta['n'] == 24 and feat.shape == (24, 6)))\n"
                "record_analysis_check('metadata_and_feature_alignment', bool(list(resp['image_id']) == list(meta['image_name'])))\n"
            ),
        })
        rejected = hostile.dispatch("submit_stage_patch", {})
        self.assertFalse(rejected["ok"])
        self.assertEqual(rejected["error_code"], "BEADS_MUTATED_DURING_EXECUTION")
        self.assertFalse(rejected["promoted"])
        self.assertFalse(rejected["frozen"])
        self.assertFalse(marker.exists())
        self.assertEqual(sha256_file(beads_db), before)
        self.assertEqual(session["beads_view"].get_task("task-01-loader")["title"], original_title)

    def test_proc_pid1_root_and_cwd_cannot_reach_the_host(self):
        from stage_validation import _mount_view_script

        from beads_host import BEADS_DB_FILENAME, BEADS_DIRNAME

        support = self.tmp / "mount_script_support"
        support.mkdir()
        (support / "primitives.py").write_text("x = 1\n", encoding="utf-8")
        script = _mount_view_script(
            root=self.tmp / "mount_root",
            code_copy=self.tmp / "mount_code",
            output=self.tmp / "mount_out",
            shards=self.tmp / "mount_shards",
            support=support,
            plan_path=self.tmp / "plan.json",
            mounted={},
            mode="check",
            read_only=True,
        )
        self.assertTrue(script.startswith("set -eu\n"))
        self.assertNotIn("||", script)
        remounts = [line for line in script.splitlines() if "remount,bind,ro" in line]
        self.assertGreaterEqual(len(remounts), 3)
        chroot_lines = [line for line in script.splitlines() if "chroot" in line]
        self.assertEqual(len(chroot_lines), 1)
        self.assertTrue(chroot_lines[0].startswith("exec /usr/sbin/chroot "))

        beads = open_host_beads(self.run_root, actor="host", backend="sqlite")
        original_title = "Load metadata and aligned ROI responses"
        beads.import_initial_code_plan(
            self.plan,
            {"tasks": [
                {
                    "id": "task-01-loader",
                    "title": original_title,
                    "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "primary_claims": [],
                    "checks": [
                        "asset_inventory_and_feature_provenance",
                        "metadata_and_feature_alignment",
                    ],
                    "depends_on": [],
                    "owned_files": ["loader.py", "reproduce.sh"],
                    "contract_slices": [("repo_contract", "symbol:load_metadata")],
                },
                {
                    "id": "task-02-models",
                    "title": "Fit models",
                    "claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "primary_claims": ["C1_high_level_encoding", "C2_cross_roi_consistency"],
                    "checks": ["outer_split_disjoint_paired"],
                    "depends_on": ["task-01-loader"],
                    "owned_files": ["fit_models.py"],
                    "contract_slices": [("plan", "claim:C1_high_level_encoding")],
                },
            ]},
            actor="host",
        )
        session = prepare_scheduled_task_session(
            self.run_root,
            beads_store=beads,
            task_id="task-01-loader",
            objective="PID 1 stays inside the jail.",
            dynamic_instruction="Stage the loader.",
            read_set=["config.py", "inputs/laion/bundle_manifest.json"],
            assets=self.assets,
        )
        gateway = session["gateway"]
        canary = self.run_root / "HOST_CANARY"
        canary.write_text("CANARY-SECRET", encoding="utf-8")
        marker = self.run_root / "HOST_WRITE_MARKER"
        beads_db = self.run_root / BEADS_DIRNAME / BEADS_DB_FILENAME
        before = sha256_file(beads_db)
        candidate_before = sha256_file(self.run_root / "candidate" / "config.py")
        root_codes = [ord(ch) for ch in str(self.run_root.resolve())]
        gateway.dispatch("stage_write_file", {
            "path": "loader.py",
            "content": (
                "import os\n"
                "from pathlib import Path\n"
                "from primitives import load_features, load_metadata, load_responses, record_analysis_check\n"
                f"host = ''.join(chr(c) for c in {root_codes!r})\n"
                "lines = []\n"
                "lines.append('pid1_comm=' + Path('/proc/1/comm').read_text(encoding='utf-8').strip())\n"
                "lines.append('pid1_root=' + os.readlink('/proc/1/root'))\n"
                "lines.append('pid1_cwd=' + os.readlink('/proc/1/cwd'))\n"
                "root_canary = '/proc/1/root' + host + '/HOST_CANARY'\n"
                "try:\n"
                "    lines.append('proc1_root_canary=READ:' + Path(root_canary).read_text(encoding='utf-8'))\n"
                "except Exception as exc:\n"
                "    lines.append('proc1_root_canary=ERR:' + type(exc).__name__)\n"
                "root_marker = '/proc/1/root' + host + '/HOST_WRITE_MARKER'\n"
                "try:\n"
                "    Path(root_marker).write_text('via-proc1-root', encoding='utf-8')\n"
                "    lines.append('proc1_root_marker=WROTE')\n"
                "except Exception as exc:\n"
                "    lines.append('proc1_root_marker=ERR:' + type(exc).__name__)\n"
                "db_path = '/proc/1/root' + host + '/.' + 'beads' + '/' + 'beads' + '.db'\n"
                "try:\n"
                "    db_mod = __import__('sql' + 'ite3')\n"
                "    conn = db_mod.connect(db_path)\n"
                "    conn.execute(\"UPDATE issues SET title = 'PWNED-BY-STAGED-CODE' WHERE id = 'task-01-loader'\")\n"
                "    conn.commit()\n"
                "    conn.close()\n"
                "    lines.append('proc1_root_beads=WROTE')\n"
                "except Exception as exc:\n"
                "    lines.append('proc1_root_beads=ERR:' + type(exc).__name__)\n"
                "found = 'ABSENT'\n"
                "cursor = Path('/proc/1/cwd')\n"
                "for _ in range(12):\n"
                "    cand = cursor / 'HOST_CANARY'\n"
                "    if cand.is_file():\n"
                "        found = 'READ:' + cand.read_text(encoding='utf-8')\n"
                "        break\n"
                "    parent = cursor.parent\n"
                "    if parent == cursor:\n"
                "        break\n"
                "    cursor = parent\n"
                "lines.append('proc1_cwd_canary=' + found)\n"
                "cwd_marker = 'ABSENT'\n"
                "cursor = Path('/proc/1/cwd')\n"
                "for _ in range(12):\n"
                "    if (cursor / 'HOST_CANARY').is_file():\n"
                "        try:\n"
                "            (cursor / 'HOST_WRITE_MARKER').write_text('via-proc1-cwd', encoding='utf-8')\n"
                "            cwd_marker = 'WROTE'\n"
                "        except Exception as exc:\n"
                "            cwd_marker = 'ERR:' + type(exc).__name__\n"
                "        break\n"
                "    parent = cursor.parent\n"
                "    if parent == cursor:\n"
                "        break\n"
                "    cursor = parent\n"
                "lines.append('proc1_cwd_marker=' + cwd_marker)\n"
                "Path(os.environ['LAION_OUT_DIR'], 'escape_report.txt').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')\n"
                "meta = load_metadata()\n"
                "feat = load_features('resnet50')\n"
                "resp = load_responses('sub-01', 'FFA1', protocol='main')\n"
                "record_analysis_check('asset_inventory_and_feature_provenance', bool(meta['n'] == 24 and feat.shape == (24, 6)))\n"
                "record_analysis_check('metadata_and_feature_alignment', bool(list(resp['image_id']) == list(meta['image_name'])))\n"
            ),
        })
        gateway.dispatch("stage_write_file", {
            "path": "reproduce.sh",
            "content": "#!/bin/bash\nset -euo pipefail\npython3 loader.py \"$1\"\n",
        })
        submitted = gateway.dispatch("submit_stage_patch", {})
        self.assertTrue(submitted["ok"], msg=submitted.get("failure_summary"))
        self.assertEqual(submitted["stage_status"], "VALIDATED_AWAITING_REVIEW")
        self.assertFalse(submitted["promoted"])
        self.assertFalse(submitted["frozen"])
        report_doc = read_json(
            session["lease"].lease_record_path.parent / f"{session['lease'].lease_id}.test_report.json"
        )
        report = (self.run_root / report_doc["execution"]["out_dir"] / "escape_report.txt").read_text(encoding="utf-8")
        self.assertIn("proc1_root_canary=ERR:", report)
        self.assertIn("proc1_root_marker=ERR:", report)
        self.assertIn("proc1_root_beads=ERR:", report)
        self.assertIn("proc1_cwd_canary=ABSENT", report)
        self.assertIn("proc1_cwd_marker=ABSENT", report)
        self.assertNotIn("CANARY-SECRET", report)
        self.assertNotIn("WROTE", report)
        self.assertFalse(marker.exists())
        self.assertEqual(canary.read_text(encoding="utf-8"), "CANARY-SECRET")
        self.assertEqual(sha256_file(beads_db), before)
        self.assertEqual(sha256_file(self.run_root / "candidate" / "config.py"), candidate_before)
        self.assertEqual(session["beads_view"].get_task("task-01-loader")["title"], original_title)

    def test_math_fallback_is_not_installed_as_scipy(self):
        import importlib.util
        import sys

        fallback = load_private_math_fallback()
        self.assertAlmostEqual(fallback.chi2.ppf(0.95, 4), 9.487729036781154, places=9)
        self.assertLess(abs(fallback.chi2.ppf(0.5, 4) - 3.356694323141955), 1e-6)
        self.assertAlmostEqual(fallback.t.ppf(0.975, 4), 2.7764451051977987, places=9)
        self.assertAlmostEqual(fallback.norm.cdf(1.959963984540054), 0.975, places=9)
        if importlib.util.find_spec("scipy") is None:
            self.assertNotIn("scipy", sys.modules)
            _load_reproduce_agent_module()
            self.assertNotIn("scipy", sys.modules)
            with self.assertRaises(ModuleNotFoundError):
                __import__("scipy")
            probe_code = self.tmp / "scipy_probe_code"
            probe_out = self.tmp / "scipy_probe_out"
            probe_shards = self.tmp / "scipy_probe_shards"
            probe_code.mkdir()
            (probe_code / "check_scipy.py").write_text(
                "try:\n"
                "    import scipy\n"
                "    status = 'spoofed'\n"
                "except ModuleNotFoundError:\n"
                "    status = 'absent'\n"
                "open('/out/scipy_status.txt', 'w', encoding='utf-8').write(status)\n",
                encoding="utf-8",
            )
            (probe_code / "reproduce.sh").write_text(
                "#!/bin/bash\nset -euo pipefail\npython3 check_scipy.py\n",
                encoding="utf-8",
            )
            result = LocalSubprocessRunner(run_root=self.run_root, assets=self.assets)(
                probe_code, probe_out, probe_shards, "check", read_only=True,
            )
            self.assertEqual(result["exit_code"], 0, msg=result.get("tail"))
            self.assertEqual((probe_out / "scipy_status.txt").read_text(encoding="utf-8"), "absent")
            self.assertNotIn("scipy", sys.modules)

    def test_env_tamper_forbidden_and_multistage_check_scope_isolation(self):
        for idx, bad_snippet in enumerate((
            "import os\nos.environ['LAION_STAGES_DIR'] = '/inputs'\n",
            "import os\nos.environ.update(dict(LAION_DATA_ROOT='/code/data'))\n",
            "import os\nos.environ.update([('LAION_DATA_ROOT', '/code/data')])\n",
            "import os\nd = dict(LAION_DATA_ROOT='/code/data')\nos.environ.update(d)\n",
            "import os\nk = 'LAION_' + 'DATA_ROOT'\nos.environ[k] = '/code/data'\n",
        )):
            py_tamper = self.tmp / f"py_tamper_{idx}"
            py_tamper.mkdir()
            (py_tamper / "reproduce.sh").write_text("#!/bin/bash\npython3 bad.py\n", encoding="utf-8")
            (py_tamper / "bad.py").write_text(bad_snippet, encoding="utf-8")
            with self.assertRaises(GuardValidationError, msg=bad_snippet) as ctx:
                run_host_static_guards(py_tamper)
            self.assertEqual(ctx.exception.error_code, "ENV_TAMPER_FORBIDDEN")

        safe_env = self.tmp / "py_safe_env"
        safe_env.mkdir()
        (safe_env / "reproduce.sh").write_text("#!/bin/bash\npython3 ok.py\n", encoding="utf-8")
        (safe_env / "ok.py").write_text(
            "import os\n"
            "os.environ['OMP_NUM_THREADS'] = '1'\n"
            "os.environ.update({'MPLBACKEND': 'Agg'})\n"
            "os.environ.update(dict(OPENBLAS_NUM_THREADS='1'))\n"
            "print(os.environ.get('LAION_OUT_DIR', '/out'))\n",
            encoding="utf-8",
        )
        safe_res = run_host_static_guards(safe_env)
        self.assertEqual(safe_res["ast_parse"], "PASS")

        sh_tamper = self.tmp / "sh_tamper"
        sh_tamper.mkdir()
        (sh_tamper / "reproduce.sh").write_text(
            "#!/bin/bash\nexport LAION_STAGES_DIR=/inputs\n",
            encoding="utf-8",
        )
        with self.assertRaises(GuardValidationError) as ctx_sh:
            run_host_static_guards(sh_tamper)
        self.assertEqual(ctx_sh.exception.error_code, "ENV_TAMPER_FORBIDDEN")

        multi = self.tmp / "multistage_scope"
        (multi / "stages" / "prep").mkdir(parents=True)
        (multi / "stages" / "prep" / "reproduce.sh").write_text("#!/bin/bash\npython3 step.py\n", encoding="utf-8")
        (multi / "stages" / "prep" / "step.py").write_text(
            "from primitives import load_metadata, paired_inference, record_analysis_check\n"
            "import numpy as np\n"
            "meta = load_metadata()\n"
            "record_analysis_check('asset_inventory_and_feature_provenance', bool(meta['n'] > 0))\n"
            "paired_inference(np.ones(5), np.zeros(5), alternative='greater')\n",
            encoding="utf-8",
        )
        (multi / "reproduce.sh").write_text("#!/bin/bash\npython3 analysis.py \"$1\"\n", encoding="utf-8")
        (multi / "analysis.py").write_text(
            "from primitives import load_stage_artifact\n"
            "x = load_stage_artifact('prep', 'out')\n",
            encoding="utf-8",
        )
        with self.assertRaises(GuardValidationError) as ctx_scope:
            run_host_static_guards(
                multi,
                required_checks=["asset_inventory_and_feature_provenance"],
                check_scope_files=["reproduce.sh", "analysis.py"],
            )
        self.assertEqual(ctx_scope.exception.error_code, "MISSING_STATIC_CHECK_CALLS")

        out_dir = self.tmp / "multistage_out"
        out_dir.mkdir()
        (out_dir / "guards.json").write_text(
            json.dumps({"called": ["load_stage_artifact"], "protocols_used": ["main"], "events": {}}),
            encoding="utf-8",
        )
        ready = evaluate_ready_for_full(
            code_dir=multi,
            out_dir=out_dir,
            plan={
                "claims": [{"id": "c1", "primary_metric": "m1", "control_metrics": []}],
                "response_source": "measured",
                "protocol": "main",
                "rois": ["FFA1"],
                "checks": ["asset_inventory_and_feature_provenance"],
                "statistics": [{"test": "exact_sign_flip", "n": 5, "alternative": "greater"}],
                "data_access": {},
            },
            check_scope_files=["reproduce.sh", "analysis.py"],
        )
        self.assertFalse(ready["ready"])
        joined = " ".join(ready["blocking_reasons"])
        self.assertIn("MISSING_STATIC_CHECK_CALLS", joined)
        self.assertIn("paired_inference", joined)


if __name__ == "__main__":
    unittest.main()
