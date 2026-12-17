"""T06 Batch 2 tests: composable capability catalog (T06-B), ExperimentPlan v2 (T06-C),
five-state evidence feasibility gate (T06-D), and real-bwrap EEG+Behavioral joint E2E."""
from __future__ import annotations

import copy
import csv
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path

import numpy as np

from capability_catalog import bind, describe_dataset, discover, verify
from experiment_plan import (
    CAPABILITY_AVAILABLE,
    CAPABILITY_DERIVABLE,
    CAPABILITY_UNAVAILABLE,
    CAPABILITY_UNKNOWN,
    CAPABILITY_UNSUPPORTED,
    validate_experiment_plan_v2,
)
import reproduce_agent as ra
from stage_validation import verify_objective_not_testable_evidence

ROOT = Path(__file__).resolve().parent


def _build_joint_eeg_behavioral_bundle(
    bundle_dir: Path,
    *,
    deviant_eeg_boost_uv: float = 3.5,
    include_condition: bool = True,
    replace_epochs_with_unsupported_ext: str | None = None,
) -> dict[str, float]:
    """Create a single multimodal asset bundle with EEG epochs.npz + eeg_manifest.json + behavioral events.tsv."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    subjects = ["sub-01", "sub-02", "sub-03", "sub-04", "sub-05", "sub-06"]
    conditions = ["standard", "deviant"]
    trials_per_cond = 2  # 6 * 2 * 2 = 24 trials
    times = np.linspace(-0.1, 0.65, 16, dtype=np.float64)
    channels = np.array(["Fz", "Pz"])
    p300_mask = (times >= 0.30) & (times <= 0.50)

    subj_ids: list[str] = []
    trial_ids: list[str] = []
    rows: list[dict[str, str]] = []
    epochs_list: list[np.ndarray] = []

    subj_erp_diffs: list[float] = []
    subj_rt_diffs: list[float] = []

    trial_counter = 0
    for s_idx, subj in enumerate(subjects):
        std_amps: list[float] = []
        dev_amps: list[float] = []
        std_rts: list[float] = []
        dev_rts: list[float] = []
        for cond in conditions:
            for rep in range(trials_per_cond):
                trial_counter += 1
                tid = f"t{trial_counter:03d}"
                subj_ids.append(subj)
                trial_ids.append(tid)

                base_amp = 1.0 + 0.15 * s_idx + 0.05 * rep
                extra_amp = (deviant_eeg_boost_uv + 0.2 * s_idx) if cond == "deviant" else 0.0
                epoch = np.full((2, len(times)), 0.2, dtype=np.float64)
                epoch[1, p300_mask] = base_amp + extra_amp
                epoch[0, p300_mask] = 0.5 * (base_amp + extra_amp)
                epochs_list.append(epoch)

                rt_ms = (410.0 + 8.0 * s_idx + 2.0 * rep) + ((65.0 + 4.0 * s_idx) if cond == "deviant" else 0.0)
                acc = 1 if (cond == "standard" or rep == 0) else 1

                if cond == "standard":
                    std_amps.append(float(epoch[1, p300_mask].mean()))
                    std_rts.append(rt_ms)
                else:
                    dev_amps.append(float(epoch[1, p300_mask].mean()))
                    dev_rts.append(rt_ms)

                row = {
                    "subject_id": subj,
                    "trial_id": tid,
                    "rt_ms": f"{rt_ms:.3f}",
                    "accuracy": str(acc),
                }
                if include_condition:
                    row["condition"] = cond
                rows.append(row)
        subj_erp_diffs.append(float(np.mean(dev_amps) - np.mean(std_amps)))
        subj_rt_diffs.append(float(np.mean(dev_rts) - np.mean(std_rts)))

    epochs_arr = np.stack(epochs_list, axis=0)
    if replace_epochs_with_unsupported_ext:
        (bundle_dir / f"epochs{replace_epochs_with_unsupported_ext}").write_bytes(b"UNSUPPORTED_BINARY_HEADER")
    else:
        np.savez(
            bundle_dir / "epochs.npz",
            epochs=epochs_arr,
            times=times,
            channels=channels,
            subject_id=np.array(subj_ids),
            trial_id=np.array(trial_ids),
        )
        (bundle_dir / "eeg_manifest.json").write_text(
            json.dumps({
                "sampling_rate_hz": 100.0,
                "channels": ["Fz", "Pz"],
                "resources": {
                    "epochs.npz": {
                        "modality": "eeg",
                        "axes": ["trial", "channel", "time"],
                        "unit": "uV",
                    }
                },
            }, indent=2),
            encoding="utf-8",
        )

    fieldnames = ["subject_id", "trial_id", "condition", "rt_ms", "accuracy"] if include_condition else [
        "subject_id", "trial_id", "rt_ms", "accuracy"
    ]
    with (bundle_dir / "events.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    return {
        "expected_p300_amp_uv": float(np.mean(subj_erp_diffs)),
        "expected_rt_diff_ms": float(np.mean(subj_rt_diffs)),
    }


def _joint_v2_plan(*, data_access: dict | None = None, include_declarative: bool = True) -> dict:
    plan: dict = {
        "plan_version": 2,
        "experimental_units": {
            "inference": "subject",
            "observation": "trial",
            "grouping": ["subject", "trial"],
        },
        "design": {
            "type": "within_subject",
            "factors": ["stimulus_type"],
            "conditions": ["standard", "deviant"],
            "pairing": "subject_id",
        },
        "conditions": ["standard", "deviant"],
        "resources": [
            {"id": "epochs", "asset": "study", "path": "epochs.npz", "modality": "eeg"},
            {"id": "events", "asset": "study", "path": "events.tsv", "modality": "behavioral"},
        ],
        "observations": [
            {
                "id": "pz_erp",
                "resource": "epochs",
                "measure": "amplitude",
                "unit": "uV",
                "extensions": {"channels": ["Pz"], "time_window_s": [0.30, 0.50]},
            },
            {
                "id": "choice_rt",
                "resource": "events",
                "measure": "rt_ms",
            },
        ],
        "preprocessing": [
            {
                "id": "align_trials",
                "description": "Join EEG epochs and behavioral events strictly on verified (subject_id, trial_id).",
                "inputs": ["epochs", "events"],
                "outputs": ["aligned_trials"],
            }
        ],
        "analyses": [
            {
                "id": "erp_contrast",
                "method": "within_subject_condition_difference",
                "inputs": ["epochs", "events"],
                "outputs": ["erp_waveform", "subject_erp_contrast"],
                "derives": ["erp_waveform", "condition_contrast"],
                "extensions": {"channel": "Pz", "time_window_s": [0.30, 0.50]},
            },
            {
                "id": "behavioral_rt_contrast",
                "method": "within_subject_rt_difference",
                "inputs": ["events"],
                "outputs": ["rt_condition_contrast"],
                "derives": ["rt_condition_contrast"],
            },
            {
                "id": "joint_coupling",
                "method": "subject_level_erp_rt_association",
                "inputs": ["subject_erp_contrast", "rt_condition_contrast"],
                "outputs": ["brain_behavior_coupling"],
                "derives": ["brain_behavior_coupling"],
            },
        ],
        "claims": [
            {
                "id": "C1_erp",
                "source": "Paper Section 2.1",
                "prediction": "Deviant trials elicit larger Pz P300 amplitude than standard trials.",
                "primary_metric": "p300_amp_uv",
                "control_metrics": ["fz_amp_uv"],
                "requires": [
                    "trial_level_signal",
                    "event_condition_mapping",
                    "subject_identity",
                    "time_axis",
                    "cross_modal_alignment",
                    "erp_waveform",
                ],
                "evidence": ["erp_waveform", "subject_erp_contrast"],
            },
            {
                "id": "C2_beh",
                "source": "Paper Section 2.2",
                "prediction": "Deviant trials show longer reaction times than standard trials.",
                "primary_metric": "rt_diff_ms",
                "control_metrics": [],
                "requires": [
                    "behavioral_rt",
                    "event_condition_mapping",
                    "subject_identity",
                    "rt_condition_contrast",
                ],
                "evidence": ["rt_condition_contrast"],
            },
        ],
        "statistics": [
            {"test": "paired_t", "n": 6, "alternative": "greater", "alpha": 0.05, "family_size": 1},
        ],
        "checks": ["trial_key_alignment_verified"],
        "result_specs": [
            {"id": "joint_summary_table", "claim_id": "C1_erp", "artifact": "joint_summary.csv"},
        ],
        "execution_policy": {"check_sampling": "all_subjects_bounded_trials"},
        "paper_code_conflicts": [],
        "undisclosed_assumptions": [],
        "data_access": data_access if data_access is not None else {
            "study": ["epochs.npz", "eeg_manifest.json", "events.tsv"],
        },
        "require_figures": False,
    }
    if include_declarative:
        plan["declarative_checks"] = [
            {
                "id": "joint_summary_schema",
                "artifact_id": "joint_summary",
                "rule": "schema_columns",
                "artifact": "joint_summary.csv",
                "required_columns": ["subject_id", "p300_diff_uv", "rt_diff_ms"],
                "column_types": {"p300_diff_uv": "float", "rt_diff_ms": "float"},
                "non_null_columns": ["subject_id", "p300_diff_uv", "rt_diff_ms"],
                "min_rows": 2,
            },
            {
                "id": "joint_summary_unique_subj",
                "artifact_id": "joint_summary",
                "rule": "no_duplicate_keys",
                "artifact": "joint_summary.csv",
                "key_columns": ["subject_id"],
            },
        ]
    return plan


class ComposableCapabilityCatalogTests(unittest.TestCase):
    def test_multimodal_single_bundle_discovers_all_resources_and_verified_relations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = root / "study"
            _build_joint_eeg_behavioral_bundle(study)

            catalog = discover({"study": study})
            self.assertEqual(catalog["version"], 2)
            self.assertIn("eeg_meg", catalog["modalities"])
            self.assertIn("behavioral", catalog["modalities"])

            res_by_id = {r["id"]: r for r in catalog["resources"]}
            self.assertIn("epochs", res_by_id)
            self.assertIn("events", res_by_id)

            ep = res_by_id["epochs"]
            self.assertEqual(ep["kind"], "array")
            self.assertEqual(ep["format"], "npz")
            self.assertEqual(ep["modality"], "eeg")
            self.assertEqual(ep["axes"], ["trial", "channel", "time"])
            self.assertEqual(ep["unit"], "uV")
            self.assertEqual(ep["sampling_rate_hz"], 100.0)
            self.assertTrue(ep["has_time_axis"])

            ev = res_by_id["events"]
            self.assertEqual(ev["kind"], "table")
            self.assertEqual(ev["format"], "tsv")
            self.assertEqual(ev["modality"], "behavioral")
            self.assertEqual(ev["columns"], ["subject_id", "trial_id", "condition", "rt_ms", "accuracy"])

            # Verified relation strictly from embedded key arrays & real value overlap
            self.assertEqual(len(catalog["relations"]), 1)
            rel = catalog["relations"][0]
            self.assertEqual({rel["left"], rel["right"]}, {"epochs", "events"})
            self.assertEqual(rel["keys"], ["subject_id", "trial_id"])
            self.assertEqual(rel["evidence"], "verified_embedded_key_arrays_and_value_overlap")
            self.assertEqual(rel["aligned_length"], 24)

            for cap in (
                "trial_level_signal",
                "time_axis",
                "channel_metadata",
                "sampling_rate",
                "subject_identity",
                "trial_identity",
                "event_condition_mapping",
                "behavioral_rt",
                "behavioral_accuracy",
                "cross_modal_alignment",
            ):
                self.assertEqual(catalog["capabilities"][cap]["status"], CAPABILITY_AVAILABLE, cap)

            # describe_dataset stays backward-compatible while surfacing multi-adapter modalities + resources
            desc = describe_dataset(root, assets={"study": study})
            self.assertIn("eeg_meg", desc["modalities"])
            self.assertIn("behavioral", desc["modalities"])
            self.assertEqual(len(desc["relations"]), 1)

    def test_no_filename_guessing_for_axes_unit_or_relations(self):
        with tempfile.TemporaryDirectory() as tmp:
            study = Path(tmp) / "unlabeled_study"
            study.mkdir()
            # No sidecar JSON, no embedded key arrays, no times array — ONLY raw X array in epochs.npz!
            np.savez(study / "epochs.npz", X=np.zeros((8, 3, 10), dtype=np.float32))
            (study / "events.tsv").write_text(
                "subject_id\ttrial_id\tcondition\trt_ms\n"
                "s1\tt1\tstandard\t410\n"
                "s1\tt2\tdeviant\t480\n",
                encoding="utf-8",
            )
            catalog = discover({"study": study})
            ep = {r["id"]: r for r in catalog["resources"]}["epochs"]
            self.assertNotIn("axes", ep)
            self.assertNotIn("unit", ep)
            self.assertNotIn("sampling_rate_hz", ep)
            self.assertFalse(ep["has_time_axis"])
            self.assertEqual(catalog["relations"], [])
            self.assertNotIn("cross_modal_alignment", catalog["capabilities"])

    def test_table_to_table_relation_requires_real_value_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "tables"
            d.mkdir()
            (d / "a.tsv").write_text("subject_id\ttrial_id\trt_ms\ns1\tt1\t400\n", encoding="utf-8")
            (d / "b.tsv").write_text("subject_id\ttrial_id\tcondition\ns9\tt9\tdev\n", encoding="utf-8")
            cat_disjoint = discover({"d": d})
            self.assertEqual(cat_disjoint["relations"], [])

            (d / "b.tsv").write_text("subject_id\ttrial_id\tcondition\ns1\tt1\tdev\n", encoding="utf-8")
            cat_overlap = discover({"d": d})
            self.assertEqual(len(cat_overlap["relations"]), 1)
            self.assertEqual(cat_overlap["relations"][0]["keys"], ["subject_id", "trial_id"])
            self.assertEqual(cat_overlap["relations"][0]["evidence"], "verified_shared_columns_and_value_overlap")

    def test_discover_bind_verify_lifecycle_and_domain_is_preset_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = root / "study"
            _build_joint_eeg_behavioral_bundle(study)

            catalog = discover({"study": study})
            for dom in (None, "generic", "laion_fmri"):
                plan = _joint_v2_plan()
                if dom is not None:
                    plan["domain"] = dom
                ra.validate_plan(plan)
                contract = bind(plan, catalog)
                self.assertTrue(contract["feasible"], f"domain={dom}: {contract['blocking_issues']}")
                self.assertEqual(contract["plan_version"], 2)

            out = root / "out"
            out.mkdir()
            (out / "joint_summary.csv").write_text(
                "subject_id,p300_diff_uv,rt_diff_ms\nsub-01,3.5,65.0\nsub-02,3.7,69.0\n",
                encoding="utf-8",
            )
            plan = _joint_v2_plan()
            contract = bind(plan, catalog)
            ev_ok = verify(contract, out, mode="full")
            self.assertTrue(ev_ok["verified"], ev_ok["issues"])
            self.assertTrue(ev_ok["coverage"]["closed"])
            self.assertEqual(ev_ok["coverage"]["expected"], ["joint_summary_schema", "joint_summary_unique_subj"])
            self.assertIn("joint_summary.csv", ev_ok["checked_outputs"])

            # Mutate output to violate duplicate key invariant -> verify fails closed
            (out / "joint_summary.csv").write_text(
                "subject_id,p300_diff_uv,rt_diff_ms\nsub-01,3.5,65.0\nsub-01,3.7,69.0\n",
                encoding="utf-8",
            )
            ev_bad = verify(contract, out, mode="full")
            self.assertFalse(ev_bad["verified"])
            self.assertTrue(ev_bad["issues"])


class ExperimentPlanV2Tests(unittest.TestCase):
    def test_v2_validates_joint_and_simulation_plans_without_laion_fields(self):
        joint = _joint_v2_plan()
        self.assertNotIn("rois", joint)
        self.assertNotIn("protocol", joint)
        self.assertNotIn("response_source", joint)
        ra.validate_plan(joint)

        sim = {
            "plan_version": 2,
            "experimental_units": {"inference": "model_run", "observation": "simulated_trial"},
            "design": {"type": "simulation", "conditions": ["easy", "hard"]},
            "conditions": ["easy", "hard"],
            "resources": [],
            "observations": [
                {"id": "ddm_choices", "extensions": {"parameter_space": {"drift": [0.5, 2.0], "bound": [1.0, 2.0]}}}
            ],
            "preprocessing": [],
            "analyses": [
                {"id": "ddm_recovery", "method": "mle_recovery", "inputs": [], "outputs": ["param_recovery_r"]}
            ],
            "claims": [
                {
                    "id": "C_sim",
                    "source": "Methods 3.1",
                    "prediction": "Drift rate is recoverable across simulated parameter settings.",
                    "primary_metric": "drift_recovery_r",
                    "requires": ["simulation_model"],
                    "evidence": ["param_recovery_r"],
                }
            ],
            "data_access": {},
        }
        ra.validate_plan(sim)
        cat = discover({})
        contract = bind(sim, cat)
        self.assertTrue(contract["feasible"], contract["blocking_issues"])

    def test_v2_rejects_missing_experimental_units_and_empty_requires(self):
        base = _joint_v2_plan()

        no_units = copy.deepcopy(base)
        del no_units["experimental_units"]
        with self.assertRaisesRegex(ValueError, "experimental_units"):
            validate_experiment_plan_v2(no_units)

        bad_design = copy.deepcopy(base)
        bad_design["design"]["type"] = "magic_design"
        with self.assertRaisesRegex(ValueError, "design.type"):
            validate_experiment_plan_v2(bad_design)

        empty_req = copy.deepcopy(base)
        empty_req["claims"][0]["requires"] = []
        with self.assertRaisesRegex(ValueError, "requires"):
            validate_experiment_plan_v2(empty_req)

        no_ev = copy.deepcopy(base)
        del no_ev["claims"][0]["evidence"]
        with self.assertRaisesRegex(ValueError, "evidence"):
            validate_experiment_plan_v2(no_ev)

        bad_ver = copy.deepcopy(base)
        bad_ver["plan_version"] = 3
        with self.assertRaisesRegex(ValueError, "plan_version"):
            ra.validate_plan(bad_ver)

    def test_v1_backward_compat_and_verify_guards_for_v2(self):
        v1_laion = {
            "claims": [{"id": "c1", "source": "s", "prediction": "p", "primary_metric": "r_main"}],
            "rois": ["FFA1"],
            "conditions": ["main"],
            "preprocessing_chain": ["train_only"],
            "paper_code_conflicts": [],
            "undisclosed_assumptions": [],
            "response_source": "measured",
            "protocol": "main",
            "data_access": {"laion": [""]},
            "statistics": [],
            "checks": [],
        }
        ra.validate_plan(v1_laion)
        bad_laion = copy.deepcopy(v1_laion)
        bad_laion["rois"] = ["OFA"]
        with self.assertRaises(ValueError):
            ra.validate_plan(bad_laion)

        with tempfile.TemporaryDirectory() as tmp:
            g = Path(tmp) / "guards.json"
            g.write_text(
                json.dumps({
                    "called": ["load_input_npz", "load_input_table", "analysis_check"],
                    "protocols_used": [],
                    "events": {"analysis_check": [{"check": "trial_key_alignment_verified"}]},
                }),
                encoding="utf-8",
            )
            ra.verify_guards(g, _joint_v2_plan(), full=False)


class FiveStateFeasibilityGateTests(unittest.TestCase):
    def test_all_five_states_and_strict_unsupported_vs_not_testable_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) AVAILABLE & DERIVABLE (declared vs undeclared)
            study_ok = root / "study_ok"
            _build_joint_eeg_behavioral_bundle(study_ok)
            cat_ok = discover({"study": study_ok})
            plan_ok = _joint_v2_plan()
            contract_ok = bind(plan_ok, cat_ok)
            self.assertTrue(contract_ok["feasible"], contract_ok["blocking_issues"])
            self.assertEqual(contract_ok["capability_matrix"]["trial_level_signal"]["state"], CAPABILITY_AVAILABLE)
            self.assertEqual(contract_ok["capability_matrix"]["erp_waveform"]["state"], CAPABILITY_DERIVABLE)
            self.assertTrue(contract_ok["capability_matrix"]["erp_waveform"]["derivation_declared"])

            # Remove derivation declaration for erp_waveform -> DERIVABLE blocks with MISSING_DERIVATION_SPEC
            plan_no_deriv = copy.deepcopy(plan_ok)
            plan_no_deriv["analyses"][0]["outputs"] = ["subject_erp_contrast"]
            plan_no_deriv["analyses"][0]["derives"] = ["condition_contrast"]
            c_no_deriv = bind(plan_no_deriv, cat_ok)
            self.assertFalse(c_no_deriv["feasible"])
            self.assertEqual(c_no_deriv["capability_matrix"]["erp_waveform"]["state"], CAPABILITY_DERIVABLE)
            self.assertFalse(c_no_deriv["capability_matrix"]["erp_waveform"]["derivation_declared"])
            self.assertTrue(any(it["code"] == "MISSING_DERIVATION_SPEC" for it in c_no_deriv["blocking_issues"]))

            # 2) UNKNOWN (uninspected oversized file -> probe required, NOT UNAVAILABLE)
            cat_unknown = discover({"study": study_ok}, max_discovery_bytes=16)
            self.assertTrue(cat_unknown["uninspected_files"])
            c_unknown = bind(plan_ok, cat_unknown)
            self.assertFalse(c_unknown["feasible"])
            self.assertEqual(c_unknown["capability_matrix"]["event_condition_mapping"]["state"], CAPABILITY_UNKNOWN)
            self.assertTrue(c_unknown["probe_required"])
            self.assertTrue(any(it["code"] == "CAPABILITY_UNKNOWN_PROBE_REQUIRED" for it in c_unknown["blocking_issues"]))

            # 3) UNAVAILABLE (delete condition column from events.tsv -> blocked before any worker!)
            study_no_cond = root / "study_no_cond"
            _build_joint_eeg_behavioral_bundle(study_no_cond, include_condition=False)
            cat_no_cond = discover({"study": study_no_cond})
            issues_no_cond = ra.validate_plan_evidence_feasibility(
                plan_ok, assets={"study": study_no_cond}, catalog=cat_no_cond
            )
            self.assertTrue(
                any(
                    it["code"] == "CAPABILITY_UNAVAILABLE"
                    and it.get("state") == CAPABILITY_UNAVAILABLE
                    and it.get("capability") == "event_condition_mapping"
                    for it in issues_no_cond
                ),
                issues_no_cond,
            )
            # Explicitly routing UNAVAILABLE claim to testability review is permitted for UNAVAILABLE
            plan_nt = copy.deepcopy(plan_ok)
            plan_nt["claims"][0]["expected_testability"] = "not_testable"
            plan_nt["claims"][1]["expected_testability"] = "not_testable"
            c_nt = bind(plan_nt, cat_no_cond)
            self.assertTrue(c_nt["feasible"], c_nt["blocking_issues"])
            self.assertTrue(c_nt["testability_review_required"])

            # 4) UNSUPPORTED (raw .fif and .mat files -> ENGINEERING_CAPABILITY_GAP, NEVER not_testable!)
            for ext in (".fif", ".mat"):
                study_unsup = root / f"study_{ext.lstrip('.')}"
                _build_joint_eeg_behavioral_bundle(study_unsup, replace_epochs_with_unsupported_ext=ext)
                plan_unsup = copy.deepcopy(plan_ok)
                plan_unsup["data_access"] = {"study": [f"epochs{ext}", "events.tsv"]}
                plan_unsup["resources"][0]["path"] = f"epochs{ext}"
                cat_unsup = discover({"study": study_unsup}, plan=plan_unsup)
                self.assertEqual(len(cat_unsup["unsupported_resources"]), 1)
                c_unsup = bind(plan_unsup, cat_unsup)
                self.assertFalse(c_unsup["feasible"])
                self.assertEqual(c_unsup["capability_matrix"]["trial_level_signal"]["state"], CAPABILITY_UNSUPPORTED)
                self.assertTrue(c_unsup["engineering_gaps"])
                self.assertTrue(any(it["code"] == "ENGINEERING_CAPABILITY_GAP" for it in c_unsup["blocking_issues"]))

                # Attempting to conflate UNSUPPORTED with expected_testability='not_testable' MUST BE FORBIDDEN!
                plan_unsup_sneak = copy.deepcopy(plan_unsup)
                plan_unsup_sneak["claims"][0]["expected_testability"] = "not_testable"
                c_sneak = bind(plan_unsup_sneak, cat_unsup)
                self.assertFalse(c_sneak["feasible"])
                self.assertTrue(
                    any(it["code"] == "UNSUPPORTED_NOT_TESTABLE_FORBIDDEN" for it in c_sneak["blocking_issues"]),
                    c_sneak["blocking_issues"],
                )

                # Execution-side Δ7 gate also rejects conflating UNSUPPORTED with not_testable!
                out_nt = root / f"out_nt_{ext.lstrip('.')}"
                out_nt.mkdir()
                (out_nt / "not_testable_evidence.json").write_text(
                    json.dumps({
                        "claims": {
                            "C1_erp": {"kind": "missing_catalog_capability", "capability": "trial_level_signal"}
                        }
                    }),
                    encoding="utf-8",
                )
                delta7 = verify_objective_not_testable_evidence(
                    [{"claim_id": "C1_erp", "metric": "not_testable", "value": "unsupported format"}],
                    out_dir=out_nt,
                    plan=plan_unsup,
                    assets={"study": study_unsup},
                )
                self.assertFalse(delta7["objective_evidence_verified"])
                self.assertTrue(any("UNSUPPORTED" in msg for msg in delta7["issues"]), delta7["issues"])

            # Verify Δ7 accepts genuine scientific UNAVAILABLE via missing_catalog_capability
            out_valid_nt = root / "out_valid_nt"
            out_valid_nt.mkdir()
            (out_valid_nt / "not_testable_evidence.json").write_text(
                json.dumps({
                    "claims": {
                        "C1_erp": {"kind": "missing_catalog_capability", "capability": "event_condition_mapping"}
                    }
                }),
                encoding="utf-8",
            )
            delta7_ok = verify_objective_not_testable_evidence(
                [{"claim_id": "C1_erp", "metric": "not_testable", "value": "missing condition mapping"}],
                out_dir=out_valid_nt,
                plan=plan_ok,
                assets={"study": study_no_cond},
            )
            self.assertTrue(delta7_ok["objective_evidence_verified"], delta7_ok["issues"])

    def test_independent_reviewer_receives_catalog_binding_and_catches_omitted_requires(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = root / "study"
            _build_joint_eeg_behavioral_bundle(study)
            paper = root / "paper.md"
            paper.write_text("# Multimodal EEG + Behavioral Oddball Paper\nDeviant > Standard.\n", encoding="utf-8")

            run = ra.Reproduction.__new__(ra.Reproduction)
            run.root = root / "run"
            run.work = run.root / "execution"
            run.root.mkdir()
            run.work.mkdir()
            run.paper_path = paper
            run.figure_paths = []
            run.assets = {"study": study}
            run.laion_vision = None
            run.domain = "generic"
            run.spec = (ROOT / "prompts" / "generic_neuro_spec.md").read_text(encoding="utf-8")
            raw_cl = (ROOT / "prompts" / "generic_checklist.md").read_text(encoding="utf-8")
            run.plan_checklist, run.final_checklist = ra.split_checklist(raw_cl)
            run.kimi, run.repairer, run.reviewer = object(), object(), object()
            run.retry_count = 0

            # Verify checklist explicitly enforces anti-omission of `requires` and UNSUPPORTED vs not_testable!
            self.assertIn("requires", run.plan_checklist)
            self.assertIn("UNSUPPORTED", run.plan_checklist)
            self.assertIn("not_testable", run.plan_checklist)

            # Attempt 1: planner omits `event_condition_mapping` from C1_erp.requires to try bypassing gate!
            sneaky_plan = _joint_v2_plan()
            sneaky_plan["claims"][0]["requires"] = ["trial_level_signal", "subject_identity", "time_axis"]
            full_requires = _joint_v2_plan()["claims"][0]["requires"]

            reviewer_payloads: list[dict] = []
            replies = [
                (run.kimi, sneaky_plan),
                (run.reviewer, {
                    "verdict": "REVISE",
                    "blocking_issues": [{
                        "issue": "Planner omitted event_condition_mapping and cross_modal_alignment from C1_erp.requires",
                        "paths": ["claims[0]"],
                        "why": "Omitting required capabilities bypasses the host 5-state feasibility gate",
                        "fix": "Restore event_condition_mapping, cross_modal_alignment, and erp_waveform in claims[0].requires",
                    }],
                }),
                (run.kimi, {"edits": [{"path": ["claims", 0, "requires"], "value": full_requires}]}),
                (run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
            ]

            def fake_model(client, messages, **kwargs):
                expected_client, payload = replies.pop(0)
                self.assertIs(client, expected_client)
                if client is run.reviewer:
                    reviewer_payloads.append(json.loads(messages[-1]["content"]))
                return {"content": json.dumps(payload, ensure_ascii=False)}

            run.model = fake_model
            locked_plan, _ = run.plan_and_audit()
            self.assertEqual(locked_plan["plan_version"], 2)
            self.assertIn("event_condition_mapping", locked_plan["claims"][0]["requires"])
            self.assertEqual(len(reviewer_payloads), 2)
            self.assertIn("capability_catalog", reviewer_payloads[0])
            self.assertIn("feasibility_binding", reviewer_payloads[0])
            self.assertEqual(len(reviewer_payloads[0]["capability_catalog"]["relations"]), 1)
            self.assertTrue((run.work / "capability_catalog.json").is_file())
            self.assertTrue((run.work / "plan_binding.json").is_file())
            audit = json.loads((run.root / "audit.json").read_text(encoding="utf-8"))
            self.assertTrue(audit.get("catalog_sha256"))
            self.assertTrue(audit.get("contract_sha256"))


def _joint_worker_code_files() -> dict[str, str]:
    reproduce_sh = textwrap.dedent(
        """\
        #!/bin/bash
        set -euo pipefail
        python analysis.py "${1:-check}"
        """
    )
    analysis_py = textwrap.dedent(
        """\
        from __future__ import annotations

        import csv
        import sys
        from pathlib import Path

        import numpy as np
        import primitives


        def main() -> int:
            mode = sys.argv[1] if len(sys.argv) > 1 else "check"
            out_dir = Path("/out")
            out_dir.mkdir(parents=True, exist_ok=True)

            npz = primitives.load_input_npz("study", "epochs.npz")
            events = primitives.load_input_table(
                "study",
                "events.tsv",
                required_columns=["subject_id", "trial_id", "condition", "rt_ms", "accuracy"],
            )
            epochs = np.asarray(npz["epochs"], dtype=np.float64)
            times = np.asarray(npz["times"], dtype=np.float64)
            channels = [str(c) for c in npz["channels"].tolist()]
            ep_subj = [str(s) for s in npz["subject_id"].tolist()]
            ep_trial = [str(t) for t in npz["trial_id"].tolist()]

            ev_by_key = {(r["subject_id"], r["trial_id"]): r for r in events["rows"]}
            aligned_ok = (len(ev_by_key) == len(ep_subj)) and all(
                (s, t) in ev_by_key for s, t in zip(ep_subj, ep_trial)
            )
            primitives.record_analysis_check("trial_key_alignment_verified", bool(aligned_ok))
            if not aligned_ok:
                raise RuntimeError("Epoch and event keys failed alignment check")

            pz_idx = channels.index("Pz")
            fz_idx = channels.index("Fz")
            win = (times >= 0.30) & (times <= 0.50)

            by_subj: dict[str, dict[str, list[float]]] = {}
            for i, (subj, tid) in enumerate(zip(ep_subj, ep_trial)):
                row = ev_by_key[(subj, tid)]
                cond = row["condition"]
                pz_val = float(epochs[i, pz_idx, win].mean())
                fz_val = float(epochs[i, fz_idx, win].mean())
                rt_val = float(row["rt_ms"])
                bucket = by_subj.setdefault(
                    subj,
                    {"pz_std": [], "pz_dev": [], "fz_std": [], "fz_dev": [], "rt_std": [], "rt_dev": []},
                )
                if cond == "standard":
                    bucket["pz_std"].append(pz_val)
                    bucket["fz_std"].append(fz_val)
                    bucket["rt_std"].append(rt_val)
                elif cond == "deviant":
                    bucket["pz_dev"].append(pz_val)
                    bucket["fz_dev"].append(fz_val)
                    bucket["rt_dev"].append(rt_val)

            subjects = sorted(by_subj.keys())

            pz_diffs = []
            fz_diffs = []
            rt_diffs = []
            summary_rows = []
            for subj in subjects:
                b = by_subj[subj]
                d_pz = float(np.mean(b["pz_dev"]) - np.mean(b["pz_std"]))
                d_fz = float(np.mean(b["fz_dev"]) - np.mean(b["fz_std"]))
                d_rt = float(np.mean(b["rt_dev"]) - np.mean(b["rt_std"]))
                pz_diffs.append(d_pz)
                fz_diffs.append(d_fz)
                rt_diffs.append(d_rt)
                summary_rows.append({
                    "subject_id": subj,
                    "p300_diff_uv": f"{d_pz:.6f}",
                    "rt_diff_ms": f"{d_rt:.6f}",
                })

            primitives.paired_inference(
                np.asarray(pz_diffs, dtype=np.float64),
                np.zeros(len(pz_diffs), dtype=np.float64),
                alternative="greater",
                alpha=0.05,
            )

            with (out_dir / "joint_summary.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["subject_id", "p300_diff_uv", "rt_diff_ms"])
                writer.writeheader()
                writer.writerows(summary_rows)

            fname = "smoke.csv" if mode == "check" else "results.csv"
            with (out_dir / fname).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["claim_id", "metric", "value"])
                writer.writeheader()
                writer.writerow({"claim_id": "C1_erp", "metric": "p300_amp_uv", "value": f"{float(np.mean(pz_diffs)):.6f}"})
                writer.writerow({"claim_id": "C1_erp", "metric": "fz_amp_uv", "value": f"{float(np.mean(fz_diffs)):.6f}"})
                writer.writerow({"claim_id": "C2_beh", "metric": "rt_diff_ms", "value": f"{float(np.mean(rt_diffs)):.6f}"})
            return 0


        if __name__ == "__main__":
            raise SystemExit(main())
        """
    )
    return {"reproduce.sh": reproduce_sh, "analysis.py": analysis_py}


class _ReplayServer:
    """Minimal local OpenAI-compatible HTTP replay server with distinct provider hostnames (127.0.0.1 vs localhost)."""

    def __init__(self, plan_v2: dict, worker_files: dict[str, str]):
        self.plan_v2 = plan_v2
        self.worker_files = worker_files
        self.coord_step = 0
        self.worker_step = 0
        self.plan_review_seen = False
        self.final_review_seen = False
        self._lock = threading.Lock()
        server_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                del fmt, args

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msg = server_ref._handle(body)
                resp = {
                    "id": "chatcmpl-t06b2",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
                }
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def _handle(self, body: dict) -> dict:
        with self._lock:
            messages = body.get("messages") or []
            sys_msg = str(messages[0].get("content", "")) if messages else ""
            user_content = messages[-1].get("content", "") if messages else ""
            user_text = user_content if isinstance(user_content, str) else json.dumps(user_content, ensure_ascii=False)
            tools = body.get("tools") or []
            tool_names = {t.get("function", {}).get("name") for t in tools if isinstance(t, dict)}

            # 1) Stage patch review (always check Reviewer identity BEFORE final review!)
            if "Reviewer identity:" in sys_msg:
                packet = json.loads(user_text)
                return {
                    "role": "assistant",
                    "content": json.dumps({
                        "verdict": "PASS",
                        "grade": "fully",
                        "summary": "Verified joint EEG and behavioral stage patch.",
                        "reviewer_host": "127.0.0.1",
                        "reviewer_model": "kimi-k2.5",
                        "bound_hashes": packet["bound_hashes"],
                    }),
                }

            # 2) Independent plan review
            if "实验计划审核任务" in sys_msg:
                self.plan_review_seen = True
                return {"role": "assistant", "content": json.dumps({"verdict": "PASS", "blocking_issues": []})}

            # 3) Independent final review
            if "终审评级与定性总结任务" in sys_msg:
                self.final_review_seen = True
                return {
                    "role": "assistant",
                    "content": json.dumps({
                        "verdict": "PASS",
                        "grade": "fully",
                        "summary": "Both p300_amp_uv and rt_diff_ms reproduced the predicted within-subject direction across all subjects.",
                    }),
                }

            # 4) Report writer
            if "placeholder" in sys_msg.lower() or "{{table:results}}" in user_text:
                md = (
                    "# 科研复现实验报告\n\n"
                    "**结论评级**：`{{audit:grade}}`\n\n"
                    "{{audit:summary}}\n\n"
                    "响应来源：`{{plan:response_source}}`。\n\n"
                    "终审范围：{{audit:scope}}\n\n"
                    "## 统计分辨率预检\n\n{{table:preflight}}\n\n"
                    "## 干净沙箱独立复跑结果\n\n{{table:results}}\n\n"
                    "主要指标：`C1_erp` / `p300_amp_uv` = {{metric:r1}}，`C1_erp` / `fz_amp_uv` = {{metric:r2}}，"
                    "`C2_beh` / `rt_diff_ms` = {{metric:r3}}。\n\n"
                    "正式数据文件：`{{results:file}}`。\n"
                )
                return {"role": "assistant", "content": json.dumps({"markdown": md}, ensure_ascii=False)}

            # 5) Coordinator tool loop
            if "propose_task_graph" in tool_names:
                step = self.coord_step
                self.coord_step += 1
                if step == 0:
                    return {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "coord_0",
                            "type": "function",
                            "function": {
                                "name": "propose_task_graph",
                                "arguments": json.dumps({
                                    "rationale": "Single terminal stage for joint EEG + behavioral verification.",
                                    "tasks": [{
                                        "id": "final_joint",
                                        "kind": "final_pipeline",
                                        "title": "Joint EEG and behavioral analysis",
                                        "depends_on": [],
                                        "owned_files": ["reproduce.sh", "analysis.py"],
                                        "produces": ["joint_summary"],
                                        "claims": ["C1_erp", "C2_beh"],
                                        "checks": ["trial_key_alignment_verified"],
                                    }],
                                }),
                            },
                        }],
                    }
                if step == 1:
                    return {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "coord_1",
                            "type": "function",
                            "function": {
                                "name": "dispatch_coder",
                                "arguments": json.dumps({
                                    "task_id": "final_joint",
                                    "brief": "Implement joint EEG P300 and behavioral RT within-subject analysis.",
                                }),
                            },
                        }],
                    }
                if step == 2:
                    return {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "coord_2",
                            "type": "function",
                            "function": {"name": "run_full_pipeline", "arguments": "{}"},
                        }],
                    }
                return {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "coord_3",
                        "type": "function",
                        "function": {
                            "name": "finish_execution",
                            "arguments": json.dumps({"summary": "Joint EEG + behavioral pipeline complete."}),
                        },
                    }],
                }

            # 6) Coding worker tool loop
            if "stage_write_file" in tool_names:
                wstep = self.worker_step
                self.worker_step += 1
                if wstep == 0:
                    return {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "w_0",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({
                                        "path": "reproduce.sh",
                                        "content": self.worker_files["reproduce.sh"],
                                    }),
                                },
                            },
                            {
                                "id": "w_1",
                                "type": "function",
                                "function": {
                                    "name": "stage_write_file",
                                    "arguments": json.dumps({
                                        "path": "analysis.py",
                                        "content": self.worker_files["analysis.py"],
                                    }),
                                },
                            },
                            {
                                "id": "w_2",
                                "type": "function",
                                "function": {"name": "stage_run_check", "arguments": "{}"},
                            },
                        ],
                    }
                return {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "w_3",
                        "type": "function",
                        "function": {"name": "submit_stage_patch", "arguments": "{}"},
                    }],
                }

            # 7) Initial ExperimentPlan v2 generation
            return {"role": "assistant", "content": json.dumps(self.plan_v2, ensure_ascii=False)}


class RealSandboxMultimodalEegBehavioralE2ETests(unittest.TestCase):
    def _resolve_bwrap_runtime(self) -> Path:
        if shutil.which("bwrap") is None:
            self.fail("bwrap is not available; the real sandbox did not run and this case is not passed")
        env_rt = os.environ.get("TEST_BWRAP_RUNTIME", "").strip()
        if env_rt:
            return Path(env_rt).expanduser().resolve()
        py = Path(sys.executable).resolve()
        return py.parent.parent if py.parent.name == "bin" else py

    def test_joint_eeg_behavioral_full_cli_chain_and_signal_sensitivity(self):
        runtime_root = self._resolve_bwrap_runtime()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            allow_root = base / "inputs_root"
            study_dir = allow_root / "study_joint"
            expected = _build_joint_eeg_behavioral_bundle(study_dir, deviant_eeg_boost_uv=3.5)
            paper = allow_root / "paper.md"
            paper.write_text(
                "# Joint EEG P300 and Behavioral Reaction Time Oddball Study\n"
                "Deviant trials increase Pz P300 amplitude and reaction time relative to standard trials.\n",
                encoding="utf-8",
            )

            plan_v2 = _joint_v2_plan()
            worker_files = _joint_worker_code_files()
            replay = _ReplayServer(plan_v2, worker_files)
            try:
                env = os.environ.copy()
                env.update({
                    "KIMI_BASE_URL": f"http://127.0.0.1:{replay.port}/v1",
                    "KIMI_API_KEY": "test-kimi-key",
                    "KIMI_MODEL": "kimi-k2.5",
                    "DEEPSEEK_BASE_URL": f"http://localhost:{replay.port}/v1",
                    "DEEPSEEK_API_KEY": "test-deepseek-key",
                    "DEEPSEEK_MODEL": "deepseek-reasoner",
                })

                # 1) Positive full production chain: formal CLI -> discover -> validate_plan(v2) ->
                #    independent plan review -> lock -> staged worker -> real bwrap check -> full -> clean_verify -> report!
                out_pos = base / "run_joint_pos"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "reproduce_agent.py"),
                        str(paper),
                        "--output", str(out_pos),
                        "--runtime", str(runtime_root),
                        "--backend", "bwrap",
                        "--allow-root", str(allow_root),
                        "--asset", f"study={study_dir}",
                        "--domain", "generic",
                        "--execution-mode", "staged",
                        "--seconds", "180",
                        "--tokens", "200000",
                        "--turns", "12",
                    ],
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                self.assertTrue(replay.plan_review_seen)
                self.assertTrue(replay.final_review_seen)

                # Verify catalog, v2 plan, 5-state binding, independent audit, clean_verify, and report.md
                cat_doc = json.loads((out_pos / "execution" / "capability_catalog.json").read_text(encoding="utf-8"))
                self.assertIn("eeg_meg", cat_doc["modalities"])
                self.assertIn("behavioral", cat_doc["modalities"])
                self.assertEqual(len(cat_doc["relations"]), 1)
                self.assertEqual(cat_doc["relations"][0]["keys"], ["subject_id", "trial_id"])

                bind_doc = json.loads((out_pos / "execution" / "plan_binding.json").read_text(encoding="utf-8"))
                self.assertEqual(bind_doc["plan_version"], 2)
                self.assertTrue(bind_doc["feasible"])
                self.assertGreaterEqual(bind_doc["state_counts"][CAPABILITY_AVAILABLE], 4)
                self.assertGreaterEqual(bind_doc["state_counts"][CAPABILITY_DERIVABLE], 1)

                locked_doc = json.loads((out_pos / "plan.locked.json").read_text(encoding="utf-8"))
                self.assertEqual(locked_doc["plan_version"], 2)
                self.assertEqual(locked_doc["experimental_units"]["inference"], "subject")

                audit_doc = json.loads((out_pos / "audit.json").read_text(encoding="utf-8"))
                self.assertEqual(audit_doc["verdict"], "PASS")
                self.assertIsNot(audit_doc.get("independent_model_review"), False)

                ver_doc = json.loads((out_pos / "verification.done.json").read_text(encoding="utf-8"))
                clean_dir = out_pos / ver_doc["directory"]
                with (clean_dir / "results.csv").open(encoding="utf-8", newline="") as fh:
                    rows_pos = {(r["claim_id"], r["metric"]): float(r["value"]) for r in csv.DictReader(fh)}
                self.assertAlmostEqual(
                    rows_pos[("C1_erp", "p300_amp_uv")], expected["expected_p300_amp_uv"], places=4
                )
                self.assertAlmostEqual(
                    rows_pos[("C2_beh", "rt_diff_ms")], expected["expected_rt_diff_ms"], places=4
                )

                decl_path = out_pos / ver_doc["declarative_checks_evidence_path"]
                decl_ev = json.loads(decl_path.read_text(encoding="utf-8"))
                self.assertTrue(decl_ev["coverage"]["closed"])
                self.assertTrue((out_pos / "completion.done.json").is_file())
                report_text = (out_pos / "report.md").read_text(encoding="utf-8")
                self.assertIn("# 科研复现实验报告", report_text)
                self.assertIn("p300_amp_uv", report_text)

                # 2) Signal-sensitivity test: mutate EEG deviant signal (+4.0 uV) -> results.csv metric shifts by +4.0 uV!
                study_mut = allow_root / "study_joint_mutated"
                expected_mut = _build_joint_eeg_behavioral_bundle(study_mut, deviant_eeg_boost_uv=7.5)
                replay_mut = _ReplayServer(plan_v2, worker_files)
                try:
                    env_mut = env.copy()
                    env_mut["KIMI_BASE_URL"] = f"http://127.0.0.1:{replay_mut.port}/v1"
                    env_mut["DEEPSEEK_BASE_URL"] = f"http://localhost:{replay_mut.port}/v1"
                    out_mut = base / "run_joint_mut"
                    proc_mut = subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "reproduce_agent.py"),
                            str(paper),
                            "--output", str(out_mut),
                            "--runtime", str(runtime_root),
                            "--backend", "bwrap",
                            "--allow-root", str(allow_root),
                            "--asset", f"study={study_mut}",
                            "--domain", "generic",
                            "--execution-mode", "staged",
                            "--seconds", "180",
                            "--tokens", "200000",
                            "--turns", "12",
                        ],
                        cwd=str(ROOT),
                        env=env_mut,
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    self.assertEqual(proc_mut.returncode, 0, proc_mut.stderr)
                    ver_mut = json.loads((out_mut / "verification.done.json").read_text(encoding="utf-8"))
                    with (out_mut / ver_mut["directory"] / "results.csv").open(encoding="utf-8", newline="") as fh:
                        rows_mut = {(r["claim_id"], r["metric"]): float(r["value"]) for r in csv.DictReader(fh)}
                    self.assertAlmostEqual(
                        rows_mut[("C1_erp", "p300_amp_uv")], expected_mut["expected_p300_amp_uv"], places=4
                    )
                    self.assertAlmostEqual(
                        rows_mut[("C1_erp", "p300_amp_uv")] - rows_pos[("C1_erp", "p300_amp_uv")],
                        4.0,
                        places=4,
                    )
                finally:
                    replay_mut.close()

                # 3) Negative CLI gate: missing condition column -> blocked as UNAVAILABLE before running sandbox!
                study_no_cond = allow_root / "study_no_cond"
                _build_joint_eeg_behavioral_bundle(study_no_cond, include_condition=False)
                out_neg_unavail = base / "run_neg_unavail"
                (out_neg_unavail / "candidate").mkdir(parents=True)
                for fn, content in worker_files.items():
                    (out_neg_unavail / "candidate" / fn).write_text(content, encoding="utf-8")
                plan_file = base / "plan_v2.json"
                plan_file.write_text(json.dumps(plan_v2), encoding="utf-8")
                proc_unavail = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "reproduce_agent.py"),
                        str(paper),
                        "--output", str(out_neg_unavail),
                        "--runtime", str(runtime_root),
                        "--backend", "bwrap",
                        "--allow-root", str(allow_root),
                        "--asset", f"study={study_no_cond}",
                        "--domain", "generic",
                        "--lock-and-check", str(plan_file),
                        "--seconds", "60",
                        "--tokens", "50000",
                    ],
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertNotEqual(proc_unavail.returncode, 0)
                self.assertIn("CAPABILITY_UNAVAILABLE", proc_unavail.stderr)
                self.assertFalse((out_neg_unavail / "plan.locked.json").exists())

                # 4) Negative CLI gate: unsupported .fif file -> blocked as UNSUPPORTED (engineering gap)!
                study_fif = allow_root / "study_fif"
                _build_joint_eeg_behavioral_bundle(study_fif, replace_epochs_with_unsupported_ext=".fif")
                plan_fif = copy.deepcopy(plan_v2)
                plan_fif["data_access"] = {"study": ["epochs.fif", "events.tsv"]}
                plan_fif["resources"][0]["path"] = "epochs.fif"
                plan_fif_file = base / "plan_fif.json"
                plan_fif_file.write_text(json.dumps(plan_fif), encoding="utf-8")
                out_neg_unsup = base / "run_neg_unsup"
                (out_neg_unsup / "candidate").mkdir(parents=True)
                for fn, content in worker_files.items():
                    (out_neg_unsup / "candidate" / fn).write_text(content, encoding="utf-8")
                proc_unsup = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "reproduce_agent.py"),
                        str(paper),
                        "--output", str(out_neg_unsup),
                        "--runtime", str(runtime_root),
                        "--backend", "bwrap",
                        "--allow-root", str(allow_root),
                        "--asset", f"study={study_fif}",
                        "--domain", "generic",
                        "--lock-and-check", str(plan_fif_file),
                        "--seconds", "60",
                        "--tokens", "50000",
                    ],
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertNotEqual(proc_unsup.returncode, 0)
                self.assertIn("ENGINEERING_CAPABILITY_GAP", proc_unsup.stderr)
                self.assertFalse((out_neg_unsup / "plan.locked.json").exists())
            finally:
                replay.close()


if __name__ == "__main__":
    unittest.main()
