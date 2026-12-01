"""Unit tests for T02: automatic repo_contract.locked.json detection and literal slicing."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from repo_contract import (
    PROMPT_MANIFEST_FILENAME,
    REPO_CONTRACT_FILENAME,
    ROOT,
    atomic_json,
    compact_verbatim_json,
    detect_repo_contract,
    extract_slice,
    extract_slices,
    inspect_table_schema,
    lock_repo_contract,
    main as repo_contract_main,
    parse_spec_sections,
    read_json,
    sha256_file,
    sha256_text,
)


def _write_sample_bundle(bundle_dir: Path, *, rows: int = 400) -> tuple[list[str], list[str]]:
    """Create a realistic LAION-like asset bundle with low- and high-cardinality columns."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    large_file_hashes = {f"shard_{i:04d}.npz": f"{i:064x}" for i in range(60)}
    manifest = {
        "layout": "hardlink_bundle_v1",
        "protocol_default": "main",
        "rois": ["V1v", "FFA1", "EBA", "PPA"],
        "files": large_file_hashes,
    }
    atomic_json(bundle_dir / "bundle_manifest.json", manifest)

    stimuli_dir = bundle_dir / "stimuli"
    stimuli_dir.mkdir(parents=True, exist_ok=True)
    meta_csv = stimuli_dir / "task-images_metadata.csv"

    secret_images: list[str] = []
    secret_numeric_ids: list[str] = []
    with meta_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_name", "trial_uid", "dataset", "participant", "unique_or_shared", "n_reps"])
        for i in range(rows):
            ext = ".png" if i >= rows - 10 else ".jpg"
            img_name = f"secretimg_{i + 10000:05d}{ext}"
            uid_val = str(8800000 + i)
            secret_images.append(img_name)
            secret_numeric_ids.append(uid_val)
            dataset = "LAION" if i % 2 == 0 else "NSD"
            participant = "shared" if i < 20 else f"sub-0{(i % 3) + 1}"
            uniq = "shared" if i < 20 else "unique"
            if i == rows - 1:
                # Empty string at the very last row: catches head()-only truncation bugs.
                n_reps = ""
            elif i == rows - 2:
                n_reps = "1rep"
            elif i < 20:
                n_reps = "12rep"
            else:
                n_reps = "4rep"
            writer.writerow([img_name, uid_val, dataset, participant, uniq, n_reps])

    return secret_images, secret_numeric_ids


class RepoContractDetectorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_detects_real_primitives_and_spec_deterministically(self):
        contract = detect_repo_contract()
        primitives = contract["primitives"]
        self.assertEqual(primitives["source_sha256"], sha256_file(ROOT / "primitives.py"))
        self.assertEqual(primitives["constants"]["MAIN_ROIS"], ["V1v", "FFA1", "EBA", "PPA"])
        self.assertEqual(primitives["constants"]["FACE_ROIS"], ["OFA", "FFA1", "FFA2"])
        self.assertEqual(
            primitives["constants"]["INDIVIDUAL_SUBJECTS"],
            ["sub-01", "sub-03", "sub-05", "sub-06", "sub-07"],
        )
        # 20-entry checkpoint SHA256 map is summarized rather than dumped verbatim.
        self.assertEqual(primitives["constants"]["INDIVIDUAL_SHA256"]["_summary"], "dict")
        self.assertEqual(primitives["constants"]["INDIVIDUAL_SHA256"]["len"], 20)

        symbols = primitives["symbols"]
        load_meta = symbols["load_metadata"]
        self.assertEqual(load_meta["signature"], "load_metadata(path=None) -> dict")
        self.assertEqual(load_meta["return_type"], "dict")
        self.assertEqual(
            load_meta["return_keys"],
            ["path", "n", "image_name", "dataset", "participant", "unique_or_shared", "n_reps", "index"],
        )

        load_resp = symbols["load_responses"]
        self.assertEqual(load_resp["return_keys"], ["y", "image_id", "session", "run", "beta_index", "meta"])
        self.assertIn("normalization_pool", load_resp["meta_keys"])
        self.assertEqual(load_resp["guards"], ["load_responses"])

        paired = symbols["paired_inference"]
        self.assertIn("p_exact", paired["return_keys"])
        self.assertIn("p_tost", paired["return_keys"])
        self.assertEqual(paired["guards"], ["paired_t", "exact_sign_flip", "paired_tost"])

        scaler = symbols["TrainOnlyScaler"]
        self.assertEqual(scaler["kind"], "class")
        self.assertIn("fit", scaler["methods"])
        self.assertIn("transform", scaler["methods"])
        self.assertEqual(scaler["guards"], ["TrainOnlyScaler.fit"])

        spec_info = contract["spec"]
        self.assertEqual(spec_info["source_sha256"], sha256_file(ROOT / "prompts/laion_spec.md"))
        numbers = [s.get("number") for s in spec_info["sections"] if s.get("number")]
        self.assertEqual(numbers, ["1", "2", "3", "4"])

    def test_fenced_code_comments_are_not_parsed_as_markdown_headings(self):
        md = (
            "# Top Title\n\n"
            "## 1. Overview\n"
            "```python\n"
            "# Not a markdown heading\n"
            "## Also inside fence\n"
            "x = 1\n"
            "```\n\n"
            "## 2. Rules\n"
            "Body line.\n"
        )
        sections = parse_spec_sections(md)
        headings = [s["heading"] for s in sections]
        self.assertEqual(headings, ["Top Title", "1. Overview", "2. Rules"])
        self.assertEqual(sections[1]["start_line"], 3)
        self.assertEqual(sections[1]["end_line"], 8)

    def test_full_table_low_cardinality_exact_enum_and_high_cardinality_isolation(self):
        bundle = self.tmp / "laion_bundle"
        secret_images, secret_uids = _write_sample_bundle(bundle, rows=400)
        run_root = self.tmp / "run"

        contract, locked_path = lock_repo_contract(run_root, assets={"laion": bundle})
        self.assertEqual(locked_path, run_root / REPO_CONTRACT_FILENAME)
        self.assertTrue(locked_path.is_file())

        # Manifest scalar preserved verbatim; 60-entry file map summarized without raw keys.
        manifest_entry = contract["assets"]["laion"]["manifests"]["bundle_manifest.json"]
        self.assertEqual(manifest_entry["fields"]["layout"], "hardlink_bundle_v1")
        self.assertEqual(manifest_entry["fields"]["files"]["_summary"], "dict")
        self.assertEqual(manifest_entry["fields"]["files"]["len"], 60)

        table_entry = contract["assets"]["laion"]["tables"]["stimuli/task-images_metadata.csv"]
        self.assertEqual(table_entry["row_count"], 400)
        schema = table_entry["schema"]

        # Low-cardinality column catches tail anomalies (row 399 '1rep' and row 400 '').
        n_reps = schema["n_reps"]
        self.assertEqual(n_reps["cardinality"], "low")
        self.assertTrue(n_reps["has_empty_string"])
        self.assertEqual(n_reps["empty_count"], 1)
        self.assertEqual(n_reps["value_counts"], {"": 1, "12rep": 20, "1rep": 1, "4rep": 378})
        self.assertEqual(n_reps["pattern_counts"], {"<empty>": 1, "<int><alpha>": 399})

        # High-cardinality string and integer columns expose ONLY stats & structural patterns.
        img_col = schema["image_name"]
        self.assertEqual(img_col["cardinality"], "high")
        self.assertNotIn("value_counts", img_col)
        self.assertEqual(img_col["unique_count"], 400)
        self.assertEqual(
            img_col["pattern_counts"],
            {"<alpha>_<int>.jpg": 390, "<alpha>_<int>.png": 10},
        )

        uid_col = schema["trial_uid"]
        self.assertEqual(uid_col["cardinality"], "high")
        self.assertEqual(uid_col["inferred_type"], "int")
        self.assertNotIn("value_counts", uid_col)
        self.assertEqual(uid_col["pattern_counts"], {"<int>": 400})

        # Verify ZERO high-cardinality raw values appear anywhere in repo_contract.locked.json
        # or in any slice extracted from the table or columns.
        locked_raw_text = locked_path.read_text(encoding="utf-8")
        table_slice = extract_slice(run_root, "repo_contract", "table:task-images_metadata.csv")
        img_slice = extract_slice(run_root, "repo_contract", "column:task-images_metadata.csv:image_name")
        uid_slice = extract_slice(run_root, "repo_contract", "column:task-images_metadata.csv:trial_uid")

        combined_texts = "\n".join([
            locked_raw_text,
            table_slice["text"],
            img_slice["text"],
            uid_slice["text"],
            "shard_0000_check",
        ])
        for secret in (*secret_images, *secret_uids, "shard_0001.npz"):
            self.assertNotIn(secret, combined_texts)

    def test_lock_is_idempotent_and_rejects_drift_or_contaminated_assets(self):
        bundle = self.tmp / "laion_bundle"
        _write_sample_bundle(bundle, rows=50)
        run_root = self.tmp / "run"

        first, path1 = lock_repo_contract(run_root, assets={"laion": bundle})
        digest1 = sha256_file(path1)
        second, path2 = lock_repo_contract(run_root, assets={"laion": bundle})
        self.assertEqual(first, second)
        self.assertEqual(digest1, sha256_file(path2))

        # Mutate manifest after locking -> must reject drift.
        atomic_json(bundle / "bundle_manifest.json", {"layout": "changed_v2"})
        with self.assertRaisesRegex(ValueError, "disagrees"):
            lock_repo_contract(run_root, assets={"laion": bundle})

        # Forbidden directory segment inside asset -> rejected immediately.
        bad_asset = self.tmp / "contaminated_asset"
        (bad_asset / "paper_source_leak").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "forbidden|Forbidden"):
            detect_repo_contract(assets={"laion": bad_asset})

    def test_tsv_and_diverse_high_cardinality_formats_never_leak_values(self):
        tsv_path = self.tmp / "participants_and_captions.tsv"
        uuids = [f"550e8400-e29b-41d4-a716-{i:012d}" for i in range(60)]
        captions = [f"Secret visual scene caption number {i} in studio" for i in range(60)]
        unicode_ids = [f"机密被试标签_{i + 500}" for i in range(60)]
        with tsv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["uuid", "caption", "unicode_tag", "group"])
            for i in range(60):
                writer.writerow([uuids[i], captions[i], unicode_ids[i], "ctrl" if i % 2 else "exp"])

        info = inspect_table_schema(tsv_path)
        self.assertEqual(info["row_count"], 60)
        self.assertEqual(info["schema"]["group"]["cardinality"], "low")
        self.assertEqual(info["schema"]["group"]["value_counts"], {"ctrl": 30, "exp": 30})
        for col in ("uuid", "caption", "unicode_tag"):
            self.assertEqual(info["schema"][col]["cardinality"], "high")
            self.assertNotIn("value_counts", info["schema"][col])
        serialized = compact_verbatim_json(info)
        for token in (*uuids, *captions, *unicode_ids, "550e8400", "studio", "机密被试标签"):
            self.assertNotIn(token, serialized)


class OnDemandLiteralSlicerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.bundle = self.tmp / "laion_bundle"
        self.secret_images, self.secret_uids = _write_sample_bundle(self.bundle, rows=120)
        self.run_root = self.tmp / "run_dir"
        self.run_root.mkdir(parents=True)

        self.spec_file = self.tmp / "laion_spec.md"
        self.spec_file.write_text(
            "# Spec Title\n\n"
            "## 1. Boundary\nKeep locked rules.\n\n"
            "## 3. 读取方式（硬性）\nUse primitives.load_metadata() -> dict.\n",
            encoding="utf-8",
        )
        self.contract, _ = lock_repo_contract(
            self.run_root, spec_path=self.spec_file, assets={"laion": self.bundle}
        )

        self.plan = {
            "protocol": "main",
            "rois": ["V1v", "FFA1", "EBA", "PPA"],
            "claims": [
                {
                    "id": "C1_clip_vs_imagenet_encoding",
                    "source": "Results p.1416",
                    "prediction": "CLIP > ResNet50 in high-level ROIs",
                    "primary_metric": "mean_high_level_r2_clip_minus_resnet50",
                    "control_metrics": ["v1v_r2_diff"],
                }
            ],
            "checks": ["asset_inventory_and_feature_provenance", "outer_split_disjoint_paired"],
            "data_access": {"laion": [""]},
        }
        plan_path = self.run_root / "plan.locked.json"
        atomic_json(plan_path, self.plan)
        atomic_json(
            self.run_root / "audit.json",
            {"verdict": "PASS", "blocking_issues": [], "plan_sha256": sha256_file(plan_path)},
        )

        self.inputs = {
            "laion_vision": {"n_metadata": 120, "features": {"clip": [120, 1024]}},
            "laion_spec": sha256_file(self.spec_file),
        }
        atomic_json(self.run_root / "inputs.json", self.inputs)

        self.code_plan = {
            "modules": [
                {"id": "mod_metrics", "path": "compute_metrics.py", "exports": ["collect_tables"]}
            ],
            "tasks": [
                {"id": "T_load", "summary": "Load metadata and responses"}
            ],
        }
        atomic_json(self.run_root / "initial_code_plan.json", self.code_plan)

    def test_slices_verbatim_from_all_five_locked_sources_without_static_slice_files(self):
        code_plan_before = sha256_file(self.run_root / "initial_code_plan.json")

        # Seed an existing prompt_manifest.json to verify preservation of pre-existing fields.
        manifest_path = self.run_root / PROMPT_MANIFEST_FILENAME
        atomic_json(manifest_path, {
            "schema_version": 1,
            "session_tag": "existing-manifest-preserved",
            "input_file_sha256": {"inputs.json": sha256_file(self.run_root / "inputs.json")},
            "slices": [],
        })

        results = extract_slices(
            self.run_root,
            [
                ("repo_contract", "symbol:load_metadata"),
                ("repo_contract", "manifest:bundle_manifest.json"),
                ("repo_contract", "column:task-images_metadata.csv:n_reps"),
                ("repo_contract", "column:task-images_metadata.csv:image_name"),
                ("plan", "claim:C1_clip_vs_imagenet_encoding"),
                ("plan", "check:outer_split_disjoint_paired"),
                ("inputs", "/laion_vision"),
                ("initial_code_plan", "module:compute_metrics.py"),
                ("laion_spec", "section:3"),
            ],
            consumer="exec_task_1",
            spec_path=self.spec_file,
        )
        self.assertEqual(len(results), 9)

        # 1) Verbatim check: JSON slices equal exact compact serialization of the locked nodes.
        self.assertEqual(
            results[0]["text"],
            compact_verbatim_json(self.contract["primitives"]["symbols"]["load_metadata"]),
        )
        self.assertEqual(
            json.loads(results[1]["text"])["fields"]["layout"],
            "hardlink_bundle_v1",
        )
        self.assertEqual(
            json.loads(results[2]["text"])["value_counts"],
            {"": 1, "12rep": 20, "1rep": 1, "4rep": 98},
        )
        # High-cardinality column slice has zero raw image names.
        for secret in self.secret_images:
            self.assertNotIn(secret, results[3]["text"])

        self.assertEqual(results[4]["text"], compact_verbatim_json(self.plan["claims"][0]))
        self.assertEqual(results[5]["text"], '"outer_split_disjoint_paired"')
        self.assertEqual(results[6]["text"], compact_verbatim_json(self.inputs["laion_vision"]))
        self.assertEqual(results[7]["text"], compact_verbatim_json(self.code_plan["modules"][0]))
        self.assertEqual(
            results[8]["text"],
            "## 3. 读取方式（硬性）\nUse primitives.load_metadata() -> dict.",
        )

        # 2) Read-only initial_code_plan.json was not modified.
        self.assertEqual(sha256_file(self.run_root / "initial_code_plan.json"), code_plan_before)

        # 3) No static slice files or extra directories accumulated in run_root.
        all_files = sorted(p.relative_to(self.run_root).as_posix() for p in self.run_root.rglob("*"))
        self.assertEqual(
            all_files,
            sorted([
                REPO_CONTRACT_FILENAME,
                "plan.locked.json",
                "audit.json",
                "inputs.json",
                "initial_code_plan.json",
                PROMPT_MANIFEST_FILENAME,
            ]),
        )

        # 4) prompt_manifest.json preserved existing fields and recorded provenance without text bloat.
        manifest = read_json(manifest_path)
        self.assertEqual(manifest["session_tag"], "existing-manifest-preserved")
        self.assertEqual(len(manifest["slices"]), 9)
        for rec, item in zip(manifest["slices"], results):
            self.assertNotIn("text", rec)
            self.assertEqual(rec["slice_sha256"], sha256_text(item["text"]))
            self.assertEqual(rec["consumer"], "exec_task_1")

    def test_detects_tampered_spec_or_locked_file_across_slice_calls(self):
        extract_slice(
            self.run_root, "plan", "/rois", consumer="step_a", spec_path=self.spec_file
        )
        # Tamper with plan.locked.json without updating audit.json -> blocked.
        tampered = dict(self.plan, rois=["V1v"])
        atomic_json(self.run_root / "plan.locked.json", tampered)
        with self.assertRaisesRegex(ValueError, "audit.json|changed"):
            extract_slice(
                self.run_root, "plan", "/rois", consumer="step_b", spec_path=self.spec_file
            )

        # Restore plan, then tamper with laion_spec.md -> blocked by locked spec SHA256.
        atomic_json(self.run_root / "plan.locked.json", self.plan)
        self.spec_file.write_text("# Tampered spec\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "laion_spec.md SHA256 disagrees"):
            extract_slice(
                self.run_root, "laion_spec", "lines:1-1", consumer="step_c", spec_path=self.spec_file
            )

    def test_rejects_unknown_sources_missing_selectors_and_ambiguous_tables(self):
        with self.assertRaisesRegex(ValueError, "Unsupported slice source"):
            extract_slice(self.run_root, "arbitrary.json", "/a")
        with self.assertRaises(KeyError):
            extract_slice(self.run_root, "repo_contract", "symbol:nonexistent_fn")
        with self.assertRaises(KeyError):
            extract_slice(self.run_root, "plan", "claim:missing_claim")

        # Ambiguous table basename across two assets must raise ValueError unless qualified by asset.
        other_bundle = self.tmp / "aux_bundle"
        _write_sample_bundle(other_bundle, rows=10)
        dual_root = self.tmp / "dual_run"
        lock_repo_contract(dual_root, assets={"laion": self.bundle, "aux": other_bundle})
        with self.assertRaisesRegex(ValueError, "Ambiguous tables selector"):
            extract_slice(dual_root, "repo_contract", "table:task-images_metadata.csv")
        qualified = extract_slice(dual_root, "repo_contract", "table:laion/stimuli/task-images_metadata.csv")
        self.assertEqual(json.loads(qualified["text"])["row_count"], 120)

    def test_inspect_table_schema_rejects_oversized_or_ragged_csv(self):
        ragged = self.tmp / "ragged.csv"
        ragged.write_text("a,b\n1,2,3\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ragged row"):
            inspect_table_schema(ragged)

        with self.assertRaisesRegex(ValueError, "exceeds max_table_bytes"):
            inspect_table_schema(
                self.bundle / "stimuli/task-images_metadata.csv", max_table_bytes=32
            )

    def test_plan_data_access_scopes_asset_detection(self):
        scoped_asset = self.tmp / "scoped_asset"
        (scoped_asset / "used").mkdir(parents=True)
        (scoped_asset / "used" / "allowed.csv").write_text("k,v\na,1\n", encoding="utf-8")
        (scoped_asset / "unused").mkdir(parents=True)
        (scoped_asset / "unused" / "hidden.csv").write_text("k,v\nsecret_val,999\n", encoding="utf-8")
        extra_asset = self.tmp / "extra_asset"
        extra_asset.mkdir()
        (extra_asset / "extra_secret.csv").write_text("k,v\nnever_mount,1\n", encoding="utf-8")
        brain_asset = self.tmp / "brain_asset"
        brain_asset.mkdir()
        (brain_asset / "ckpt.pt").write_bytes(b"pt")

        scoped_run = self.tmp / "scoped_run"
        scoped_run.mkdir()
        atomic_json(scoped_run / "plan.locked.json", {
            "response_source": "measured",
            "data_access": {"data": ["used"], "extra": [], "brain": [""]},
        })
        contract, locked_file = lock_repo_contract(
            scoped_run,
            assets={"data": scoped_asset, "extra": extra_asset, "brain": brain_asset},
        )
        self.assertEqual(list(contract["assets"]), ["data"])
        self.assertEqual(list(contract["assets"]["data"]["tables"]), ["used/allowed.csv"])
        raw = locked_file.read_text(encoding="utf-8")
        self.assertNotIn("secret_val", raw)
        self.assertNotIn("never_mount", raw)

    def test_cli_detect_and_slice_roundtrip(self):
        import io
        from contextlib import redirect_stdout

        cli_run = self.tmp / "cli_run"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = repo_contract_main([
                "detect",
                "--run-root", str(cli_run),
                "--asset", f"laion={self.bundle}",
                "--spec", str(self.spec_file),
            ])
        self.assertEqual(rc, 0)
        self.assertTrue((cli_run / REPO_CONTRACT_FILENAME).is_file())

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = repo_contract_main([
                "slice",
                "--run-root", str(cli_run),
                "--consumer", "cli_test",
                "--spec", str(self.spec_file),
                "repo_contract::symbol:load_metadata",
                "laion_spec::section:3",
            ])
        self.assertEqual(rc2, 0)
        out = json.loads(buf2.getvalue())
        self.assertEqual(len(out), 2)
        manifest = read_json(cli_run / PROMPT_MANIFEST_FILENAME)
        self.assertEqual(len(manifest["slices"]), 2)
        self.assertEqual(manifest["slices"][0]["consumer"], "cli_test")


if __name__ == "__main__":
    unittest.main()
