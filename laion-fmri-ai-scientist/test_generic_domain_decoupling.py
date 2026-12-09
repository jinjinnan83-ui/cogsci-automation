"""Generic-domain decoupling tests: input loaders, domain detection, plan/guard validation, report terms."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from primitives import (
    load_input_array,
    load_input_json,
    load_input_npy,
    load_input_npz,
    load_input_table,
    sha256_file,
)
from report_writer import render_deterministic_report
import reproduce_agent as ra


def _plan(**over):
    base = {
        "claims": [{"id": "c1", "source": "s", "prediction": "p", "primary_metric": "m1"}],
        "rois": [], "conditions": [], "preprocessing_chain": [],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "data_access": {}, "statistics": [], "checks": [],
    }
    base.update(over)
    return base


class GenericInputLoaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.inputs = self.root / "inputs"
        (self.inputs / "eeg").mkdir(parents=True)
        (self.inputs / "nsd_like").mkdir()
        np.savez(self.inputs / "eeg" / "epochs.npz", X=np.zeros((2, 3, 4)), t=np.arange(4))
        np.save(self.inputs / "eeg" / "w.npy", np.ones(3))
        (self.inputs / "eeg" / "trials.csv").write_text("subject,rt\ns1,400\ns2,420\n", encoding="utf-8")
        (self.inputs / "eeg" / "meta.json").write_text(json.dumps({"fs": 250}), encoding="utf-8")
        (self.inputs / "eeg" / "secret.npz").write_bytes(b"x")
        (self.inputs / "nsd_like" / "a.json").write_text("{}", encoding="utf-8")
        self.plan = self.root / "plan.json"
        self.plan.write_text(json.dumps({"data_access": {
            "eeg": ["epochs.npz", "w.npy", "trials.csv", "meta.json"], "nsd_like": [""],
        }}), encoding="utf-8")
        self.out = self.root / "out"
        self.out.mkdir()
        self._old = {k: os.environ.get(k) for k in ("LAION_GUARDS_PATH",)}
        os.environ["LAION_GUARDS_PATH"] = str(self.out / "guards.json")

    def tearDown(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def kw(self):
        return {"inputs_root": self.inputs, "plan_path": self.plan}

    def test_authorized_reads_record_guards(self):
        arrays = load_input_npz("eeg", "epochs.npz", **self.kw())
        self.assertEqual(arrays["X"].shape, (2, 3, 4))
        self.assertEqual(load_input_npy("eeg", "w.npy", **self.kw()).shape, (3,))
        tab = load_input_table("eeg", "trials.csv", **self.kw())
        self.assertEqual(tab["n_rows"], 2)
        self.assertEqual(load_input_json("eeg", "meta.json", **self.kw())["fs"], 250)
        self.assertEqual(load_input_json("nsd_like", "a.json", **self.kw()), {})
        guards = json.loads((self.out / "guards.json").read_text(encoding="utf-8"))
        self.assertIn("load_input_npz", guards["called"])
        reads = {item["path"]: item for item in guards["input_reads"]}
        self.assertEqual(reads["epochs.npz"]["sha256"], sha256_file(self.inputs / "eeg" / "epochs.npz"))
        self.assertEqual(reads["epochs.npz"]["read_mode"], "full")
        self.assertEqual(reads["epochs.npz"]["schema"]["shapes"]["X"], [2, 3, 4])
        self.assertEqual(reads["trials.csv"]["schema"]["columns"], ["subject", "rt"])
        self.assertEqual(load_input_array("eeg", "epochs.npz", key="X", **self.kw()).shape, (2, 3, 4))
        with self.assertRaises(ValueError):
            load_input_table("eeg", "trials.csv", required_columns=["missing"], **self.kw())

    def test_fail_closed(self):
        with self.assertRaises(PermissionError):
            load_input_npz("eeg", "secret.npz", **self.kw())  # not in data_access
        with self.assertRaises(ValueError):
            load_input_npz("eeg", "../eeg/epochs.npz", **self.kw())
        with self.assertRaises(ValueError):
            load_input_npz("eeg", "/etc/passwd", **self.kw())
        os.symlink(self.inputs / "eeg" / "epochs.npz", self.inputs / "eeg" / "link.npz")
        self.plan.write_text(json.dumps({"data_access": {"eeg": [""]}}), encoding="utf-8")
        with self.assertRaises(PermissionError):
            load_input_npz("eeg", "link.npz", **self.kw())
        with self.assertRaises(KeyError):
            load_input_npz("eeg", "epochs.npz", keys=["nope"], **self.kw())

    def test_static_guard_accepts_loader_script(self):
        code = self.root / "code"
        code.mkdir()
        (code / "run.py").write_text(
            "import primitives\nx = primitives.load_input_npz('eeg', 'epochs.npz')\n", encoding="utf-8")
        ra.check_no_raw_data_io(code)
        (code / "bad.py").write_text("import numpy as np\nnp.load('x.npz')\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "load_input"):
            ra.check_no_raw_data_io(code)


class DomainDetectionTests(unittest.TestCase):
    def test_detection(self):
        with tempfile.TemporaryDirectory() as d:
            eeg = Path(d) / "eeg"
            eeg.mkdir()
            self.assertEqual(ra._detect_run_domain("auto", [f"eeg={eeg}"]), "generic")
            self.assertEqual(ra._detect_run_domain("auto", []), "laion_fmri")
            self.assertEqual(ra._detect_run_domain("auto", [f"laion={eeg}"]), "laion_fmri")
            (eeg / "stimuli").mkdir()
            (eeg / "stimuli" / "task-images_metadata.csv").write_text("a\n", encoding="utf-8")
            self.assertEqual(ra._detect_run_domain("auto", [f"data={eeg}"]), "laion_fmri")
            self.assertEqual(ra._detect_run_domain("generic", [f"laion={eeg}"]), "generic")
            with self.assertRaises(ValueError):
                ra._detect_run_domain("bogus", [])

    def test_generic_prompts_are_laion_free(self):
        for name in ("generic_neuro_spec.md", "generic_checklist.md"):
            text = (ra.ROOT / "prompts" / name).read_text(encoding="utf-8")
            for token in ("LAION", "25,052", "unique_or_shared", "normalization_pool"):
                self.assertNotIn(token, text, f"{name} leaks {token}")
        _, final = ra.split_checklist((ra.ROOT / "prompts" / "generic_checklist.md").read_text(encoding="utf-8"))
        self.assertIn("终审", final)


class PlanAndGuardTests(unittest.TestCase):
    def test_generic_plan_passes_and_laion_still_strict(self):
        ra.validate_plan(_plan(domain="generic", response_source="measured", protocol="oddball",
                               rois=["Fz", "Cz"]))
        ra.validate_plan(_plan(domain="generic", response_source="measured", rois=[]))
        with self.assertRaises(ValueError):
            ra.validate_plan(_plan(response_source="measured", protocol="main", rois=["OFA"]))
        with self.assertRaises(ValueError):
            ra.validate_plan(_plan(domain="generic", declarative_checks=[{"id": "x", "rule": "nope"}]))

    def test_verify_guards_generic_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            g = Path(d) / "guards.json"
            g.write_text(json.dumps({"called": ["load_input_npz"], "protocols_used": [], "events": {}}),
                         encoding="utf-8")
            plan = _plan(domain="generic", response_source="measured", protocol="oddball", rois=["Fz"])
            ra.verify_guards(g, plan, full=False)
            laion = _plan(response_source="measured", protocol="main", rois=["FFA1"])
            with self.assertRaises(ValueError):
                ra.verify_guards(g, laion, full=False)

    def test_feasibility_general_checks(self):
        gen = _plan(domain="generic", response_source="model", protocol="x", rois=[], data_access={"eeg": [""]})
        issues = ra.validate_plan_evidence_feasibility(gen, assets={"eeg": Path("/tmp")})
        self.assertTrue(any("brain" in i["problem"] for i in issues))
        gen2 = _plan(domain="generic", response_source="measured", data_access={"eeg": []})
        issues2 = ra.validate_plan_evidence_feasibility(gen2, assets={"eeg": Path("/tmp")})
        self.assertTrue(any(i["paths"] == ["plan.data_access"] for i in issues2))
        bad = _plan(domain="generic", declarative_checks=[{"id": "x", "rule": "nope"}])
        self.assertTrue(any(i["code"] == "INVALID_DECLARATIVE_SPEC"
                            for i in ra.validate_plan_evidence_feasibility(bad, assets={})))


class ReportTermTests(unittest.TestCase):
    def test_title_and_stat_terms(self):
        generic = render_deterministic_report(
            plan={"domain": "generic"}, preflight={}, rows=[], figures=[], out_name="o",
            grade="unclear", summary="s", audit_scope="a")
        self.assertTrue(generic.startswith("# 科研复现实验报告"))
        laion = render_deterministic_report(
            plan={}, preflight={}, rows=[], figures=[], out_name="o",
            grade="unclear", summary="s", audit_scope="a")
        self.assertTrue(laion.startswith("# LAION 复现实验报告"))
        from report_writer import _ENGLISH_NUM_WORD_RE, _HARMLESS_STAT_TERMS_RE
        ok = _HARMLESS_STAT_TERMS_RE.sub(" ", "A two-way ANOVA with a two-tailed test")
        self.assertIsNone(_ENGLISH_NUM_WORD_RE.search(ok))
        bad = _HARMLESS_STAT_TERMS_RE.sub(" ", "There were two subjects and fifty percent")
        self.assertIsNotNone(_ENGLISH_NUM_WORD_RE.search(bad))


if __name__ == "__main__":
    unittest.main()
