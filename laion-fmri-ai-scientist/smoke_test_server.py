"""One-command server smoke test for bwrap + GPU + clean LAION bundle + data/protocol guards."""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import reproduce_agent as ra
from primitives import INDIVIDUAL_SUBJECTS


SCRIPT = """#!/usr/bin/env bash
set -euo pipefail
mode="$1"
python - "$mode" << 'EOF'
import os, socket, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import primitives

mode = sys.argv[1]
assert torch.cuda.is_available(), "CUDA not available inside bwrap!"
x = torch.ones((64, 64), device="cuda:0") @ torch.ones((64, 64), device="cuda:0")
assert float(x[0, 0].item()) == 64.0

assert all(d.name != "projects" for u in Path("/nfs/t1/userhome").iterdir() for d in u.iterdir()), "Host projects dir leaked!"
assert "KIMI_API_KEY" not in os.environ, "Host API key leaked!"

try:
    socket.create_connection(("1.1.1.1", 443), timeout=1.0)
    raise AssertionError("Network was NOT blocked!")
except OSError:
    pass

# Full LAION data-layer verification inside offline bwrap (only laion_bundle mounted by default!)
desc = primitives.describe()
assert "other" not in desc["roles"], f"Unexpected other bucket: {desc}"
full_paths = [f["path"] for f in primitives.describe(full=True)["files"]]
assert not any("face_roi_responses_smoke" in p for p in full_paths), "Smoke dir still in laion_bundle!"
align = primitives.verify_alignment()
assert align["ok"] is True, f"Alignment failed: {align}"

resp = primitives.load_responses("sub-01", "FFA1", protocol="main")
assert resp["y"].shape == (31856,)
sample_ids = resp["image_id"][:3]
feat_r50 = primitives.load_features("resnet50", sample_ids)
feat_clip = primitives.load_features("clip", sample_ids)
feat_dinov2 = primitives.load_features("dinov2", sample_ids)
assert feat_r50.shape == (3, 2048) and feat_r50.dtype == np.float32
assert feat_clip.shape == feat_dinov2.shape == (3, 1024)
assert feat_clip.dtype == feat_dinov2.dtype == np.float32
stim = primitives.load_stimuli(sample_ids[:2])
assert stim.shape == (2, 227, 227, 3) and stim.dtype == np.uint8
nc_vox = primitives.load_nc_values("sub-01", "V1v", protocol="main")
assert (nc_vox["nc_support"] >= nc_vox["nc_threshold"]).all()
nc_roi = primitives.load_noise_ceiling("FFA1")
assert type(nc_roi["rows"][0]["across_subject_nc_mean"]) is float

primitives.save_shard("smoke_cache", sample=feat_r50)
assert np.allclose(primitives.load_shard("smoke_cache")["sample"], feat_r50)
primitives.record_analysis_check("feature_alignment", align["ok"])

brain_rows = ""
if Path("/inputs/brain").is_dir():
    ids = primitives.load_metadata()["image_name"][:2]
    predictions = primitives.predict_roi(primitives.load_stimuli(ids), "FFA1")
    brain_rows = "".join(f"c1,brain_ffa1_{i},{value:.9g}\\n" for i, value in enumerate(predictions))

if mode == "check":
    Path("/out/smoke.csv").write_text(f"claim_id,metric,value\\nc1,cuda_devs,{torch.cuda.device_count()}\\n")
else:
    mat = np.arange(15, dtype=float).reshape(5, 3)
    res = primitives.structured_permutation(mat, mat * 0.9 + 0.1, scheme="within_subject_roi_permutation")
    Path("/out/results.csv").write_text(f"claim_id,metric,value\\nc1,pooled_r,{res['effect']:.4f}\\n" + brain_rows)
    Path("/out/figures").mkdir(exist_ok=True)
    plt.figure(figsize=(3, 2))
    plt.plot([1, 2, 3], [0.2, 0.5, 0.8])
    plt.title("Smoke Check")
    plt.savefig("/out/figures/smoke.png")
print(f"SANDBOX_SMOKE_SUCCESS mode={mode} gpus={torch.cuda.device_count()} n_files={desc['n_files']}")
EOF
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brain", type=Path, help="Clean 20-checkpoint LAION Individual bundle")
    parser.add_argument("--reference-preds", type=Path, help="Original pred_*.npy directory for host-only parity check")
    options = parser.parse_args()
    if options.reference_preds and not options.brain:
        parser.error("--reference-preds requires --brain")
    work = Path(tempfile.mkdtemp(prefix="laion_bwrap_smoke_"))
    try:
        paper_dir = work / "paper_in"
        paper_dir.mkdir()
        paper = paper_dir / "smoke_paper.md"
        paper.write_text("# Smoke Test Paper\n", encoding="utf-8")
        out_dir = work / "run_out"
        dirty_data = Path.home() / "projects/revision/data"
        dirty_results = Path.home() / "projects/revision/results"

        os.environ.setdefault("KIMI_BASE_URL", "https://api.moonshot.cn/v1")
        os.environ.setdefault("KIMI_API_KEY", "sk-dummy-host-secret-never-leak")
        os.environ.setdefault("KIMI_MODEL", "kimi-k3.1-pro")
        os.environ.setdefault("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        os.environ.setdefault("DEEPSEEK_API_KEY", "sk-dummy-ds-secret")
        os.environ.setdefault("DEEPSEEK_MODEL", "deepseek-reasoner")

        # Prove dirty_data and results/ are blocked at mount time
        for idx, forbidden_asset in enumerate((dirty_data, dirty_results)):
            try:
                ra.Reproduction(SimpleNamespace(
                    paper=paper, output=work / f"dirty_out_{idx}", runtime=str(Path.home() / "pytorch"),
                    backend="bwrap", allow_root=[paper_dir, Path.home() / "projects/revision"],
                    asset=[f"bad={forbidden_asset}"], figure=[], seconds=60, tokens=10000, turns=2, gpu=False,
                ))
                raise AssertionError(f"Contaminated path {forbidden_asset} was NOT blocked!")
            except ValueError:
                pass

        # Default run mounts ONLY laion_bundle (zero paper-specific weights mounted by default)
        args = SimpleNamespace(
            paper=paper, output=out_dir, runtime=str(Path.home() / "pytorch"),
            backend="bwrap", allow_root=[paper_dir],
            asset=[], figure=[],
            seconds=120, tokens=50000, turns=4, gpu=True,
        )
        if options.brain:
            brain = options.brain.resolve()
            args.allow_root.append(brain)
            args.asset.append(f"brain={brain}")
        run = ra.Reproduction(args)
        assert run.laion_asset == "laion", "Expected the default full LAION bundle"
        assert run.laion_vision["n_metadata"] == 25052
        plan = {
            "protocol": "main",
            "claims": [{"id": "c1", "source": "Smoke", "prediction": "ROI check", "primary_metric": "pooled_r", "control_metrics": []}],
            "rois": ["V1v", "FFA1", "EBA"],
            "conditions": ["main"], "checks": ["feature_alignment"], "require_figures": True,
            "preprocessing_chain": ["session_z"],
            "paper_code_conflicts": [], "undisclosed_assumptions": [],
            "statistics": [{"test": "within_subject_roi_permutation", "n": 5, "n_roi": 3}],
            "seeds": {"split": 0, "subset": 1, "init": 2, "perm": 3},
            "data_access": {name: ([""] if name == "laion" or options.brain else []) for name in run.assets},
        }
        if options.brain:
            plan["response_source"] = "both"
            plan["rois"] = ["FFA1"]
            plan["statistics"] = [{"test": "estimate", "n": 5}]
            plan["claims"][0]["control_metrics"] = ["brain_ffa1_0", "brain_ffa1_1"]
        ra.atomic_json(out_dir / "plan.locked.json", plan)
        run.dispatch("write_file", {"path": "reproduce.sh", "content": SCRIPT}, plan)
        r_check = run.dispatch("run_check", {}, plan)
        assert r_check["exit_code"] == 0, r_check
        r_full = run.dispatch("run_experiment", {}, plan)
        assert r_full["exit_code"] == 0, r_full
        assert (out_dir / "execution.done.json").is_file()
        if options.reference_preds:
            rows = ra.load_results(run.last_out_dir / "results.csv", plan)
            actual = {row["metric"]: float(row["value"]) for row in rows}
            cached = np.stack([
                np.load(options.reference_preds / f"pred_{subject}_FFA1.npy", allow_pickle=False)[:2]
                for subject in INDIVIDUAL_SUBJECTS
            ])
            np.testing.assert_allclose(
                [actual[f"brain_ffa1_{i}"] for i in range(2)], cached.mean(axis=0), rtol=1e-4, atol=1e-5,
            )
            print("LAION_INDIVIDUAL_FFA1_PARITY_PASSED!")
        print("ALL_SERVER_BWRAP_CHECKS_PASSED!")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
