# Core Sandbox Worker Protocol

- Read authorized inputs exclusively through `/support/primitives.py` (`load_input_array`, `load_input_npz`, `load_input_npy`, `load_input_h5`, `load_input_table`, `load_input_json`); never call raw `np.load`, `h5py`, or `pickle`.
- Exchange inter-stage outputs strictly via read-only `/stages/<dep_id>/` and `primitives.save_stage_artifact` / `load_stage_artifact`.
- In `check` mode, follow locked `plan.execution_policy.check_sampling` faithfully. When `defer_confirmatory_stats` is true and smoke subsampling prevents exact full-`n` inference, call `primitives.record_deferred_statistic(...)` in `check` mode while keeping the real statistical primitive call executed in `full` and `clean_verify` modes.
- Save high-dimensional primary outputs (RSA matrices, connectivity matrices, ERP waveforms, decoding curves, model parameters) via `primitives.save_structured_result(...)` so `/out/results/result_manifest.json` records verified shapes, axes, units, uncertainty, SHA256 hashes, and numerical equivalence rules.
