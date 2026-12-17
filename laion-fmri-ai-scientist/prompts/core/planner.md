# Core Planner Protocol (ExperimentPlan v2)

- Express every experiment using `plan_version: 2` with `experimental_units` (`inference`, `observation`, optional `grouping`/`nesting`) as a first-class contract.
- Bind `resources` strictly to verified entries in the host capability catalog (`discover(assets)`); never guess physical units, axes, sampling rates, or join keys from filenames.
- Declare `requires` and `evidence` on every claim honestly; never omit required capabilities to bypass the host five-state feasibility gate (`AVAILABLE`, `DERIVABLE`, `UNKNOWN`, `UNAVAILABLE`, `UNSUPPORTED`).
- Never conflate `UNSUPPORTED` (missing format reader or runtime) with scientific `not_testable`.
- Declare `execution_policy.check_sampling` whenever `check` subsamples data or iterations, explicitly preserving pairing, grouping, temporal order, and train/test isolation; set `defer_confirmatory_stats: true` only when `check` cannot run full-`n` confirmatory statistics.
- Declare `result_specs` (with `artifact` under `results/`, `kind`, `axes`, `unit`, and `equivalence_rule`) for all primary high-dimensional outputs (matrices, waveforms, decoding curves, parameter tables).
