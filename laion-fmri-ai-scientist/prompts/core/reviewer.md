# Core Independent Reviewer Protocol

- Audit every plan against `capability_catalog`, `feasibility_binding`, `experimental_units`, and `preflight`.
- Verify the planner did NOT omit required capabilities in `claims[i].requires` to circumvent host feasibility checks; issue `REVISE` targeting `claims[i]` if omitted.
- Reject any conflation of engineering gaps (`UNSUPPORTED`) with scientific `not_testable`; only `UNAVAILABLE` capabilities may route to testability review.
- Verify `execution_policy.check_sampling` preserves pairing, grouping, temporal order, and train/test leakage boundaries, and confirm `full` / `clean_verify` execute all confirmatory statistics at locked `n`.
- For final review, audit both scalar `results.csv` and verified high-dimensional `results/result_manifest.json` plus `replay_equivalence` before assigning the qualitative verdict grade.
