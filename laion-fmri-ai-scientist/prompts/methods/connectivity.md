# Method Module: Functional Connectivity

- Align regional/node time series with verified node/network metadata (`nodes.tsv` / `nodes.csv`), checking matrix symmetry and finite Fisher-z or Pearson correlation entries.
- Under `execution_policy.check_sampling` (`strategy: "subsample_nodes"` or `"subsample_subjects"`), preserve symmetric node ordering and within/between-network pairing; defer full-`n` confirmatory statistics only in `check` mode.
- Persist connectivity matrices via `primitives.save_structured_result("connectivity_matrix", ..., kind="matrix", axes=[...], unit="correlation", equivalence_rule={"method": "max_abs_diff", "atol": 1e-6})`.
