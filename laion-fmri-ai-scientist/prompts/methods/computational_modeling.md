# Method Module: Computational Cognitive Modeling

- Declare parameter spaces, bounds, and deterministic seeds explicitly in `observations`/`analyses` extensions and `plan.seeds`.
- Separate parameter recovery / simulation validation from empirical model fitting, and verify convergence diagnostics and finite log-likelihoods/estimates.
- Under `execution_policy.check_sampling` (`strategy: "subsample_iterations"` or `"subsample_grid"`), reduce simulation draws or optimizer iterations in `check` mode while preserving full convergence and exact confirmatory tests in `full` and `clean_verify`.
- Persist fitted/recovered parameter tables via `primitives.save_structured_result("model_parameters", ..., kind="parameters", axes=[...], unit="parameter_value", equivalence_rule={"method": "allclose", "atol": 1e-5, "rtol": 1e-4})`.
