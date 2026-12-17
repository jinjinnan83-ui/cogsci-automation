# Method Module: Representational Similarity Analysis (RSA)

- Construct neural and model Representational Dissimilarity Matrices (RDMs) on aligned stimulus indices, verifying symmetry, zero diagonal, and exact stimulus-order correspondence before correlating upper triangles (`triu(k=1)`).
- Under `execution_policy.check_sampling` (`strategy: "subsample_stimuli"`), subsample the exact same stimulus subset across neural patterns and model RDMs to preserve matrix correspondence; defer full-`n` confirmatory statistics only in `check` mode.
- Persist primary RDM tensors via `primitives.save_structured_result("rsa_matrix", ..., kind="matrix", axes=[...], unit="dissimilarity", equivalence_rule={"method": "allclose", "atol": 1e-6, "rtol": 1e-5})`.
