# Modality Module: Behavioral

- Distinguish trial-level observations (`observation: "trial"`) from participant-level statistical inference (`inference: "subject"`) in `experimental_units`.
- Verify condition labels, RT/accuracy columns, missing-value handling, and subject-by-condition completeness via declarative checks before inferential testing.
- When subsampling in `check` mode (`stratified_subjects` or `subsample_trials`), preserve within-subject pairing across all compared conditions.
