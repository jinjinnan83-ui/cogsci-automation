# Modality Module: fMRI

- Declare spatial units (ROIs, parcels, or voxels) in `observations[*].extensions` and match inference units (`subject`, `stimulus`, `session`) to `experimental_units`.
- Prevent leakage across runs, sessions, and repeated stimulus presentations; fit all scalers, PCA transforms, and hyperparameters strictly inside training folds.
- Document spatial aggregation granularity and noise-ceiling units explicitly when interpreting encoding or representational metrics.
