# Dataset Adapter Module: LAION-fMRI

- Only activate when the LAION-fMRI dataset bundle (`laion` / `laion_main` / `fmri_laion`) is explicitly mounted.
- Use `primitives.load_metadata()`, `primitives.load_responses(subject, roi, protocol=...)`, `primitives.load_noise_ceiling(roi=...)`, and `primitives.load_nc_values(...)` with their verified return schemas.
- Respect LAION ROI sets (`main`: `V1v, FFA1, EBA, PPA`; `face`: `OFA, FFA1, FFA2`) and `brain` encoder bundle requirements when `response_source` uses `model` or `both`.
