# Modality Module: EEG / MEG

- Verify sensor/channel labels, time axis coordinates, and sampling rate from inspected arrays or verified sidecar manifests; never assume physical units or time units from filenames.
- Align epochs to behavioral or stimulus event tables strictly using verified join keys (`subject_id`, `trial_id`, etc.) and record an explicit alignment check.
- When subsampling in `check` mode, preserve condition balance and trial-event pairing before computing ERP waveforms or time-resolved metrics.
