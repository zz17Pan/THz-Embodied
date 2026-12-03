# Reusing configurations and observations

Read observations using the frame and arrival times saved in the archive. For exact replay, use the package build recorded in the manifest. To pair random draws across runs, set the same `realization_id` and seed in both recipes. For a recipe that used its physical parent as the random key, use that `parent_id` as the explicit realization ID. Keep the aperture, channel, sensor clocks, pilot power and sampling grid fixed when comparing observations. Match events by modality and source index.

A complete JSON recipe keeps its specified per-tone data and pilot powers. `journal_config(tones=M)` divides the full-band data budget over M tones and recalibrates pilot power. For a user-supplied configuration, specify a pilot SNR to recalibrate it. A partial recipe inherits the defaults from `twc-base.json`.

For a complete task, the motion determines the frame count. The motion and receiver mount determine the automatic parent ID. Use `auto` to request one. Generated IDs start with `motion-` followed by 64 hexadecimal characters. Other nonempty labels identify user-defined groups.
