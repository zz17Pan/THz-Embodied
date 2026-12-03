# Fields and units

Q is frame count, M is the tone count, K is subarray count, J is Rx count, I is Tx count per subarray, and L = ceil(M/K). Arrays use subarray-major, z-row-major, x-fast indexing. Floats are float64 and channels, weights and pilots are complex128.

| Frame callback field | Shape and meaning |
|---|---|
| episode_id, frame, time_s | Physical recipe identifier, zero-based frame, frame-clock seconds |
| pilot_raw_y, pilot_mask, pilot_indices | [K,L] complex noisy samples, bool validity and int64 tone IDs; padding is 0, false and −1 |
| frequencies_hz | [M] absolute frequencies, centred about fc; even M need not sample fc |
| tx_weights, rx_weights | [K,I], [J] executed local beam weights, applied as wᴴ H f |
| pilot_power_w, pilot_noise_variance | Per-active-tone radiated W and complex antenna-noise variance W; unit-norm combining preserves variance |
| event_frame, event_sample_id, event_modality | [E] current frame number, source identity and modality ID for each new valid delivery |
| event_source_s, event_arrival_s, event_age_s | [E] acquisition, arrival, frame time minus acquisition in seconds |
| event_valid, event_value, event_value_mask | [E] valid, [E,2] reported values and corresponding component mask |

Modality IDs 0–4 denote odometry xy in world metres, body yaw in radians, carriage lift in metres, task code and cargo presence. Yaw in the reference configuration wraps to [−π,π). Unused components are zero/false. Deliveries are stable-sorted by arrival time. The first valid sample of a given identity is delivered exactly once. The schedule is shared by the light and full paths.

| Feature export | Meaning |
|---|---|
| features.json | Schema, installed code/version, opaque episode and export IDs, parent and split, sampling, feature ID, source digest if introspectable, parameters, selected events/labels and row hashes |
| features/000000.npz etc. | One public row with episode_id, frame, time_s and the transform's outputs plus selected event columns |
| labels/000000.npz etc. | Optional, separate selected supervision, aligned with all three keys |
| power_w, valid | Example [K] mean squared magnitude over active pilot samples, zero and invalid for an empty comb |

Read a single row with read_feature_frame. Benchmark code may receive labels via a separate consumer. Available label names are rx_reference_m [3], rx_reference_velocity_mps [3] and eta [K]. A custom feature may use raw complex samples and actual indices to compute adjacent-bin products within a comb or condition cross-subarray products on exact index relationships.

| Full archive | Meaning |
|---|---|
| observations.json, observations.npz | Public metadata plus Q-stacked pilot/mask/time, static grids and flattened delivered events. Copy both files together to read observations and reconstruct the weights for each frame. |
| truth.npz | Offline replay and evaluation arrays, including B, hit, eta, posed elements, reference motion, noise-free pilots, phase/hardware state, data-symbol example and source-event schedule. Statistical recipes also include path and LSF fields. |
| H | [Q,M,J,K×I] complex128, dense inside truth.npz or NPY blocks in channel/. Per-frame shape [M,J,K×I]. |
| B, hit, eta | [Q,K,J,I] bool direct visibility and signed first-hit ID (clear −1), [Q,K] ratio of surviving to free LoS Frobenius energy at fc. |
| tx_m, tx_subarray, subarray_m | [K×I,3], [K×I], [K,3] fixed elements (m), mapping, centres (m) |
| rx_m, ray_target_m | [Q,J,3] physical element endpoints (m) |
| visibility_geometry_id | [Q] geometry fingerprint binding endpoints, boxes, poses, world and ray rule |
| root_m, root_velocity_mps, rx_reference_m, rx_reference_velocity_mps | [Q,3] world chassis/reference position and analytic velocity |
| rx_rotation_world, heading_rad, yaw_rate_radps, lift_m, lift_rate_mps | [Q,3,3] local-to-world rotation, [Q] yaw, angular speed, carriage lift and vertical speed |
| path_gain_complex, path_toa_s and path angles | [Q,K,P] path reference gains, path delays, and departure/arrival azimuth/elevation in radians, direct path first |
| manifest.json | Complete replay recipe, source parameters if embedded, random domains, file hashes, geometry and visibility rule, version, code and trajectory IDs, backend evidence and array inventory |

The unblocked inverse-square element weights are normalized within each subarray. This label is independent of the noise, beam and chosen tone schedule. Total data radiated per tone is data.power_w, split among streams. The raw received pilot is scaled by sqrt(probe.power_w) before adding its complex noise.
