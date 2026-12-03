# Receiver orientation and pilot prediction

The orientation examples estimate body yaw from delivered sensor reports and use it to predict a pilot at a candidate receiver position. Run them from the source distribution after installing the package. The commands below use an episode’s `observations.json` and `observations.npz` in a directory named `observations`.

```sh
python examples/causal_orientation.py observations --time 6.75
python examples/orientation_sensitivity.py observations --time 6.75 --reference 1.25 3.0 1.7
```

## Coordinates and probe weights

Body axes are +x forward, +y left and +z up. Positive yaw rotates body +x toward world +y about world +z. The receiver array lies in its local x-z plane. Its indices run over [z, x] with x varying fastest. The reference recipe uses half-wavelength element spacing. The zero-lift carriage origin is [0.45, 0, 0.74] m in body coordinates. The carriage carries the array, shares body yaw and translates vertically during lift.

The input to `receiver_elements(candidate_reference, explicit_rotation, local_elements)` is the receiver reference position in world coordinates. To convert a chassis position to that reference, apply the mounting offset and the applicable lift displacement. Use `Rz(yaw) @ mount.rotation_matrix` for the array rotation. The observation metadata stores the mounting transform, array spacings and nominal sensor calibration. Yaw reports are in [−π, π), and load reports indicate cargo presence.

`predict_pilots(metadata, candidate_reference, body_yaw, frame=q)` uses the published Tx and Rx weights for communication frame `q`. The CLI selects the latest frame at or before the query time and reports `probe_frame`. The eight-frame DFT cycle spans 160 ms at the 20 ms reference sampling interval.

## Yaw from delivered reports

For each query time, `causal_orientation.py` selects valid yaw reports that have arrived, keeps the earliest delivery of each sample and sorts the samples by source time. It filters forward from the prior at time zero and predicts to the query time. The filter tracks yaw and yaw rate, wraps angular innovations and models angular acceleration as white noise. Each query can use a report from its arrival time onward.

The CLI accepts the initial yaw and rate, their variances, the process noise density and a maximum sample age. A valid estimate needs two distinct source times, a sample within the chosen age limit and yaw variance below (π/2)². The output includes `valid`, age and variance. The local filter represents one angular mode. During long gaps, multiple full turns can fit the same wrapped measurements.

For additional-delay experiments, point both examples at the directory produced by `delay-observations`. Its arrival times determine which reports the filter can use. Keep both example scripts together so the sensitivity command can load the yaw estimator.

## Prediction and uncertainty

The predictor uses an unobstructed free-space spherical wave, ideal hardware and zero common phase. It combines the resulting channel using the published weights at the selected frame. The `--reference` argument supplies the candidate receiver position in metres.

`orientation_moments` holds the receiver position and weights fixed and integrates over a Gaussian yaw distribution with Gauss–Hermite quadrature. It returns a complex mean, Hermitian covariance and pseudo-covariance. Matrix indices follow flattened [subarray, padded comb index] order. With zero yaw variance, the mean equals the point prediction and both covariance matrices are zero. Increase the number of quadrature nodes to check convergence for wider distributions. The example accepts up to 512 complex pilot entries. The CLI reports the mean and covariance trace for a valid yaw estimate.

## Offline reference

`examples/oracle_orientation.py` reads the archived body heading and returns it as `oracle_yaw` with zero yaw variance. To measure the effect of yaw uncertainty, evaluate both yaw inputs with the same observations, candidate position, frame and predictor.
