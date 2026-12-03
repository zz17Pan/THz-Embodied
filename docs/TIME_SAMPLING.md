# Timing, units and paired runs

Frames use t[q]=q dt starting at zero. For a complete-task recipe the duration follows from the two smooth travel legs, lift and turn. The final frame is the first grid point covering completion. The default straight/open-aisle task has 1,223 frames at 0.02 s. `World.at(t)` evaluates continuous motion at any sample time.

Each sensor channel has a source period, noise standard deviation, nominal delay and jitter in events. The generator samples the world at that source time, applies independently keyed sensor noise then simulates transport and dropout. Within a frame the consumer gets only the first valid delivery of an identity, in stable arrival order. A causal feature at time t uses the reports delivered by t. Heading examples use delivered valid yaw reports and source age. Load reports refer to cargo presence.

Set probe.power_w to vary transmit power per valid tone. The physical channel, antenna noise realization and probe cycle have independent random domains. To adjust delay only, modify events.delay_s and retain all other fields including parent_id and seed. Source values and raw pilots are paired. The exported events include arrivals through the end of the window. For a strictly additional nonnegative delay, delay_observations also re-bins already received events directly from the two public files. A fixed nominal reference gain is available from reference.reference_snr. Keep the reference pose separate from the realized trajectory.

variants.physical_parent produces a physical-motion identity. Applying payload, power, noise or transport variants afterwards preserves parent assignment. Group all variants of one parent together. Choose split sizes and feature columns for your experiment.

The journal application clock uses decimal schedule seconds with an inclusive final source instant. Exact mathematical boundaries map to the archived float64 frame stamp. First delivery uses a lower-bound search. An arrival one representable float after a frame is delivered at the following frame. Nonnegative delay variants use the same boundary convention.

For example, with dt=0.02 s, a 0.10 s source, zero latency/jitter and no losses, windows of either 16 or 17 frames deliver at indices 0, 5, 10 and 15. Source rates are independent of task motion, so changing yaw sampling leaves the underlying reference trajectory, geometry and RF invariant.
