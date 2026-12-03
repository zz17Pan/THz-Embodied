# THz-Embodied

Generate time-aligned THz pilot measurements and asynchronous forklift reports from a common moving scene. A separate offline interface provides receiver position, velocity and subarray visibility. The package includes a CPU example and the recipe and reference visibility matrices for Figure 2 of the accompanying paper.

## First run on a CPU

From the source root, install in a virtual environment. The same commands below work after installing the supplied wheel or source distribution. Select the `plot` extra to render the paper figures.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ".[plot]"
thz-embodied paired-demo --out demo
```

The example runs a quarter-turn twice, with a pallet and then with cargo on that pallet. It uses the paper aperture and motion, 16 tones and a 0.5 s communication interval for 70 frames per load. Edit the short example with `--tones` and `--dt`. Sensors keep their own clocks. The summary selects the first cargo delivery where a subarray loses at least 0.10 visibility and its noisy pilot changes at the same active frequency. The two columns in each result follow pallet-only, loaded order.

With the included seed, frame 44 at 22.0 s illustrates subarray 1 at 298.125 GHz. Its visibility falls from 1.0000 to 0.5000. The complex pilot changes from approximately −1.1160 + 0.0780i to −1.2160 + 0.2166i µ√W. The load reports carry 0 and 1. Both were sampled at 21.500 s and arrived at 21.669865 s, after frame 43. Frame 44 is their first delivery, at age 0.500 s. The summary also gives the valid-tone power in watts, modality counts and mean and maximum age.

Read one public observation and its separately stored offline target. Each row carries the episode ID, zero-based frame and time. Match the two loads by their common physical parent and frame. The two payloads have distinct episode IDs.

```python
import json
from pathlib import Path
from thz_embodied.features import read_feature_frame

pair = Path("demo")
sample = json.loads((pair / "summary.json").read_text())["sample"]
q = sample["frame"]
y = read_feature_frame(pair / "loaded", q)
target = read_feature_frame(pair / "loaded", q, labels=True)
assert all(y[k] == target[k] for k in ("episode_id", "frame", "time_s"))
k = sample["subarray_one_based"] - 1
j = next(j for j, m in enumerate(y["pilot_indices"][k])
         if y["pilot_mask"][k, j] and m == sample["tone_index_zero_based"])
m = y["pilot_indices"][k, j]
print(y["frequencies_hz"][m], y["pilot_raw_y"][k, j], abs(y["pilot_raw_y"][k, j])**2)
print(y["event_sample_id"], y["event_value"], y["event_source_s"], y["event_arrival_s"])
print(target["rx_reference_m"], target["rx_reference_velocity_mps"], target["eta"][k])
```

Each public row includes the comb mask, actual frequencies, normalized Tx and Rx weights, known unit pilot, per-active-tone pilot power, complex noise variance and only the events delivered at that frame. An event carries a modality, ID, value, component mask, source time, arrival time and age. For the journal comb the subcarrier index of the next valid tone of a given subarray increases by eight. Code indices start at zero. The figures label subarrays from one to eight. Full array shapes and units are in the [data dictionary](docs/DATA_DICTIONARY.md).

## Change a trajectory and generate data

```sh
thz-embodied trajectory --speed 0.50 --out my-route
```

This generates the complete straight, open-aisle motion and checks every frame. Read `my-route/config.json` and `my-route/diagnostics.json`. At 20 ms the speed change from 0.45 to 0.50 m/s changes the task from 1,223 to 1,181 frames. The diagnostics give continuous and sampled duration, stage boundaries, peak chassis/yaw/lift speeds, receiver mounting, per-subarray visibility and per-modality report coverage. They identify the frame, robot part and obstacle for the smallest horizontal gap and report intervals of potential overlap. The clearance calculation projects upright robot boxes and axis-aligned fixtures onto the floor at each sample. For overlapping footprints, inspect the component heights. Reduce the sampling interval to examine motion between frames.

Edit the saved JSON directly or start with a partial JSON file, for example `{"sampling":{"dt_s":0.04}}`. With that file a speed-only override keeps the 40 ms grid. A fixed window uses `{"sampling":{"dt_s":0.02,"frames":12}}` in a partial recipe. For a complete task use `"window":"complete_task"`. The generator derives its frame count when reading the recipe.

```sh
thz-embodied trajectory --config my-route/config.json --root-start 0.1 3.25 0 --out shifted
thz-embodied features --config my-route/config.json --out my-data --labels rx_reference_m rx_reference_velocity_mps eta --events event_sample_id event_frame event_modality event_source_s event_arrival_s event_age_s event_value event_value_mask
```

The complete journal RF export evaluates all 512 tones at every frame. To test your pipeline quickly, use the saved demo configuration or construct a 16-tone task. Use new output directories for new feature exports. Generate paired cases in Python by copying a resolved configuration.

```python
from copy import deepcopy
from thz_embodied.journal import journal_config
from thz_embodied.features import export_features
from thz_embodied.variants import physical_parent

base = journal_config(tones=16, cargo=False)
route = physical_parent(base, speed_mps=0.50)
loaded = deepcopy(route)
loaded["world"]["robot"]["cargo"] = True
for name, config in (("pallet-run", route), ("cargo-run", loaded)):
    export_features(config, name, labels=("eta",), event_fields=("event_modality","event_value"))
```

A pose or motion edit rebuilds an automatic group ID. Equivalent numbers, including signed zero and matrix entries, share a group. Cargo, SNR and transport changes preserve it. Supply `group_id="my-study-group"` to `physical_parent` to assign an explicit split label. `realization_id` can pin the random streams across related recipes. Episode IDs bind each observation instance, and export IDs also bind the chosen transform and fields. For a training, validation and test split, assign all episodes from a physical parent to the same group.

## Recompute and redraw Figure 2

```sh
thz-embodied figure2 --out fig2
thz-embodied figure2 --plot-only --out reference-plot
thz-embodied figure2 --plot-only --matrix fig2/visibility.npz --full-time --out full-time
```

The first command computes both masks and first-hit objects from recipe 90011 at every frame. It compares both 1,722 × 8 matrices and all 64 selected values, checks cargo attribution and writes `results.json`, `visibility.npz`, `Fig_visibility_time.pdf` and `Fig_visibility_snapshots.pdf`. The second command redraws from the bundled reference matrices. The paper view ends at 32 s. The saved arrays and statistics reach 34.42 s. Use `--no-plot` for a NumPy-only geometry run.

On this recipe cargo adds 1,617,708 blocked element pairs over 344 frames. Across 341 frames the maximum subarray difference reaches 0.10. Cargo is the first object hit on every newly blocked link.

## Physical reference and extensions

The journal configuration uses 300 GHz, 4 GHz bandwidth, 512 tones, a 4 × 2 grid of 8 × 8 Tx subarrays and a 4 × 4 Rx. Element spacing is λ/2 and subarray spacing is 128λ. All data tones share 0.1 W equally. Per-antenna, per-tone complex noise variance is 10⁻¹² W. Pilot power is calibrated separately from the mean projected gain at the clear reference position (0.45, 2.68, 1.03) m, zero chassis yaw, across all eight DFT frames and active comb tones. The journal test levels are −5, 0, 5, 10 and 15 dB. To reproduce the training distribution draw a uniform level on [−5,15] dB and pass it to `journal_config(pilot_snr_db=level)`. `reference-snr --snr-db` accepts explicit levels. `probe.power_w` specifies an absolute power.

Odometry, yaw, lift, task and cargo periods are 100, 50, 150, 500 and 500 ms. Nominal delays are 30, 40, 80, 100 and 150 ms with one-sided uniform jitter up to 10, 10, 20, 10 and 20 ms and independent dropout probability 0.03. Position, yaw and lift source standard deviations are 0.01 m per coordinate, 0.01 rad and 0.005 m. All public times are seconds.

| Extend | Implementation |
| --- | --- |
| Motion and geometry | `motion.py` defines trajectory primitives and duration. `world.World.at(t)` places the chassis, carriage, pallet, cargo and mounted array in a single metre-scale z-up snapshot. `robot_geometry.py` defines components and installation. |
| Reports | `events.py` samples the chassis/heading/lift/task/load and models transport. `clocks.py` bins first deliveries. Rx velocity additionally includes the rotated mount lever arm and carriage lift rate. |
| Channel | `rf.py` computes the direct spherical wave. `twc_config.py`, `twc_lsf.py` and `twc_paths.py` generate one direct path and up to three NLoS paths from a QuaDRiGa-style parameter file. The model samples NLoS paths independently at each snapshot, conditional on the large-scale fading parameters. Supply your own parameter file with `generate --twc-conf`. |
| RF archive | `resources --output archive` reports the full complex H allocation. `generate` writes observations and offline truth. `read_truth(path)["H"][q]` reads a channel frame and `replay` regenerates it with the recorded implementation. For selected features use `resources --output features`. Output size depends on the chosen fields. |
| Other short presets | `quickstart` uses 32 tones, 48 frames at 20 ms, 2 × 2 local Tx/Rx arrays, broadside probes and a geometric LoS channel. `two-stream`, `calibrated-los-demo`, `hardware-residual-demo`, `weak-nlos-demo` and `habitat-reference` cover specific controls on that reduced grid. Bare `features` uses the first 12 frames. |

Habitat-Sim maps world (x, y, z) to (x, z, −y). Native visibility uses Bullet intersections with the transformed procedural geometry. Follow the Linux setup and run the controlled and Figure 2 snapshot comparisons. [Native environment](docs/HABITAT.md) · [Geometry](docs/GEOMETRY.md) · [Signal model](docs/MODEL.md)

## License and citation

Zhi Zeng (Shanghai Jiao Tong University) is the author and licensor of THz-Embodied. The license permits modification, redistribution and commercial use of the software and its accompanying examples and data.

If you find THz-Embodied useful in your research, please consider citing our paper.

> Zhi Zeng, Chong Han, Vitaly Petrov, and Emil Björnson. “Belief-Guided Robust THz Near-Field Beam Focusing for Embodied Agents.”

[License terms](LICENSE) · [Citation details](CITATION.md) · [Source notice](SOURCE_NOTICE.md)

