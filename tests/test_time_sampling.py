import copy
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from thz_embodied.config import preset, validate_config, resource_estimate
from thz_embodied.episode import compute, generate, read_truth, replay, validate
from thz_embodied.motion import primitive_durations
from thz_embodied.observations import ObservationReader, EVENT_FIELDS
from thz_embodied.probing import weights
from thz_embodied.reference import reference_snr
from thz_embodied.variants import delayed_arrays, delay_observations, physical_parent, trajectory_record
from thz_embodied.world import World
from thz_embodied.cli import main


def compact():
    c = preset("weak-nlos-demo")
    c["array"].update(bs_shape=[1, 2], tx_shape=[1, 2], rx_shape=[1, 2])
    c["rf"]["tones"] = 8
    c["sampling"] = {"frames": 40, "dt_s": .02}
    return c


def test_complete_task_grid_motion_and_dft():
    c = validate_config(preset("twc-journal"))
    assert c["sampling"] == {"frames": 1223, "dt_s": .02, "window": "complete_task"}
    duration = primitive_durations(c["world"])["total_s"]
    assert duration == pytest.approx(24.42477796076938)
    assert 1221*.02 < duration <= 1222*.02
    world = World(c)
    snapshots = [world.at(q*.02) for q in range(1223)]
    assert set(s.task for s in snapshots) == {0, 1, 2, 3, 4}
    np.testing.assert_allclose(snapshots[-1].root, c["world"]["root_start_m"])
    assert snapshots[-1].lift == .4
    assert max(np.linalg.norm(s.root_velocity) for s in snapshots) <= .5
    assert any(s.rx_reference_velocity[2] > .08 for s in snapshots)
    for q in (23, 188, 325, 600, 890):
        t = q*.02
        expected = (world.at(t+1e-5).rx_reference-world.at(t-1e-5).rx_reference)/2e-5
        np.testing.assert_allclose(snapshots[q].rx_reference_velocity, expected, atol=1e-8)
    for q in (0, 7, 8, 127, 128, 1222):
        for a, b in zip(weights(c["array"], c["probe"], q), weights(c["array"], c["probe"], q+8)):
            np.testing.assert_array_equal(a, b)
    assert 8*c["sampling"]["dt_s"] == .16
    c["world"]["speed_mps"] = .4
    assert validate_config(c)["sampling"]["frames"] > 1223
    c["sampling"].pop("frames")
    other = validate_config(c)
    assert other["sampling"]["frames"] > 1223


def test_long_complete_task_chunk_rng_and_streaming_replay(tmp_path):
    c = physical_parent(compact())
    c["storage"]["channel_chunk_frames"] = 17
    path = generate(c, tmp_path/"episode")
    saved = read_truth(path)
    assert saved["H"].shape == (1223, 8, 2, 4)
    assert np.all(np.sum(abs(saved["path_gain_complex"][:, :, 1:])**2, axis=2) > 0)
    c["storage"]["channel_chunk_frames"] = 31
    seen = []

    def compare(frame, h):
        np.testing.assert_array_equal(h, saved["H"][frame])
        seen.append(frame)

    obs, fresh, _ = compute(c, channel_consumer=compare)
    assert seen == list(range(1223))
    for name, value in fresh.items():
        if name.startswith("lsf_") or name in ("path_aod_rad", "path_eod_rad", "path_aoa_rad", "path_eoa_rad", "pathpar_view"):
            np.testing.assert_allclose(value, saved[name], rtol=1e-13, atol=1e-14, err_msg=name)
        else:
            np.testing.assert_array_equal(value, saved[name])
    reader = ObservationReader(path)
    for key, value in reader.read().items():
        np.testing.assert_array_equal(value, obs[key])
    ids = [identity for block in reader.iter_blocks(19) for frame in block for identity in frame["event_sample_id"]]
    assert len(ids) == len(set(ids)) == len(obs["event_sample_id"])
    assert any(len(reader.read(q)["event_frame"]) == 0 for q in range(len(reader)))
    result = replay(path)
    assert result["max_absolute_error"] < 1e-12
    assert result["channel_frames_compared"] == 1223
    assert result["extra_channel_disk_bytes"] == 0
    assert validate(path)["ok"]


@pytest.mark.parametrize("delay", [0., .02, .04, .08, .16])
def test_public_delay_pairing_and_causal_yaw(tmp_path, delay):
    path = generate(compact(), tmp_path/"base")
    public = tmp_path/"public"
    public.mkdir()
    for name in ("observations.json", "observations.npz"):
        shutil.copyfile(path/name, public/name)
    original = ObservationReader(public).read()
    result = delay_observations(public, tmp_path/"delayed", delay)
    reader = ObservationReader(tmp_path/"delayed")
    actual = reader.read()
    assert not result["channel_copied"]
    assert set(p.name for p in (tmp_path/"delayed").iterdir()) == {"observations.npz", "observations.json"}
    for key in set(original)-set(EVENT_FIELDS):
        np.testing.assert_array_equal(actual[key], original[key])
    selected = original["event_arrival_s"]+delay <= original["time_s"][-1]
    for key in set(EVENT_FIELDS)-{"event_frame", "event_arrival_s", "event_age_s"}:
        np.testing.assert_array_equal(actual[key], original[key][selected])
    np.testing.assert_array_equal(actual["event_arrival_s"], (original["event_arrival_s"]+delay)[selected])
    for row, arrival in enumerate(actual["event_arrival_s"]):
        q = next(q for q, t in enumerate(actual["time_s"]) if t >= arrival)
        assert actual["event_frame"][row] == q
        assert actual["event_age_s"][row] == actual["time_s"][q]-actual["event_source_s"][row]
    if delay == 0:
        for key in original:
            np.testing.assert_array_equal(original[key], actual[key])
    spec = importlib.util.spec_from_file_location("causal_delay", Path(__file__).resolve().parents[1]/"examples"/"causal_orientation.py")
    causal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(causal)
    yaw = causal.estimate_yaw(actual, .3, .01)
    expected_count = np.count_nonzero((actual["event_modality"] == 1) & (actual["event_arrival_s"] <= .3))
    assert yaw["sample_count"] == expected_count
    assert reader.metadata["parent_id"] == ObservationReader(public).metadata["parent_id"]


def test_power_pairing_fixed_reference_and_parent():
    c = compact()
    a, ta, _ = compute(c)
    altered = copy.deepcopy(c)
    altered["probe"]["power_w"] *= 4
    b, tb, _ = compute(altered)
    for key in ta:
        if key != "pilot_noiseless_y":
            np.testing.assert_array_equal(ta[key], tb[key])
    for key in EVENT_FIELDS:
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(tb["pilot_noiseless_y"], 2*ta["pilot_noiseless_y"])
    np.testing.assert_allclose(b["pilot_raw_y"]-tb["pilot_noiseless_y"], a["pilot_raw_y"]-ta["pilot_noiseless_y"], atol=1e-18, rtol=1e-12)
    mapping = reference_snr(c)
    powers = np.array(mapping["pilot_power_w_per_active_tone"])
    np.testing.assert_allclose(10*np.log10(powers*mapping["gain_ref"]/c["probe"]["noise_variance"]), [-5,0,5,10,15])
    # Reference gain does not depend on dynamic route, seed, power or statistical channel.
    altered["world"]["root_start_m"] = [.1, 3.1, 0]
    altered["seed"] += 1
    other = reference_snr(altered)
    assert other["reference_id"] == mapping["reference_id"]
    assert other["gain_ref"] == mapping["gain_ref"]
    assert physical_parent(c)["parent_id"] != physical_parent(altered)["parent_id"]
    noise_variant = copy.deepcopy(c)
    noise_variant["seed"] += 5
    noise_variant["world"]["robot"]["cargo"] = False
    noise_variant["probe"]["power_w"] *= 7
    assert physical_parent(c)["parent_id"] == physical_parent(noise_variant)["parent_id"]
    assert trajectory_record(c)["fingerprint"] == trajectory_record(noise_variant)["fingerprint"]
    base_world = World(physical_parent(c))
    changed_recipe = physical_parent(c, root_start_m=[.1, 3.1, 0.], speed_mps=.4, lift_height_m=.5)
    changed_world = World(changed_recipe)
    assert not np.array_equal(base_world.at(5.).rx_reference, changed_world.at(5.).rx_reference)
    assert not np.array_equal(base_world.at(12.).rx_reference, changed_world.at(12.).rx_reference)
    endpoint = (changed_recipe["sampling"]["frames"]-1)*.02
    assert changed_world.at(endpoint).task == 4
    np.testing.assert_array_equal(changed_world.at(endpoint).root, [.1, 3.1, 0.])


def test_resource_guards_and_invalid_delay(tmp_path, monkeypatch):
    c = validate_config(preset("twc-journal"))
    resources = resource_estimate(c)
    assert resources["channel_bytes"] == 1223*512*16*512*16
    assert resources["estimated_working_bytes"] < 750_000_000
    monkeypatch.setattr("thz_embodied.episode.shutil.disk_usage", lambda path: type("Usage", (), {"free": 1})())
    with pytest.raises(OSError, match="insufficient output disk"):
        generate(c, tmp_path/"no-space")
    assert not list((tmp_path/"no-space").iterdir())
    c = compact()
    c["sampling"]["frames"] = 129
    with pytest.raises(ValueError, match="bounded channel storage"):
        validate_config(c)
    for delay in (-.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            delayed_arrays({}, delay)


def test_reference_gain_independent_complex_contraction():
    from thz_embodied.config import C0
    c = compact()
    # Non-broadside centered DFT weights, including complex global phase.
    c["probe"]["plan"] = {"rule": "unit_symbol_centered_local_xz_dft_cycle_v1",
                          "tx_indices": [[[0, 1], [0, 0]], [[0, 0], [0, 1]]],
                          "rx_indices": [[0, 1], [0, 0]]}
    point = np.array([.4, 2.8, 1.1])
    result = reference_snr(c, point, 0.)
    world = World(c)
    frequencies = c["rf"]["fc_hz"]+(np.arange(8)-3.5)*c["rf"]["bandwidth_hz"]/8
    gains = []
    for q in range(2):
        tx, rx = weights(c["array"], c["probe"], q)
        for m, f in enumerate(frequencies):
            k = (m-c["probe"]["comb_offset"]) % 2
            value = 0j
            for r in range(2):
                for a in range(2):
                    distance = np.linalg.norm(point+world.rx_local[r]-world.tx[k*2+a])
                    h = C0/(4*np.pi*f*distance)*np.exp(-2j*np.pi*f*distance/C0)
                    value += rx[r].conjugate()*h*tx[k, a]
            gains.append(abs(value)**2)
    assert result["gain_ref"] == pytest.approx(np.mean(gains), rel=1e-13)


def test_new_cli_interfaces(tmp_path, capsys):
    main(["resources"])
    assert json.loads(capsys.readouterr().out)["channel_bytes"] == 1223*67108864
    main(["parent-config", "--speed", ".4", "--root-start", ".1", "3.1", "0"])
    recipe = json.loads(capsys.readouterr().out)
    assert recipe["world"]["speed_mps"] == .4 and recipe["sampling"]["frames"] > 1223
    config_file = tmp_path/"recipe.json"
    config_file.write_text(json.dumps(compact()), encoding="utf-8")
    main(["reference-snr", "--config", str(config_file)])
    assert json.loads(capsys.readouterr().out)["snr_db"] == [-5, 0, 5, 10, 15]
    main(["generate", "--config", str(config_file), "--pilot-power", ".003", "--out", str(tmp_path/"episode")])
    episode = json.loads(capsys.readouterr().out)["episode"]
    assert ObservationReader(episode).metadata["probe"]["power_w"] == .003
    main(["delay-observations", episode, "--additional-delay", ".16", "--out", str(tmp_path/"late")])
    assert json.loads(capsys.readouterr().out)["ok"]
    main(["validate-observations", str(tmp_path/"late")])
    assert json.loads(capsys.readouterr().out)["ok"]
