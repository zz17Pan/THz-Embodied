"""Paired signal, clock and long-window checks from an installed package."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from thz_embodied import __version__
from thz_embodied.config import digest, preset, resource_estimate, validate_config
from thz_embodied.episode import code_id, compute
from thz_embodied.features import export_features, read_feature_frame, validate_features
from thz_embodied.journal import JOURNAL_SNR_DB, data_budget, journal_config
from thz_embodied.reference import reference_snr
from thz_embodied.variants import physical_parent
from thz_embodied.world import World


def realize(config):
    channel_hash = hashlib.sha256()
    def consume(frame, h):
        channel_hash.update(np.ascontiguousarray(h).view(np.uint8))
    obs, truth, _ = compute(config, channel_consumer=consume)
    return obs, truth, channel_hash.hexdigest()


def paired():
    low = journal_config()
    low["sampling"] = {"dt_s": .02, "frames": 22}
    high = copy.deepcopy(low)
    high["data"]["power_w"] *= 2
    obs, truth, channel = realize(low)
    other, high_truth, high_h = realize(high)
    assert channel == high_h
    for key in obs:
        np.testing.assert_array_equal(obs[key], other[key])
    for key in truth:
        if not key.startswith("data_"):
            np.testing.assert_array_equal(truth[key], high_truth[key])
    budgets = []
    for run, actual in ((low, truth), (high, high_truth)):
        tx = actual["data_tx_power"]
        assert tx.shape == (22,512)
        np.testing.assert_allclose(tx, run["data"]["power_w"], rtol=1e-12, atol=0.)
        budgets.append(dict(data_budget(run), measured_tone_range_w=[float(tx.min()), float(tx.max())],
                            measured_band_range_w=[float(tx.sum(1).min()), float(tx.sum(1).max())]))
    slow = copy.deepcopy(low)
    slow["events"]["period_s"][1] = .2
    slow_obs, slow_truth, slow_h = realize(slow)
    assert channel == slow_h
    for key in truth:
        if not key.startswith("source_event_"):
            np.testing.assert_array_equal(truth[key], slow_truth[key])
    for key in obs:
        if not key.startswith("event_"):
            np.testing.assert_array_equal(obs[key], slow_obs[key])
        else:
            np.testing.assert_array_equal(obs[key][obs["event_modality"] != 1],
                                          slow_obs[key][slow_obs["event_modality"] != 1])
    clocks = []
    for period, o, t in ((.05, obs, truth), (.2, slow_obs, slow_truth)):
        src = t["source_event_source_s"][t["source_event_modality"] == 1]
        np.testing.assert_allclose(src, np.arange(int(.42/period)+1)*period, atol=1e-15)
        yaw = o["event_modality"] == 1
        frame = np.searchsorted(o["time_s"], o["event_arrival_s"][yaw])
        np.testing.assert_array_equal(frame, o["event_frame"][yaw])
        clocks.append(dict(period_s=period, sources_s=src.tolist(), received_sources_s=o["event_source_s"][yaw].tolist(),
                           arrival_s=o["event_arrival_s"][yaw].tolist(), received_frames=frame.tolist()))
    calibration = reference_snr(low, snr_db=JOURNAL_SNR_DB)
    for snr, power in zip(JOURNAL_SNR_DB, calibration["pilot_power_w_per_active_tone"]):
        cfg = journal_config(pilot_snr_db=snr)
        assert np.isclose(cfg["probe"]["power_w"], power, rtol=1e-13, atol=0.)
        cfg["probe"]["power_w"] = low["probe"]["power_w"]
        cfg["sampling"] = low["sampling"]
        assert cfg == low
    return {"frames":22, "channel_sha256":channel, "compared_observation_fields":sorted(obs),
            "equal_non_data_truth_fields":sorted(k for k in truth if not k.startswith("data_")),
            "power_controls":budgets, "yaw_controls":clocks, "pilot_calibration":calibration}


def long_task(out):
    c = physical_parent(preset("twc-journal"), root_start_m=[-.20520013468553266,3.28811588277366,0.],
                        route_length_m=1.25, speed_mps=.37307323649306395,
                        turn_rate_radps=.4456802275482879, lift_height_m=.586651537851206,
                        lift_rate_mps=.08089191096353654)
    assert c["sampling"]["frames"] == 1577 and c["rf"]["tones"] == 512
    world = World(c, streaming=True)
    assert world.at(31.50).task != 4 and world.at(31.52).task == 4
    try:
        validate_config(c)
    except ValueError as error:
        assert "750MB" in str(error)
        archive_guard = str(error)
    else:
        raise AssertionError("archive budget was not enforced")
    start = time.monotonic()
    export_features(c, out)
    result = validate_features(out)
    final = read_feature_frame(out, 1576)
    assert final["time_s"] == 31.52 and set(final) == {"episode_id","frame","time_s","valid","power_w"}
    return dict(result, seconds=time.monotonic()-start, config=c, config_id=digest(c),
                end_s=31.52, output_bytes=sum(f.stat().st_size for f in out.rglob("*") if f.is_file()),
                budget=resource_estimate(c, streaming=True), archive_guard=archive_guard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--long-output", type=Path)
    args = parser.parse_args()
    result = long_task(args.long_output) if args.long_output else paired()
    args.report.write_text(json.dumps(dict(result, version=__version__, code_id=code_id()), indent=2)+"\n")
