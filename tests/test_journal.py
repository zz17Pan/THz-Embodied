import copy

import numpy as np
import pytest

from thz_embodied.cli import main
from thz_embodied.config import preset, validate_config
from thz_embodied.episode import compute, generate_observations
from thz_embodied.features import short_episode
from thz_embodied.journal import data_budget, journal_config
from thz_embodied.observations import validate_arrays, metadata_from_episode
from thz_embodied.reference import reference_snr
from thz_embodied.variants import delayed_arrays, physical_parent
from thz_embodied.world import World, visibility


@pytest.mark.parametrize("frames", [16, 17])
def test_exact_source_and_delivery_clock(frames):
    c = short_episode()
    c["sampling"] = {"frames": frames, "dt_s": .02}
    c["events"].update(period_s=[.1]*5, delay_s=[0.]*5, jitter_s=[0.]*5, dropout=0.)
    obs, truth, meta = compute(c)
    public = metadata_from_episode(dict(meta, files={"observations.npz": "0"*64}))
    idx = obs["event_modality"] == 0
    np.testing.assert_array_equal(obs["event_frame"][idx], [0, 5, 10, 15])
    np.testing.assert_array_equal(obs["event_age_s"][idx], 0.)
    np.testing.assert_array_equal(truth["source_event_source_s"][truth["source_event_modality"] == 0],
                                  obs["time_s"][[0, 5, 10, 15]])
    for delay, frames_expected in ((.1, [5, 10, 15]), (np.nextafter(.1, 1.).item(), [6, 11, 16])):
        shifted = delayed_arrays(obs, delay)
        selected = shifted["event_modality"] == 0
        expected = [q for q in frames_expected if q < frames]
        np.testing.assert_array_equal(shifted["event_frame"][selected], expected)
        validate_arrays(shifted, public)
    # A literal arrival one float above a saved frame must fail early delivery.
    bad = copy.deepcopy(obs)
    bad["event_arrival_s"][idx] = np.nextafter(obs["event_arrival_s"][idx], np.inf)
    with pytest.raises(ValueError, match="causality"):
        validate_arrays(bad, public)


def test_output_specific_budgets(tmp_path, capsys):
    import json
    c = short_episode()
    c["sampling"]["frames"] = 129
    path = tmp_path/"long.json"
    path.write_text(json.dumps(c))
    seen = []
    generate_observations(c, lambda f: seen.append(f["frame"]))
    assert seen == list(range(129))
    main(["resources", "--config", str(path), "--output", "features"])
    assert json.loads(capsys.readouterr().out)["channel_bytes_written"] == 0
    main(["reference-snr", "--config", str(path)])
    assert json.loads(capsys.readouterr().out)["gain_ref"] > 0
    with pytest.raises(ValueError, match="bounded"):
        main(["resources", "--config", str(path), "--output", "archive"])
    main(["parent-config", "--config", str(path)])
    assert json.loads(capsys.readouterr().out)["sampling"]["window"] == "complete_task"
    # Even an episode beyond the stream budget cannot affect the cost of one fixed reference.
    c["sampling"]["frames"] = 10000000
    with pytest.raises(ValueError, match="budget"):
        validate_config(c, streaming=True)
    assert reference_snr(c)["gain_ref"] > 0
    c["rf"]["tones"] = 10000000
    with pytest.raises(ValueError, match="budget"):
        reference_snr(c)


@pytest.mark.parametrize("m", [7, 48, 512])
def test_journal_power_and_clocks(m):
    c = journal_config(tones=m)
    assert data_budget(c) == {"active_data_tones": m, "total_w": .1, "per_tone_w": .1/m}
    assert c["events"]["period_s"] == [.1,.05,.15,.5,.5]
    assert c["events"]["delay_s"] == [.03,.04,.08,.1,.15]
    assert c["events"]["jitter_s"] == [.01,.01,.02,.01,.02]
    assert c["events"]["dropout"] == .03
    assert c["sampling"] == {"frames":1223, "window":"complete_task", "dt_s":.02}
    assert c["data"]["power_w"] != c["probe"]["power_w"]
    assert data_budget(preset("twc-journal"))["total_w"] == .1


def test_route_pairing_and_layout_bound_cache():
    c = journal_config(tones=16, route="s-bend", layout="pallet-stack")
    open_case = copy.deepcopy(c)
    open_case["world"]["layout"] = "open-aisle"
    assert physical_parent(open_case)["parent_id"] == c["parent_id"]
    assert physical_parent(c, route="quarter-turn")["parent_id"] != c["parent_id"]
    w = World(c, streaming=True)
    clear = World(open_case, streaming=True)
    snap = w.at(11.5)
    v = visibility(w, snap)
    np.testing.assert_array_equal(v["B"].sum((1,2)), [0]*4+[1024]*4)
    assert visibility(clear, clear.at(11.5))["B"].all()
    with pytest.raises(ValueError, match="geometry mismatch"):
        visibility(clear, clear.at(11.5), cache=v)


@pytest.mark.parametrize("statistical", [False, True])
def test_fixture_reaches_both_signal_branches(statistical):
    c = journal_config(tones=8, route="s-bend", layout="pallet-stack")
    c.pop("storage")
    if not statistical:
        c.pop("channel")
    c["sampling"] = {"frames": 2, "dt_s": 11.5}
    obs, truth, _ = compute(c)
    c["world"]["layout"] = "open-aisle"
    open_obs, open_truth, _ = compute(c)
    np.testing.assert_array_equal(truth["rx_m"], open_truth["rx_m"])
    assert np.all(open_truth["B"][1]) and not np.any(truth["B"][1, :4])
    assert np.any(truth["H"][1,:,:,:256] != open_truth["H"][1,:,:,:256])
    np.testing.assert_array_equal(truth["H"][1,:,:,256:], open_truth["H"][1,:,:,256:])
    assert np.any(obs["pilot_raw_y"][1] != open_obs["pilot_raw_y"][1])
