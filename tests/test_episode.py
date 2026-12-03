import copy
import json
import numpy as np
import pytest
from thz_embodied.config import preset
from thz_embodied.events import generate_events, available_events
from thz_embodied.world import World
from thz_embodied.episode import generate, read_observations, read_truth, validate, replay, split_for


def test_event_identity_causality_and_delay():
    c = preset()
    times = np.arange(6)*.2
    e = generate_events(World(c), times)
    assert len(np.unique(e["sample_id"])) == len(e["sample_id"])
    assert np.all(e["arrival_s"] >= e["source_s"])
    c2 = copy.deepcopy(c)
    c2["events"]["delay_s"] = [x+.5 for x in c["events"]["delay_s"]]
    e2 = generate_events(World(c2), times)
    np.testing.assert_array_equal(e["value"],e2["value"])
    np.testing.assert_array_equal(e["sample_id"],e2["sample_id"])
    for q,t in enumerate(times):
        seen = available_events(e, times, q)
        assert np.all(seen["arrival_s"] <= t)
        assert np.all(seen["arrival_s"] > (times[q-1] if q else -np.inf))
        assert np.all(seen["valid"])
    # Boundary, out-of-order, duplicate deliveries: one immutable sample value.
    fake = {k:np.concatenate([v[:3],v[:1]]) for k,v in e.items()}
    fake["arrival_s"][:] = [.4, .2, .6, .4]
    fake["valid"][:] = True
    selected = available_events(fake, np.array([0.,.2,.4,.6]), 2)
    assert len(selected["sample_id"]) == 1


def test_episode_replay_and_default_truth_isolation(tmp_path):
    c = preset()
    c["sampling"]["frames"] = 3
    path = generate(c,tmp_path)
    assert validate(path)["ok"]
    assert replay(path)["ok"]
    obs = read_observations(path)
    assert "H" not in obs and "root_m" not in obs and "eta" not in obs
    assert not any(k.startswith("data_") or "noiseless" in k for k in obs)
    truth = read_truth(path)
    assert truth["H"].shape == (3,32,4,32)
    with pytest.raises(FileExistsError):
        generate(c,tmp_path)
    assert path == next(p for p in tmp_path.iterdir() if not p.name.startswith("."))


@pytest.mark.parametrize("intervention", ["streams", "comb", "pilot_noise", "delay"])
def test_interventions_and_split(tmp_path, intervention):
    c = preset()
    c["sampling"]["frames"] = 2
    p = generate(c,tmp_path/"a")
    c2 = copy.deepcopy(c)
    if intervention == "streams":
        c2["data"]["streams"] = 2
    elif intervention == "comb":
        c2["probe"]["comb_offset"] = 1
    elif intervention == "pilot_noise":
        c2["probe"]["noise_variance"] *= 10
    else:
        c2["events"]["delay_s"] = [2.]*5
    p2 = generate(c2,tmp_path/"b")
    for k in ("H", "eta", "rx_m", "root_m", "hit"):
        np.testing.assert_array_equal(read_truth(p)[k],read_truth(p2)[k])
    assert json.loads((p/"manifest.json").read_text())["split"] == json.loads((p2/"manifest.json").read_text())["split"]
    assert split_for("same-parent") == split_for("same-parent")
    assert read_truth(p2)["data_y"].shape[-1] == c2["data"]["streams"]


def test_interrupt_and_corruption(tmp_path):
    c = preset()
    c["sampling"]["frames"] = 2
    def fail(stage):
        raise RuntimeError("injected before publish")
    with pytest.raises(RuntimeError):
        generate(c,tmp_path, before_publish=fail)
    assert not any(not p.name.startswith(".") for p in tmp_path.iterdir())
    p = generate(c,tmp_path)
    with (p/"observations.npz").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        validate(p)


def test_load_intervention_explains_rf(tmp_path):
    c = preset()
    c["sampling"]["frames"] = 2
    # Front illumination places the cargo between the transmitter and the receiver.
    c["array"].update(bs_shape=[1, 1], bs_center_m=[2., 3., 1.03])
    loaded = read_truth(generate(c,tmp_path/"loaded"))
    c["world"]["robot"]["cargo"] = False
    absent = read_truth(generate(c,tmp_path/"absent"))
    assert np.any(loaded["hit"] == 6)
    assert np.any(loaded["eta"] != absent["eta"])
    assert np.any(loaded["H"] != absent["H"])
    assert np.any(loaded["pilot_noiseless_y"] != absent["pilot_noiseless_y"])


def test_validator_rejects_semantically_false_mask(tmp_path):
    from thz_embodied.episode import file_hash
    c = preset()
    c["sampling"]["frames"] = 2
    p = generate(c,tmp_path)
    with np.load(p/"observations.npz") as archive:
        obs = dict(archive)
    obs["pilot_mask"][:] = False
    np.savez_compressed(p/"observations.npz",**obs)
    manifest = json.loads((p/"manifest.json").read_text())
    manifest["files"]["observations.npz"] = file_hash(p/"observations.npz")
    (p/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    with pytest.raises(ValueError,match="mask"):
        validate(p)
