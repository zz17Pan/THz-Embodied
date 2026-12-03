"""End-to-end statistical episodes with synthetic scenario parameters."""
import copy
import hashlib
import json

import numpy as np
import pytest

from thz_embodied.config import preset
from thz_embodied.twc_config import channel_from_conf
from thz_embodied.episode import generate, read_truth, read_observations, replay, compute, validate, file_hash


def configuration(tmp_path):
    source=tmp_path/"synthetic_LOS.conf"
    text="% Valid frequency range: 306-321 GHz\nPL_A = 20\nPL_B = 32.4\nNumClusters = 4\nNumSubPaths = 20\n"
    for field,mu,std in (("DS",-8.,.2),("KF",10.,2.),("SF",0.,1.),
                         ("AS_D",1.,.1),("AS_A",1.,.1),("ES_D",1.,.1),("ES_A",1.,.1),("XPR",10.,1.)):
        if field!="SF": text+=f"{field}_mu = {mu}\n"
        text+=f"{field}_sigma = {std}\n{field}_lambda = 3\n"
    source.write_text(text,encoding="utf-8")
    c=preset(); c["sampling"]["frames"]=3
    c["channel"]=channel_from_conf(source)
    return c,source


def test_weak_nlos_preset_embeds_the_channel_parameters():
    c=preset("weak-nlos-demo")
    source = c["channel"]["source"]
    assert source["name"] == "synthetic_LOS.conf"
    assert hashlib.sha256(source["text"].encode("utf-8")).hexdigest() == source["sha256"]
    c["sampling"]["frames"]=2
    _,truth,meta=compute(c)
    assert np.all(np.sum(abs(truth["path_gain_complex"][:,:,1:])**2,axis=2)>0)
    assert not meta["capabilities"]["measurement_calibrated"]


def test_self_contained_twc_episode_truth_and_replay(tmp_path):
    c,source=configuration(tmp_path)
    p=generate(c,tmp_path/"output")
    source.unlink()  # Replay reads the parameter text embedded in the archive.
    assert replay(p)["ok"]
    truth=read_truth(p); obs=read_observations(p)
    assert truth["path_gain_complex"].shape==(3,8,4)
    assert truth["pathpar_view"].shape==(3,8,4,7)
    assert truth["H"].shape==(3,32,4,32)
    assert np.any(abs(truth["path_gain_complex"][:,:,1:])>0)
    assert not any(k.startswith(("path_","lsf_")) for k in obs)
    meta=json.loads((p/"manifest.json").read_text(encoding="utf-8"))
    assert meta["capabilities"]["weak_nlos"]
    assert not meta["capabilities"]["quadriga_engine"]
    assert meta["channel_model"]["nlos_time_coherent"] is False
    assert meta["channel_model"]["source_sha256"]==c["channel"]["source"]["sha256"]
    assert str(tmp_path) not in (p/"manifest.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("change",["streams","probe","events"])
def test_twc_physics_independent_of_observation_policy(tmp_path,change):
    c,_=configuration(tmp_path)
    _,a,_=compute(c)
    b=copy.deepcopy(c)
    if change=="streams": b["data"]["streams"]=2
    elif change=="probe": b["probe"].update(comb_offset=2,noise_variance=1e-8,power_w=.02)
    else: b["events"]["delay_s"]=[2.]*5
    _,bt,_=compute(b)
    for key in ("H","path_gain_complex","path_toa_s","lsf_DS_s","rx_m","eta"):
        np.testing.assert_array_equal(a[key],bt[key])
    assert bt["data_y"].shape[-1]==b["data"]["streams"]


def test_twc_load_intervention_keeps_paths_and_lsf(tmp_path):
    c,_=configuration(tmp_path)
    c["array"].update(bs_shape=[1, 1], bs_center_m=[2., 3., 1.03])
    _,a,_=compute(c)
    c["world"]["robot"]["cargo"]=False
    _,b,_=compute(c)
    for key in a:
        if key.startswith(("path_","lsf_")):
            np.testing.assert_array_equal(a[key],b[key])
    assert np.any(a["eta"]!=b["eta"])
    assert np.any(a["H"]!=b["H"])


def test_source_hash_mismatch_rejected(tmp_path):
    c,_=configuration(tmp_path)
    c["channel"]["source"]["text"]+="\nPL_A = 25\n"
    with pytest.raises(ValueError,match="source hash"):
        compute(c)


def test_twc_validator_rejects_path_tampering_even_with_updated_archive_hash(tmp_path):
    c,_=configuration(tmp_path); p=generate(c,tmp_path/"output")
    with np.load(p/"truth.npz") as archive: truth=dict(archive)
    truth["path_gain_complex"][:,:,1:]*=10
    np.savez_compressed(p/"truth.npz",**truth)
    manifest=json.loads((p/"manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["truth.npz"]=file_hash(p/"truth.npz")
    (p/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    with pytest.raises(ValueError,match="path"):
        validate(p)


def test_twc_cli_uses_explicit_numerical_frequency(tmp_path,capsys):
    from thz_embodied.cli import main
    c,source=configuration(tmp_path)
    del c["channel"]
    config=tmp_path/"input.json"
    config.write_text(json.dumps(c),encoding="utf-8")
    main(["generate","--config",str(config),"--twc-conf",str(source),
          "--fc-ghz","313.5","--out",str(tmp_path/"cli")])
    output=json.loads(capsys.readouterr().out)
    truth=read_truth(output["episode"])
    obs=read_observations(output["episode"])
    assert obs["frequencies_hz"].mean()==313.5e9
    assert truth["path_gain_complex"].shape==(3,8,4)
    assert replay(output["episode"])["ok"]
