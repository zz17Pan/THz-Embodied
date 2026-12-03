import copy
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from thz_embodied.config import C0, array_spacing, preset, validate_config
from thz_embodied.world import World, visibility
from thz_embodied.probing import weights, codeword
from thz_embodied.rf import channel, pilots, complex_noise, hybrid_weights
from thz_embodied.episode import compute, generate, read_truth, replay, validate, file_hash
from thz_embodied.observations import ObservationReader, validate_observations
from thz_embodied.storage import ChannelBlocks


def small():
    c = preset("twc-journal")
    c["rf"]["tones"] = 17
    c["sampling"] = {"frames": 3, "dt_s": 1.0}
    return c


def test_full_reference_geometry_and_cache():
    c = preset("twc-journal")
    w = World(c)
    wavelength = C0/300e9
    assert w.tx.shape == (512,3) and w.rx_local.shape == (16,3)
    np.testing.assert_array_equal(w.tx_ids, np.repeat(np.arange(8),64))
    np.testing.assert_allclose(np.diff(w.centers[:4,0]), 128*wavelength, rtol=0, atol=1e-15)
    assert w.centers[4,2]-w.centers[0,2] == pytest.approx(128*wavelength)
    np.testing.assert_allclose(np.diff(w.tx[:8,0]), wavelength/2, atol=1e-15)
    for q in range(8):
        tx, rx = weights(c["array"],c["probe"],q)
        assert tx.shape == (8,64) and rx.shape == (16,)
        np.testing.assert_allclose(abs(tx),1/8,atol=1e-15)
        assert np.vdot(rx,rx) == pytest.approx(1)
        frf = np.zeros((512,8),complex)
        for k in range(8):
            frf[k*64:(k+1)*64,k] = tx[k]
        np.testing.assert_allclose(frf.conj().T@frf,np.eye(8),atol=1e-14)
    f,wdata = hybrid_weights(w.tx_ids,16,2,2)
    assert f.shape == (512,2) and wdata.shape == (16,2)
    np.testing.assert_allclose(f.conj().T@f,np.eye(2),atol=1e-14)
    np.testing.assert_allclose(wdata.conj().T@wdata,np.eye(2),atol=1e-14)
    changed = copy.deepcopy(c)
    changed["array"]["bs_spacing_lambda"] = [129,128]
    new = World(changed)
    cache = visibility(w,w.at(0))
    with pytest.raises(ValueError, match="cache geometry"):
        visibility(new,new.at(0),cache=cache)


def test_spacing_unit_resolution_and_rejection():
    c = small()
    a = c["array"]
    a["bs_spacing_m"] = [.1,.1]
    with pytest.raises(ValueError,match="spacing"):
        validate_config(c)
    del a["bs_spacing_lambda"]
    before = array_spacing(a,300e9)
    after = array_spacing(a,600e9)
    np.testing.assert_array_equal(before[0],after[0])
    np.testing.assert_array_equal(before[1]/2,after[1])
    for bad in ([True,1], [float("nan"),1], [-1,1]):
        a["bs_spacing_m"] = bad
        with pytest.raises(ValueError):
            validate_config(c)


def test_complex_probe_independent_reference_and_noise():
    c = small()
    c["probe"]["comb_offset"] = 3
    w = World(c)
    rng = np.random.default_rng(347)
    h = rng.normal(size=(17,16,512))+1j*rng.normal(size=(17,16,512))
    q = 6
    tx, rx = weights(c["array"],c["probe"],q)
    # Independent centred-coordinate formula, including signed aliases.
    local = np.array([[x,0,z] for z in np.arange(8)-3.5 for x in np.arange(8)-3.5])
    iz, ix = c["probe"]["plan"]["tx_indices"][q][0]
    iz = iz-8 if iz>4 else iz
    reference = np.exp(-2j*np.pi*(iz*local[:,2]/8+ix*local[:,0]/8))/8
    np.testing.assert_allclose(tx[0],reference,atol=1e-15)
    out = pilots(h,w.tx_ids,.13,0.,3,4,(tx,rx))
    for k in range(8):
        for j,m in enumerate(range((k+3)%8,17,8)):
            expected = 0j
            for r in range(16):
                for t in range(64):
                    expected += np.conj(rx[r])*h[m,r,k*64+t]*tx[k,t]*np.sqrt(.13)
            assert out["noiseless_y"][k,j] == pytest.approx(expected,rel=1e-12,abs=1e-12)
    assert .13*np.sum(abs(tx[0])**2) == pytest.approx(.13)
    noise = complex_noise(rng,(100000,16),.07)
    combined = noise@rx.conj()
    assert np.mean(abs(combined)**2) == pytest.approx(.07,rel=.015)


def test_chunk_size_rng_identity_and_public_only(tmp_path):
    c = small()
    one = generate(c,tmp_path/"one")
    c["storage"]["channel_chunk_frames"] = 2
    two = generate(c,tmp_path/"two")
    a,b = read_truth(one),read_truth(two)
    dense_cfg = copy.deepcopy(c)
    dense_cfg.pop("storage")
    dense_obs,dense_truth,_ = compute(dense_cfg)
    for key in a:
        if key == "H":
            for q in range(3):
                np.testing.assert_array_equal(a[key][q],dense_truth[key][q])
        else:
            np.testing.assert_array_equal(a[key],dense_truth[key])
    for key,value in ObservationReader(one).read().items():
        np.testing.assert_array_equal(value,dense_obs[key])
    assert isinstance(a["H"],ChannelBlocks)
    with pytest.raises(ValueError,match="chunked"):
        np.asarray(a["H"])
    np.testing.assert_array_equal(b["H"][1:3],np.stack([a["H"][1],a["H"][2]]))
    assert b["H"][0:0].shape == (0,17,16,512)
    for key in a:
        if key == "H":
            for q in range(3):
                np.testing.assert_array_equal(a[key][q],b[key][q])
        else:
            np.testing.assert_array_equal(a[key],b[key])
    for key,value in ObservationReader(one).read().items():
        np.testing.assert_array_equal(value,ObservationReader(two).read()[key])
    assert max(replay(one)["max_absolute_error"], replay(two)["max_absolute_error"]) <= 1e-18
    public = tmp_path/"public"
    public.mkdir()
    for name in ("observations.json","observations.npz"):
        shutil.copyfile(one/name,public/name)
    reader = ObservationReader(public)
    assert validate_observations(public)["ok"]
    assert [len(b) for b in reader.iter_blocks(2)] == [2,1]
    for q in range(3):
        original = weights(c["array"],c["probe"],q)
        reconstructed = weights(reader.metadata["array"],reader.metadata["probe"],q)
        for x,y in zip(original,reconstructed):
            np.testing.assert_array_equal(x,y)
    # Verify the physical identities after updating the file hashes.
    block = one/"channel"/"000000.npy"
    data = np.load(block,allow_pickle=False)
    data *= 2
    np.save(block,data,allow_pickle=False)
    manifest = json.loads((one/"manifest.json").read_text())
    manifest["files"]["channel/000000.npy"] = file_hash(block)
    (one/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    with pytest.raises(ValueError,match="channel reconstruction"):
        validate(one)


def test_dft_prediction_public_pose_and_channel_independence(tmp_path):
    c = small()
    c.pop("channel")
    c["sampling"]["frames"] = 2
    path = generate(c,tmp_path)
    meta = ObservationReader(path).metadata
    spec = importlib.util.spec_from_file_location("probe_predict",Path(__file__).resolve().parents[1]/"examples"/"orientation_sensitivity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    world = World(c)
    snap = world.at(1.)
    freqs = ObservationReader(path).read()["frequencies_hz"]
    h = channel(world.tx,snap.rx,freqs,np.ones(512),np.zeros(512),np.zeros(512),300e9)
    expected = pilots(h,world.tx_ids,c["probe"]["power_w"],0,0,99,weights(c["array"],c["probe"],1))["noiseless_y"]
    np.testing.assert_allclose(mod.predict_pilots(meta,snap.rx_reference,snap.heading,frame=1),expected,rtol=1e-10,atol=1e-16)
    altered = copy.deepcopy(c)
    altered["probe"].pop("plan")
    altered["probe"]["power_w"] = .5
    altered["probe"]["noise_variance"] = 1e-7
    altered["data"]["streams"] = 2
    other = generate(altered,tmp_path/"other")
    ta,tb = read_truth(path),read_truth(other)
    for q in range(2):
        np.testing.assert_array_equal(ta["H"][q],tb["H"][q])
