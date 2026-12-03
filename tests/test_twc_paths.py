import copy
from pathlib import Path

import numpy as np
import pytest

from thz_embodied.config import C0
from thz_embodied.twc_config import TWCScenarioConfig
from thz_embodied.twc_paths import generate_paths, realize_paths, pathpar_view


def inputs():
    cfg = TWCScenarioConfig("synthetic_LOS", Path("synthetic.conf"),
                            {"PL_A": 20., "PL_B": 32.4, "NumClusters": 4}, {}, ())
    lsf = {"KF_dB": np.array([10., 0., 20.]), "SF_dB": np.zeros(3),
           "DS_s": np.full(3, 1e-8)}
    for key in ("AS_D_deg", "AS_A_deg", "ES_D_deg", "ES_A_deg"):
        lsf[key] = np.full(3, 5.)
    return cfg, np.array([0.,0.,0.]), np.array([[0.,4.,0.]]*3), lsf


def test_path_budget_los_anchor_and_seven_column_view():
    cfg, tx, rx, lsf = inputs()
    paths = generate_paths(cfg, tx, rx, lsf, 313.5e9, seed=4, max_nlos=3, power_cap=.25)
    gain = paths["gain_complex"]
    ratio = np.sum(abs(gain[:,1:])**2, axis=1)/abs(gain[:,0])**2
    np.testing.assert_allclose(ratio, [.1, .25, .01])
    los = generate_paths(cfg, tx, rx, lsf, 313.5e9, seed=4, max_nlos=0, power_cap=.25)
    np.testing.assert_array_equal(los["gain_complex"][:,0], gain[:,0])
    np.testing.assert_allclose(gain[:,0], gain[0,0], rtol=0, atol=0)
    assert np.all(paths["toa_s"][:,1:] > paths["toa_s"][:,:1])
    view = pathpar_view(paths)
    assert view.shape == (3,4,7)
    np.testing.assert_allclose(view[:,:,0], paths["toa_s"]*1e9)
    np.testing.assert_allclose(view[:,:,5]*np.exp(1j*view[:,:,6]), gain)
    assert np.all(paths["cluster_id"][:,1:] == [1,2,3])


def test_snapshot_nlos_is_explicit_but_los_does_not_reset():
    cfg, tx, rx, lsf = inputs()
    lsf["KF_dB"][:] = 10.
    a = generate_paths(cfg, tx, rx, lsf, 300e9, seed=8)
    b = generate_paths(cfg, tx, rx, lsf, 300e9, seed=8)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(a["gain_complex"][:,0], np.full(3,a["gain_complex"][0,0]))
    assert not np.array_equal(a["gain_complex"][0,1:], a["gain_complex"][1,1:])


def test_los_phase_uses_true_element_distances_without_double_pathloss():
    cfg, ref, centers, lsf = inputs()
    paths = generate_paths(cfg, ref, centers, lsf, 300e9, seed=5, max_nlos=0)
    tx = np.array([[-.00025,0.,0.],[.00025,0.,0.]])
    rx = np.array([[-.00025,4.,0.],[.00025,4.,0.]])
    f = np.array([299e9,300e9,301e9])
    h = realize_paths(tx, rx, f, paths, 0, ref, centers[0], np.ones(2), np.zeros(2), np.zeros(2), 300e9)
    d = np.linalg.norm(rx[:,None]-tx[None],axis=-1)
    expected = paths["gain_complex"][0,0]*(4/d)[None]*(300e9/f)[:,None,None]*np.exp(-2j*np.pi*f[:,None,None]*d/C0)
    np.testing.assert_allclose(h, expected, rtol=1e-12)
    assert np.any(abs(h[:,0]-h[:,1]) > 1e-12)


def test_nlos_arrival_departure_and_hardware_match_scalar_reference():
    cfg, ref, centers, lsf = inputs()
    p = generate_paths(cfg,ref,centers,lsf,300e9,seed=5,max_nlos=1)
    p["gain_complex"][0] = [0., 2e-5*np.exp(.4j)]
    p["toa_s"][0,1] = 20e-9
    p["aod_rad"][0,1], p["eod_rad"][0,1] = 0., 0.
    p["aoa_rad"][0,1], p["eoa_rad"][0,1] = np.pi/2, 0.
    tx = np.array([[-.0003,0.,0.],[.0003,0.,0.]])
    rx = centers[0]+np.array([[0.,-.0002,0.],[0.,.0002,0.]])
    f = np.array([299e9,301e9]); phi=np.array([.1,-.2]); skew=np.array([0.,1e-12])
    h = realize_paths(tx,rx,f,p,0,ref,centers[0],np.zeros(2),phi,skew,300e9)
    expected = np.empty_like(h)
    for m,freq in enumerate(f):
        for r in range(2):
            for t in range(2):
                delay = 20e-9-tx[t,0]/C0-(rx[r,1]-4.)/C0
                expected[m,r,t] = (300e9/freq)*p["gain_complex"][0,1]*np.exp(-2j*np.pi*freq*delay+1j*phi[t]-2j*np.pi*(freq-300e9)*skew[t])
    np.testing.assert_allclose(h,expected,rtol=2e-11)
    assert not np.allclose(h[:,0]/h[:,1],1.)
    # Swapping receiver elements should permute the rows of H.
    swapped=realize_paths(tx,rx[::-1],f,p,0,ref,centers[0],np.zeros(2),phi,skew,300e9)
    np.testing.assert_array_equal(swapped,h[:,::-1])


def test_blockage_changes_only_direct_component_and_preserves_paths():
    cfg, ref, centers, lsf = inputs()
    p = generate_paths(cfg,ref,centers,lsf,300e9,seed=9)
    before=copy.deepcopy(p)
    tx=np.array([[0.,0.,0.]]); rx=np.array([[0.,4.,0.]])
    args=(tx,rx,np.array([300e9]),p,0,ref,centers[0])
    clear=realize_paths(*args,np.ones(1),np.zeros(1),np.zeros(1),300e9)
    blocked=realize_paths(*args,np.zeros(1),np.zeros(1),np.zeros(1),300e9)
    assert np.any(abs(blocked)>0)
    expected=p["gain_complex"][0,0]*np.exp(-2j*np.pi*300e9*4/C0)
    np.testing.assert_allclose(clear-blocked,expected,rtol=1e-12)
    for key in p:
        np.testing.assert_array_equal(p[key],before[key])


@pytest.mark.parametrize("change", ["nan", "missing_angle", "bad_clusters"])
def test_invalid_path_sources_are_rejected(change):
    cfg,ref,rx,lsf=inputs()
    if change=="nan": lsf["DS_s"][0]=np.nan
    elif change=="missing_angle": del lsf["AS_A_deg"]
    else: cfg.values["NumClusters"]=2.5
    with pytest.raises(ValueError):
        generate_paths(cfg,ref,rx,lsf,300e9,seed=1)



def test_path_angles_are_independent_of_input_buffer_alignment():
    import math
    from thz_embodied.twc_paths import _angles

    vectors = np.random.default_rng(291).normal(size=(1223, 3))
    expected = np.array([(math.atan2(y, x), math.atan2(z, math.hypot(x, y)))
                         for x, y, z in vectors]).T
    buffer = np.empty((len(vectors)+4, 3))
    for offset in range(4):
        shifted = buffer[offset:offset+len(vectors)]
        shifted[:] = vectors
        np.testing.assert_array_equal(_angles(shifted), expected)
