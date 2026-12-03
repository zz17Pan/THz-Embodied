import copy
import numpy as np
import pytest
from thz_embodied.config import C0, preset
from thz_embodied.world import World, rotation_z
from thz_embodied.rf import channel, transmit, hybrid_weights, pilots


def test_friis_phase_motion_and_rigid_transform():
    f = np.array([299e9, 301e9])
    tx = np.array([[0., 0, 0], [.1, 0, 0]])
    rx = np.array([[0., 4, 0], [.0005, 4, 0]])
    h = channel(tx, rx, f, np.ones(2), np.zeros(2), np.zeros(2), 300e9)
    d = np.linalg.norm(rx[:, None]-tx[None], axis=-1)
    expected = C0/(4*np.pi*f[:, None, None]*d)*np.exp(-2j*np.pi*f[:, None, None]*d/C0)
    np.testing.assert_allclose(h, expected, rtol=1e-12)
    moved = rx+[0., 1e-5, 0.]
    h2 = channel(tx, moved, f, np.ones(2), np.zeros(2), np.zeros(2), 300e9)
    d2 = np.linalg.norm(moved[:, None]-tx[None], axis=-1)
    np.testing.assert_allclose(h2/h, d/d2*np.exp(-2j*np.pi*f[:, None, None]*(d2-d)/C0), atol=2e-11)
    r = rotation_z(.37)
    transformed = channel(tx@r.T+2, rx@r.T+2, f, np.ones(2), np.zeros(2), np.zeros(2), 300e9)
    np.testing.assert_allclose(transformed, h, rtol=3e-11)
    assert not np.allclose(h[:, 0]/h[:, 1], 1., atol=1e-5)


def test_hardware_reference_and_visibility():
    f = np.array([299e9, 300e9, 301e9])
    args = (np.array([[0.,0,0]]), np.array([[0.,2,0]]), f)
    base = channel(*args, np.ones(1), np.zeros(1), np.zeros(1), 300e9)
    with pytest.raises(ValueError, match="binary"):
        channel(*args, np.array([.25]), np.zeros(1), np.zeros(1), 300e9)
    h = channel(*args, np.ones((1,1),bool), np.array([.2]), np.array([2e-12]), 300e9)
    np.testing.assert_allclose((h/base).ravel(), np.exp(1j*.2-2j*np.pi*(f-300e9)*2e-12))


@pytest.mark.parametrize("ns", [1, 2])
def test_stream_signal_and_power(ns):
    cfg = preset()
    world = World(cfg)
    f, w = hybrid_weights(world.tx_ids, 4, ns, 2)
    h = np.arange(4*32).reshape(4,32)*(.01+.02j)
    s = np.ones(ns, complex)*np.sqrt(.1/ns)
    n = np.arange(4)*(.1+.1j)
    y = transmit(h, f, w, s, n)
    np.testing.assert_allclose(y, w.conj().T@(h@f@s+n))
    assert np.linalg.norm(f, "fro")**2 == pytest.approx(ns)
    assert np.linalg.norm(f@s)**2 == pytest.approx(.1)
    assert np.any(np.abs(y) > 0)
    with pytest.raises(ValueError):
        hybrid_weights(world.tx_ids, 4, 3, 2)


def test_nonorthogonal_noise_covariance():
    rng = np.random.default_rng(813)
    w = np.array([[1, .5j], [.3, .7]], complex)
    sigma2 = .7
    noise = np.sqrt(sigma2/2)*(rng.normal(size=(30000,2))+1j*rng.normal(size=(30000,2)))
    outputs = np.stack([transmit(np.zeros((2,1)),np.ones((1,1)),w,np.zeros(1),n) for n in noise])
    measured = outputs.T@outputs.conj()/len(outputs)
    np.testing.assert_allclose(measured, sigma2*w.conj().T@w, rtol=.03, atol=.012)


def test_controlled_two_spatial_modes():
    # Two widely spaced subarrays with one element each, lambda/2 Rx spacing.
    lam = C0/300e9
    tx = np.array([[-1., 0, 0], [1., 0, 0]])
    rx = np.array([[-lam/4, .3, 0], [lam/4, .3, 0]])
    h = channel(tx, rx, np.array([300e9]), np.ones(2), np.zeros(2), np.zeros(2), 300e9)[0]
    f,w = hybrid_weights(np.array([0,1]), 2, 2, 2)
    sv = np.linalg.svd(w.conj().T@h@f, compute_uv=False)
    print("controlled_effective_singular_values", sv.tolist(), "condition", float(sv[0]/sv[1]))
    assert sv[1]/sv[0] > .05


def test_comb_power_reference_and_observation_independence():
    world = World(preset())
    snap = world.at(0)
    freqs = np.linspace(299e9,301e9,17)
    h = channel(world.tx, snap.rx, freqs, np.ones(32), np.zeros(32), np.zeros(32), 300e9)
    before = h.copy()
    p = pilots(h, world.tx_ids, .4, 0., 0, 5)
    for k in range(8):
        for l,m in enumerate(p["indices"][k]):
            if m >= 0:
                expected = np.sum(h[m,:,world.tx_ids==k]) / np.sqrt(4*4)*np.sqrt(.4)
                assert p["raw_y"][k,l] == pytest.approx(expected)
    pilots(h, world.tx_ids, .2, .1, 2, 9)
    np.testing.assert_array_equal(h, before)
