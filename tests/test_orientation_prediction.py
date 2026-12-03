"""Compare the pilot from a candidate pose with a controlled channel."""
import importlib.util
from pathlib import Path

import numpy as np

from thz_embodied.episode import compute
from thz_embodied.observations import metadata_from_episode
from thz_embodied.world import World, visibility
from test_episode_v3 import configuration


def example(name="orientation_sensitivity"):
    path = Path(__file__).resolve().parents[1] / "examples" / (name+".py")
    assert path.exists(), "orientation prediction example missing"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    c = configuration()
    c["probe"]["noise_variance"] = 0.
    world = World(c)
    snapshots = [world.at(t*c["sampling"]["dt_s"]) for t in range(3)]
    geometry = [visibility(world,s) for s in snapshots]
    mask = np.ones((3,*geometry[0]["B"].shape), dtype=bool)
    override = {"eta": np.ones((3,len(world.centers))), "B":mask,
                "hit":np.full(mask.shape,-1,dtype=np.int16),
                "visibility_geometry_id":[v["geometry_id"] for v in geometry]}
    _, truth, meta = compute(c, override)
    meta["files"] = {"observations.npz": "0"*64}
    return metadata_from_episode(meta), truth


def test_explicit_pose_public_geometry_reconstructs_controlled_pilots():
    module = example()
    meta, truth = fixture()
    for i in range(3):
        prediction = module.predict_pilots(meta, truth["rx_reference_m"][i], truth["heading_rad"][i])
        np.testing.assert_allclose(prediction, truth["pilot_noiseless_y"][i], rtol=1e-10, atol=1e-17)


def test_rotation_at_fixed_position_changes_fixed_combiner_prediction():
    module = example()
    meta, _ = fixture()
    a = module.predict_pilots(meta, [1.25, 3., 1.7], 0.)
    b = module.predict_pilots(meta, [1.25, 3., 1.7], np.pi/2)
    assert np.linalg.norm(a-b) > .01*np.linalg.norm(a)


def test_yaw_quadrature_moments_zero_and_nonzero_uncertainty():
    module = example()
    meta, _ = fixture()
    ref = [1.25, 3., 1.7]
    exact = module.orientation_moments(meta, ref, .3, 0.)
    np.testing.assert_array_equal(exact["mean"], module.predict_pilots(meta, ref, .3))
    np.testing.assert_array_equal(exact["covariance"], 0.)
    uncertain = module.orientation_moments(meta, ref, .3, .04)
    cov = uncertain["covariance"]
    np.testing.assert_allclose(cov, cov.conj().T, rtol=1e-12, atol=1e-25)
    assert np.linalg.eigvalsh(cov).min() >= -1e-12*np.trace(cov).real
    assert np.trace(cov).real > 0
    assert uncertain["pseudo_covariance"].shape == cov.shape


def test_oracle_named_separately_and_does_not_mutate_observations(tmp_path):
    from thz_embodied.episode import generate, file_hash
    source = generate(configuration(), tmp_path)
    before = file_hash(source / "observations.npz")
    result = example("oracle_orientation").oracle_yaw(source, 1)
    assert result["oracle"] is True and result["yaw_variance_rad2"] == 0.
    assert file_hash(source / "observations.npz") == before
