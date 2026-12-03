"""Check yaw estimation against delivered reports and missing-sample cases."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


def example():
    source = Path(__file__).resolve().parents[1] / "examples" / "causal_orientation.py"
    assert source.exists(), "causal orientation example missing"
    spec = importlib.util.spec_from_file_location("causal_orientation_example", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def events(source=(), arrival=(), yaw=(), ids=None):
    n = len(source)
    return {"event_source_s": np.array(source, float), "event_arrival_s": np.array(arrival, float),
            "event_value": np.column_stack((yaw, np.zeros(n))),
            "event_modality": np.ones(n, dtype=int), "event_valid": np.ones(n, dtype=bool),
            "event_sample_id": np.array(ids if ids is not None else [str(i) for i in range(n)])}


def test_no_sample_is_finite_broad_and_invalid():
    result = example().estimate_yaw(events(), 1., .01)
    assert not result["valid"] and result["sample_count"] == 0
    assert result["latest_source_s"] is None and result["age_s"] is None
    assert np.isfinite(result["yaw_variance_rad2"]) and result["yaw_variance_rad2"] >= np.pi**2


def test_future_arrivals_do_not_change_current_or_historical_result():
    module = example()
    obs = events([0., .2, .4], [.1, .3, 10.], [.1, .2, -2.])
    a = module.estimate_yaw(obs, .5, .01)
    reduced = {k: v[:2] for k, v in obs.items()}
    assert a == module.estimate_yaw(reduced, .5, .01)
    module.estimate_yaw(obs, 11., .01)
    assert a == module.estimate_yaw(obs, .5, .01)
    assert a["valid"] and a["sample_count"] == 2


def test_delayed_out_of_order_samples_recomputed_by_source_and_deduplicated():
    module = example()
    a = events([0., .2, .4], [.1, .8, .5], [.1, .2, .3])
    b = {k: v[[2, 0, 1, 1]] for k, v in a.items()}
    b["event_arrival_s"][-1] = .9
    b["event_value"][-1, 0] = -2.  # Later duplicate cannot replace first delivery.
    assert module.estimate_yaw(a, 1., .01) == module.estimate_yaw(b, 1., .01)
    assert module.estimate_yaw(a, .6, .01)["sample_count"] == 2


def test_wrap_crossing_uses_short_arc_and_dropout_increases_uncertainty():
    module = example()
    obs = events([0., .2, .4], [.01, .21, .41], [3.10, -3.14, -3.10])
    a = module.estimate_yaw(obs, .5, .01, prior_yaw=3.)
    b = module.estimate_yaw(obs, 1.5, .01, prior_yaw=3.)
    assert 0 < a["yaw_rate_radps"] < .5
    assert b["yaw_variance_rad2"] > a["yaw_variance_rad2"]
    assert not module.estimate_yaw(obs, 5., .01)["valid"]


def test_invalid_dropped_sample_cannot_supply_orientation():
    obs = events([0., .2], [.1, .3], [.1, .2])
    obs["event_valid"][:] = False
    assert example().estimate_yaw(obs, .5, .01)["sample_count"] == 0


def test_zero_noise_exact_samples_remain_finite():
    result = example().estimate_yaw(events([0., .2], [.1, .3], [0., 0.]), .5, 0.)
    assert result["valid"] and np.isfinite(result["yaw_variance_rad2"])
    assert result["yaw_variance_rad2"] >= 0


def test_example_cli_runs_in_observation_only_directory(tmp_path):
    from thz_embodied.episode import generate
    from test_episode_v3 import configuration
    source = generate(configuration(), tmp_path / "full")
    public = tmp_path / "public"
    public.mkdir()
    for name in ("observations.json", "observations.npz"):
        shutil.copyfile(source / name, public / name)
    module = example()
    result = subprocess.run([sys.executable, "-B", module.__file__, str(public), "--time", "6.75"],
                            cwd=public, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["valid"] and report["latest_source_s"] <= 6.75
    assert set(p.name for p in public.iterdir()) == {"observations.json", "observations.npz"}


@pytest.mark.parametrize("noise", [-1., float("nan"), float("inf")])
def test_invalid_nominal_noise_is_rejected(noise):
    with pytest.raises(ValueError):
        example().estimate_yaw(events(), 1., noise)
