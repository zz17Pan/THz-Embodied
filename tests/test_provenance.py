"""Check sampled frequencies and distances against declared parameter ranges."""
import copy
import hashlib
import json

import numpy as np
import pytest

from thz_embodied.config import preset
from thz_embodied.episode import compute, generate, validate


def config_with_header(header):
    c = preset("weak-nlos-demo")
    c["sampling"].update(frames=3, dt_s=1.)
    source = c["channel"]["source"]
    source["text"] = header + source["text"]
    source["sha256"] = hashlib.sha256(source["text"].encode("utf-8")).hexdigest()
    return c


def audit_from_compute(c):
    obs, truth, meta = compute(c)
    assert "applicability_audit" in meta["channel_model"]
    return obs, truth, meta["channel_model"]["applicability_audit"]


def test_outside_frequency_and_distance_are_independent_and_actual_geometry_based():
    c = config_with_header("% Valid frequency range: 306-321 GHz\n% Valid distance range: 10 to 38 m\n")
    obs, truth, audit = audit_from_compute(c)
    assert audit["schema"] == "thz-source-applicability-v1"
    assert audit["scope"] == "sampled_frames_and_tones"
    assert audit["measurement_verified"] is False
    assert audit["source_verification"] == "unverified_source_declarations"
    f, d = audit["frequency_ghz"], audit["distance_m"]
    assert f["comparison"] == d["comparison"] == "outside_declared_range"
    assert f["declared_bounds"] == [306., 321.]
    assert d["declared_bounds"] == [10., 38.]
    assert f["outside_count"] == 32 and f["sample_count"] == 32
    assert d["outside_count"] == 3*8 and d["sample_count"] == 3*8
    np.testing.assert_allclose(f["actual_bounds"], [298.0625, 301.9375], rtol=0, atol=0)
    # Compute reference distances from the archived element positions.
    distances = np.sqrt(np.sum((truth["rx_m"].mean(axis=1)[:, None]-truth["subarray_m"][None])**2, axis=-1))
    np.testing.assert_allclose(d["actual_bounds"], [distances.min(), distances.max()], atol=1e-14)
    np.testing.assert_allclose(d["per_subarray_actual_bounds"], np.stack([distances.min(axis=0), distances.max(axis=0)], axis=1), atol=1e-14)
    assert np.mean(obs["frequencies_hz"]) == 300e9
    c["rf"]["fc_hz"] = 313.5e9
    _, _, audit = audit_from_compute(c)
    assert audit["frequency_ghz"]["comparison"] == "within_declared_range"
    assert audit["distance_m"]["comparison"] == "outside_declared_range"
    assert not audit["measurement_verified"]


@pytest.mark.parametrize("header,status", [
    ("", "missing"),
    ("% Valid frequency range: 321-306 GHz\n", "invalid"),
    ("% Valid frequency range: -10 to 20 GHz\n", "invalid"),
    ("% Valid frequency range: unknown GHz\n", "invalid"),
    ("% Valid frequency range: 306-321 MHz\n", "invalid"),
    ("% Valid frequency range: 306-321 GHz\n% Valid frequency range: 290-310 GHz\n", "conflicting"),
])
def test_unknown_invalid_or_conflicting_source_range_is_not_certified(header, status):
    _, _, audit = audit_from_compute(config_with_header(header))
    item = audit["frequency_ghz"]
    assert item["declaration_status"] == status
    assert item["comparison"] == "unknown"
    assert item["declared_bounds"] is None and item["outside_count"] is None
    assert audit["distance_m"]["declaration_status"] == "missing"
    assert audit["measurement_verified"] is False


def test_boundary_inclusion_and_conflicting_distance_header():
    c = config_with_header("% Valid frequency range: 298.0625–301.9375 GHz\n"
                           "% Valid frequency range: 298.0625 to 301.9375 GHz\n"
                           "% Valid distance range: 1 to 5 m\n% Valid distance range: 10 to 38 m\n")
    _, _, audit = audit_from_compute(c)
    assert audit["frequency_ghz"]["comparison"] == "within_declared_range"
    assert audit["frequency_ghz"]["outside_count"] == 0
    assert audit["distance_m"]["declaration_status"] == "conflicting"
    assert audit["distance_m"]["comparison"] == "unknown"


def test_header_scenario_identity_does_not_automatically_certify_measurements():
    c = config_with_header('% Config file for scenario "TWC_CampusStreet_LOS"\n')
    _, _, audit = audit_from_compute(c)
    assert audit["source_basename"] == "synthetic_LOS.conf"
    assert audit["header_scenarios"] == ["TWC_CampusStreet_LOS"]
    assert audit["source_verification"] == "unverified_source_declarations"
    assert not audit["measurement_verified"]


@pytest.mark.parametrize("field", ["measurement_verified", "distance_m", "frequency_ghz"])
def test_full_validation_recomputes_applicability_not_manifest_trust(tmp_path, field):
    c = config_with_header("% Valid frequency range: 306-321 GHz\n% Valid distance range: 10 to 38 m\n")
    p = generate(c, tmp_path)
    meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
    assert "applicability_audit" in meta["channel_model"]
    audit = meta["channel_model"]["applicability_audit"]
    if field == "measurement_verified":
        audit[field] = True
    else:
        audit[field]["comparison"] = "within_declared_range"
    (p / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="applicability"):
        validate(p)


def test_source_header_audit_does_not_change_physical_arrays():
    c = preset("weak-nlos-demo")
    c["sampling"]["frames"] = 3
    a, t, _ = compute(c)
    changed = config_with_header("% Valid frequency range: 306-321 GHz\n% Valid distance range: 10 to 38 m\n")
    changed["sampling"] = copy.deepcopy(c["sampling"])
    b, u, audit = audit_from_compute(changed)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    for key in t:
        np.testing.assert_array_equal(t[key], u[key])
    assert audit["frequency_ghz"]["comparison"] == "outside_declared_range"


def test_in_range_distance_and_all_paper_tones_are_reported():
    c = config_with_header("% Valid frequency range: 290-310 GHz\n% Valid distance range: 1-5 m\n")
    c["sampling"]["frames"] = 1
    c["rf"]["tones"] = 512
    _, _, audit = audit_from_compute(c)
    assert audit["frequency_ghz"]["sample_count"] == 512
    assert audit["frequency_ghz"]["actual_bounds"] == [298.00390625, 301.99609375]
    assert audit["distance_m"]["comparison"] == "within_declared_range"
    assert audit["distance_m"]["outside_count"] == 0
    assert not audit["measurement_verified"]


def test_new_statistical_archive_cannot_drop_required_applicability_audit(tmp_path):
    p = generate(config_with_header(""), tmp_path)
    meta = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
    del meta["channel_model"]["applicability_audit"]
    (p / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="applicability"):
        validate(p)
