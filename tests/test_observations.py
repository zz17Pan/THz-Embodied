"""Validate observation exports through their public files and APIs."""
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from thz_embodied import episode as ep
from thz_embodied.config import preset


@pytest.fixture
def episode(tmp_path):
    c = preset("weak-nlos-demo")
    c["sampling"]["frames"] = 3
    return ep.generate(c, tmp_path / "full")


def rewrite_observations(path, transform):
    with np.load(path / "observations.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    transform(arrays)
    np.savez_compressed(path / "observations.npz", **arrays)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["observations.npz"] = ep.file_hash(path / "observations.npz")
    manifest["arrays"]["observations"] = {
        key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()}
    public = path / "observations.json"
    if public.exists():
        metadata = json.loads(public.read_text(encoding="utf-8"))
        metadata["archive_sha256"] = manifest["files"]["observations.npz"]
        public.write_text(json.dumps(metadata), encoding="utf-8")
        manifest["files"][public.name] = ep.file_hash(public)
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_legacy_manifest_and_observation_only_need_no_truth(episode, tmp_path):
    output = tmp_path / "legacy-view"
    output.mkdir()
    for name in ("manifest.json", "observations.npz"):
        shutil.copyfile(episode / name, output / name)
    obs = ep.read_observations(output)
    assert obs["pilot_raw_y"].shape == (3, 8, 4)
    assert not (output / "truth.npz").exists()
    # Full offline validation must still require all declared files.
    with pytest.raises((ValueError, FileNotFoundError)):
        ep.validate(output)


def test_public_only_distribution_has_no_recipe(episode, tmp_path):
    public = episode / "observations.json"
    assert public.exists()
    metadata = json.loads(public.read_text(encoding="utf-8"))
    assert set(metadata) == {"schema", "archive_sha256", "parent_id", "split", "sampling", "rf", "array", "probe", "probe_rule", "receiver", "sensors"}
    assert set(metadata["rf"]) == {"fc_hz", "bandwidth_hz", "tones"}
    assert "world" not in metadata and "seed" not in metadata and "source" not in metadata
    output = tmp_path / "public-only"
    output.mkdir()
    for name in ("observations.json", "observations.npz"):
        shutil.copyfile(episode / name, output / name)
    # The observation reader uses the two observation files.
    with patch.object(ep, "validate", side_effect=AssertionError("offline validation forbidden")), \
         patch.object(ep, "compute", side_effect=AssertionError("regeneration forbidden")):
        obs = ep.read_observations(output, frame=1)
        result = ep.validate_observations(output)
    assert result["ok"] and result["frames"] == 3
    assert obs["pilot_raw_y"].shape == (8, 4)
    assert np.all(obs["event_frame"] == 1)


@pytest.mark.parametrize("field", ["H", "eta", "root_m", "path_gain_complex", "pilot_noiseless_y", "event_oracle"])
def test_unknown_or_privileged_fields_rejected_even_with_matching_inventories(episode, field):
    rewrite_observations(episode, lambda a: a.update({field: np.zeros((3, 2))}))
    with pytest.raises(ValueError, match="observation.*field"):
        ep.read_observations(episode, frame=1)
    with pytest.raises(ValueError, match="observation.*field"):
        ep.validate(episode)


@pytest.mark.parametrize("field,change", [
    ("event_frame", lambda a: a.astype(np.float64)),
    ("event_value_mask", lambda a: a.astype(np.int64)),
    ("event_source_s", lambda a: a[:-1]),
    ("event_value", lambda a: a[:, :1]),
    ("pilot_noise_variance", lambda a: np.array([a.item()])),
    ("pilot_raw_y", lambda a: a.astype(np.complex64)),
    ("pilot_power_w", lambda a: np.array(-1.)),
    ("event_modality", lambda a: np.full_like(a, 99)),
    ("event_age_s", lambda a: a + 1),
])
def test_observation_semantic_and_dtype_contract(episode, field, change):
    rewrite_observations(episode, lambda a: a.update({field: change(a[field])}))
    with pytest.raises(ValueError):
        ep.read_observations(episode)


def test_reader_validates_once_and_returns_defensive_frame_copies(episode, monkeypatch):
    from thz_embodied.observations import ObservationReader
    import thz_embodied.observations as module
    with patch.object(module, "validate_arrays", wraps=module.validate_arrays) as check:
        reader = ObservationReader(episode)
        whole = reader.read()
        for frame in range(len(reader)):
            part = reader.read(frame)
            selected = whole["event_frame"] == frame
            for key, array in whole.items():
                expected = array[selected] if key.startswith("event_") else (
                    array[frame] if key in ("time_s", "pilot_raw_y", "pilot_mask") else array)
                np.testing.assert_array_equal(part[key], expected)
        assert check.call_count == 1
        first = reader.read(0)
        first["pilot_raw_y"][:] = 123.
        assert not np.all(reader.read(0)["pilot_raw_y"] == 123.)
        # Subsequent reads use the in-memory snapshot.
        monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(AssertionError("reload")))
        assert reader.read(2)["pilot_raw_y"].shape == (8, 4)
    for invalid in (-1, 3, True, 1.2):
        with pytest.raises(ValueError, match="frame"):
            reader.read(invalid)


def test_public_metadata_rejects_privileged_extension(episode):
    public = episode / "observations.json"
    assert public.exists()
    metadata = json.loads(public.read_text(encoding="utf-8"))
    metadata["world"] = {"root_start_m": [0, 3, 0]}
    public.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        ep.read_observations(episode)


@pytest.mark.parametrize("tones,dropout", [(3, 0.), (10, 1.)])
def test_integer_numeric_config_empty_events_and_comb_padding(tmp_path, tones, dropout):
    from thz_embodied.observations import ObservationReader
    c = preset()
    c["sampling"].update(frames=2, dt_s=1)
    c["rf"]["tones"] = tones
    c["probe"].update(power_w=1, noise_variance=0, comb_offset=-1)
    c["events"].update(period_s=[1]*5, dropout=dropout)
    path = ep.generate(c, tmp_path / "edge")
    reader = ObservationReader(path)
    obs = reader.read()
    assert obs["time_s"].dtype == np.float64
    assert obs["pilot_power_w"].dtype == np.float64
    assert np.count_nonzero(obs["pilot_mask"][0]) == tones
    assert not np.any(obs["pilot_raw_y"][~obs["pilot_mask"]])
    if dropout == 1:
        assert len(obs["event_frame"]) == 0
        assert reader.read(1)["event_value"].shape == (0, 2)
    assert ep.replay(path)["max_absolute_error"] <= 1e-18


def test_corrupt_truth_does_not_prevent_observation_validation(episode, capsys):
    from thz_embodied.cli import main
    (episode / "truth.npz").write_bytes(b"injected corruption in test fixture only")
    main(["validate-observations", str(episode)])
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["scope"] == "observations_only"
    main(["inspect", str(episode)])
    assert "H" not in json.loads(capsys.readouterr().out)["observation_fields"]
    with pytest.raises(ValueError, match="hash"):
        ep.validate(episode)


def test_reader_snapshot_is_stable_but_new_reader_detects_archive_change(episode):
    from thz_embodied.observations import ObservationReader
    reader = ObservationReader(episode)
    before = reader.read(1)
    (episode / "observations.npz").write_bytes(b"injected corruption in test fixture only")
    np.testing.assert_array_equal(reader.read(1)["pilot_raw_y"], before["pilot_raw_y"])
    with pytest.raises(ValueError, match="hash"):
        ObservationReader(episode)


@pytest.mark.parametrize("field", ["event_sample_id", "frequencies_hz", "pilot_indices"])
def test_missing_required_fields_rejected(episode, field):
    rewrite_observations(episode, lambda a: a.pop(field))
    with pytest.raises(ValueError, match="observation.*field"):
        ep.read_observations(episode)


@pytest.mark.parametrize("section", ["rf", "probe", "array", "sampling"])
def test_public_metadata_nested_extension_rejected(episode, section):
    path = episode / "observations.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta[section]["privileged"] = 1
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        ep.read_observations(episode)
