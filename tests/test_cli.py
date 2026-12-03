import json
from pathlib import Path

import numpy as np
import pytest

from thz_embodied import cli
from thz_embodied.config import preset
from thz_embodied.cli import main


def test_cli_configuration(capsys):
    main(["config","quickstart"])
    assert json.loads(capsys.readouterr().out)["rf"]["fc_hz"] == 300e9


@pytest.mark.parametrize("source,initial,requested,expected", [
    ("preset", "los_plus_weak_nlos", "los_only", "los_only"),
    ("preset", "los_plus_weak_nlos", None, "los_plus_weak_nlos"),
    ("json", "los_plus_weak_nlos", "los_only", "los_only"),
    ("json", "los_only", "los_plus_weak_nlos", "los_plus_weak_nlos"),
    ("json", "los_only", None, "los_only"),
    ("json", "los_plus_weak_nlos", None, "los_plus_weak_nlos"),
    ("external", "los_plus_weak_nlos", "los_only", "los_only"),
    ("external", "los_only", "los_plus_weak_nlos", "los_plus_weak_nlos"),
    ("external", "los_only", None, "los_plus_weak_nlos"),
])
def test_cli_channel_override_changes_actual_paths(tmp_path, capsys, monkeypatch,
                                                  source, initial, requested, expected):
    c = preset("weak-nlos-demo")
    c["sampling"]["frames"] = 2
    c["channel"]["mode"] = initial
    args = ["generate", "--out", str(tmp_path / "output")]
    if source == "preset":
        # Keep the real preset fields and real generator; bound this test to two frames.
        monkeypatch.setattr(cli, "preset", lambda name: c)
        args += ["--preset", "weak-nlos-demo"]
    else:
        path = tmp_path / "input.json"
        path.write_text(json.dumps(c), encoding="utf-8")
        args += ["--config", str(path)]
    if source == "external":
        conf = tmp_path / "synthetic_LOS.conf"
        conf.write_text(c["channel"]["source"]["text"], encoding="utf-8")
        args += ["--twc-conf", str(conf)]
    if requested is not None:
        args += ["--channel-mode", requested]
    main(args)
    path = Path(json.loads(capsys.readouterr().out)["episode"])
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert meta["config"]["channel"]["mode"] == expected
    assert meta["capabilities"]["weak_nlos"] == (expected == "los_plus_weak_nlos")
    with np.load(path / "truth.npz", allow_pickle=False) as truth:
        gain = truth["path_gain_complex"]
        if expected == "los_only":
            assert gain.shape[-1] == 1
            assert np.sum(abs(gain[..., 1:]) ** 2) == 0
        else:
            assert gain.shape[-1] == 4
            assert np.all(np.sum(abs(gain[..., 1:]) ** 2, axis=-1) > 0)


@pytest.mark.parametrize("mode", ["los_only", "los_plus_weak_nlos"])
def test_cli_channel_override_without_statistical_source_is_error(tmp_path, capsys, mode):
    with pytest.raises(SystemExit) as error:
        main(["generate", "--preset", "quickstart", "--channel-mode", mode,
              "--out", str(tmp_path / "output")])
    assert error.value.code == 2
    assert "--channel-mode requires" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()
