import json

import numpy as np

from thz_embodied.cli import main
from thz_embodied.config import load_config, validate_config
from thz_embodied.features import read_feature_frame
from thz_embodied.journal import data_budget, journal_config
from thz_embodied.variants import physical_parent


def test_direct_motion_edit_reaches_archive_and_features(tmp_path, capsys):
    # Preserve a complete-task window while keeping this RF check small.
    cfg = journal_config(tones=8, dt_s=8.)
    cfg["world"]["speed_mps"] = .5
    stale_id = cfg["parent_id"]
    path = tmp_path/"edited.json"
    path.write_text(json.dumps(cfg))
    expected = physical_parent(cfg)
    assert expected["parent_id"] != stale_id and expected["sampling"]["frames"] == 4
    for cmd in ("generate","features"):
        out = tmp_path/cmd
        main([cmd,"--config",str(path),"--out",str(out),"--pilot-snr-db","11"])
        response = json.loads(capsys.readouterr().out)
        if cmd == "generate":
            from pathlib import Path
            meta = json.loads((Path(response["episode"])/"manifest.json").read_text())
            assert meta["config"]["sampling"] == expected["sampling"]
            assert meta["config"]["probe"]["power_w"] > cfg["probe"]["power_w"]
            assert meta["data_budget"] == data_budget(cfg)
        else:
            meta = json.loads((out/"features.json").read_text())
            assert meta["frames"] == 4
            assert float(read_feature_frame(out,3)["time_s"]) == 24.
        assert meta["parent_id"] == expected["parent_id"]


def test_partial_and_explicit_clock_and_reference(tmp_path,capsys):
    user = {"world":{"speed_mps":.35}, "sampling":{"dt_s":.04}, "probe":{"snr_db_levels":[-3., 7.]}}
    path = tmp_path/"user.json"
    path.write_text(json.dumps(user))
    main(["parent-config","--config",str(path),"--speed",".50"])
    cfg = json.loads(capsys.readouterr().out)
    assert cfg == journal_config(user,speed_mps=.50)
    assert cfg["sampling"] == {"window":"complete_task","dt_s":.04,"frames":591}
    other = validate_config(load_config({"world":{"rx_mount":{"translation_m":[-0.,-.32,.311749481145]}}}),streaming=True)
    assert other["parent_id"] == journal_config()["parent_id"]
    main(["reference-snr","--config",str(path),"--snr-db","-9","9"])
    result = json.loads(capsys.readouterr().out)
    np.testing.assert_array_equal(result["snr_db"],[-9.,9.])

