"""Controlled front illumination of cargo and the physical Rx aperture."""
import numpy as np

from thz_embodied.config import preset
from thz_embodied.rf import channel, pilots
from thz_embodied.world import World, visibility


def controlled_cargo_check(backend_name):
    if backend_name not in ("analytic", "habitat"):
        raise ValueError("explicit analytic or real habitat backend required")
    c = preset("quickstart")
    c["world"]["root_start_m"] = [0., 3., 0.]
    c["array"].update(bs_shape=[1, 1], bs_center_m=[2., 3., 1.03])
    records = []
    snapshots = []
    channels, clean = [], []
    real = False
    for cargo in (True, False):
        c["world"]["robot"]["cargo"] = cargo
        world = World(c)
        snap = world.at(0.)
        snapshots.append(snap)
        backend = None
        try:
            if backend_name == "habitat":
                from thz_embodied.habitat import HabitatBackend
                backend = HabitatBackend(world)
                backend.update(snap)
            v = visibility(world, snap, backend=backend)
            np.testing.assert_array_equal(v["hit"], visibility(world, snap)["hit"])
            if backend is not None:
                evidence = backend.evidence()
                assert evidence["real_habitat_executed"] and evidence["cast_ray_count"] == v["B"].size
                real = True
        finally:
            if backend is not None:
                backend.close()
        frequency = np.array([c["rf"]["fc_hz"]])
        h = channel(world.tx, snap.rx, frequency, v["B"][0],
                    np.zeros(len(world.tx)), np.zeros(len(world.tx)), c["rf"]["fc_hz"])
        p = pilots(h, world.tx_ids, c["probe"]["power_w"], 0., 0, 0)["noiseless_y"]
        records.append({"hit": v["hit"].tolist(), "eta": float(v["eta"][0]),
                        "origin_m": v["ray_origin"].tolist(), "target_m": v["ray_target"].tolist()})
        channels.append(h)
        clean.append(p)
        assert {10, 11, 12, 13} <= {box[0] for box in snap.boxes}
    np.testing.assert_array_equal(snapshots[0].rx, snapshots[1].rx)
    np.testing.assert_array_equal(snapshots[0].rx_rotation_world, snapshots[1].rx_rotation_world)
    count = int(np.count_nonzero(np.asarray(records[0]["hit"]) == 6))
    assert count > 0 and not np.any(np.asarray(records[1]["hit"]) == 6)
    assert records[1]["eta"] > records[0]["eta"]
    delta_h = float(np.linalg.norm(channels[0]-channels[1]))
    delta_p = float(np.linalg.norm(clean[0]-clean[1]))
    assert delta_h > 0 and delta_p > 0
    return {"backend": backend_name, "real_habitat_executed": real,
            "cargo_hit_count": count, "eta_loaded": records[0]["eta"], "eta_absent": records[1]["eta"],
            "channel_delta_norm": delta_h, "pilot_delta_norm": delta_p,
            "rx_pose_unchanged": True, "pallet_retained": True, "rays": records,
            "model": "controlled_ideal_free_space"}
