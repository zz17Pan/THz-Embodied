"""Recompute the paper's visibility experiment from element-pair geometry."""
from copy import deepcopy
from importlib.resources import files
import json
from pathlib import Path

import numpy as np

from .journal import journal_config
from .motion import primitive_durations
from .world import World, visibility


def recipe():
    resource = files("thz_embodied").joinpath("resources/figure2.json")
    return json.loads(resource.read_text("utf-8"))


def configurations(tones=None):
    r = recipe()
    pallet = journal_config(route=r["route"], layout=r["layout"], cargo=False,
                            dt_s=r["sampling"]["dt_s"], tones=tones, **r["motion_params"])
    pallet["world"]["robot"].update(pallet=True, cargo_size_m=list(r["cargo_size_m"]))
    loaded = deepcopy(pallet)
    loaded["world"]["robot"]["cargo"] = True
    return pallet, loaded


def reference_matrix():
    with files("thz_embodied").joinpath("resources/figure2-reference.npz").open("rb") as f:
        with np.load(f, allow_pickle=False) as z:
            return dict(z)


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [[int(a), int(b-1)] for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def recompute():
    r = recipe()
    worlds = [World(c, streaming=True) for c in configurations()]
    p, l = worlds
    np.testing.assert_array_equal(p.tx, l.tx)
    dt = p.config["sampling"]["dt_s"]
    times = np.arange(p.config["sampling"]["frames"]) * dt
    values = np.empty((2, len(times), len(p.centers)))
    phase = np.empty(len(times), dtype=int)
    added = np.zeros(len(times), dtype=int)
    recovered = np.zeros_like(added)
    cargo_id, = [i for i, role in l.part_roles.items() if role == "cargo"]
    for q, t in enumerate(times):
        a, b = p.at(t), l.at(t)
        for key in ("root", "root_velocity", "heading", "yaw_rate", "lift", "lift_rate",
                    "rx_reference", "rx_reference_velocity", "rx_rotation_world", "rx", "task"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        phase[q] = a.task
        va, vb = visibility(p, a), visibility(l, b)
        for row, v in enumerate((va, vb)):
            values[row, q] = v["eta"]
        # Independent energy reduction uses the physical array coordinates.
        delta = a.rx[None, :, None, :] - p.tx.reshape(len(p.centers), 1, -1, 3)
        weights = 1 / np.sum(delta*delta, axis=-1)
        for v in (va, vb):
            expected = np.sum(weights*v["B"], axis=(1, 2)) / weights.sum(axis=(1, 2))
            np.testing.assert_allclose(v["eta"], expected, atol=1e-12, rtol=0)
        new = va["B"] & ~vb["B"]
        if np.any(vb["hit"][new] != cargo_id):
            raise ValueError(f"unexpected first hit on an added blockage at frame {q}")
        added[q] = new.sum()
        recovered[q] = np.count_nonzero(~va["B"] & vb["B"])
    result = dict(time_s=times, phase=phase, pallet=values[0], loaded=values[1],
                  added=added, recovered=recovered)
    reference = reference_matrix()
    for key in ("pallet", "loaded"):
        np.testing.assert_allclose(result[key], reference[key], atol=1e-12, rtol=0)
    for key in ("time_s", "phase", "added", "recovered"):
        np.testing.assert_array_equal(result[key], reference[key])
    selected = np.rint(np.array(r["selected_snapshot_times_s"])/dt).astype(int)
    snapshot_error = 0.
    for q, (label, expected) in zip(selected, sorted(r["snapshot_values"].items())):
        for key in ("pallet", "loaded"):
            diff = result[key][q] - expected[key]
            np.testing.assert_allclose(diff, 0, atol=1e-12, rtol=0, err_msg=label)
            snapshot_error = max(snapshot_error, float(np.abs(diff).max()))
    significant = np.max(np.abs(values[0]-values[1]), axis=1) >= .10
    tail = times > 32.
    lift = values[0, phase == 1]
    durations = primitive_durations(p.config["world"])
    summary = dict(recipe=r["candidate_id"], backend="analytic", frames_per_load=len(times),
                   dt_s=dt, last_frame_s=float(times[-1]), continuous_end_s=durations["total_s"],
                   pairs_per_frame=int(np.prod(va["B"].shape)), added_frames=int(np.count_nonzero(added)),
                   first_hits_on_newly_blocked_links={"cargo": int(added.sum())},
                   reverse_links=int(recovered.sum()), significant_frames=int(significant.sum()),
                   inclusive_frame_intervals=_runs(significant),
                   inclusive_time_intervals_s=[[float(times[a]), float(times[b])] for a,b in _runs(significant)],
                   snapshot_frames=selected.tolist(), snapshot_added_links=added[selected].tolist(),
                   snapshots_compared=2*len(selected)*len(p.centers), snapshot_max_error=snapshot_error,
                   matrix_max_error=max(float(abs(result[k]-reference[k]).max()) for k in ("pallet","loaded")),
                   all_clear_tail_frames=int(tail.sum()),
                   near_blackout_frames=[int(np.count_nonzero(row.max(1) <= .01)) for row in values],
                   pallet_lift_mean=float(lift.mean()), pallet_lift_occluded_mean=float(lift[lift < .99].mean()),
                   pallet_lift_min=float(lift.min()))
    np.testing.assert_array_equal([len(times), tail.sum(), (added > 0).sum(), added.sum(), recovered.sum(),
                                   significant.sum()], [1722,121,344,1617708,0,341])
    np.testing.assert_array_equal(values[:, tail], 1)
    np.testing.assert_array_equal(summary["inclusive_frame_intervals"], [[1094,1287],[1389,1535]])
    np.testing.assert_array_equal(added[selected], [0,0,7728,4776])
    np.testing.assert_array_equal(summary["near_blackout_frames"], [0,0])
    targets = r["verification_targets"]
    for name, key in (("pallet_lift_mean","lift_phase_mean_visibility_pallet"),
                      ("pallet_lift_occluded_mean","lift_phase_mean_occluded_visibility_pallet"),
                      ("pallet_lift_min","lift_phase_min_visibility_pallet")):
        np.testing.assert_allclose(summary[name], targets[key], atol=1e-12, rtol=0)
    return result, summary


def plot(matrix, directory, full_time=False):
    """Draw the two manuscript panels from saved matrices, with the original grid."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install thz-embodied-dataset[plot] to render Figure 2") from error
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    times = matrix["time_s"]
    dt = times[1]-times[0]
    stop = float(times[-1]) if full_time else 32.
    shots = recipe()["selected_snapshot_times_s"]
    d = primitive_durations(configurations()[0]["world"])
    bounds = np.r_[0., np.cumsum([d["travel_out_s"], d["lift_s"], d["turn_s"], d["return_s"]])]
    cmap = plt.get_cmap("viridis")
    fig = plt.figure(figsize=(6.6, 3.65), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1,.034])
    axes = [fig.add_subplot(grid[i, 0]) for i in range(2)]
    for ax, key, title in zip(axes, ("pallet", "loaded"), ("Unloaded (pallet only)", "Loaded")):
        im = ax.imshow(matrix[key].T, origin="lower", aspect="auto", interpolation="nearest",
                       cmap=cmap, vmin=0, vmax=1, extent=[-dt/2,times[-1]+dt/2,.5,8.5])
        ax.set(xlim=(0,stop), ylabel="Subarray index", yticks=range(1,9))
        ax.set_title(title, loc="left", fontsize=10, pad=3)
        for t, letter in zip(shots, "ABCD"):
            ax.axvline(t, color="white", lw=.75, ls="--")
            ax.text(t, 8.33, letter, va="top", ha="center", color="white", fontsize=8,
                    bbox=dict(facecolor=".15", alpha=.72, edgecolor="none", pad=.8))
        for t in bounds[1:-1]:
            ax.axvline(t, color="white", lw=.6, ls=":")
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_xticks(np.arange(0,stop+.01,4))
    for start, end, name in zip(bounds[:-1],bounds[1:],("Travel","Lift","Turn","Return")):
        axes[0].text((start+min(end,stop))/2,1.24,name,transform=axes[0].get_xaxis_transform(),
                     ha="center", fontsize=9)
    fig.colorbar(im,cax=fig.add_subplot(grid[:,1]),label="LoS visibility")
    fig.savefig(directory/"Fig_visibility_time.pdf", bbox_inches="tight")
    plt.close(fig)
    fig = plt.figure(figsize=(6.6, 1.85), layout="constrained")
    grid = fig.add_gridspec(2, 5, width_ratios=[1,1,1,1,.12])
    for i, key in enumerate(("pallet","loaded")):
        for j, t in enumerate(shots):
            ax = fig.add_subplot(grid[i,j])
            cells = matrix[key][int(round(t/dt))].reshape(2,4)
            im = ax.imshow(cells, cmap=cmap, vmin=0, vmax=1, origin="lower", interpolation="nearest")
            for z,x in np.ndindex(2,4):
                lum = np.dot(cmap(cells[z,x])[:3], [.2126,.7152,.0722])
                ax.text(x,z,str(1+4*z+x),va="center",ha="center",fontsize=8,
                        color="white" if lum < .45 else "black")
            ax.set(xticks=[],yticks=[])
            if not i:
                ax.set_title(f"{'ABCD'[j]}: {t:.2f} s",fontsize=9)
            if not j:
                ax.text(-.06, .5, ("Pallet only","Loaded")[i], transform=ax.transAxes,
                        ha="right", va="center", fontsize=9)
    fig.colorbar(im,cax=fig.add_subplot(grid[:,4]),label="LoS visibility")
    fig.savefig(directory/"Fig_visibility_snapshots.pdf", bbox_inches="tight")
    plt.close(fig)


def run(out, *, plot_only=False, matrix=None, full_time=False, no_plot=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if plot_only:
        if matrix is None:
            data = reference_matrix()
        else:
            with np.load(matrix, allow_pickle=False) as archive:
                data = dict(archive)
        summary = {"mode":"redraw", "frames_per_load":len(data["time_s"])}
    else:
        data, summary = recompute()
        np.savez_compressed(out/"visibility.npz", **data)
        (out/"results.json").write_text(json.dumps(summary, indent=2)+"\n")
    if not no_plot:
        plot(data, out, full_time)
    return summary

