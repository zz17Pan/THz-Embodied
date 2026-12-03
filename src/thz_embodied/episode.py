"""Versioned NPZ observations/truth, immutable publication and deterministic replay."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import numpy as np
from . import __version__
from .config import canonical, digest, realization_key, seed_for, validate_config, resource_estimate
from .world import World, visibility, ray_targets, RAY_RULE
from .events import generate_events, event_bins
from .rf import channel, pilots, signal_example
from .probing import weights as probing_weights
from .storage import ChannelBlocks, ChannelWriter
from .phase import phase_state
from .observations import (ObservationReader, validate_observations,
                           metadata_from_episode, validate_arrays)

SCHEMA = "thz-embodied-episode-v3"
PREVIOUS_SCHEMA = "thz-embodied-episode-v2"
LEGACY_SCHEMA = "thz-embodied-episode-v1"
CHUNK_SCHEMA = "thz-embodied-episode-v4"


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def split_for(parent_id):
    bucket = int(digest(["split-v1",parent_id])[:8],16)%10
    return "train" if bucket < 7 else ("val" if bucket < 8 else "test")


def code_id():
    root = Path(__file__).parent
    return digest([[p.relative_to(root).as_posix(),file_hash(p)] for p in sorted(root.rglob("*.py"))])


def physical_id(config, implementation=None):
    """Physical recipe identity, independent of output storage and display name."""
    return digest([implementation or code_id(), {k:v for k,v in config.items() if k not in ("storage","name")}])


def generate_observations(config, observer, *, labels=(), label_consumer=None):
    """Call observer(frame) synchronously with newly available public inputs only."""
    if not callable(observer) or (label_consumer is not None and not callable(label_consumer)):
        raise TypeError("expected a callable consumer")
    if set(labels)-{"rx_reference_m","rx_reference_velocity_mps","eta"} or bool(labels) != (label_consumer is not None):
        raise ValueError("select supported labels and provide their separate consumer")
    return _run(config, observer=observer, labels=labels, label_consumer=label_consumer)


def compute(config, visibility_override=None, channel_directory=None, channel_consumer=None):
    return _run(config, visibility_override, channel_directory, channel_consumer)


def _run(config, visibility_override=None, channel_directory=None, channel_consumer=None,
         *, observer=None, label_consumer=None, labels=()):
    streaming = observer is not None
    c = validate_config(config, streaming=streaming)
    world = World(c, streaming=streaming)
    if not streaming and "storage" in c and channel_directory is None and channel_consumer is None:
        raise ValueError("chunked compute requires channel_directory; use generate for managed storage")
    if channel_consumer is not None and channel_directory is not None:
        raise ValueError("choose channel storage or streaming consumer, not both")
    q = c["sampling"]["frames"]
    times = np.arange(q, dtype=float)*c["sampling"]["dt_s"]
    rf = c["rf"]
    freqs = rf["fc_hz"]+(np.arange(rf["tones"])-(rf["tones"]-1)/2)*rf["bandwidth_hz"]/rf["tones"]
    backend = None
    writer = (ChannelWriter(channel_directory, (q, rf["tones"], len(world.rx_local), len(world.tx)),
                            c["storage"]["channel_chunk_frames"]) if not streaming and "storage" in c and channel_consumer is None else None)
    snapshots, vis, hs, ps, data, phases, delays = [],[],[],[],[],[],[]
    domains = ("pilot", "data", "hardware")
    seeds = {domain:seed_for(c["seed"],realization_key(c),domain) for domain in domains}
    phase_truth, phase_report = phase_state(c, len(world.centers), times)
    statistical_paths, lsf, channel_info = None, None, None
    if "channel" in c:
        from .twc_config import validate_channel
        from .twc_lsf import sample_lsf_sequence
        from .twc_paths import generate_paths, TIME_MODEL, POWER_RULE, SPATIAL_MODEL
        from .provenance import applicability_audit
        cfg = validate_channel(c["channel"])
        seeds.update({domain:seed_for(c["seed"],realization_key(c),domain) for domain in ("lsf","paths")})
        references = np.stack([world.at(float(t)).rx.mean(axis=0) for t in times])
        lsf, lsf_report = sample_lsf_sequence(cfg,q,seed=seeds["lsf"],positions_m=references,return_report=True)
        options = c["channel"]
        count = options["max_nlos"] if options["mode"] == "los_plus_weak_nlos" else 0
        statistical_paths = [generate_paths(cfg,center,references,lsf,rf["fc_hz"],
                             seed=seed_for(seeds["paths"],str(a),"subarray"),max_nlos=count,
                             power_cap=options["power_cap"],
                             los_initial_phase_rad=float(phase_truth["los_initial_phase_rad"][a]))
                             for a,center in enumerate(world.centers)]
        channel_info = {"source_name":options["source"]["name"],"source_sha256":options["source"]["sha256"],
                        "applicability_audit":applicability_audit(cfg, freqs, world.centers, references),
                        "source_frequency_ghz":cfg.valid_frequency_ghz,"source_distance_m":cfg.valid_distance_m,
                        "actual_fc_hz":rf["fc_hz"],"actual_frequency_min_hz":float(freqs.min()),
                        "actual_frequency_max_hz":float(freqs.max()),"time_model":TIME_MODEL,
                        "power_rule":POWER_RULE,"spatial_model":SPATIAL_MODEL,"lsf_report":lsf_report,
                        "nlos_time_coherent":False,"quadriga_engine":False,"polarization":False,
                        "full_subpath_model":False,"nlos_blockage":"unattenuated_statistical_residual",
                        "lsf_links":"shared_terminal_lsf_with_per_subarray_pathloss_and_paths"}
    k = len(world.centers)
    backend_info = {"backend":c["backend"],"real_habitat_executed":False}
    events = generate_events(world,times)
    delivered = event_bins(events,times)
    episode_key = physical_id(c)
    # Validate/build statistical sources before acquiring simulator resources.
    if c["backend"] == "habitat" and visibility_override is None:
        from .habitat import HabitatBackend
        backend = HabitatBackend(world)
    try:
        for i,t in enumerate(times):
            snap = world.at(float(t))
            if backend is not None:
                backend.update(snap)
            cache = None
            if visibility_override is not None:
                cache = {key: visibility_override[key][i] for key in ("B","eta","hit")}
                cache["geometry_id"] = visibility_override["visibility_geometry_id"][i]
            v = visibility(world,snap,cache=cache,backend=backend)
            phi, tau = phase_truth["hardware_phi_rad"][i], phase_truth["hardware_tau_s"][i]
            if statistical_paths is None:
                h = channel(world.tx,snap.rx,freqs,v["B"].transpose(1,0,2).reshape(len(snap.rx),-1),phi[world.tx_ids],tau[world.tx_ids],rf["fc_hz"])
                if phase_truth["los_initial_phase_rad"][0] != 0:
                    h *= np.exp(1j*phase_truth["los_initial_phase_rad"][0])
            else:
                from .twc_paths import realize_paths
                h = np.concatenate([realize_paths(world.tx[world.tx_ids==a],snap.rx,freqs,paths,i,
                    world.centers[a],snap.rx.mean(axis=0),v["B"][a],
                    np.full(np.sum(world.tx_ids==a),phi[a]),np.full(np.sum(world.tx_ids==a),tau[a]),rf["fc_hz"])
                    for a,paths in enumerate(statistical_paths)],axis=2)
            pw = probing_weights(c["array"], c["probe"], i) if "plan" in c["probe"] else None
            p = pilots(h,world.tx_ids,c["probe"]["power_w"],c["probe"]["noise_variance"],c["probe"]["comb_offset"],seed_for(seeds["pilot"],str(i),"frame"), pw)
            if streaming:
                tx_w, rx_w = pw if pw is not None else probing_weights(c["array"], c["probe"], i)
                received = delivered[i]
                frame = {"episode_id": episode_key, "frame": i, "time_s": float(t),
                         "pilot_raw_y": p["raw_y"], "pilot_indices": p["indices"],
                         "pilot_mask": p["mask"], "frequencies_hz": freqs.copy(),
                         "pilot_power_w": float(c["probe"]["power_w"]),
                         "pilot_noise_variance": float(c["probe"]["noise_variance"]),
                         "tx_weights": tx_w.copy(), "rx_weights": rx_w.copy(),
                         "event_frame": np.full(len(received["valid"]),i,dtype=np.int64),
                         "event_age_s": t-received["source_s"]}
                frame.update({"event_"+key: value.copy() for key,value in received.items()})
                del h
                observer(frame)
                if label_consumer is not None:
                    selected = {"rx_reference_m": snap.rx_reference,
                                "rx_reference_velocity_mps": snap.rx_reference_velocity,
                                "eta": v["eta"]}
                    label_consumer(episode_key, i, {name:selected[name].copy() for name in labels})
                continue
            d = signal_example(h,world.tx_ids,c["data"]["streams"],c["data"]["rx_rf_chains"],c["data"]["power_w"],c["probe"]["noise_variance"],seed_for(seeds["data"],str(i),"frame"))
            snapshots.append(snap); vis.append(v); ps.append(p); data.append(d)
            if channel_consumer is not None:
                channel_consumer(i, h)
            elif writer is None:
                hs.append(h)
            else:
                writer.append(h)
            del h
            phases.append(phi); delays.append(tau)
        if backend is not None:
            backend_info = backend.evidence()
    finally:
        if backend is not None:
            backend.close()
    if streaming:
        return backend_info
    observations = {
        "time_s":times, "frequencies_hz":freqs,
        "pilot_raw_y":np.stack([p["raw_y"] for p in ps]),
        "pilot_mask":np.stack([p["mask"] for p in ps]),
        "pilot_indices":ps[0]["indices"],
        "pilot_noise_variance":np.array(c["probe"]["noise_variance"], dtype=float),
        "pilot_power_w":np.array(c["probe"]["power_w"], dtype=float),
        "event_frame":np.concatenate([np.full(len(e["sample_id"]),i,dtype=np.int64) for i,e in enumerate(delivered)]),
    }
    for name in events:
        observations["event_"+name] = np.concatenate([e[name] for e in delivered])
    observations["event_age_s"] = times[observations["event_frame"]]-observations["event_source_s"]
    truth = {
        "root_m":np.stack([s.root for s in snapshots]),
        "root_velocity_mps":np.stack([s.root_velocity for s in snapshots]),
        "rx_reference_m":np.stack([s.rx_reference for s in snapshots]),
        "rx_reference_velocity_mps":np.stack([s.rx_reference_velocity for s in snapshots]),
        "lift_rate_mps":np.array([s.lift_rate for s in snapshots]),
        "yaw_rate_radps":np.array([s.yaw_rate for s in snapshots]),
        "heading_rad":np.array([s.heading for s in snapshots]), "lift_m":np.array([s.lift for s in snapshots]),
        "task":np.array([s.task for s in snapshots]), "rx_m":np.stack([s.rx for s in snapshots]),
        "tx_m":world.tx, "tx_subarray":world.tx_ids, "subarray_m":world.centers,
        "eta":np.stack([v["eta"] for v in vis]), "hit":np.stack([v["hit"] for v in vis]),
        "B":np.stack([v["B"] for v in vis]),
        "visibility_geometry_id":np.array([v["geometry_id"] for v in vis]),
        "ray_target_m":np.stack([v["ray_target"] for v in vis]),
        "hardware_phi_rad":np.stack(phases), "hardware_tau_s":np.stack(delays),
        "pilot_noiseless_y":np.stack([p["noiseless_y"] for p in ps]),
    }
    if channel_consumer is None:
        truth["H"] = writer.finish() if writer else np.stack(hs)
    truth.update({"source_event_"+n:v for n,v in events.items()})
    if world.modern:
        truth["rx_rotation_world"] = np.stack([s.rx_rotation_world for s in snapshots])
    truth.update(phase_truth)
    truth.update({"data_"+n:np.stack([d[n] for d in data]) for n in data[0]})
    if statistical_paths is not None:
        from .twc_paths import pathpar_view
        truth.update({"path_"+name:np.stack([p[name] for p in statistical_paths],axis=1)
                      for name in statistical_paths[0]})
        truth["pathpar_view"] = np.stack([pathpar_view(p) for p in statistical_paths],axis=1)
        truth.update({"lsf_"+name:value for name,value in lsf.items()})
    meta = {"visibility_rule":RAY_RULE, "episode_id":episode_key, "schema":SCHEMA if world.modern else PREVIOUS_SCHEMA,"version":__version__,"code_id":code_id(),"config":c,
            "config_id":digest(c),"geometry_id":world.geometry_id,"parent_id":c["parent_id"],
            "split":split_for(c["parent_id"]),"seed_domains":seeds,"backend_evidence":backend_info,
            "environment":{"python":platform.python_version(),"numpy":np.__version__,"system":platform.system()},
            "phase_model":phase_report,
            "hardware_reference_frequency_hz":rf["fc_hz"],"phase_state_semantics":"phase_at_reference_frequency",
            "hardware_state_convention_version":"reference_frequency_phase_delay_v1",
            "delay_state_semantics":"relative_group_delay_skew",
            "capabilities":{"model":"isotropic_friis_swm_los","weak_nlos":False,"measurement_calibrated":False,
                            "derived_templates":False,"electromagnetic_blockage_validated":False}}
    if channel_info is not None:
        meta["channel_model"] = channel_info
        meta["capabilities"].update(model="twc_python_compact_mimo",quadriga_engine=False,
                                    weak_nlos=c["channel"]["mode"]=="los_plus_weak_nlos")
    from .variants import trajectory_record
    meta["physical_trajectory"] = trajectory_record(c)
    from .journal import data_budget
    meta["data_budget"] = data_budget(c)
    if "storage" in c:
        meta["schema"] = CHUNK_SCHEMA
    return observations,truth,meta


def generate(config, output_root, before_publish=None):
    c = validate_config(config)
    root = Path(output_root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    budget = resource_estimate(c)["uncompressed_output_budget_bytes"]
    reserve = max(256*1024**2, budget//20)
    if shutil.disk_usage(root).free < budget + reserve:
        raise OSError(f"insufficient output disk: need {budget+reserve} free bytes including reserve")
    identity = digest([digest(c),code_id()])
    final = root/identity
    if final.exists():
        raise FileExistsError(final)
    lock = root/("."+identity+".lock")
    # Cooperative writer lock. Interrupted staging remains hidden and recoverable.
    fd = os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    staging = Path(tempfile.mkdtemp(prefix="."+identity+"-",suffix=".staging",dir=root))
    try:
        obs,truth,meta = compute(c, channel_directory=staging/"channel" if "storage" in c else None)
        np.savez_compressed(staging/"observations.npz",**obs)
        np.savez_compressed(staging/"truth.npz",**{n:a for n,a in truth.items() if not isinstance(a, ChannelBlocks)})
        meta["files"] = {name:file_hash(staging/name) for name in ("observations.npz","truth.npz")}
        if isinstance(truth["H"], ChannelBlocks):
            meta["files"].update({p.relative_to(staging).as_posix():file_hash(p) for p in truth["H"].paths()})
        (staging/"observations.json").write_bytes(canonical(metadata_from_episode(meta))+b"\n")
        meta["files"]["observations.json"] = file_hash(staging/"observations.json")
        meta["arrays"] = {group:{name:{"shape":list(a.shape),"dtype":str(a.dtype)} for name,a in values.items()}
                          for group,values in (("observations",obs),("truth",truth))}
        (staging/"manifest.json").write_bytes(canonical(meta)+b"\n")
        validate(staging)
        for name in (*meta["files"], "manifest.json"):
            with (staging/name).open("rb+") as stream:
                os.fsync(stream.fileno())
        if before_publish:
            before_publish(staging)
        if final.exists():
            raise FileExistsError(final)
        os.rename(staging,final)
        return final
    finally:
        os.close(fd)
        lock.unlink()


def _load(path, name):
    with np.load(Path(path)/name,allow_pickle=False) as archive:
        result = {k:archive[k] for k in archive.files}
    if name == "truth.npz":
        meta = json.loads((Path(path)/"manifest.json").read_text(encoding="utf-8"))
        if meta["schema"] == CHUNK_SCHEMA:
            if "H" in result:
                raise ValueError("duplicate full and chunked channel")
            result["H"] = ChannelBlocks(Path(path)/"channel", meta["arrays"]["truth"]["H"]["shape"],
                                        meta["config"]["storage"]["channel_chunk_frames"])
    return result


def read_observations(path, frame=None):
    """Convenience read; use ObservationReader for repeated frames without revalidation."""
    return ObservationReader(path).read(frame)


def read_truth(path):
    validate(path)
    return _load(path,"truth.npz")


def _validate_noiseless_pilots(truth, obs, tx_ids, config):
    """Complex weighted comb contraction, independent of rf.pilots/noise RNG."""
    clean = truth.get("pilot_noiseless_y")
    if (clean is None or clean.shape != obs["pilot_raw_y"].shape or
            clean.dtype != np.complex128):
        raise ValueError("noiseless pilot missing/shape/dtype mismatch")
    if np.any(clean[~obs["pilot_mask"]] != 0):
        raise ValueError("noiseless pilot padding must be zero")
    h = truth["H"]
    nr = h.shape[2]
    for q in range(len(obs["time_s"])):
        local, w = probing_weights(config["array"], config["probe"], q)
        frame_h = h[q]
        for a, indices in enumerate(obs["pilot_indices"]):
            tones = indices[indices >= 0]
            if not len(tones):
                continue
            tx = np.flatnonzero(tx_ids == a)
            block = frame_h[tones][:, :, tx]
            scale = np.sqrt(float(obs["pilot_power_w"]))
            weighted = block*w.conj()[None,:,None]*local[a][None,None,:]
            expected = scale*np.sum(weighted, axis=(1, 2))
            roundoff = 32*np.finfo(float).eps*(nr+len(tx))*scale*np.sum(abs(weighted), axis=(1, 2))
            if np.any(abs(clean[q,a,:len(tones)]-expected) > 1e-10*abs(expected)+roundoff):
                raise ValueError("noiseless pilot-to-channel reconstruction mismatch")


def validate(path):
    path = Path(path)
    if (path/"features.json").is_file():
        from .features import validate_features
        return validate_features(path)
    meta = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    if meta.get("visibility_rule") != RAY_RULE:
        raise ValueError("legacy visibility archive: use the recorded software for exact replay")
    expected_files = {"observations.npz", "truth.npz"}
    if meta["schema"] in (CHUNK_SCHEMA, SCHEMA, PREVIOUS_SCHEMA) or "observations.json" in meta["files"]:
        expected_files.add("observations.json")
    c = validate_config(meta["config"], archived=True)
    if meta["schema"] == CHUNK_SCHEMA:
        step = c["storage"]["channel_chunk_frames"]
        expected_files.update(f"channel/{i:06d}.npy" for i in range(0,c["sampling"]["frames"],step))
    if meta["schema"] not in (CHUNK_SCHEMA, SCHEMA, PREVIOUS_SCHEMA, LEGACY_SCHEMA) or set(meta["files"]) != expected_files:
        raise ValueError("invalid episode schema/files")
    if (meta["schema"] == CHUNK_SCHEMA) != ("storage" in c):
        raise ValueError("episode/storage schema mismatch")
    if (meta["schema"] in (SCHEMA, CHUNK_SCHEMA)) != (c["schema"] == "thz-embodied-config-v2"):
        raise ValueError("episode/config schema mismatch")
    if (meta.get("hardware_state_convention_version") != "reference_frequency_phase_delay_v1"
            or meta.get("hardware_reference_frequency_hz") != c["rf"]["fc_hz"]
            or meta.get("phase_state_semantics") != "phase_at_reference_frequency"
            or meta.get("delay_state_semantics") != "relative_group_delay_skew"):
        raise ValueError("hardware convention mismatch")
    if digest(c) != meta["config_id"] or meta["split"] != split_for(meta["parent_id"]) or c["parent_id"] != meta["parent_id"]:
        raise ValueError("config/split identity mismatch")
    if "physical_trajectory" in meta:
        from .variants import trajectory_record
        historical = meta["physical_trajectory"].get("rule") == "smoothstep_receiver_parent_v1"
        if not historical and validate_config(c)["parent_id"] != c["parent_id"]:
            raise ValueError("physical parent identity mismatch")
        if meta["physical_trajectory"] != trajectory_record(c, historical=historical):
            raise ValueError("physical trajectory fingerprint mismatch")
    for name,expected in meta["files"].items():
        if file_hash(path/name) != expected:
            raise ValueError("archive hash mismatch: "+name)
    obs,truth = _load(path,"observations.npz"),_load(path,"truth.npz")
    public_meta = metadata_from_episode(meta)
    validate_arrays(obs, public_meta)
    if "observations.json" in expected_files:
        actual_public = json.loads((path/"observations.json").read_text(encoding="utf-8"))
        if actual_public != public_meta:
            raise ValueError("public observation metadata disagrees with offline manifest")
    for group,values in (("observations",obs),("truth",truth)):
        if set(values) != set(meta["arrays"][group]):
            raise ValueError("array inventory mismatch")
        for name,a in values.items():
            if {"shape":list(a.shape),"dtype":str(a.dtype)} != meta["arrays"][group][name]:
                raise ValueError("array shape/dtype mismatch")
            if a.dtype.kind in "fc":
                blocks = (v for _,v in a.iter_blocks()) if isinstance(a, ChannelBlocks) else (a,)
                if any(not np.all(np.isfinite(v)) for v in blocks):
                    raise ValueError("nonfinite array "+name)
    times = obs["time_s"]
    q,m = c["sampling"]["frames"],c["rf"]["tones"]
    k,nt,nr = len(truth["subarray_m"]),len(truth["tx_m"]),truth["rx_m"].shape[1]
    if truth["H"].shape != (q,m,nr,nt) or obs["pilot_raw_y"].shape != (q,k,(m+k-1)//k):
        raise ValueError("physical channel/pilot shape mismatch")
    world = World(c)
    if meta["schema"] in (CHUNK_SCHEMA, SCHEMA, PREVIOUS_SCHEMA) or "phase_model" in meta or "phase" in c:
        expected_phase, expected_report = phase_state(c, len(world.centers), times)
        if meta.get("phase_model") != expected_report:
            raise ValueError("phase model metadata mismatch")
        for name, expected in expected_phase.items():
            if name not in truth or truth[name].dtype != np.float64 or not np.array_equal(truth[name], expected):
                raise ValueError("phase truth mismatch: "+name)
    evidence = meta["backend_evidence"]
    if meta.get("episode_id") != physical_id(c, meta["code_id"]):
        raise ValueError("physical recipe identity mismatch")
    if c["backend"] == "habitat" and (not evidence.get("real_habitat_executed") or
            evidence.get("cast_ray_count") != q*nr*nt or
            evidence.get("native_triangle_query_count",0) < q*nr*nt):
        raise ValueError("incomplete native element-pair evidence")
    if meta["geometry_id"] != world.geometry_id:
        raise ValueError("geometry identity mismatch")
    if not np.array_equal(truth["tx_m"],world.tx) or not np.array_equal(truth["tx_subarray"],world.tx_ids):
        raise ValueError("transmitter geometry mismatch")
    if not np.array_equal(truth["subarray_m"],world.centers):
        raise ValueError("ray origin geometry mismatch")
    if meta["schema"] in (CHUNK_SCHEMA, SCHEMA, PREVIOUS_SCHEMA):
        motion_fields = {"root_velocity_mps": "root_velocity", "rx_reference_m": "rx_reference",
                         "rx_reference_velocity_mps": "rx_reference_velocity",
                         "lift_rate_mps": "lift_rate", "yaw_rate_radps": "yaw_rate"}
        if "velocity_mps" in truth:
            raise ValueError("ambiguous legacy motion label in schema v2")
    else:
        motion_fields = {"velocity_mps": "root_velocity"}
    motion_fields.update(heading_rad="heading", lift_m="lift", task="task")
    for name, attribute in motion_fields.items():
        expected_shape = (q, 3) if attribute in ("root_velocity", "rx_reference", "rx_reference_velocity") else (q,)
        if name not in truth or truth[name].shape != expected_shape:
            raise ValueError("motion field missing/shape mismatch: "+name)
    if world.modern:
        for name, shape in (("rx_rotation_world", (q, 3, 3)), ("ray_target_m", (q, nr, 3))):
            if name not in truth or truth[name].shape != shape or truth[name].dtype != np.float64:
                raise ValueError("geometry missing/shape/dtype mismatch: "+name)
    pair_shape = (q,k,nr,nt//k)
    if (truth["B"].shape != pair_shape or truth["B"].dtype != bool or
            truth["hit"].shape != pair_shape or truth["hit"].dtype.kind != "i" or
            truth["eta"].shape != (q,k) or truth["eta"].dtype != np.float64):
        raise ValueError("invalid pair visibility fields")
    for i,t in enumerate(times):
        snap = world.at(float(t))
        cache = {key:truth[key][i] for key in ("B","hit","eta")}
        cache["geometry_id"] = truth["visibility_geometry_id"][i]
        visibility(world,snap,cache=cache)
        if not np.array_equal(truth["rx_m"][i],snap.rx) or not np.array_equal(truth["root_m"][i],snap.root):
            raise ValueError("receiver geometry mismatch")
        if world.modern:
            if not np.array_equal(truth["rx_rotation_world"][i], snap.rx_rotation_world):
                raise ValueError("receiver rotation geometry mismatch")
            if not np.array_equal(truth["ray_target_m"][i], ray_targets(snap)):
                raise ValueError("ray target geometry mismatch")
        for name, attribute in motion_fields.items():
            if not np.array_equal(truth[name][i], getattr(snap, attribute)):
                raise ValueError("motion semantics mismatch: "+name)
    frequency = obs["frequencies_hz"]  # Already checked against the public/config grid.
    if truth["H"].dtype != np.complex128:
        raise ValueError("physical channel must be complex128")
    if "channel" in c:
        from .twc_config import validate_channel
        from .twc_paths import pathpar_view, realize_paths, TIME_MODEL
        cfg=validate_channel(c["channel"])
        count=min(int(cfg.get_float("NumClusters"))-1,c["channel"]["max_nlos"]) if c["channel"]["mode"]=="los_plus_weak_nlos" else 0
        shape=(q,k,count+1)
        for name in ("gain_complex","toa_s","aod_rad","eod_rad","aoa_rad","eoa_rad","is_los","cluster_id"):
            if "path_"+name not in truth or truth["path_"+name].shape!=shape:
                raise ValueError("statistical path shape mismatch")
        gain=truth["path_gain_complex"]
        if gain.dtype!=np.complex128 or np.any(abs(gain[:,:,0])<=0):
            raise ValueError("invalid statistical path gain")
        if "phase_model" in meta:
            if not np.allclose(gain[:, :, 0]/abs(gain[:, :, 0]),
                               np.exp(1j*truth["los_initial_phase_rad"])[None], rtol=0, atol=1e-14):
                raise ValueError("path phase policy mismatch")
        ratio=np.sum(abs(gain[:,:,1:])**2,axis=2)/abs(gain[:,:,0])**2
        if np.any(ratio>c["channel"]["power_cap"]*(1+1e-12)):
            raise ValueError("statistical path power cap violated")
        for a in range(k):
            paths={name[5:]:value[:,a] for name,value in truth.items() if name.startswith("path_")}
            if not np.allclose(truth["pathpar_view"][:,a],pathpar_view(paths),rtol=1e-12,atol=1e-14):
                raise ValueError("path seven-column view mismatch")
            dist=np.linalg.norm(truth["rx_m"].mean(axis=1)-world.centers[a],axis=1)
            if not np.allclose(paths["toa_s"][:,0],dist/299792458.,rtol=1e-12,atol=1e-18):
                raise ValueError("path LoS geometry mismatch")
        for i in range(q):
            frame_h = truth["H"][i]
            for a in range(k):
                selected=world.tx_ids==a
                paths={name[5:]:value[:,a] for name,value in truth.items() if name.startswith("path_")}
                expected=realize_paths(world.tx[selected],truth["rx_m"][i],frequency,paths,i,
                    world.centers[a],truth["rx_m"][i].mean(axis=0),truth["B"][i,a],
                    np.full(selected.sum(),truth["hardware_phi_rad"][i,a]),
                    np.full(selected.sum(),truth["hardware_tau_s"][i,a]),c["rf"]["fc_hz"])
                if not np.allclose(frame_h[:,:,selected],expected,rtol=1e-10,atol=1e-14):
                    raise ValueError("path-to-channel reconstruction mismatch")
        info=meta.get("channel_model",{})
        if info.get("source_sha256")!=c["channel"]["source"]["sha256"] or info.get("time_model")!=TIME_MODEL:
            raise ValueError("statistical path provenance mismatch")
        if meta["schema"] in (CHUNK_SCHEMA, SCHEMA, PREVIOUS_SCHEMA) or "applicability_audit" in info:
            from .provenance import applicability_audit
            expected_audit = applicability_audit(cfg, frequency, world.centers, truth["rx_m"].mean(axis=1))
            recorded_audit = info.get("applicability_audit")
            # Earlier v1 manifests used a different explanatory sentence with the same range fields.
            if isinstance(recorded_audit, dict) and recorded_audit != expected_audit:
                note = recorded_audit.get("interpretation")
                if isinstance(note, str) and hashlib.sha256(note.encode()).hexdigest() == "353e558edd2d2f6830f2d562560d24199502bde5d7471f60b617a0a0e8efeed9":
                    recorded_audit = dict(recorded_audit, interpretation=expected_audit["interpretation"])
            if recorded_audit != expected_audit:
                raise ValueError("source applicability audit mismatch")
    else:
        # Free-space v1 archives use zero initial phase when the phase field is absent.
        initial_phase = truth.get("los_initial_phase_rad", np.zeros(k))[0]
        for i in range(q):
            expected = channel(world.tx, truth["rx_m"][i], frequency,
                               truth["B"][i].transpose(1,0,2).reshape(nr,nt),
                               truth["hardware_phi_rad"][i, world.tx_ids],
                               truth["hardware_tau_s"][i, world.tx_ids], c["rf"]["fc_hz"])
            if initial_phase != 0:
                expected *= np.exp(1j*initial_phase)
            if not np.allclose(truth["H"][i], expected, rtol=1e-10, atol=1e-14):
                raise ValueError("free-space channel reconstruction mismatch")
    if np.any((truth["eta"] < 0)|(truth["eta"] > 1)):
        raise ValueError("visibility outside [0,1]")
    _validate_noiseless_pilots(truth, obs, world.tx_ids, c)
    return {"ok":True,"frames":q,"split":meta["split"],"channel_shape":list(truth["H"].shape)}


def replay(path, *, config=None, transform=None, feature_id=None):
    """Recompute channel frames and compare them with the stored archive as they are generated."""
    if (Path(path)/"features.json").is_file():
        from .features import replay_features
        return replay_features(path, config, transform, feature_id=feature_id)
    return _replay(path)


def _replay(path):
    validate(path)
    meta = json.loads((Path(path)/"manifest.json").read_text(encoding="utf-8"))
    if meta["code_id"] != code_id():
        raise ValueError("replay code identity mismatch; use the recorded version")
    saved_o,saved_t = _load(path,"observations.npz"),_load(path,"truth.npz")
    max_error = 0.
    compared_frames = 0

    def compare_channel(frame, fresh):
        nonlocal max_error, compared_frames
        original = saved_t["H"][frame]
        np.testing.assert_allclose(original, fresh, rtol=1e-10, atol=1e-14, err_msg=f"H[{frame}]")
        max_error = max(max_error, float(np.max(abs(original-fresh))))
        compared_frames += 1

    # RF replay uses the archived Habitat visibility masks.
    new_o,new_t,_ = compute(meta["config"],visibility_override=saved_t if meta["config"]["backend"] == "habitat" else None,
                          channel_consumer=compare_channel)
    if compared_frames != len(saved_t["H"]):
        raise ValueError("incomplete channel replay")
    for saved,new in ((saved_o,new_o),(saved_t,new_t)):
        if set(saved)-({"H"} if saved is saved_t else set()) != set(new):
            raise ValueError("replay inventory mismatch")
        for name,a in saved.items():
            if name == "H":
                continue
            b = new[name]
            if a.dtype.kind in "fc":
                np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-14,err_msg=name)
                if a.size:
                    max_error = max(max_error,float(np.max(abs(a-b))))
            elif not np.array_equal(a,b):
                raise ValueError("replay mismatch: "+name)
    return {"ok":True,"max_absolute_error":max_error,"habitat_recast":False,
            "channel_frames_compared":compared_frames,"extra_channel_disk_bytes":0,
            "comparison":"all observation/truth arrays; stored Habitat hits if applicable"}
