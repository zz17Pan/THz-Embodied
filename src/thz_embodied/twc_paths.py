"""Statistical THz paths with a spherical direct wave and local departure and arrival responses.

The direct path has a fixed initial phase per link and episode. NLoS paths use independent snapshots. Reference gains include path loss and shadow fading. The channel calculation supplies propagation phase. Angles point from each endpoint toward the path."""
import math

import numpy as np
from .rf import pair_mask
from .config import C0, seed_for
from .twc_pathloss import path_loss_db, path_gain_linear

TIME_MODEL = "geometric_los_fixed_initial_phase_independent_snapshot_nlos_v1"
POWER_RULE = "unblocked_los_pathloss_anchor_plus_capped_nlos_path_power_v1"
SPATIAL_MODEL = "elementwise_los_swm_local_tx_departure_rx_arrival_nlos_v1"


def _finite(value, name, shape=None):
    a = np.asarray(value)
    if (shape is not None and a.shape != shape) or not np.all(np.isfinite(a)):
        raise ValueError("invalid "+name)
    return a


def _complex_product(gain, phase):
    """Apply a complex gain using separate real products at every array alignment."""
    value = np.empty(np.broadcast_shapes(np.shape(gain), np.shape(phase)), dtype=complex)
    value.real = gain.real*phase.real - gain.imag*phase.imag
    value.imag = gain.real*phase.imag + gain.imag*phase.real
    return value


def _angles(vec):
    # Scalar libm gives consistent path angles across array alignments.
    azimuth = np.empty(len(vec))
    elevation = np.empty(len(vec))
    for i, (x, y, z) in enumerate(vec):
        azimuth[i] = math.atan2(y, x)
        elevation[i] = math.atan2(z, math.hypot(x, y))
    return azimuth, elevation


def _unit(az, el):
    return np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])


def generate_paths(cfg, tx_reference, rx_references, lsf, reference_frequency,
                   seed=0, max_nlos=3, power_cap=.25, los_initial_phase_rad=None):
    """Generate per-link [Q,P] paths from the configured delay and angle statistics. The power cap uses unblocked direct power, and NLoS angles use the supplied large-scale fading fields."""
    tx = _finite(tx_reference,"Tx reference",(3,)).astype(float)
    rx = _finite(rx_references,"Rx references").astype(float)
    if rx.ndim != 2 or rx.shape[1] != 3 or len(rx) == 0:
        raise ValueError("Rx references must be [Q,3]")
    if type(max_nlos) is not int or not 0 <= max_nlos <= 3:
        raise ValueError("max_nlos must be an integer in [0,3]")
    if not np.isfinite(power_cap) or not 0 < power_cap <= 1:
        raise ValueError("power_cap must be in (0,1]")
    if not np.isfinite(reference_frequency) or reference_frequency <= 0:
        raise ValueError("reference frequency must be positive")
    clusters=cfg.get_float("NumClusters")
    if not np.isfinite(clusters) or clusters < 1 or clusters != int(clusters):
        raise ValueError("NumClusters must be positive integer")
    n=min(int(clusters)-1,max_nlos)
    if max_nlos and n == 0:
        raise ValueError("weak NLoS requires at least two configured clusters")
    q,p=len(rx),n+1
    keys=["SF_dB"]+(["KF_dB","DS_s","AS_D_deg","AS_A_deg","ES_D_deg","ES_A_deg"] if n else [])
    values={}
    for key in keys:
        if key not in lsf:
            raise ValueError("missing LSF field "+key)
        values[key]=_finite(lsf[key],key,(q,)).astype(float)
    for key in keys:
        if (key.endswith("_deg") or key=="DS_s") and np.any(values[key]<=0):
            raise ValueError(key+" must be positive")
    vec=rx-tx
    distance=np.linalg.norm(vec,axis=1)
    if np.any(distance<=0):
        raise ValueError("coincident link references")
    pl=path_loss_db(cfg,distance,reference_frequency,values["SF_dB"])
    amplitude=path_gain_linear(pl)
    if not np.all(np.isfinite(amplitude)) or np.any(amplitude<=0):
        raise ValueError("invalid path-loss gain")
    arrays={key:np.zeros((q,p)) for key in ("toa_s","aod_rad","eod_rad","aoa_rad","eoa_rad")}
    arrays["toa_s"][:,0]=distance/C0
    arrays["aod_rad"][:,0],arrays["eod_rad"][:,0]=_angles(vec)
    arrays["aoa_rad"][:,0],arrays["eoa_rad"][:,0]=_angles(-vec)
    gain=np.zeros((q,p),complex)
    if los_initial_phase_rad is None:
        phase=np.random.default_rng(seed_for(seed,"paths","los-initial-phase")).uniform(-np.pi,np.pi)
    elif type(los_initial_phase_rad) in (int, float) and np.isfinite(los_initial_phase_rad):
        phase=los_initial_phase_rad
    else:
        raise ValueError("LoS initial phase must be a finite scalar")
    gain[:,0]=amplitude*np.exp(1j*phase)
    for i in range(q):
        if not n:
            continue
        rng=np.random.default_rng(seed_for(seed,str(i),"nlos-snapshot"))
        # DS scales the delay draw before truncation and power capping.
        relative=rng.exponential(size=n)*(.6+.4*np.arange(1,p))
        arrays["toa_s"][i,1:]=distance[i]/C0+relative*values["DS_s"][i]
        for angle,spread in (("aod_rad","AS_D_deg"),("aoa_rad","AS_A_deg"),
                             ("eod_rad","ES_D_deg"),("eoa_rad","ES_A_deg")):
            sampled=arrays[angle][i,0]+rng.normal(size=n)*np.deg2rad(values[spread][i])
            arrays[angle][i,1:]=((sampled+np.pi)%(2*np.pi)-np.pi if angle in ("aod_rad","aoa_rad")
                                  else np.clip(sampled,-np.pi/2,np.pi/2))
        weights=np.exp(-(relative-relative.min()))
        weights/=weights.sum()
        ratio=min(float(10**np.clip(-values["KF_dB"][i]/10,-300,300)),power_cap)
        gain[i,1:]=amplitude[i]*np.sqrt(ratio*weights)*np.exp(1j*rng.uniform(-np.pi,np.pi,n))
    arrays.update(gain_complex=gain, distance_m=distance, path_loss_db=pl,
                  is_los=np.broadcast_to(np.arange(p)==0,(q,p)).copy(),
                  cluster_id=np.broadcast_to(np.arange(p),(q,p)).copy())
    return arrays


def pathpar_view(paths):
    """[Q,P,7] ToA(ns), AoD/EoD/AoA/EoA(deg), abs(gain), phase(rad)."""
    gain=paths["gain_complex"]
    return np.stack([paths["toa_s"]*1e9,np.rad2deg(paths["aod_rad"])%360,
                     np.rad2deg(paths["eod_rad"]),np.rad2deg(paths["aoa_rad"])%360,
                     np.rad2deg(paths["eoa_rad"]),abs(gain),np.angle(gain)],axis=-1)


def realize_paths(tx, rx, frequencies, paths, frame, tx_reference, rx_reference,
                  visibility, phase, hardware_delay, reference_frequency):
    """Compute H[M,Nr,Nt] for one subarray link.

    The reference gain includes path loss and shadow fading. The direct-path amplitude scales by d_ref/d_rt and fc/f. Each NLoS path uses a local plane wave at each endpoint."""
    tx,rx=(_finite(x,name).astype(float) for x,name in ((tx,"Tx"),(rx,"Rx")))
    if any(x.ndim!=2 or x.shape[1]!=3 or len(x)==0 for x in (tx,rx)):
        raise ValueError("arrays must be nonempty [N,3]")
    f=_finite(frequencies,"frequencies").astype(float)
    if f.ndim!=1 or len(f)==0 or np.any(f<=0) or not np.isfinite(reference_frequency) or reference_frequency<=0:
        raise ValueError("frequencies must be positive")
    nt=len(tx)
    mask=pair_mask(visibility,len(rx),nt)
    phi=_finite(phase,"hardware phase",(nt,))
    tau=_finite(hardware_delay,"hardware delay",(nt,))
    tr=_finite(tx_reference,"Tx reference",(3,))
    rr=_finite(rx_reference,"Rx reference",(3,))
    gain=_finite(paths["gain_complex"],"gain")
    if gain.ndim!=2 or gain.shape[1]<1 or type(frame) is not int or not 0<=frame<len(gain):
        raise ValueError("invalid path frame/shape")
    for key in ("toa_s","aod_rad","eod_rad","aoa_rad","eoa_rad"):
        _finite(paths[key],key,gain.shape)
    if np.any(paths["toa_s"]<0):
        raise ValueError("negative path delay")
    d=np.linalg.norm(rx[:,None]-tx[None],axis=-1)
    dref=np.linalg.norm(rr-tr)
    if np.any(d<=0) or dref<=0:
        raise ValueError("coincident geometry")
    if not np.isclose(paths["toa_s"][frame,0],dref/C0,rtol=1e-12,atol=1e-18):
        raise ValueError("LoS path reference does not match geometry")
    h = _complex_product(gain[frame,0], np.exp(-2j*np.pi*f[:,None,None]*d/C0))
    h *= ((dref/d)*mask)[None]
    for j in range(1,gain.shape[1]):
        departure=_unit(paths["aod_rad"][frame,j],paths["eod_rad"][frame,j])
        arrival=_unit(paths["aoa_rad"][frame,j],paths["eoa_rad"][frame,j])
        delay=paths["toa_s"][frame,j]-(rx-rr)@arrival[:,None]/C0-((tx-tr)@departure)[None,:]/C0
        h += _complex_product(gain[frame,j], np.exp(-2j*np.pi*f[:,None,None]*delay[None]))
    hardware=np.exp(1j*phi[None,:]-2j*np.pi*(f[:,None]-reference_frequency)*tau[None,:])
    return _complex_product(h*(reference_frequency/f)[:,None,None], hardware[:,None,:])
