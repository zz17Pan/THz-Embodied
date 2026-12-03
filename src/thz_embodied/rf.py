"""SWM LoS truth and separate linear signal contracts. SI units, complex128."""
import numpy as np
from .config import C0


def pair_mask(value, nr, nt):
    mask = np.asarray(value)
    if mask.shape == (nt,):
        mask = np.broadcast_to(mask, (nr,nt))
    if mask.shape != (nr,nt) or mask.dtype.kind not in "bifu" or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("visibility requires a binary Rx-by-Tx mask")
    return mask.astype(bool, copy=False)


def channel(tx, rx, frequencies, visibility, phase, delay, reference_frequency):
    tx, rx = np.asarray(tx, float), np.asarray(rx, float)
    f = np.asarray(frequencies, float)
    if tx.ndim != 2 or rx.ndim != 2 or tx.shape[1] != 3 or rx.shape[1] != 3 or f.ndim != 1:
        raise ValueError("channel geometry requires [N,3] and frequencies [M]")
    mask = pair_mask(visibility, len(rx), len(tx))
    phi, tau = (np.asarray(a, float) for a in (phase, delay))
    if any(a.shape != (len(tx),) for a in (phi, tau)):
        raise ValueError("visibility/hardware arrays must match Nt")
    if any(not np.all(np.isfinite(a)) for a in (tx,rx,f,phi,tau)) or not np.isfinite(reference_frequency):
        raise ValueError("channel inputs must be finite")
    if len(f) == 0 or np.any(f <= 0) or reference_frequency <= 0:
        raise ValueError("invalid channel frequencies or visibility")
    d = np.linalg.norm(rx[:,None,:]-tx[None,:,:], axis=-1)
    if np.any(d <= 0):
        raise ValueError("coincident Tx/Rx")
    propagation = np.exp(-2j*np.pi*f[:,None,None]*d[None]/C0)
    amplitude = C0/(4*np.pi*f[:,None,None]*d[None])
    hardware = np.exp(1j*phi[None,:]-2j*np.pi*(f[:,None]-reference_frequency)*tau[None,:])
    return amplitude*propagation*mask[None]*hardware[:,None,:]


def hybrid_weights(tx_ids, nr, streams, rx_rf_chains):
    ids = np.asarray(tx_ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) == 0 or np.any(ids < 0):
        raise ValueError("invalid Tx subarray mapping")
    k = int(ids.max())+1
    if any(type(v) is not int or v <= 0 for v in (nr, streams, rx_rf_chains)):
        raise ValueError("stream dimensions must be positive integers")
    if streams > min(k, nr, rx_rf_chains) or rx_rf_chains > nr:
        raise ValueError("Ns <= min(K,Nr,Lr) and Lr <= Nr required")
    frf = np.zeros((len(ids),k), complex)
    for i in range(k):
        active = ids == i
        if not active.any():
            raise ValueError("subarray ids must be contiguous")
        frf[active,i] = 1/np.sqrt(active.sum())
    # Orthonormal DFT columns define the digital precoder.
    fbb = np.exp(-2j*np.pi*np.arange(k)[:,None]*np.arange(streams)[None,:]/k)/np.sqrt(k)
    wrf = np.exp(-2j*np.pi*np.arange(nr)[:,None]*np.arange(rx_rf_chains)[None,:]/nr)/np.sqrt(nr)
    wbb = np.eye(rx_rf_chains, streams)
    return frf@fbb, wrf@wbb


def transmit(h, f, w, symbols, antenna_noise):
    h,f,w,s,n = (np.asarray(x, complex) for x in (h,f,w,symbols,antenna_noise))
    if h.ndim != 2 or f.ndim != 2 or w.ndim != 2:
        raise ValueError("H,F,W must be matrices")
    nr,nt = h.shape
    if f.shape[0] != nt or w.shape[0] != nr or s.shape != (f.shape[1],) or n.shape != (nr,):
        raise ValueError("signal shape mismatch")
    if any(not np.all(np.isfinite(x)) for x in (h,f,w,s,n)):
        raise ValueError("nonfinite signal input")
    if not np.isclose(np.linalg.norm(f, "fro")**2, f.shape[1], rtol=1e-10):
        raise ValueError("F must satisfy ||F||_F^2=Ns; symbols carry power")
    return w.conj().T@(h@f@s+n)


def complex_noise(rng, shape, variance):
    if not np.isfinite(variance) or variance < 0:
        raise ValueError("noise variance must be finite nonnegative")
    return np.sqrt(variance/2)*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))


def pilots(h, tx_ids, power, variance, offset, seed, probe_weights=None):
    h = np.asarray(h, complex)
    ids = np.asarray(tx_ids)
    if h.ndim != 3 or ids.shape != (h.shape[2],) or power <= 0 or not np.isfinite(power):
        raise ValueError("invalid pilot input")
    m,nr,nt = h.shape
    k = int(ids.max())+1
    analog,_ = hybrid_weights(ids, nr, 1, 1)
    # hybrid_weights includes K-way digital normalization; probe activates ONE subarray.
    analog = analog[:,0]*np.sqrt(k)
    w = np.ones(nr,complex)/np.sqrt(nr)
    if probe_weights is not None:
        local, w = (np.asarray(v, complex) for v in probe_weights)
        if (local.shape != (k, int(np.sum(ids == 0))) or w.shape != (nr,) or
                any(np.sum(ids == a) != local.shape[1] for a in range(k)) or
                not np.all(np.isfinite(local)) or not np.all(np.isfinite(w)) or
                not np.allclose(np.sum(abs(local)**2, axis=1), 1., atol=1e-12, rtol=0) or
                not np.isclose(np.vdot(w,w), 1., atol=1e-12, rtol=0)):
            raise ValueError("invalid unit-norm probe weights")
        analog = np.empty(nt,complex)
        for a in range(k):
            analog[ids == a] = local[a]
    length = (m+k-1)//k
    y = np.zeros((k,length), complex)
    clean = y.copy()
    indices = np.full((k,length), -1, dtype=np.int64)
    mask = np.zeros((k,length), bool)
    rng = np.random.default_rng(seed)
    noise = complex_noise(rng, (m,nr), variance)
    for a in range(k):
        tones = np.arange((a+offset)%k,m,k)
        f = analog*(ids == a)
        for j,tone in enumerate(tones):
            clean[a,j] = np.sqrt(power)*np.vdot(w,h[tone]@f)
            y[a,j] = clean[a,j]+np.vdot(w,noise[tone])
            indices[a,j], mask[a,j] = tone, True
    return {"raw_y":y, "noiseless_y":clean, "indices":indices, "mask":mask}


def signal_example(h, tx_ids, streams, rx_rf_chains, power, variance, seed):
    rng = np.random.default_rng(seed)
    m,nr,_ = h.shape
    f,w = hybrid_weights(tx_ids, nr, streams, rx_rf_chains)
    symbols = np.sqrt(power/streams)*np.exp(.5j*np.pi*rng.integers(0,4,(m,streams)))
    noise = complex_noise(rng,(m,nr),variance)
    y = np.stack([transmit(h[i],f,w,symbols[i],noise[i]) for i in range(m)])
    return {"y":y, "symbols":symbols, "F":f, "W":w,
            "noise_covariance":variance*w.conj().T@w,
            "tx_power":np.sum(abs(symbols@f.T)**2,axis=1)}
