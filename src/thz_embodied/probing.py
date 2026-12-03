"""Local-coordinate DFT probes for the published frame cycle."""
import numpy as np

RULE = "unit_symbol_centered_local_xz_dft_cycle_v1"


def validate_plan(plan, array):
    if not isinstance(plan, dict) or set(plan) != {"rule", "tx_indices", "rx_indices"} or plan["rule"] != RULE:
        raise ValueError("invalid DFT probe plan")
    tx, rx = np.asarray(plan["tx_indices"]), np.asarray(plan["rx_indices"])
    k = int(np.prod(array["bs_shape"]))
    if (tx.ndim != 3 or tx.shape[1:] != (k, 2) or not 1 <= len(tx) <= 128 or
            rx.shape != (len(tx), 2) or tx.dtype.kind not in "iu" or rx.dtype.kind not in "iu"):
        raise ValueError("DFT plan requires integer [cycle,K,2] Tx and [cycle,2] Rx indices")
    for indices, shape in ((tx, array["tx_shape"]), (rx, array["rx_shape"])):
        if np.any(indices < 0) or np.any(indices >= np.asarray(shape)):
            raise ValueError("DFT indices must be canonical zero-based [z,x]")


def codeword(shape, index):
    """Compute exp(-2πj(iz*z/nz + ix*x/nx))/sqrt(N) on centred positions with x varying fastest.

    Indices above N/2 use their signed alias to fix global phase for even arrays. The weights use array-local coordinates before mount rotation."""
    nz, nx = shape
    iz, ix = (v if v <= n//2 else v-n for v, n in zip(index, shape))
    z, x = np.meshgrid(np.arange(nz)-(nz-1)/2, np.arange(nx)-(nx-1)/2, indexing="ij")
    return np.exp(-2j*np.pi*(iz*z/nz+ix*x/nx)).ravel()/np.sqrt(nz*nx)


def weights(array, probe, frame):
    if type(frame) is not int or frame < 0:
        raise ValueError("probe frame must be nonnegative integer")
    k = int(np.prod(array["bs_shape"]))
    plan = probe.get("plan")
    if plan is None:
        return (np.ones((k, int(np.prod(array["tx_shape"]))), complex)/np.sqrt(np.prod(array["tx_shape"])),
                np.ones(int(np.prod(array["rx_shape"])), complex)/np.sqrt(np.prod(array["rx_shape"])))
    validate_plan(plan, array)
    cycle = frame % len(plan["tx_indices"])
    return (np.stack([codeword(array["tx_shape"], idx) for idx in plan["tx_indices"][cycle]]),
            codeword(array["rx_shape"], plan["rx_indices"][cycle]))
