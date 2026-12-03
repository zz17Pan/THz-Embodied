"""Independent finite-face oracle and direct complex arithmetic on controlled screens."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from thz_embodied.config import C0, preset
from thz_embodied.episode import code_id
from thz_embodied.habitat import HabitatBackend
from thz_embodied.probing import codeword
from thz_embodied.rf import channel, pilots
from thz_embodied.twc_paths import realize_paths
from thz_embodied.world import World, visibility

# Intersect the six box faces up to the open receiver endpoint.
# For coincident hits, use the lowest object ID.
def first_face(a, b, boxes):
    delta = b-a
    length = np.linalg.norm(delta)
    stop = 1-16*np.finfo(np.float32).eps*max(1.,*abs(a),*abs(b),length)/length
    hits = []
    for ident, center, size, rotation in boxes:
        for axis in range(3):
            normal = rotation[:,axis]
            speed = delta @ normal
            if abs(speed) < 1e-15:
                continue
            for sign in (-1,1):
                t = ((center-a) @ normal + sign*size[axis]/2)/speed
                if 0 <= t < stop:
                    point = (a+t*delta-center) @ rotation
                    if np.all(abs(point) <= size/2+1e-12):
                        hits.append((t,ident))
    return min(hits)[1] if hits else -1


class ScreenWorld(World):
    def __init__(self, config, left):
        self.left = left
        super().__init__(config)

    def at(self, t):
        snap = super().at(t)
        # At a screen's near face the oblique centre ray is x=.45+.18*(1-y/2.68).
        boxes = tuple((i,np.array([self.left+.015+.18*(1-(y-.01)/2.68),y,snap.rx_reference[2]]),np.array([.03,.02,.03]),
                       np.eye(3)) for i,y in ((6,1.8),(9,1.1)))
        return replace(snap,boxes=boxes)


def check(backend_name):
    records = []
    for name, left, rotated in (("clear",.47,False),("blocked",.435,False),
                                ("partial",.45008,False),("rotated-partial",.45008,True)):
        c = preset()
        c["world"]["root_start_m"] = [0., 3., 0.]
        c["array"].update(bs_shape=[1,1],tx_shape=[2,3],rx_shape=[2,2],
                          bs_center_m=[.63,0.,1.051749481145])
        if rotated:
            c["world"]["rx_mount"]["rotation_matrix"] = [[0,0,1],[0,1,0],[-1,0,0]]
        world = ScreenWorld(c,left)
        snap = world.at(0.)
        # Independent installation composition; rotation stays in the board plane.
        e = C0/c["rf"]["fc_hz"]/2
        local = np.array([[x*e,0,z*e] for z in (-.5,.5) for x in (-.5,.5)])
        expected_rx = np.array([.45,2.68,1.051749481145])+local@np.asarray(c["world"]["rx_mount"]["rotation_matrix"]).T
        np.testing.assert_allclose(snap.rx,expected_rx,atol=1e-15,rtol=0)
        first = np.array([[first_face(a,b,snap.boxes) for a in world.tx] for b in expected_rx])
        mask = first == -1
        if name == "clear":
            assert mask.all()
        elif name == "blocked":
            assert np.all(first == 9)
        else:
            assert mask.any() and not mask.all() and np.any(mask != mask[0])
        analytic = visibility(world,snap)
        np.testing.assert_array_equal(analytic["hit"][0],first)
        native_count = 0
        measured = analytic
        if backend_name == "habitat":
            native = HabitatBackend(world)
            try:
                native.update(snap)
                measured = visibility(world,snap,backend=native)
                evidence = native.evidence()
                native_count = evidence["native_triangle_query_count"]
                assert evidence["cast_ray_count"] == mask.size and native_count >= mask.size
            finally:
                native.close()
            np.testing.assert_array_equal(measured["hit"][0],first)
        np.testing.assert_array_equal(measured["B"][0],mask)
        fc = c["rf"]["fc_hz"]
        f = fc+np.array([-1.5,-.5,.5,1.5])*1e8
        tx,rx = world.tx,expected_rx
        d = np.array([[np.linalg.norm(a-b) for a in tx] for b in rx])
        h0 = C0/(4*np.pi*fc*d)*np.exp(-2j*np.pi*fc*d/C0)
        eta = np.linalg.norm(h0*mask)**2/np.linalg.norm(h0)**2
        if "partial" in name:
            assert abs(eta-mask.mean()) > 1e-8
        np.testing.assert_allclose(measured["eta"],eta,rtol=0,atol=5e-16)
        phi = np.arange(len(tx))*.04
        tau = np.arange(len(tx))*1e-13
        hardware = np.exp(1j*phi[None,:]-2j*np.pi*(f[:,None]-fc)*tau)
        direct = np.exp(-2j*np.pi*f[:,None,None]*d/C0)*mask
        friis = C0/(4*np.pi*f[:,None,None]*d)*direct*hardware[:,None,:]
        tref,rref = world.centers[0],rx.mean(axis=0)
        dref = np.linalg.norm(tref-rref)
        gain = [2e-5+3e-5j,-4e-6+2e-6j]
        paths = {"gain_complex":np.array([gain]),"toa_s":np.array([[dref/C0,19e-9]]),
                 "aod_rad":np.array([[0,0.]]),"aoa_rad":np.array([[0,np.pi/2]]),
                 "eod_rad":np.zeros((1,2)),"eoa_rad":np.zeros((1,2))}
        # With axis-aligned directions the extra delay simplifies independently.
        delay = 19e-9-(rx[:,1]-rref[1])[:,None]/C0-(tx[:,0]-tref[0])/C0
        residual = gain[1]*np.exp(-2j*np.pi*f[:,None,None]*delay)
        twc = (gain[0]*dref/d*direct+residual)*(fc/f)[:,None,None]*hardware[:,None,:]
        actual = [channel(tx,snap.rx,f,measured["B"][0],phi,tau,fc),
                  realize_paths(tx,snap.rx,f,paths,0,tref,rref,measured["B"][0],phi,tau,fc)]
        w, v = codeword([2,2],[0,1]),codeword([2,3],[1,1])
        power,variance,seed = .037,1e-12,361
        rng = np.random.default_rng(seed)
        noise = np.sqrt(variance/2)*(rng.standard_normal((4,4))+1j*rng.standard_normal((4,4)))
        errors = []
        for h, ref in zip(actual,(friis,twc)):
            np.testing.assert_allclose(h,ref,rtol=3e-11,atol=3e-16)
            y = pilots(h,world.tx_ids,power,variance,0,seed,(v[None,:],w))
            wanted = np.array([sum(w[j].conjugate()*(sum(ref[m,j,i]*v[i] for i in range(len(v)))
                        *np.sqrt(power)+noise[m,j]) for j in range(len(w))) for m in range(4)])
            np.testing.assert_allclose(y["raw_y"][0],wanted,rtol=3e-11,atol=3e-16)
            errors.append({"H_max_abs":float(abs(h-ref).max()),"pilot_max_abs":float(abs(y["raw_y"][0]-wanted).max())})
        if name == "blocked":
            assert not np.any(actual[0]) and np.linalg.norm(actual[1]) > 0
        records.append(dict(case=name,clear_pairs=int(mask.sum()),physical_segments=mask.size,
                            native_queries=native_count,first_hit=first.tolist(),eta=float(eta),
                            errors=errors,statistical_channel_norm=float(np.linalg.norm(actual[1]))))
    return {"ok":True,"code_id":code_id(),"backend":backend_name,"cases":records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend",choices=["analytic","habitat"],required=True)
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    args.report.write_text(json.dumps(check(args.backend),indent=2)+"\n")
