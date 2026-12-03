"""Independent finite-plane intersections and mounting checks on a complete native archive."""
import argparse
import json
from pathlib import Path

import numpy as np

from thz_embodied.episode import code_id, file_hash
from thz_embodied.robot_geometry import receiver_carrier
from thz_embodied.world import World


def face_ids(tx, rx, boxes):
    """Intersect the six bounded faces, independently of generator slab intervals."""
    start = tx.reshape(-1,1,3)
    direction = rx[None,:,:]-start
    length = np.linalg.norm(direction,axis=-1)
    scale = np.maximum(np.max(abs(start),axis=-1),np.max(abs(rx),axis=-1))
    limit = 1-16*np.finfo(np.float32).eps*np.maximum(1.,np.maximum(scale,length))/length
    best = limit.copy()
    ids = np.full(best.shape,-1,dtype=np.int16)
    for ident,center,size,rotation in sorted(boxes,key=lambda b:b[0]):
        origin = (tx-center) @ rotation
        dest = (rx-center) @ rotation
        delta = dest[None,:,:]-origin[:,None,:]
        # An axis-aligned envelope around all endpoints is a conservative cull.
        lo = np.minimum(origin.min(0),dest.min(0))
        hi = np.maximum(origin.max(0),dest.max(0))
        if np.any(lo > size/2) or np.any(hi < -size/2):
            continue
        for a in range(3):
            b,c = (a+1)%3,(a+2)%3
            slope = delta[:,:,a]
            for face in (-size[a]/2,size[a]/2):
                frac = np.full(slope.shape,np.inf)
                np.divide(face-origin[:,None,a],slope,out=frac,where=slope!=0.)
                valid = (frac >= 0) & (frac < best)
                if not valid.any():
                    continue
                i,j = np.nonzero(valid)
                t = frac[i,j]
                inside = ((abs(origin[i,b]+t*delta[i,j,b]) <= size[b]/2+1e-14) &
                          (abs(origin[i,c]+t*delta[i,j,c]) <= size[c]/2+1e-14))
                which = i[inside],j[inside]
                ids[which] = ident
                best[which] = t[inside]
    return ids


def audit(archive):
    meta = json.loads((archive/"manifest.json").read_text())
    assert meta["code_id"] == code_id() and meta["backend_evidence"]["real_habitat_executed"]
    world = World(meta["config"])
    k, nr = len(world.centers),len(world.rx_local)
    partial = total = mismatch = 0
    examples = []
    clearance = np.inf
    vel_error = ref_error = eta_error = 0.
    with np.load(archive/"truth.npz",allow_pickle=False) as arrays:
        native,labels = arrays["hit"],arrays["eta"]
        poses,velocities = arrays["rx_reference_m"],arrays["rx_reference_velocity_mps"]
        for q in range(len(native)):
            t = q*meta["config"]["sampling"]["dt_s"]
            snap = world.at(t)
            cz,sz = np.cos(snap.heading),np.sin(snap.heading)
            rotation = np.array([[cz,-sz,0.],[sz,cz,0.],[0.,0.,1.]])
            offset = np.array([.45,-.32,1.051749481145])
            lever = rotation @ offset
            pos = snap.root+lever+[0,0,snap.lift]
            vel = snap.root_velocity+snap.yaw_rate*np.array([-lever[1],lever[0],0.])+[0,0,snap.lift_rate]
            ref_error = max(ref_error,float(np.max(abs(pos-poses[q]))))
            vel_error = max(vel_error,float(np.max(abs(vel-velocities[q]))))
            body = (snap.rx-snap.root) @ rotation
            board = receiver_carrier(snap.lift)
            lower,upper = board.center-board.size/2,board.center+board.size/2
            assert np.all(body >= lower-2e-12) and np.all(body <= upper+2e-12)
            assert np.max(abs(body[:,1]-lower[1])) < 2e-12
            for ident,center,size,rot in snap.boxes:
                local = (snap.rx-center) @ rot
                assert not np.any(np.all(abs(local)<size/2-1e-12,axis=1))
                if ident == 9:
                    p = (center-snap.root) @ rotation
                    top = p[2]+size[2]/2
                    assert abs(lower[2]-top) < 2e-12
                    assert np.all(lower[:2] >= p[:2]-size[:2]/2-2e-12)
                    assert np.all(upper[:2] <= p[:2]+size[:2]/2+2e-12)
                    clearance = min(clearance,float(body[:,2].min()-top))
            first = face_ids(world.tx,snap.rx,snap.boxes).reshape(k,-1,nr).transpose(0,2,1)
            delta = first != native[q]
            mismatch += int(delta.sum())
            if delta.any() and len(examples)<16:
                index = tuple(np.argwhere(delta)[0])
                examples.append([q,*map(int,index),int(first[index]),int(native[q][index])])
            visible = first==-1
            block_counts = visible.sum(axis=(1,2))
            partial += int(np.sum((block_counts>0)&(block_counts<visible[0].size)))
            energies = 1/np.sum((snap.rx[None,:,None,:]-world.tx.reshape(k,1,-1,3))**2,axis=-1)
            eta = (visible*energies).sum((1,2))/energies.sum((1,2))
            eta_error=max(eta_error,float(np.max(abs(eta-labels[q]))))
            total += first.size
    return {"ok":mismatch==0 and vel_error<1e-12 and ref_error<1e-12 and eta_error<2e-12,
            "code_id":code_id(),"archive_manifest_sha256":file_hash(archive/"manifest.json"),
            "frames":len(native),"physical_segments_compared":total,"different_first_ids":mismatch,
            "examples_q_k_rx_tx_face_native":examples,"partial_subarray_frames":partial,
            "minimum_element_clearance_above_bracket_m":clearance,"max_eta_error":eta_error,
            "max_reference_error_m":ref_error,"max_velocity_error_mps":vel_error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    result = audit(args.archive)
    args.report.write_text(json.dumps(result,indent=2)+"\n")
    if not result["ok"]:
        raise SystemExit(1)
