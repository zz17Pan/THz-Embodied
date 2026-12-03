"""Generate, validate and replay a full reference archive with the installed wheel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import thz_embodied
from thz_embodied.config import preset, canonical, digest, validate_config
from thz_embodied.episode import code_id, file_hash, generate, validate, replay
from thz_embodied.observations import ObservationReader
from thz_embodied.storage import ChannelBlocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel",required=True,type=Path)
    parser.add_argument("--root",type=Path,required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    wheel = args.wheel.resolve()
    installed = Path(thz_embodied.__file__).resolve()
    assert "site-packages" in installed.parts
    c = preset("twc-journal")
    c["backend"] = "habitat"
    c = validate_config(c)
    frames_expected = 1223
    assert c["sampling"] == {"frames":frames_expected,"window":"complete_task","dt_s":.02}
    assert c["channel"]["source"]["name"] == "synthetic_LOS.conf"
    (root/"recipe.json").write_bytes(canonical(c)+b"\n")
    identity = digest([digest(c),code_id()])
    path = root/"archives"/identity
    receipt = root/"receipt.json"
    binding = {"version":thz_embodied.__version__,"code_id":code_id(),"wheel_sha256":file_hash(wheel),
               "config_id":digest(c),"archive_id":identity,
               "python":platform.python_version(),"numpy":np.__version__,
               "driver_sha256":file_hash(__file__)}
    record = json.loads(receipt.read_text()) if receipt.exists() else {"binding":binding,"stages":{}}
    if record["binding"] != binding:
        raise ValueError("acceptance binding changed")
    def save():
        temp = receipt.with_suffix(".tmp")
        temp.write_text(json.dumps(record,indent=2)+"\n")
        os.replace(temp,receipt)
    def stage(name, call):
        if name in record["stages"]:
            if not path.is_dir():
                raise RuntimeError("missing published archive")
            return
        record.update(status="running", stage=name)
        save()
        print("Starting", name, flush=True)
        start = time.monotonic()
        try:
            result = call()
        except BaseException as error:
            record.update(status="failed",error=type(error).__name__)
            save()
            raise
        record["stages"][name] = {"elapsed_s":time.monotonic()-start, "result":result}
        save()

    def create():
        if path.exists():
            raise FileExistsError("archive already published without a recorded generation stage")
        assert generate(c, path.parent) == path
        m = json.loads((path/"manifest.json").read_text())
        e = m["backend_evidence"]
        assert e["real_habitat_executed"] and e["cast_ray_count"] == frames_expected*16*512
        assert e["native_triangle_query_count"] >= e["cast_ray_count"]
        files = [p for p in path.rglob("*") if p.is_file()]
        return {"archive":path.relative_to(root).as_posix(),"manifest_sha256":file_hash(path/"manifest.json"),
                "backend_evidence":e,"H":m["arrays"]["truth"]["H"],
                "logical_file_bytes":sum(p.stat().st_size for p in files),
                "files":len(files)}

    def read_all():
        reader = ObservationReader(path)
        meta = json.loads((path/"manifest.json").read_text())
        hmeta = meta["arrays"]["truth"]["H"]
        assert hmeta == {"shape":[frames_expected,512,16,512],"dtype":"complex128"}
        blocks = ChannelBlocks(path/"channel", hmeta["shape"], c["storage"]["channel_chunk_frames"])
        checksum = hashlib.sha256()
        frames = events = active = 0
        for start, block in blocks.iter_blocks():
            checksum.update(memoryview(block).cast("B"))
            for q in range(start,start+len(block)):
                frame = reader.read(q)
                events += len(frame["event_sample_id"])
                active += int(frame["pilot_mask"].sum())
                frames += 1
        assert frames == len(reader) == frames_expected and active == 512*frames and events > 0
        return {"frames":frames,"active_pilots":active,"received_events":events,
                "channel_bytes":blocks.nbytes,"complex128_content_sha256":checksum.hexdigest()}

    stage("native_generate_and_publication_validation",create)
    stage("read_complete_archive",read_all)
    stage("validate_complete_archive",lambda: validate(path))
    stage("rf_replay_stored_native_masks",lambda: replay(path))
    record.update(status="passed")
    save()


if __name__ == "__main__":
    main()
