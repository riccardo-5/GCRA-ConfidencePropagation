"""CPU odometry timing, sequence 09 only; never replace the cached poses."""
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
from kiss_icp.config import load_config
from kiss_icp.kiss_icp import KissICP
from kiss_icp.pybind import kiss_icp_pybind as native
from common import N, run_folder, read, write, verify_inputs, verified_file, stats

def main():
    drive,out = map(Path,sys.argv[1:])
    seq="09"
    root=Path(__file__).resolve().parents[2]
    version=importlib.metadata.version("kiss-icp")
    if version!="1.2.3":
        raise RuntimeError("Wrong odometry version")
    manifest=read(run_folder(drive,seq)/"manifest.json")
    source,hashes=verify_inputs(drive,seq,manifest)
    config=load_config(None,None)
    config.data.deskew=False
    config.registration.max_num_threads=1
    if json.loads(config.model_dump_json())!=read(root/"reports/kiss08/config.json")["kiss"]:
        raise ValueError("KISS-ICP configuration mismatch")
    reference=np.load(verified_file(source,hashes,f"kiss{seq}.npy"),allow_pickle=False)
    odom=KissICP(config)
    times=[]; trajectory=[]
    for i in range(N):
        name=f"velodyne/{i:06d}.bin"
        raw=(source/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=hashes[name]:
            raise ValueError("Scan hash mismatch")
        scan=np.frombuffer(raw,"<f4").reshape(-1,4)
        x=scan[:,:3].astype(float)
        start=time.perf_counter()
        odom.register_frame(np.asarray(native._correct_kitti_scan(native._Vector3dVector(x))),np.array([]))
        trajectory.append(odom.last_pose.copy())
        times.append((time.perf_counter()-start)*1000)
        if i%50==49:
            print("CPU KISS-ICP",i+1,flush=True)
    p=np.stack(trajectory)
    if p.shape!=reference.shape or not np.isfinite(p).all():
        raise ValueError("Invalid measured odometry")
    cpu=platform.processor()
    try:
        cpu=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    except (OSError,StopIteration):
        pass
    write(out/"kiss_cpu.json",dict(complete=True,sequence=seq,version=version,cpu=cpu,
          frames=N,threads=1,first_ms=times[0],all_frames=stats(times),after_first=stats(times[1:]),
          timings_ms=times,trajectory_matches=bool(np.allclose(p,reference,atol=1e-5,rtol=1e-5)),
          max_pose_element_delta=float(np.max(np.abs(p-reference)))))
if __name__=="__main__":
    main()
