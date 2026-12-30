"""CPU-only sequence 08 audit. Run with uv run --script validate_kiss.py ROOT OUTPUT.
ROOT contains velodyne/, poses.txt, calib.txt and optionally times.txt.
OUTPUT must be new. No model, labels or updates to KITTI files.
"""
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["kiss-icp==1.2.3", "numpy==1.26.4", "scipy==1.13.1"]
# ///
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import hashlib
import json
import sys
from pathlib import Path
from importlib.metadata import distributions

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from kiss_icp.config import load_config
from kiss_icp.kiss_icp import KissICP
from kiss_icp.pybind import kiss_icp_pybind as native

N = 200
STEP, MIN_TRAVEL = 15, 10.0
NEAR, FAR, MATCH = 20., 25., .30


def check(p):
    r = p[:3, :3]
    if (p.shape != (4, 4) or not np.isfinite(p).all()
            or not np.allclose(p[3], [0, 0, 0, 1])
            or np.linalg.norm(r.T @ r - np.eye(3)) > 1e-4
            or abs(np.linalg.det(r) - 1) > 1e-4):
        raise ValueError(f"Invalid SE(3): {p}")
    return p


def matrix(row):
    return check(np.vstack([np.asarray(row, float).reshape(3, 4), [0, 0, 0, 1]]))


def relative(poses, s, t):
    return np.linalg.inv(poses[t]) @ poses[s]


def errors(ref, est):
    delta = np.linalg.inv(ref) @ est
    return dict(m=float(np.linalg.norm(delta[:3, 3])),
                deg=float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())))


def pairs(poses):
    # Frozen GCRA 89ec488 sampling rule, including fallback.
    xyz = poses[:, :3, 3].astype(np.float32)
    for t in range(1, len(poses)):
        s = next((i for i in range(t-1, max(-1, t-3*STEP-1), -1)
                  if np.linalg.norm(xyz[t]-xyz[i]) >= MIN_TRAVEL), t-STEP)
        if s >= 0:
            yield s, t


def geometry(source, target, transform):
    # Directed target-to-source 1-NN on raw points, no confidence filtering.
    aligned = source @ transform[:3, :3].T + transform[:3, 3]
    d = cKDTree(aligned).query(target, workers=4)[0]
    return dict(overlap=float(np.mean(d <= MATCH)), median_m=float(np.median(d)),
                p95_m=float(np.percentile(d, 95)))


def describe(values):
    a = np.array(values)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max()))


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}

    def read(path):
        data = (root/path).read_bytes()
        hashes[path] = hashlib.sha256(data).hexdigest()
        return data

    def save(name, value):
        tmp = out/(name+'.tmp')
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
        tmp.replace(out/name)

    tr, = [matrix(line.split()[1:]) for line in read('calib.txt').decode().splitlines()
           if line.startswith('Tr:')]
    rows = np.loadtxt(read('poses.txt').splitlines(), max_rows=N)
    if rows.shape != (N, 12):
        raise ValueError('Missing reference poses')
    ref = np.stack([check(np.linalg.inv(tr) @ matrix(row) @ tr) for row in rows])
    timing = None
    if (root/'times.txt').exists():
        times = np.loadtxt(read('times.txt').splitlines(), max_rows=N)
        if times.shape != (N,) or not np.isfinite(times).all() or not (np.diff(times)>0).all():
            raise ValueError('Frame timestamps')
        timing = describe(np.diff(times))
    config = load_config(None, None)
    config.data.deskew = False
    config.registration.max_num_threads = 1
    odom = KissICP(config)
    schedule = dict((t, s) for s, t in pairs(ref))
    save('config.json', dict(kiss=config.model_dump(), frame_dt_s=timing,
         kitti_scan_correction=True, sequence='08', frames=N, step=STEP,
         min_travel=MIN_TRAVEL, near=NEAR, far=FAR, match=MATCH,
         target_to_source=schedule, python=sys.version,
         script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         packages={d.name:d.version for d in distributions()}))
    poses, records, cache = [], [], {}
    for t in range(N):
        raw = read(f'velodyne/{t:06d}.bin')
        if not raw or len(raw)%16:
            raise ValueError(f'Bad XYZI length at {t}')
        scan = np.frombuffer(raw, '<f4').reshape(-1, 4)
        if not np.isfinite(scan).all():
            raise ValueError(f'Nonfinite scan {t}')
        x = scan[:, :3].astype(float)
        corrected = np.asarray(native._correct_kitti_scan(native._Vector3dVector(x)))
        odom.register_frame(corrected, np.array([]))
        poses.append(check(odom.last_pose.copy()))
        radius = np.linalg.norm(x, axis=1)
        cache[t] = x, x[radius < NEAR]
        cache.pop(t-3*STEP-1, None)
        if t in schedule:
            s = schedule[t]
            a, b = relative(ref, s, t), relative(poses, s, t)
            entry = dict(s=s, t=t, **errors(a, b))
            for region, src, dst in [('all', cache[s][0], x),
                                     ('near_far', cache[s][1], x[radius > FAR])]:
                entry[region] = {key:geometry(src, dst, mat)
                                 for key, mat in [('kitti', a), ('kiss', b)]}
            records.append(entry)
        if (t+1)%10 == 0:
            save('progress.json', dict(frames=t+1, sha256=hashes,
                 lidar_to_world=np.array(poses).tolist(), pairs=records))
            print(t+1, len(records), flush=True)
    stats = {k:describe([r[k] for r in records]) for k in ('m','deg')}
    for region in ('all','near_far'):
        for metric in ('overlap','median_m','p95_m'):
            a, b = [np.array([r[region][key][metric] for r in records])
                    for key in ('kitti','kiss')]
            stats[region+'_'+metric] = dict(kitti=a.mean(), kiss=b.mean(),
                paired_delta=describe(b-a), positive=int((b>a).sum()))
    np.savetxt(out/'kiss_lidar_to_world.txt', np.array(poses)[:, :3].reshape(N,12))
    save('summary.json', dict(pairs=len(records), endpoint=errors(
        relative(ref, N-1, 0), relative(poses, N-1, 0)), **stats))
    print((out/'summary.json').read_text())


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
