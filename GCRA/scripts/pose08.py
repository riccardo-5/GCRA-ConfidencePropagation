"""Read-only backends for the frozen sequence 08 benchmark."""
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root, report, suma):
    for name, expected in json.loads((report/'sha256.json').read_text()).items():
        if name == 'times.txt' and not (root/name).exists():
            continue
        if digest(root/name) != expected:
            raise ValueError(f'Unexpected input {name}')
    if digest(suma) != 'a3542bb46e42048609edd5c88a0a678f972a60b7bf3f592066a19ae05d48c36f':
        raise ValueError('Unexpected SuMa poses')
    tr = np.eye(4)
    line, = [l for l in (root/'calib.txt').read_text().splitlines() if l.startswith('Tr:')]
    tr[:3] = np.asarray(line.split()[1:], float).reshape(3,4)
    paths = dict(kitti=root/'poses.txt', kiss_icp=report/'kiss_lidar_to_world.txt', suma=suma)
    poses = {}
    for key, path in paths.items():
        p = np.tile(np.eye(4),(200,1,1))
        p[:,:3] = np.loadtxt(path,max_rows=200).reshape(200,3,4)
        if key != 'kiss_icp':
            p = np.linalg.inv(tr) @ p @ tr
        r = p[:,:3,:3]
        if not (np.isfinite(p).all() and np.allclose(r.transpose(0,2,1)@r,np.eye(3),atol=1e-4)
                and np.allclose(np.linalg.det(r),1,atol=1e-4) and np.allclose(p[0],np.eye(4),atol=1e-4)):
            raise ValueError(key)
        poses[key] = p
    idx = json.loads((report/'config.json').read_text())['target_to_source']
    pairs = {int(t):s for t,s in idx.items()}
    if len(pairs)!=185 or not all(0<=s<t<200 for t,s in pairs.items()):
        raise ValueError('Invalid schedule')
    return poses,pairs
