"""Post-hoc sensitivity analysis, not a deployable estimator.
Substitute only the target-frame z translation with KISS-ICP's value.
Use the same reference schedule and raw clouds, with exact bounded NN.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from validate_kiss import relative, matrix, N, MATCH

root, out = map(Path, sys.argv[1:])
tr, = [matrix(line.split()[1:]) for line in (root/'calib.txt').read_text().splitlines()
       if line.startswith('Tr:')]
ref = np.stack([np.linalg.inv(tr) @ matrix(row) @ tr
                for row in np.loadtxt(root/'poses.txt')[:N]])


def scan(i):
    return np.fromfile(root/f'velodyne/{i:06d}.bin','<f4').reshape(-1,4)[:,:3].astype(float)


def evaluate(progress):
    poses = np.array(progress['lidar_to_world'])
    for r in progress['pairs']:
        s, t = r['s'], r['t']
        a, b = [relative(p, s, t) for p in (ref, poses)]
        a[2,3] = b[2,3]
        src = scan(s) @ a[:3,:3].T + a[:3,3]
        d = cKDTree(src).query(scan(t),distance_upper_bound=MATCH,workers=2)[0]
        yield [s,t,r['all']['kitti']['overlap'],np.isfinite(d).mean(),r['all']['kiss']['overlap']]


if __name__ == '__main__':
    progress = json.loads((out/'progress.json').read_text())
    if progress['frames'] != N:
        raise ValueError('Incomplete odometry')
    rows = np.array(list(evaluate(progress)))
    np.savetxt(out/'control.csv',rows,delimiter=',',fmt='%.10g',comments='',
               header='s,t,kitti,kitti_with_kiss_z,kiss')
    print(rows[:,2:].mean(axis=0))
