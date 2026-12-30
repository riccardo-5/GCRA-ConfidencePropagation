"""Exploratory vertical diagnostic. Run after validate_kiss.py with same arguments."""
import sys
import json
from pathlib import Path
import numpy as np
from validate_kiss import matrix, relative, describe, N

root, out = map(Path, sys.argv[1:])
tr, = [matrix(line.split()[1:]) for line in (root/'calib.txt').read_text().splitlines()
       if line.startswith('Tr:')]
ref = np.stack([np.linalg.inv(tr) @ matrix(row) @ tr
                for row in np.loadtxt(root/'poses.txt')[:N]])
progress = json.loads((out/'progress.json').read_text())
poses = np.array(progress['lidar_to_world'])
if len(poses) != N:
    raise ValueError('Incomplete odometry')
rows = []
for r in progress['pairs']:
    s, t = r['s'], r['t']
    a, b = [relative(p, s, t) for p in (ref, poses)]
    d = a[:3, 3]-b[:3, 3]
    rows.append([s,t,*d,np.linalg.norm(d[:2]),abs(d[2]),
                 r['all']['kiss']['overlap']-r['all']['kitti']['overlap']])
x = np.array(rows)
np.savetxt(out/'components.csv', x, delimiter=',', fmt='%.9g', comments='',
           header='s,t,dx_m,dy_m,dz_m,horizontal_m,vertical_abs_m,delta_overlap')
report = dict(horizontal_m=describe(x[:,5]), vertical_abs_m=describe(x[:,6]),
              vertical_larger=int(sum(x[:,6]>x[:,5])),
              vertical_squared_share=float(sum(x[:,6]**2)/sum(x[:,5]**2+x[:,6]**2)),
              z_at_100_m=[float(p[100,2,3]) for p in (ref,poses)])
print(json.dumps(report, indent=2))
