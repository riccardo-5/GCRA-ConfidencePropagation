"""Run in a fresh directory after fetch08.py. Arguments: sequence root, audit report folder."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

root,report=map(Path,sys.argv[1:])
n=200
hashes=json.loads((report/'sha256.json').read_text())
for name,digest in hashes.items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
        raise ValueError(name)
def calib(file):
    return {s.split(':')[0]:np.fromstring(s.split(':')[1],sep=' ') for s in Path(file).read_text().splitlines() if s.startswith(('R:','T:','R_rect_00:','Tr:'))}
def rt(name):
    d=calib('2011_09_30/calib_'+name+'.txt')
    m=np.eye(4)
    m[:3,:3]=d['R'].reshape(3,3)
    m[:3,3]=d['T']
    return m
def poses(path):
    p=np.tile(np.eye(4),(n,1,1))
    p[:,:3]=np.loadtxt(path,max_rows=n).reshape(n,3,4)
    return p
inv=np.linalg.inv
tr=np.eye(4)
tr[:3]=calib(root/'calib.txt')['Tr'].reshape(3,4)
rect=np.eye(4)
rect[:3,:3]=calib('2011_09_30/calib_cam_to_cam.txt')['R_rect_00'].reshape(3,3)
print('Tr max abs',abs(tr-rect@rt('velo_to_cam')).max())
imu=rt('imu_to_velo')
k=inv(tr)@poses(root/'poses.txt')@tr
u=inv(tr)@poses('suma.txt')@tr
b=poses(report/'kiss_lidar_to_world.txt')
o=np.loadtxt('oxts.txt')
lat,lon=np.radians(o[:,:2]).T
p=np.tile(np.eye(4),(n,1,1))
p[:,:3,:3]=Rotation.from_euler('xyz',o[:,3:6]).as_matrix()
p[:,:2,3]=6378137*np.cos(lat[0])*np.c_[lon,np.log(np.tan(np.pi/4+lat/2))]
p[:,2,3]=o[:,2]
raw=imu@inv(p[0])@p@inv(imu)
def clock(name):
    return np.array(Path(name+'.txt').read_text().splitlines()[1100:1300],dtype='datetime64[ns]').astype('int64')
cam=clock('cam')
times=np.loadtxt(root/'times.txt')[:n]
print('max clock residual ms',np.max(abs((cam-cam[0])/1e6-times*1000)))
for name in ['cam','lidar','imu','start','end']:
    t=clock(name)
    assert (np.diff(t)>0).all()
    print(name,'ms vs camera min median max',np.percentile((t-cam)/1e6,[0,50,100]))
assert np.all((clock('start')<=cam)&(cam<=clock('end')))
for i in [0,15,30,40,99,199]:
    a=np.fromfile(f'{1100+i}.bin','<f4').reshape(-1,4)
    x=np.fromfile(root/f'velodyne/{i:06d}.bin','<f4').reshape(-1,4)
    assert np.array_equal(a[:,3],x[:,3])
    print(i,len(a),'intensities matched')
print('altitude change m',o[[0,50,100,199],2]-o[0,2])
print('z in initial lidar frame at 0,50,100,199')
for name,q in [('KITTI',k),('OXTS',raw),('SuMa',u),('KISS',b)]:
    print(name,q[[0,50,100,199],2,3])
    assert np.max(abs(np.linalg.det(q[:,:3,:3])-1))<1e-4
schedule=json.loads((report/'config.json').read_text())['target_to_source']
t=np.array(list(map(int,schedule)))
s=np.array(list(schedule.values()))
def rel(q):
    return inv(q[t])@q[s]
def compare(a,b):
    d=inv(a)@b
    return np.linalg.norm(d[:,:3,3],axis=1),np.degrees(Rotation.from_matrix(d[:,:3,:3]).magnitude())
for name,a,c in [('K-O',k,raw),('K-S',k,u),('B-S',b,u),('B-O',b,raw)]:
    print(name,'median p95 max m deg',np.percentile(compare(rel(a),rel(c)),[50,95,100],axis=1))
for lag in range(-3,4):
    print('lag',lag,'KITTI-OXTS median m',np.median(compare(k[3:-3],raw[3+lag:n-3+lag])[0]))
np.savetxt('z08.csv',np.c_[np.arange(n),times,o[:,2]-o[0,2],k[:,2,3],raw[:,2,3],u[:,2,3],b[:,2,3]],delimiter=',',fmt='%.9g',header='frame,time_s,delta_alt_m,kitti_z,raw_z,suma_z,kiss_z',comments='')
for i in [30,40]:
    x,y,z,_=np.fromfile(f'{1100+i}.bin','<f4').reshape(-1,4).T
    band=(abs(y)<1.2)&(x>3)&(x<10)
    print('raw road proxy',i,band.sum(),np.percentile(z[band],[10,50,90]))
print('OXTS 30-40 alt, horizontal velocity median, upward velocity median',
      o[40,2]-o[30,2],np.median(np.hypot(*o[30:41,6:8].T)),np.median(o[30:41,10]))
import cv2 as cv
cv.setNumThreads(1)
P0,P1=[np.array(line.split()[1:],float).reshape(3,4)
       for line in (root/'calib.txt').read_text().splitlines()[:2]]
K=P0[:,:3].copy()
def stereo(i,j):
    cv.setRNGSeed(17)
    left,right,target=[cv.imread(f'{a}_{b}.png',0) for a,b in [(i,0),(i,1),(j,0)]]
    detector=cv.SIFT_create()
    def features(image):
        kp,d=detector.detectAndCompute(image,None)
        return np.float32([v.pt for v in kp]),d
    l,ld=features(left)
    def matches(image):
        pts,d=features(image)
        return {a.queryIdx:pts[a.trainIdx] for a,b in cv.BFMatcher().knnMatch(ld,d,k=2)
                if a.distance<0.75*b.distance}
    r=matches(right)
    t=matches(target)
    ids=sorted(r.keys()&t.keys())
    L=l[ids]
    R=np.array([r[h] for h in ids])
    T=np.array([t[h] for h in ids])
    mask=(abs(L[:,1]-R[:,1])<1)&(L[:,0]-R[:,0]>8)
    X=cv.triangulatePoints(P0,P1,L[mask].T,R[mask].T)
    X=np.ascontiguousarray((X[:3]/X[3]).T,dtype=float)
    y=T[mask].astype(float)
    ok,rv,tv,idx=cv.solvePnPRansac(X,y,K,None,iterationsCount=1000,
        reprojectionError=2.,confidence=.999,flags=cv.SOLVEPNP_EPNP)
    if not ok or len(idx)<15:
        raise ValueError(f'Weak stereo support {i} {j}')
    h=idx.ravel()
    rv,tv=cv.solvePnPRefineLM(X[h],y[h],K,None,rv,tv)
    m=np.eye(4)
    m[:3,:3]=cv.Rodrigues(rv)[0]
    m[:3,3]=tv.ravel()
    err=np.linalg.norm(cv.projectPoints(X[h],rv,tv,K,None)[0][:,0]-y[h],axis=1)
    return inv(tr)@m@tr,len(h),len(X),np.median(err)
for i,j in [(0,15),(20,30),(30,40),(40,50)]:
    f,h,total,err=stereo(i,j)
    rev,h2,total2,err2=stereo(j,i)
    print(i,j,'inliers, total, median px',h,total,err,h2,total2,err2)
    print('z target from source: stereo, reverse inverted, KITTI, OXTS, SuMa, KISS',
          np.round([f[2,3],inv(rev)[2,3]]+[(inv(q[j])@q[i])[2,3] for q in (k,raw,u,b)],4))
