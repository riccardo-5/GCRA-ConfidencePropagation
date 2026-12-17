"""Stage KITTI odometry 10 and compute native LiDAR poses in an isolated process."""
from pathlib import Path
import sys, json, zipfile, zlib, hashlib, time
import numpy as np
from remotezip import RemoteZip
from kiss_icp.config import load_config
from kiss_icp.kiss_icp import KissICP
from kiss_icp.pybind import kiss_icp_pybind as native

data, cache, labels = map(Path, sys.argv[1:])
base = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_'
seq = data.name
if seq not in ('09','10') or cache.name != seq:
    raise ValueError('Unexpected dataset')
prefix = f'dataset/sequences/{seq}/'
N = 200
hashes = {}

def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_bytes(content)
    tmp.replace(path)

def stage(archive, member, name):
    info = archive.getinfo(member)
    path = cache/name
    raw = path.read_bytes() if path.exists() else b''
    if len(raw) != info.file_size or zlib.crc32(raw) != info.CRC:
        raw = archive.read(member)
        put(path, raw)
    hashes[name] = hashlib.sha256(raw).hexdigest()
    put(data/name, raw)

def fetch(kind, entries):
    for attempt in range(4):
        try:
            with RemoteZip(base + kind + '.zip', timeout=90) as archive:
                for n, (member, name) in enumerate(entries):
                    stage(archive, member, name)
                    if n % 25 == 24:
                        print(kind, n+1, flush=True)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)

fetch('poses', [(f'dataset/poses/{seq}.txt', 'poses.txt')])
fetch('calib', [(prefix+n,n) for n in ('times.txt','calib.txt')])
times = np.loadtxt(data/'times.txt')[:N]
if len(times)!=N or not np.isfinite(times).all() or not (np.diff(times)>0).all():
    raise ValueError('Invalid timestamps')
with zipfile.ZipFile(labels) as archive:
    for i in range(N):
        name = f'labels/{i:06d}.label'
        stage(archive,prefix+name,name)
names = [f'velodyne/{i:06d}.bin' for i in range(N)]
fetch('velodyne', [(prefix+n,n) for n in names])
config = load_config(None, None)
config.data.deskew = False
config.registration.max_num_threads = 1
ref = Path(__file__).resolve().parents[1]/'reports/kiss08/config.json'
odom = KissICP(config)
if json.loads(config.model_dump_json()) != json.loads(ref.read_text())['kiss']:
    raise ValueError('KISS configuration differs from sequence 08')
if (cache/f'inputs{seq}.json').exists() and (cache/f'kiss{seq}.npy').exists():
    saved = json.loads((cache/f'inputs{seq}.json').read_text())
    raw = (cache/f'kiss{seq}.npy').read_bytes()
    if saved == dict(hashes, **{f'kiss{seq}.npy':hashlib.sha256(raw).hexdigest()}):
        put(data/f'kiss{seq}.npy',raw)
        put(data/f'inputs{seq}.json',(cache/f'inputs{seq}.json').read_bytes())
        print(f'Reused sequence {seq} poses',flush=True)
        sys.exit(0)
poses = []
for i, name in enumerate(names):
    scan = np.fromfile(data/name,'<f4').reshape(-1,4)
    if not len(scan) or len(scan)*4 != (data/f'labels/{i:06d}.label').stat().st_size or not np.isfinite(scan).all():
        raise ValueError(name)
    x = scan[:,:3].astype(float)
    odom.register_frame(np.asarray(native._correct_kitti_scan(native._Vector3dVector(x))), np.array([]))
    poses.append(odom.last_pose.copy())
    if i%25==24:
        print('KISS-ICP',i+1,flush=True)
p = np.stack(poses)
r = p[:,:3,:3]
if not (np.isfinite(p).all() and np.allclose(p[0],np.eye(4),atol=1e-4)
        and np.allclose(r.transpose(0,2,1)@r,np.eye(3),atol=1e-4)
        and np.allclose(np.linalg.det(r),1,atol=1e-4) and np.allclose(p[:,3],[0,0,0,1])):
    raise ValueError('Invalid KISS trajectory')
np.save(data/f'kiss{seq}.npy',p,allow_pickle=False)
hashes[f'kiss{seq}.npy'] = hashlib.sha256((data/f'kiss{seq}.npy').read_bytes()).hexdigest()
for name, raw in [(f'kiss{seq}.npy',(data/f'kiss{seq}.npy').read_bytes()),
                  (f'inputs{seq}.json',json.dumps(hashes,sort_keys=True).encode())]:
    put(cache/name,raw)
    put(data/name,raw)
