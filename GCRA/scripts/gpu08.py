"""Final single-view evaluation. Usage: gpu08.py SEQUENCE SUMA WEIGHTS OUT."""
import sys,json,os,subprocess
from pathlib import Path
import numpy as np
import torch,yaml
from collections import OrderedDict,defaultdict
from pose08 import load,digest
from metrics08 import summary
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.model_loader import load_model
from utils.datasets.kitti_paired import SemanticKITTIPairedDataset
from utils.single_view import SingleViewInference, identity_view_metadata
from fusion08 import evaluate, protocol, compare_poses

if os.environ.get('GCRA_ABLATION08') == '1':
    raise ValueError('Historical TTA ablations require their original pinned commit')
seq,suma,weights,out=[Path(x).resolve() for x in sys.argv[1:]]
os.chdir(ROOT)
root=seq.parent
out.mkdir(parents=True,exist_ok=True)
cfg=yaml.safe_load(Path('configs/adaptation/temporal_confidence_synth4d2kitti.yaml').read_text())
independent = os.environ.get('GCRA_SEQ10') == '1'
compare = os.environ.get('GCRA_COMPARE','')
if independent:
    if seq.name!=(compare or '10') or os.environ.get('GCRA_FUSION08')!='1':
        raise ValueError('Expected fusion10')
    poses={'kiss_icp':np.load(seq/f'kiss{seq.name}.npy',allow_pickle=False)}
else:
    poses,pairs=load(seq,ROOT/'reports/kiss08',suma)
scans=[seq/f'velodyne/{i:06d}.bin' for i in range(200)]
labels=[seq/f'labels/{i:06d}.label' for i in range(200)]
lut=np.full(65536,-2)
for k,v in yaml.safe_load(Path('utils/_resources/semantic-kitti.yaml').read_text())['learning_map'].items():
    lut[k]=v
def truth(i):
    g=lut[np.fromfile(labels[i],'<u4')&65535]
    if len(g)*16!=scans[i].stat().st_size or g.min()<-1 or g.max()>6:
        raise ValueError(f'Bad labels {i}')
    return g
support=sum(int((truth(i)>=0).sum()) for i in range(200))
if support<=0 or (not independent and support!=23358158):
    raise ValueError('Unexpected label support')
t=cfg["temporal_transfer"]; d=cfg["dataset"]
torch.manual_seed(1234); np.random.seed(1234)
device=torch.device("cuda")
model=load_model(cfg,str(weights),device)
ds=SemanticKITTIPairedDataset(dataset_path=str(root),sequence=seq.name,phase="all",frame_step_s=t["frame_step_s"],min_ego_distance=t["min_ego_distance"],voxel_size=d["voxel_size"],use_intensity=d.get("use_intensity",False))
single = SingleViewInference(model=model, voxel_size=d["voxel_size"], device=device)
cache=OrderedDict()
def infer(i):
    if i not in cache:
        x,f=ds.load_point_cloud(str(scans[i]))
        x=torch.from_numpy(x).to(device); f=torch.from_numpy(f).to(device)
        cache[i]=(x,{1:single(x,f)[0]})
        if len(cache)>12: cache.popitem(last=False)
    return cache[i]

if independent:
    if not ds.metadata_valid[seq.name] or len(ds.poses[seq.name])<200 or not np.isfinite(ds.poses[seq.name][:200]).all():
        raise ValueError('Missing KITTI pairing poses')
    pairs={i:ds.find_past_frame_idx(seq.name,i) for i in range(200)}
    pairs={i:j for i,j in pairs.items() if j is not None}
    if not pairs or not all(0<=j<i for i,j in pairs.items()):
        raise ValueError('Invalid sequence 10 schedule')
    if compare:
        poses['kitti']=np.asarray(ds.poses[seq.name][:200],dtype=np.float64)
    print(f'Sequence {seq.name} pairs',len(pairs),flush=True)
elif not ds.metadata_valid['08'] or not np.allclose(ds.poses['08'][:200],poses['kitti'],atol=5e-5):
    raise ValueError('Baseline convention mismatch')
if not independent: poses['kitti']=ds.poses['08'][:200]
if not independent and any(ds.find_past_frame_idx('08',i)!=pairs.get(i) for i in range(200)):
    raise ValueError('Pair mismatch')
if t['fusion_alpha']!=.8:
    raise ValueError('Protocol mismatch')
meta=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          weights=digest(weights),labels=[digest(f) for f in labels],torch=str(torch.__version__),
          gpu=torch.cuda.get_device_name(),views=identity_view_metadata(),params=t)
meta.update(protocol)
if compare:
    meta.update(pose=['kitti','kiss_icp'], pairing='kitti',protocol='pose_comparison_v1')
if independent:
    meta.update(sequence=seq.name,support=support,pairs=pairs,inputs=digest(seq/f'inputs{seq.name}.json'),
                kiss='1.2.3')
meta=json.loads(json.dumps(meta))
def write(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)
manifest=out/'manifest.json'
if manifest.exists() and json.loads(manifest.read_text())!=meta:
    raise ValueError('Resume metadata mismatch')
write(manifest,meta)
stats=defaultdict(lambda:np.zeros(98))
with torch.no_grad():
    for i in range(200):
        path=out/f'frame_{i:03}.json'
        if not path.exists():
            if compare:
                write(path, compare_poses(i,pairs.get(i),poses,infer,truth(i),t))
            else:
                write(path, evaluate(i, pairs.get(i), poses['kiss_icp'], infer, truth(i), t))
        for name,val in json.loads(path.read_text()).items():
            stats[name]+=np.array(val)
        if i%10==9:
            write(out/'results.json',dict(frames=i+1,complete=i==199,
                  metrics={k:summary(v) for k,v in stats.items()}))
            print(i+1,summary(stats['kiss_icp_source/all' if compare else 'source/all'])['miou'],flush=True)
