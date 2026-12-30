"""Frozen-pair GPU ablation. Usage: gpu08.py SEQUENCE SUMA WEIGHTS OUT."""
import sys,json,os,subprocess
from pathlib import Path
import numpy as np
import torch,yaml
from collections import OrderedDict,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pose08 import load,digest
from metrics08 import collect,summary
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.model_loader import load_model
from utils.datasets.kitti_paired import SemanticKITTIPairedDataset
from legacy.tta_wrapper import MinkowskiTTAWrapper
from utils.confidence_transfer import propagate_near_to_far_confidence

seq,suma,weights,out=[Path(x).resolve() for x in sys.argv[1:]]
os.chdir(ROOT)
root=seq.parent
out.mkdir(parents=True,exist_ok=True)
cfg=yaml.safe_load(Path('configs/adaptation/temporal_tta_synth4d2kitti.yaml').read_text())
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
t=cfg["temporal_tta"]; d=cfg["dataset"]
torch.manual_seed(1234); np.random.seed(1234)
device=torch.device("cuda")
model=load_model(cfg,str(weights),device)
ds=SemanticKITTIPairedDataset(dataset_path=str(root),sequence=seq.name,phase="all",frame_step_s=t["frame_step_s"],min_ego_distance=t["min_ego_distance"],voxel_size=d["voxel_size"],use_intensity=d.get("use_intensity",False))
wrappers={v:MinkowskiTTAWrapper(model=model,voxel_size=d["voxel_size"],num_views=v,device=device) for v in (1,4)}
single=[]
for view in wrappers[4].views_config:
    w=MinkowskiTTAWrapper(model=model,voxel_size=d["voxel_size"],num_views=1,device=device)
    w.views_config=[view]
    single.append(w)
cache=OrderedDict()
def infer(i):
    if i not in cache:
        x,f=ds.load_point_cloud(str(scans[i]))
        x=torch.from_numpy(x).to(device); f=torch.from_numpy(f).to(device)
        views=[w(x,f)[0] for w in (single[:1] if fusion else single)]
        if fusion:
            cache[i]=(x,{1:views[0]})
            if len(cache)>12: cache.popitem(last=False)
            return cache[i]
        avg=views[0].clone()
        for q in views[1:]: avg+=q
        cache[i]=(x,{1:views[0],4:avg/4,11:views[1],12:views[2],13:views[3]})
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
if len(single)!=4 or t['fusion_alpha']!=.8:
    raise ValueError('Protocol mismatch')
meta=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          weights=digest(weights),labels=[digest(f) for f in labels],torch=str(torch.__version__),
          gpu=torch.cuda.get_device_name(),views=wrappers[4].views_config,params=t)
ablation = os.environ.get('GCRA_ABLATION08') == '1'
fusion = os.environ.get('GCRA_FUSION08') == '1'
if fusion:
    from fusion08 import evaluate, protocol
    meta.update(protocol)
    if compare:
        from fusion08 import compare_poses
        meta.update(pose=['kitti','kiss_icp'], pairing='kitti',protocol='pose_comparison_v1')
    if independent:
        meta.update(sequence=seq.name,support=support,pairs=pairs,inputs=digest(seq/f'inputs{seq.name}.json'),
                    kiss='1.2.3',views=[single[0].views_config[0]])
if ablation:
    meta['protocol'] = 'target_gates_v1'
    meta['disagreement'] = 'at least two distinct argmax labels among the four current views'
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
keys=['r_near','r_far','conf_thresh_high','conf_thresh_low','knn_k','max_nn_dist','fusion_alpha','handle_dynamic_icp','tau_pseudo']
def frame(i):
    x,p=infer(i)
    g=truth(i)
    far=x.norm(dim=1).cpu().numpy()>t['r_far']
    masks={}
    probs={'source':p[1],'tta':p[4],**{f'view{k}':p[10+k] for k in (1,2,3)}}
    j=pairs.get(i)
    for v,prefix in [(1,'propagation'),(4,'gcra')]:
        for key,path in poses.items():
            name=prefix+'_'+key
            probs[name]=p[v]
            masks[name]=np.zeros(len(g),bool)
            if j is not None:
                xp,pp=infer(j)
                T=torch.from_numpy(np.linalg.inv(path[i])@path[j]).to(x)
                res=propagate_near_to_far_confidence(xp,pp[v],x,p[v],T,**{k:t[k] for k in keys})
                probs[name]=res['refined_probs']
                masks[name]=res['transfer_mask'].cpu().numpy().astype(bool)
            if v==4 and key=='kitti':
                for alpha in (.2,.4,.6):
                    alt=f'gcra_kitti_{alpha}'
                    probs[alt]=p[v]+(probs[name]-p[v])*(alpha/.8)
                    masks[alt]=masks[name]
    return collect(probs,masks,g,far,t['tau_pseudo'])
def ablation_frame(i):
    from metrics08 import counts

    x, predictions = infer(i)
    labels = truth(i)
    far = x.norm(dim=1) > t['r_far']
    votes = torch.stack([predictions[k].argmax(1) for k in (1, 11, 12, 13)])
    disagree = (votes != votes[0]).any(dim=0)
    regions = {'all': np.ones(len(labels), bool), 'far': far.cpu().numpy()}
    output = {}

    def record(name, probabilities, masks):
        confidence, predicted = probabilities.max(dim=1)
        y = predicted.cpu().numpy()
        c = confidence.cpu().numpy()
        for region, mask in masks.items():
            output[f'{name}/{region}'] = counts(y, c, labels, mask, t['tau_pseudo'])

    split = {'agree': (~disagree).cpu().numpy(), 'disagree': disagree.cpu().numpy()}
    j = pairs.get(i)
    for v, base, prefix in [(1, 'source', 'propagation'), (4, 'tta', 'gcra')]:
        current = predictions[v]
        record(base, current, {**regions, **split})
        low = current.max(dim=1).values < t['conf_thresh_low']
        gates = {'or': far | low, 'distance': far, 'confidence': low,
                 'and': far & low, 'agree': ~disagree, 'disagree': disagree}
        for pose, trajectory in poses.items():
            fused = current
            transferred = torch.zeros_like(far)
            if j is not None:
                xp, previous = infer(j)
                transform = torch.from_numpy(np.linalg.inv(trajectory[i]) @ trajectory[j]).to(x)
                result = propagate_near_to_far_confidence(
                    xp, previous[v], x, current, transform, **{k: t[k] for k in keys})
                fused = result['refined_probs']
                transferred = result['transfer_mask'].bool()
                if (transferred & ~gates['or']).any():
                    raise ValueError('Transfer outside original eligibility')
            # Fusion is pointwise. Revert rejected targets to their original prediction.
            for gate, eligible in gates.items():
                active = transferred & eligible
                method = f'{prefix}_{pose}_{gate}'
                selected = torch.where(active[:, None], fused, current)
                mask = active.cpu().numpy()
                record(method, selected, {**regions, 'transferred': mask})
                record(method, current, {'before_transfer': mask})
    return output


with torch.no_grad():
    for i in range(200):
        path=out/f'frame_{i:03}.json'
        if not path.exists():
            if compare:
                write(path, compare_poses(i,pairs.get(i),poses,infer,truth(i),t))
            elif fusion:
                write(path, evaluate(i, pairs.get(i), poses['kiss_icp'], infer, truth(i), t))
            else:
                write(path, ablation_frame(i) if ablation else frame(i))
        for name,val in json.loads(path.read_text()).items():
            stats[name]+=np.array(val)
        if i%10==9:
            write(out/'results.json',dict(frames=i+1,complete=i==199,
                  metrics={k:summary(v) for k,v in stats.items()}))
            print(i+1,summary(stats['kiss_icp_source/all' if compare else 'source/all'])['miou'],flush=True)
