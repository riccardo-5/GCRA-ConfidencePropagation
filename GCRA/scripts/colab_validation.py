"""Paired offline ablation on 200 official scans; no weight updates."""
import os, sys, json, time, subprocess, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
OUT=Path("/content/gcra_reports")
OUT.mkdir(exist_ok=True)
report={"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"status":"running"}
def save():
    (OUT/"latest.json").write_text(json.dumps(report,indent=2,allow_nan=False))
try:
    import numpy as np
    import yaml
    import torch
    from remotezip import RemoteZip
    from generate_pseudo_labels import load_model
    from utils.datasets.kitti_paired import SemanticKITTIPairedDataset
    from utils.tta_wrapper import MinkowskiTTAWrapper
    from utils.confidence_transfer import propagate_near_to_far_confidence
    from collections import OrderedDict
    from tqdm import tqdm
    root=Path("/content/gcra_verified_dataset/sequences")
    labels=root/"08/labels"
    labels.mkdir(exist_ok=True)
    scans=sorted((root/"08/velodyne").glob("*.bin"))
    assert [p.stem for p in scans]==[f"{i:06d}" for i in range(200)]
    if not all((labels/(p.stem+".label")).exists() for p in scans):
        url="https://www.semantic-kitti.org/assets/data_odometry_labels.zip"
        with RemoteZip(url) as z:
            names={Path(n).name:n for n in z.namelist() if "/sequences/08/labels/" in "/"+n}
            for p in scans:
                name=p.stem+".label"
                data=z.read(names[name])
                assert len(data)==p.stat().st_size//4
                (labels/name).write_bytes(data)
    cfg=yaml.safe_load(Path("configs/adaptation/temporal_tta_synth4d2kitti.yaml").read_text())
    mapping=yaml.safe_load(Path("utils/_resources/semantic-kitti.yaml").read_text())["learning_map"]
    lut=np.full(65536,-2,dtype=np.int64)
    for k,v in mapping.items(): lut[k]=v
    for p in scans:
        gt=np.fromfile(labels/(p.stem+".label"),dtype=np.uint32)
        assert gt.size==p.stat().st_size//16
        assert (lut[gt & 65535]>=-1).all()
    report["ground_truth"]="200 labels checked for point count and known IDs"
    save()
    t=cfg["temporal_tta"]; d=cfg["dataset"]
    torch.manual_seed(1234); np.random.seed(1234)
    device=torch.device("cuda")
    model=load_model(cfg,"../pre_trained_model/source/synth4dkitti/epoch=99-step=12499-weights-only.ckpt",device)
    ds=SemanticKITTIPairedDataset(dataset_path=str(root),sequence="08",phase="all",frame_step_s=t["frame_step_s"],min_ego_distance=t["min_ego_distance"],voxel_size=d["voxel_size"],use_intensity=d.get("use_intensity",False))
    wrappers={v:MinkowskiTTAWrapper(model=model,voxel_size=d["voxel_size"],num_views=v,device=device) for v in (1,4)}
    cache=OrderedDict()
    def infer(i):
        if i not in cache:
            x,f=ds.load_point_cloud(str(scans[i]))
            x=torch.from_numpy(x).to(device); f=torch.from_numpy(f).to(device)
            cache[i]=(x,{v:w(x,f)[0] for v,w in wrappers.items()})
            if len(cache)>46: cache.popitem(last=False)
        return cache[i]
    names=["source","tta","propagation","gcra"]
    regions=["all","near","middle","far","transferred","transferred_far"]
    stats={n:{r:{"cm":np.zeros((7,7),dtype=np.int64),"count":0,"accepted":0,"correct_accepted":0,"conf":0.} for r in regions} for n in names}
    transfers={n:0 for n in names}
    far_transfers={n:0 for n in names}
    tau=t["tau_pseudo"]
    def accumulate(n,r,mask,gt,pred,conf):
        a=stats[n][r]; mask=mask & (gt>=0)
        g=gt[mask]; y=pred[mask]; c=conf[mask]
        a["cm"]+=np.bincount(g*7+y,minlength=49).reshape(7,7)
        accepted=c>=tau
        a["count"]+=len(g); a["accepted"]+=int(accepted.sum())
        a["correct_accepted"]+=int(((g==y)&accepted).sum())
        a["conf"]+=float(c.sum(dtype=np.float64))
    start=time.monotonic()
    with torch.no_grad():
        for i in tqdm(range(200)):
            x,p=infer(i)
            gt=lut[np.fromfile(labels/(scans[i].stem+".label"),dtype=np.uint32)&65535]
            radius=x.norm(dim=1).cpu().numpy()
            j=ds.find_past_frame_idx("08",i)
            valid=j is not None and ds.metadata_valid["08"] and 0<=j<i
            results={}
            for v,base,prop in [(1,"source","propagation"),(4,"tta","gcra")]:
                results[base]=p[v]
                mask=np.zeros(len(gt),dtype=bool)
                results[prop]=p[v]
                if valid:
                    xp,pp=infer(j)
                    poses=ds.poses["08"]
                    T=torch.from_numpy(np.linalg.inv(poses[i])@poses[j]).to(device)
                    res=propagate_near_to_far_confidence(xp,pp[v],x,p[v],T,**{k:t[k] for k in ["r_near","r_far","conf_thresh_high","conf_thresh_low","knn_k","max_nn_dist","fusion_alpha","handle_dynamic_icp","tau_pseudo"]})
                    results[prop]=res["refined_probs"]
                    mask=res["transfer_mask"].cpu().numpy()
                transfers[prop]+=int(mask.sum())
                far_transfers[prop]+=int((mask&(radius>t["r_far"])).sum())
                for n in (base,prop):
                    c,y=results[n].max(dim=1)
                    c=c.cpu().numpy(); y=y.cpu().numpy()
                    for r,m in [("all",np.ones(len(gt),bool)),("near",radius<t["r_near"]),("middle",(radius>=t["r_near"])&(radius<=t["r_far"])),("far",radius>t["r_far"]),("transferred",mask),("transferred_far",mask&(radius>t["r_far"]))]:
                        accumulate(n,r,m,gt,y,c)
    def summarize(a):
        cm=a["cm"]; union=cm.sum(0)+cm.sum(1)-cm.diagonal()
        iou=[float(cm[i,i]/union[i]) if union[i] else None for i in range(7)]
        present=[x for x in iou if x is not None]
        return {"points":a["count"],"miou":float(np.mean(present)) if present else None,"iou":iou,"accuracy":float(cm.trace()/a["count"]) if a["count"] else None,"coverage":a["accepted"]/a["count"] if a["count"] else None,"pseudo_accuracy":a["correct_accepted"]/a["accepted"] if a["accepted"] else None,"mean_confidence":a["conf"]/a["count"] if a["count"] else None}
    report["metrics"]={n:{r:summarize(a) for r,a in stats[n].items()} for n in names}
    report["transfers"]=transfers
    report["far_transfers"]=far_transfers
    report["seconds"]=time.monotonic()-start
    report["status"]="passed"
except Exception as e:
    import traceback
    report["status"]="failed"
    report["error"]=traceback.format_exc()[-4000:]
finally:
    save()
    print(json.dumps(report,indent=2))
sys.exit(report["status"]!="passed")
